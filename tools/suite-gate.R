#!/usr/bin/env Rscript
# Suite-record step of the merge gate (called by tools/merge-gate; not for
# agents). Pure R on two TSVs plus git: no GPU, no package load.
#
#   Rscript tools/suite-gate.R --record <tsv> --new <suite.tsv> --out <gate dir>
#                              [--base-ref main] [--known tools/suite-known-skips.tsv]
#                              [--record-commit <sha>]
#
# A test that passed on main and now skips (or is gone) costs nothing in the
# suite's own verdict, so the gate keeps a per-test record of the suite the way
# it keeps one of the conformance run (#315). <record> is
# scratchpad/parity/suite_baseline.tsv in the main checkout (file, test,
# status), written only by tools/merge-queue after a passing, merged gate;
# <suite.tsv> is this gate's run (tools/run-tests.R --out).
#
# Run from the gate's worktree, HEAD at the candidate (main + the squashed
# feature); <base-ref> is still the pre-merge main. The record is taken at a
# main commit that tools/merge-queue stores beside it (suite_baseline.commit,
# one line; or --record-commit): "changes that test file" below is measured
# against that commit when it is a commit of <base-ref>'s history, so a merge
# the record missed (a failed write, an interrupted queue) does not turn its
# renames and deletions into regressions of the next pull request. With no such
# commit, or one that is not in that history, it is measured against <base-ref>;
# the output says which. Rules, per (file, test):
# the number of `pass` rows in the record (duplicate names are counted) must be
# met by the new run. A shortfall (the test now skips, fails, errors or is
# gone) is
#   accepted      the known list names it (file, test, reason: `file<TAB>test<TAB>reason`,
#                 the reason is required; the candidate's working copy is read,
#                 so the change shows in the pull request's diff),
#   reclassified  the candidate changes that test file against that reference
#                 (a rename, a deletion, an edited skip: visible in the diff);
#                 for a `<file>@sorted0` row (the zero-threshold run, #317) also
#                 when it changes that run's selection inputs
#                 (tools/test-sorted0-exclude.txt, tools/test-serial.txt,
#                 tools/run-tests.R, tools/run-tests-lib.R, the helper and setup
#                 files of tests/testthat/),
#   a regression  otherwise.
# New tests and skip -> pass changes are fine.
#
# A missing record fails, unless CUPLYR_SUITE_RECORD_INIT=1 (the first
# recording, see tools/merge-queue: a queue script that has the ratchet writes
# the record after the merge; this script never does). A record that is there
# but empty or unreadable, an empty new run and a known list row without a
# reason are errors, never a pass.
#
# Writes into <gate dir>: suite_regressions.txt, suite_reclassified.txt,
# suite_known_skips_accepted.txt, suite_known_skips_stale.txt (one "file ::
# test" per line), and prints `suite record: ...` lines, the reclassified
# tests, the accepted known skips among them and the known-skips rows nobody
# needs any more (the test passes again, or this run has no such test: never a
# failure, a reminder to remove the row) (the first 20 of each; the files hold
# all). Exit 0 = PASS, 3 = FAIL; anything else is a script error (also a FAIL).

args <- commandArgs(trailingOnly = TRUE)
opt <- function(name, default = NULL) {
  i <- match(name, args)
  if (is.na(i)) {
    if (is.null(default)) stop("missing ", name, call. = FALSE)
    return(default)
  }
  if (i == length(args)) stop(name, " needs a value", call. = FALSE)
  args[[i + 1L]]
}
record_path <- opt("--record")
new_path <- opt("--new")
out <- opt("--out")
base_ref <- opt("--base-ref", "main")
known_path <- opt("--known", "tools/suite-known-skips.tsv")
record_commit_arg <- opt("--record-commit", "")
first_recording <- identical(Sys.getenv("CUPLYR_SUITE_RECORD_INIT"), "1")
zero_suffix <- "@sorted0"

git <- function(...) suppressWarnings(system2("git", c(...), stdout = TRUE, stderr = TRUE))
git_status <- function(x) if (is.null(attr(x, "status"))) 0L else attr(x, "status")

read_tsv <- function(path, what, required) {
  d <- tryCatch(
    utils::read.delim(path, sep = "\t", quote = "", stringsAsFactors = FALSE,
                      colClasses = "character", na.strings = character(), comment.char = ""),
    error = function(e) stop(what, " ", path, " is unreadable: ", conditionMessage(e), call. = FALSE)
  )
  miss <- setdiff(required, names(d))
  if (length(miss) > 0L) {
    stop(what, " ", path, " lacks the column(s) ", paste(miss, collapse = ", "), call. = FALSE)
  }
  d
}
keys <- function(d) paste(d$file, d$test, sep = "\r")
label <- function(k) sub("\r", " :: ", k, fixed = TRUE)

if (!dir.exists(out)) dir.create(out, recursive = TRUE)
write_list <- function(name, k) {
  writeLines(if (length(k) > 0L) label(k) else character(), file.path(out, name))
}

if (git_status(git("rev-parse", "--verify", "-q", paste0(base_ref, "^{commit}"))) != 0L) {
  stop("base ref '", base_ref, "' is not a commit", call. = FALSE)
}

new <- read_tsv(new_path, "the suite run", c("file", "test", "status"))
if (nrow(new) == 0L) stop("the suite run ", new_path, " has no rows", call. = FALSE)

if (!file.exists(record_path)) {
  write_list("suite_regressions.txt", character())
  write_list("suite_reclassified.txt", character())
  write_list("suite_known_skips_accepted.txt", character())
  if (first_recording) {
    cat(sprintf(paste0("suite record: PASS (first recording: no record at %s yet; a queue script that has ",
                       "the ratchet writes this gate's %d results as the record after the merge)\n"),
                record_path, nrow(new)))
    quit(status = 0L)
  }
  cat(sprintf(paste0("suite record: FAIL (no record at %s; the first recording is an explicit step: ",
                     "CUPLYR_SUITE_RECORD_INIT=1)\n"), record_path))
  quit(status = 3L)
}
record <- read_tsv(record_path, "the suite record", c("file", "test", "status"))
if (nrow(record) == 0L) stop("the suite record ", record_path, " has no rows", call. = FALSE)

known <- data.frame(file = character(), test = character(), reason = character())
if (file.exists(known_path)) {
  known <- read_tsv(known_path, "the known-skips list", c("file", "test", "reason"))
  if (any(!nzchar(trimws(known$reason)))) {
    stop("the known-skips list ", known_path, " has a row without a reason", call. = FALSE)
  }
}

# What "the candidate changes a file" is measured against: the main commit the
# record was taken at (--record-commit, else the line of the sidecar next to
# the record) when that is a commit of the base ref's history, else the base ref.
sidecar <- sub("\\.tsv$", ".commit", record_path)
if (identical(sidecar, record_path)) sidecar <- paste0(record_path, ".commit")
record_commit <- trimws(record_commit_arg)
if (!nzchar(record_commit) && file.exists(sidecar)) {
  record_commit <- trimws(paste(utils::head(readLines(sidecar, warn = FALSE), 1L), collapse = ""))
}
diff_ref <- base_ref
ref_note <- sprintf("changes measured against %s (the record has no commit stored)", base_ref)
if (nzchar(record_commit)) {
  full <- git("rev-parse", "--verify", "-q", shQuote(paste0(record_commit, "^{commit}")))
  usable <- git_status(full) == 0L && length(full) == 1L &&
    git_status(git("merge-base", "--is-ancestor", full, base_ref)) == 0L
  if (usable) {
    diff_ref <- full
    ref_note <- sprintf("changes measured against %s, the commit the record was taken at",
                        substr(full, 1L, 7L))
  } else {
    ref_note <- sprintf("the record's commit %s is not a commit of %s's history: changes measured against %s",
                        record_commit, base_ref, base_ref)
  }
}

# Does the candidate change any of `paths` against that reference?
changed <- function(paths) {
  d <- git("diff", "--quiet", diff_ref, "HEAD", "--", shQuote(paths))
  switch(as.character(git_status(d)), "0" = FALSE, "1" = TRUE,
         stop("git diff against ", diff_ref, " failed: ", paste(d, collapse = "\n"), call. = FALSE))
}
selection_inputs <- c("tools/test-sorted0-exclude.txt", "tools/test-serial.txt",
                      "tools/run-tests.R", "tools/run-tests-lib.R",
                      "tests/testthat/helper-*.R", "tests/testthat/setup*.R")
selection_changed <- NULL
file_changed <- function(file) {
  zero <- endsWith(file, zero_suffix)
  plain <- if (zero) substr(file, 1L, nchar(file) - nchar(zero_suffix)) else file
  if (changed(file.path("tests", "testthat", plain))) return(TRUE)
  if (!zero) return(FALSE)
  if (is.null(selection_changed)) selection_changed <<- changed(selection_inputs)
  selection_changed
}

rec_pass <- table(keys(record)[record$status == "pass"])
new_pass <- table(keys(new)[new$status == "pass"])
short <- names(rec_pass)[vapply(names(rec_pass), function(k) {
  have <- if (k %in% names(new_pass)) new_pass[[k]] else 0L
  rec_pass[[k]] > have
}, logical(1))]
# the record's order, for stable output
short <- unique(keys(record))[unique(keys(record)) %in% short]

known_keys <- keys(known)
accepted <- character()
reclassified <- character()
regressions <- character()
file_cache <- list()
for (k in short) {
  if (k %in% known_keys) {
    accepted <- c(accepted, k)
    next
  }
  f <- sub("\r.*$", "", k)
  if (is.null(file_cache[[f]])) file_cache[[f]] <- file_changed(f)
  if (file_cache[[f]]) reclassified <- c(reclassified, k) else regressions <- c(regressions, k)
}

write_list("suite_regressions.txt", regressions)
write_list("suite_reclassified.txt", reclassified)
write_list("suite_known_skips_accepted.txt", accepted)

# `suite record: <what>: file :: test` lines, the first 20 (the files hold all)
show_list <- function(what, k) {
  shown <- utils::head(k, 20L)
  cat(sprintf("suite record: %s: %s\n", what, label(shown)), sep = "")
  if (length(k) > length(shown)) {
    cat(sprintf("suite record: ... and %d more %s (see the gate directory)\n",
                length(k) - length(shown), what))
  }
}

# Known-skips rows nobody needs any more, like the conformance gate's warning
# for a known failure that passes now: the test passes again, or this run has
# no such test. Never a failure; the rows stay until someone removes them.
known_stale <- setdiff(known_keys, accepted)
known_passing <- known_stale[known_stale %in% names(new_pass)]
known_absent <- known_stale[!(known_stale %in% keys(new))]
write_list("suite_known_skips_stale.txt", c(known_passing, known_absent))

n_passed <- length(rec_pass)
detail <- sprintf("%d test(s) in the record, %d reclassified, %d known skip(s) accepted",
                  n_passed, length(reclassified), length(accepted))
show_known_stale <- function() {
  show_list("known skip passes again, remove the row", known_passing)
  show_list("known skip is not in this run, remove the row", known_absent)
}
if (length(regressions) > 0L) {
  cat(sprintf("suite record: FAIL (%d test(s) that passed in the record no longer pass; %s)\n",
              length(regressions), detail))
  show_list("regression", regressions)
  show_list("reclassified", reclassified)
  show_list("accepted known skip", accepted)
  show_known_stale()
  cat(sprintf("suite record: %s\n", ref_note))
  quit(status = 3L)
}
cat(sprintf("suite record: PASS (%s)\n", detail))
show_list("reclassified", reclassified)
show_list("accepted known skip", accepted)
show_known_stale()
cat(sprintf("suite record: %s\n", ref_note))
quit(status = 0L)
