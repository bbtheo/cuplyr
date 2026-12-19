#!/usr/bin/env Rscript
# Perf-baseline step of the merge gate (called by tools/merge-gate and
# tools/perf; not for agents to call on the real baseline by hand). Pure R on
# the baseline JSON and the perf run's TSV: no GPU, no package load.
#
#   Rscript tools/perf-gate.R --baseline <perf_baseline.json> --perf <perf.tsv>
#                             [--base-ref <ref>] [--out <dir>]
#
# A perf run that "passes" proves nothing when its benchmarks skipped (#315).
# This requires, for every id of the baseline that does not start with an
# underscore (the `_calibration*` entries are not benchmarks), a `pass` row
# named `perf: <id>` in the run's TSV (tests/testthat/test-perf-regression.R
# names each benchmark's test_that() block that way, which a test pins). An id
# the baseline does not hold yet needs nothing: the merge queue's ratchet adds
# it. A missing, unreadable, unparsable or empty baseline, or a missing perf
# TSV, fails.
#
# Retiring an id: a benchmark that was renamed or removed leaves its baseline
# entry without any row. With --base-ref, an id that has NO row in the run
# (a skipped, failed or errored benchmark still fails) is retired, not a
# failure, when the working tree changes tests/testthat/test-perf-regression.R
# against <ref>: the change is in the pull request's diff, and the list is
# printed. With --out, the retired ids are written to <dir>/perf_retired.txt
# (empty when none), which the merge queue hands to its perf ratchet so the
# entries leave the baseline after the merge; this script never writes the
# baseline.
#
# Prints `perf: PASS` or `perf: FAIL (...)` naming the missing ids. Exit 0 =
# PASS, 3 = FAIL; anything else is a script error.

args <- commandArgs(trailingOnly = TRUE)
opt <- function(name, default = NULL) {
  i <- match(name, args)
  if (is.na(i) || i == length(args)) {
    if (is.null(default)) stop("missing ", name, call. = FALSE)
    return(default)
  }
  args[[i + 1L]]
}
baseline_path <- opt("--baseline")
perf_path <- opt("--perf")
base_ref <- opt("--base-ref", "")
out_dir <- opt("--out", "")
benchmarks_file <- "tests/testthat/test-perf-regression.R"

write_retired <- function(ids) {
  if (nzchar(out_dir)) {
    if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)
    writeLines(ids, file.path(out_dir, "perf_retired.txt"))
  }
}

fail <- function(why) {
  write_retired(character())
  cat(sprintf("perf: FAIL (%s)\n", why))
  quit(status = 3L)
}

if (!file.exists(baseline_path)) fail(sprintf("no perf baseline at %s", baseline_path))
if (!requireNamespace("jsonlite", quietly = TRUE)) stop("jsonlite is needed to read the baseline", call. = FALSE)
txt <- paste(readLines(baseline_path, warn = FALSE), collapse = "\n")
baseline <- if (nzchar(trimws(txt))) {
  tryCatch(jsonlite::fromJSON(txt, simplifyVector = FALSE), error = function(e) NULL)
} else {
  NULL
}
if (is.null(baseline) || !is.list(baseline) || is.null(names(baseline))) {
  fail(sprintf("the perf baseline %s is empty or does not parse as a JSON object", baseline_path))
}
ids <- setdiff(names(baseline), "")
ids <- ids[!startsWith(ids, "_")]
if (length(ids) == 0L) fail(sprintf("the perf baseline %s holds no benchmark", baseline_path))

if (!file.exists(perf_path)) fail(sprintf("no perf results at %s", perf_path))
perf <- utils::read.delim(perf_path, sep = "\t", quote = "", stringsAsFactors = FALSE,
                          colClasses = "character", na.strings = character(), comment.char = "")
if (!all(c("test", "status") %in% names(perf))) stop("the perf results lack the test and status columns", call. = FALSE)

passed <- perf$test[perf$status == "pass"]
missing <- ids[!(paste0("perf: ", ids) %in% passed)]

# An id with no row at all, when the benchmarks file changed: retired.
retired <- character()
if (length(missing) > 0L && nzchar(base_ref)) {
  vanished <- missing[!(paste0("perf: ", missing) %in% perf$test)]
  if (length(vanished) > 0L) {
    d <- suppressWarnings(system2("git", c("diff", "--quiet", shQuote(base_ref), "--", shQuote(benchmarks_file)),
                                  stdout = TRUE, stderr = TRUE))
    st <- if (is.null(attr(d, "status"))) 0L else attr(d, "status")
    if (!st %in% c(0L, 1L)) {
      stop("git diff against ", base_ref, " failed: ", paste(d, collapse = "\n"), call. = FALSE)
    }
    if (st == 1L) {
      retired <- vanished
      missing <- setdiff(missing, retired)
    }
  }
}

if (length(missing) > 0L) {
  shown <- utils::head(missing, 20L)
  fail(sprintf("%d baseline id(s) without a pass row: %s%s", length(missing), paste(shown, collapse = ", "),
               if (length(missing) > length(shown)) ", ..." else ""))
}
write_retired(retired)
if (length(retired) > 0L) {
  shown <- utils::head(retired, 20L)
  cat(sprintf("perf: PASS (%d baseline id(s) retired: %s%s; %s changes against %s, the entries leave the baseline after the merge)\n",
              length(retired), paste(shown, collapse = ", "), if (length(retired) > length(shown)) ", ..." else "",
              benchmarks_file, base_ref))
} else {
  cat("perf: PASS\n")
}
quit(status = 0L)
