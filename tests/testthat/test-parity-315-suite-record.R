# #315 item 4: a test that passed on main and now skips (or vanishes) fails
# the merge gate.
#
# tools/suite-gate.R compares the gate's suite.tsv with the per-test record of
# the suite (scratchpad/parity/suite_baseline.tsv in the main checkout, which
# only tools/merge-queue writes, after a passing gate):
#
#   Rscript tools/suite-gate.R --record <tsv> --new <suite.tsv> --out <dir>
#                              [--base-ref main] [--known <tsv>]
#
# run from the gate's worktree, HEAD at the candidate. Exit 0 = PASS, 3 = FAIL,
# anything else is a script error (which the gate also counts as a FAIL). It
# prints `suite record: ...` lines and writes suite_regressions.txt,
# suite_reclassified.txt and suite_known_skips_accepted.txt (one
# "file :: test" per line) into --out.
#
# Rules: for each (file, test) the record's number of `pass` rows must be met
# by the new run. A shortfall (the test skips, fails or is gone) is
#   - accepted when the known list (file, test, reason; reason required) names it,
#   - reclassified when the candidate changes that test file against the base
#     ref, and for a `<file>@sorted0` row also when it changes the zero shard's
#     selection inputs (tools/test-sorted0-exclude.txt, tools/test-serial.txt,
#     tools/run-tests.R, tools/run-tests-lib.R, tests/testthat/helper-*.R,
#     tests/testthat/setup*.R),
#   - otherwise a regression.
# A missing record fails, unless CUPLYR_SUITE_RECORD_INIT=1 (the first
# recording). A record that is there but empty or unreadable is an error.
#
# Everything runs on fixture TSVs in a temporary git repository: no GPU, no
# real record (helpers in helper-gate-sandbox.R).

# A repository with main at a base commit and HEAD detached on it, like the
# gate's worktree before the candidate's changes.
s315_repo <- function(frame = parent.frame()) {
  dir <- normalizePath(withr::local_tempdir("cuplyr315r-", .local_envir = frame))
  s315_git_init(dir)
  s315_write(dir, "tests/testthat/test-a.R", 'test_that("a1", { expect_true(TRUE) })')
  s315_write(dir, "tests/testthat/test-b.R", 'test_that("b1", { expect_true(TRUE) })')
  s315_write(dir, "tests/testthat/helper-x.R", "x <- 1")
  s315_write(dir, "tools/test-sorted0-exclude.txt", "# none")
  s315_write(dir, "tools/test-serial.txt", "# none")
  s315_write(dir, "tools/suite-known-skips.tsv", "file\ttest\treason")
  s315_commit(dir, "base")
  s315_git(dir, "checkout", "-q", "--detach")
  dir
}

# The candidate changes `path` (a commit on the detached HEAD; main stays).
s315_change <- function(dir, path, lines = "# changed") {
  s315_write(dir, path, lines)
  s315_commit(dir, paste("change", path))
}

s315_rows <- function(...) {
  x <- list(...)
  data.frame(file = vapply(x, `[[`, "", 1L), test = vapply(x, `[[`, "", 2L),
             status = vapply(x, `[[`, "", 3L), stringsAsFactors = FALSE)
}

# A suite.tsv as tools/run-tests.R writes it.
s315_suite_tsv <- function(rows, path) {
  rows$seconds <- rep("0.1", nrow(rows))
  rows$file_seconds <- rep("1", nrow(rows))
  rows$shard <- rep("1", nrow(rows))
  s315_write_tsv(rows, path)
}

# Run tools/suite-gate.R in `repo`. `record` NULL = no record file; a character
# vector is written verbatim; a data frame as a TSV. `sidecar` is the commit
# stored beside the record. `known` (file, test, reason) replaces the
# repository's header-only list, uncommitted: the gate reads the working copy.
s315_suite_gate <- function(repo, record, new, known = NULL, sidecar = NULL,
                            args = character(), env = character()) {
  files <- withr::local_tempdir("cuplyr315f-")
  out <- file.path(files, "out")
  dir.create(out)
  rec_path <- file.path(files, "suite_baseline.tsv")
  if (is.data.frame(record)) s315_write_tsv(record, rec_path)
  if (is.character(record)) writeLines(record, rec_path)
  if (!is.null(sidecar)) writeLines(sidecar, file.path(files, "suite_baseline.commit"))
  new_path <- file.path(files, "suite.tsv")
  s315_suite_tsv(new, new_path)
  known_path <- file.path(repo, "tools", "suite-known-skips.tsv")
  if (!is.null(known)) s315_write_tsv(known, known_path)
  r <- s315_rscript(repo, "suite-gate.R",
                    c("--record", rec_path, "--new", new_path, "--out", out, "--base-ref", "main",
                      "--known", known_path, args), env)
  r["regressions"] <- list(s315_read_list(out, "suite_regressions.txt"))
  r["reclassified"] <- list(s315_read_list(out, "suite_reclassified.txt"))
  r["accepted"] <- list(s315_read_list(out, "suite_known_skips_accepted.txt"))
  r
}

s315_base <- s315_rows(
  c("test-a.R", "a1", "pass"),
  c("test-a.R", "a2", "pass"),
  c("test-b.R", "b1", "pass"),
  c("test-b.R", "b2", "skip")
)

test_that("#315: the script exists and an unchanged suite passes", {
  s315_skip()
  expect_true(file.exists(file.path(s315_root(), "tools", "suite-gate.R")))
  repo <- s315_repo()
  r <- s315_suite_gate(repo, s315_base, s315_base)
  expect_identical(r$status, 0L, info = s315_info(r))
  expect_true(any(startsWith(r$output, "suite record: PASS")), info = s315_info(r))
  expect_length(r$regressions, 0L)
})

test_that("#315: a test that passed and now skips, in an unchanged file, fails", {
  s315_skip()
  repo <- s315_repo()
  new <- s315_base
  new$status[new$test == "a2"] <- "skip"
  r <- s315_suite_gate(repo, s315_base, new)
  expect_identical(r$status, 3L, info = s315_info(r))
  expect_true(any(startsWith(r$output, "suite record: FAIL")), info = s315_info(r))
  expect_identical(r$regressions, "test-a.R :: a2")
  expect_true(any(grepl("test-a.R :: a2", r$output, fixed = TRUE)), info = s315_info(r))
})

test_that("#315: a test that passed and is gone, in an unchanged file, fails", {
  s315_skip()
  repo <- s315_repo()
  new <- s315_base[s315_base$test != "b1", ]
  r <- s315_suite_gate(repo, s315_base, new)
  expect_identical(r$status, 3L, info = s315_info(r))
  expect_identical(r$regressions, "test-b.R :: b1")
})

test_that("#315: a whole file whose tests vanished without a change to it fails", {
  s315_skip()
  repo <- s315_repo()
  new <- s315_base[s315_base$file != "test-a.R", ]
  r <- s315_suite_gate(repo, s315_base, new)
  expect_identical(r$status, 3L, info = s315_info(r))
  expect_setequal(r$regressions, c("test-a.R :: a1", "test-a.R :: a2"))
})

test_that("#315: duplicate test names are counted, not collapsed", {
  s315_skip()
  repo <- s315_repo()
  rec <- rbind(s315_base, s315_rows(c("test-a.R", "a1", "pass")))
  new <- rbind(s315_base, s315_rows(c("test-a.R", "a1", "skip")))
  r <- s315_suite_gate(repo, rec, new)
  expect_identical(r$status, 3L, info = s315_info(r))
  expect_identical(r$regressions, "test-a.R :: a1")
})

test_that("#315: new tests, skip -> pass and a skip that is gone are not regressions", {
  s315_skip()
  repo <- s315_repo()
  new <- s315_base[s315_base$test != "b2", ]
  new <- rbind(new, s315_rows(c("test-c.R", "c1", "pass"), c("test-c.R", "c2", "skip")))
  r <- s315_suite_gate(repo, s315_base, new)
  expect_identical(r$status, 0L, info = s315_info(r))
  rec <- s315_base
  new2 <- s315_base
  new2$status[new2$test == "b2"] <- "pass"
  r2 <- s315_suite_gate(repo, rec, new2)
  expect_identical(r2$status, 0L, info = s315_info(r2))
})

test_that("#315: a skip listed in the known list with a reason is accepted", {
  s315_skip()
  repo <- s315_repo()
  new <- s315_base
  new$status[new$test == "a2"] <- "skip"
  known <- data.frame(file = "test-a.R", test = "a2", reason = "needs a package the gate machine dropped",
                      stringsAsFactors = FALSE)
  r <- s315_suite_gate(repo, s315_base, new, known = known)
  expect_identical(r$status, 0L, info = s315_info(r))
  expect_identical(r$accepted, "test-a.R :: a2")
  expect_length(r$regressions, 0L)
})

test_that("#315: a known-list row without a reason is an error, not an acceptance", {
  s315_skip()
  repo <- s315_repo()
  new <- s315_base
  new$status[new$test == "a2"] <- "skip"
  known <- data.frame(file = "test-a.R", test = "a2", reason = "", stringsAsFactors = FALSE)
  r <- s315_suite_gate(repo, s315_base, new, known = known)
  expect_false(r$status == 0L, info = s315_info(r))
})

test_that("#315: a skip or a vanished test in a file the candidate changes is reclassified", {
  s315_skip()
  repo <- s315_repo()
  s315_change(repo, "tests/testthat/test-a.R", 'test_that("a1 renamed", { expect_true(TRUE) })')
  new <- s315_base[s315_base$test != "a1", ]
  new$status[new$test == "a2"] <- "skip"
  new <- rbind(new, s315_rows(c("test-a.R", "a1 renamed", "pass")))
  r <- s315_suite_gate(repo, s315_base, new)
  expect_identical(r$status, 0L, info = s315_info(r))
  expect_setequal(r$reclassified, c("test-a.R :: a1", "test-a.R :: a2"))
  expect_length(r$regressions, 0L)
})

test_that("#315: a deleted test file's tests are reclassified", {
  s315_skip()
  repo <- s315_repo()
  s315_git(repo, "rm", "-q", "tests/testthat/test-b.R")
  s315_commit(repo, "delete test-b.R")
  new <- s315_base[s315_base$file != "test-b.R", ]
  r <- s315_suite_gate(repo, s315_base, new)
  expect_identical(r$status, 0L, info = s315_info(r))
  expect_identical(r$reclassified, "test-b.R :: b1")
})

test_that("#315: a change to another file does not excuse a skip", {
  s315_skip()
  repo <- s315_repo()
  s315_change(repo, "tests/testthat/test-b.R")
  new <- s315_base
  new$status[new$test == "a2"] <- "skip"
  r <- s315_suite_gate(repo, s315_base, new)
  expect_identical(r$status, 3L, info = s315_info(r))
  expect_identical(r$regressions, "test-a.R :: a2")
})

test_that("#315: @sorted0 rows follow their file and the zero shard's selection inputs", {
  s315_skip()
  rec <- rbind(s315_base, s315_rows(c("test-a.R@sorted0", "a1", "pass"),
                                      c("test-b.R@sorted0", "b1", "pass")))
  gone <- rec[rec$file != "test-a.R@sorted0", ]

  # nothing changed: the zero run's rows vanishing is a regression
  repo <- s315_repo()
  r <- s315_suite_gate(repo, rec, gone)
  expect_identical(r$status, 3L, info = s315_info(r))
  expect_identical(r$regressions, "test-a.R@sorted0 :: a1")

  # the file itself changed
  repo2 <- s315_repo()
  s315_change(repo2, "tests/testthat/test-a.R")
  r2 <- s315_suite_gate(repo2, rec, gone)
  expect_identical(r2$status, 0L, info = s315_info(r2))
  expect_identical(r2$reclassified, "test-a.R@sorted0 :: a1")

  # the exclusion list changed
  repo3 <- s315_repo()
  s315_change(repo3, "tools/test-sorted0-exclude.txt", "test-a.R  # excluded for a reason")
  r3 <- s315_suite_gate(repo3, rec, gone)
  expect_identical(r3$status, 0L, info = s315_info(r3))
  expect_identical(r3$reclassified, "test-a.R@sorted0 :: a1")

  # a helper changed (it can change which files call the oracle)
  repo4 <- s315_repo()
  s315_change(repo4, "tests/testthat/helper-x.R", "x <- 2")
  r4 <- s315_suite_gate(repo4, rec, gone)
  expect_identical(r4$status, 0L, info = s315_info(r4))

  # ... but a selection input never excuses the plain run's rows
  repo5 <- s315_repo()
  s315_change(repo5, "tools/test-sorted0-exclude.txt", "test-a.R  # excluded for a reason")
  plain_gone <- rec[!(rec$file == "test-a.R" & rec$test == "a1"), ]
  r5 <- s315_suite_gate(repo5, rec, plain_gone)
  expect_identical(r5$status, 3L, info = s315_info(r5))
  expect_identical(r5$regressions, "test-a.R :: a1")
})

test_that("#315: a missing record fails, unless this is the first recording", {
  s315_skip()
  repo <- s315_repo()
  r <- s315_suite_gate(repo, NULL, s315_base)
  expect_identical(r$status, 3L, info = s315_info(r))
  expect_true(any(startsWith(r$output, "suite record: FAIL")), info = s315_info(r))

  r2 <- s315_suite_gate(repo, NULL, s315_base, env = c(CUPLYR_SUITE_RECORD_INIT = "1"))
  expect_identical(r2$status, 0L, info = s315_info(r2))
  expect_true(any(grepl("^suite record: .*first", r2$output)), info = s315_info(r2))
})

test_that("#315: an empty or unreadable record is an error, even on a first recording", {
  s315_skip()
  repo <- s315_repo()
  for (txt in list(character(), "garbage without the columns")) {
    r <- s315_suite_gate(repo, txt, s315_base)
    expect_false(r$status == 0L, info = s315_info(r))
    r2 <- s315_suite_gate(repo, txt, s315_base, env = c(CUPLYR_SUITE_RECORD_INIT = "1"))
    expect_false(r2$status == 0L, info = s315_info(r2))
  }
})

test_that("#315: an empty new run is an error", {
  s315_skip()
  repo <- s315_repo()
  r <- s315_suite_gate(repo, s315_base, s315_rows())
  expect_false(r$status == 0L, info = s315_info(r))
})

test_that("#315: the repository's known-skips list exists and every row has a reason", {
  s315_skip()
  path <- file.path(s315_root(), "tools", "suite-known-skips.tsv")
  expect_true(file.exists(path))
  k <- s315_read_tsv(path)
  expect_identical(names(k)[1:3], c("file", "test", "reason"))
  expect_true(all(nzchar(trimws(k$reason))))
})

test_that("#315 extra, suite-gate: changes are measured against the commit the record was taken at", {
  s315_skip()
  repo <- s315_repo()
  at_record <- s315_git(repo, "rev-parse", "HEAD")
  # a merge the record missed deletes test-b.R: main is now past the record
  s315_git(repo, "checkout", "-q", "main")
  s315_git(repo, "rm", "-q", "tests/testthat/test-b.R")
  s315_commit(repo, "an unrecorded merge deletes test-b.R")
  s315_git(repo, "checkout", "-q", "--detach")
  record <- s315_rows(c("test-a.R", "a1", "pass"), c("test-b.R", "b1", "pass"))
  new <- s315_rows(c("test-a.R", "a1", "pass"))

  # without the commit the candidate (== main) changes nothing: a regression
  r0 <- s315_suite_gate(repo, record, new)
  expect_identical(r0$status, 3L, info = s315_info(r0))
  expect_identical(r0$regressions, "test-b.R :: b1")
  expect_true(any(grepl("main", r0$output[grepl("measured against", r0$output)], fixed = TRUE)),
              info = s315_info(r0))

  # with the sidecar, the deletion is the unrecorded merge's: reclassified and listed
  r1 <- s315_suite_gate(repo, record, new, sidecar = at_record)
  expect_identical(r1$status, 0L, info = s315_info(r1))
  expect_identical(r1$reclassified, "test-b.R :: b1")
  expect_true(any(grepl("suite record: reclassified: test-b.R :: b1", r1$output, fixed = TRUE)),
              info = s315_info(r1))
  expect_true(any(grepl(substr(at_record, 1L, 7L), r1$output, fixed = TRUE)),
              info = s315_info(r1))

  # --record-commit says the same without a sidecar
  r2 <- s315_suite_gate(repo, record, new, args = c("--record-commit", at_record))
  expect_identical(r2$status, 0L, info = s315_info(r2))
  expect_identical(r2$reclassified, "test-b.R :: b1")

  # a commit that isn't in main's history falls back to main, and says so
  r3 <- s315_suite_gate(repo, record, new, sidecar = "0123456789abcdef0123456789abcdef01234567")
  expect_identical(r3$status, 3L, info = s315_info(r3))
  expect_true(any(grepl("not a commit of main", r3$output, fixed = TRUE)), info = s315_info(r3))
  r4 <- s315_suite_gate(repo, record, new, sidecar = "not a sha")
  expect_identical(r4$status, 3L, info = s315_info(r4))
})

test_that("#315 extra, suite-gate: a test that was only skipped stays a regression whatever the record's commit", {
  s315_skip()
  repo <- s315_repo()
  at_record <- s315_git(repo, "rev-parse", "HEAD")
  record <- s315_rows(c("test-a.R", "a1", "pass"), c("test-b.R", "b1", "pass"))
  new <- s315_rows(c("test-a.R", "a1", "pass"), c("test-b.R", "b1", "skip"))
  r <- s315_suite_gate(repo, record, new, sidecar = at_record)
  expect_identical(r$status, 3L, info = s315_info(r))
  expect_identical(r$regressions, "test-b.R :: b1")
})

test_that("#315 extra, suite-gate: the output lists the reclassified tests and the accepted known skips, capped", {
  s315_skip()
  repo <- s315_repo()
  s315_change(repo, "tests/testthat/test-a.R", 'test_that("a1 renamed", { expect_true(TRUE) })')
  ids <- sprintf("a%02d", 1:25)
  record <- data.frame(file = c("test-a.R", "test-b.R"), test = c("a1", "b1"), status = "pass")
  record <- rbind(record, data.frame(file = "test-a.R", test = ids[-1], status = "pass"))
  new <- s315_rows(c("test-x.R", "x", "pass"))
  known <- data.frame(file = "test-b.R", test = "b1", reason = "b1 is skipped on purpose")
  r <- s315_suite_gate(repo, record, new, known = known)
  expect_identical(r$status, 0L, info = s315_info(r))
  expect_length(r$reclassified, 25L)
  expect_identical(r$accepted, "test-b.R :: b1")
  expect_identical(sum(startsWith(r$output, "suite record: reclassified: ")), 20L)
  expect_true(any(grepl("and 5 more reclassified", r$output, fixed = TRUE)), info = s315_info(r))
  expect_true(any(grepl("suite record: accepted known skip: test-b.R :: b1", r$output, fixed = TRUE)),
              info = s315_info(r))
})

test_that("#315 extra, suite-gate: a known-skips row nobody needs is named, without failing the gate", {
  s315_skip()
  repo <- s315_repo()
  record <- s315_rows(c("test-a.R", "a1", "pass"), c("test-b.R", "b1", "pass"), c("test-a.R", "a9", "skip"))
  new <- s315_rows(c("test-a.R", "a1", "pass"), c("test-b.R", "b1", "skip"), c("test-a.R", "a9", "skip"))
  known <- data.frame(file = c("test-a.R", "test-b.R", "test-c.R", "test-a.R"),
                      test = c("a1", "b1", "c1", "a9"), reason = "a reason")
  r <- s315_suite_gate(repo, record, new, known = known)
  out <- s315_info(r)
  expect_identical(r$status, 0L, info = out)
  # b1 is what the row is for
  expect_identical(r$accepted, "test-b.R :: b1")
  # a1 passes again; c1 is not in this run
  expect_true("suite record: known skip passes again, remove the row: test-a.R :: a1" %in% r$output, info = out)
  expect_true("suite record: known skip is not in this run, remove the row: test-c.R :: c1" %in% r$output, info = out)
  # a9 still skips (as in the record): its row is left alone, and so is b1's
  expect_false(any(grepl("remove the row: test-a.R :: a9", r$output, fixed = TRUE)), info = out)
  expect_false(any(grepl("remove the row: test-b.R :: b1", r$output, fixed = TRUE)), info = out)

  # the same lines on a failing gate
  new2 <- s315_rows(c("test-a.R", "a1", "pass"), c("test-b.R", "b1", "pass"))
  record2 <- rbind(record, s315_rows(c("test-b.R", "b2", "pass")))
  r2 <- s315_suite_gate(repo, record2, new2)
  expect_identical(r2$status, 3L, info = s315_info(r2))
  expect_true("suite record: known skip passes again, remove the row: test-b.R :: b1" %in% r2$output,
              info = s315_info(r2))
})

test_that("#315 extra, suite-gate: the first-recording message doesn't claim the gate writes the record", {
  s315_skip()
  repo <- s315_repo()
  files <- withr::local_tempdir("cuplyr315f-")
  new <- file.path(files, "suite.tsv")
  s315_suite_tsv(s315_rows(c("test-a.R", "a1", "pass")), new)
  r <- s315_rscript(repo, "suite-gate.R", c("--record", file.path(files, "none.tsv"), "--new", new,
                                            "--out", files, "--base-ref", "main"),
                    env = c(CUPLYR_SUITE_RECORD_INIT = "1"))
  expect_identical(r$status, 0L)
  line <- r$output[startsWith(r$output, "suite record: PASS")]
  expect_length(line, 1L)
  expect_match(line, "first recording", fixed = TRUE)
  expect_match(line, "queue script that has the ratchet", fixed = TRUE)
  expect_false(grepl("become it", line, fixed = TRUE))
  expect_false(file.exists(file.path(files, "none.tsv")))
})

s315_hook <- function(hook, input) {
  path <- normalizePath(file.path(s315_root(), ".claude", "hooks", hook), mustWork = FALSE)
  if (!file.exists(path)) testthat::skip(paste(hook, "is not present (build-ignored)"))
  json <- as.character(jsonlite::toJSON(list(tool_input = input), auto_unbox = TRUE))
  out <- suppressWarnings(system2("bash", shQuote(path), input = json, stdout = TRUE, stderr = TRUE, timeout = 60))
  as.integer(attr(out, "status") %||% 0L)
}

test_that("#315 extra, hooks: the suite record and its commit are guarded like the conformance baseline", {
  s315_skip()
  for (f in c("suite_baseline.tsv", "suite_baseline.commit", "conformance_baseline.tsv")) {
    expect_identical(
      s315_hook("guard-files.sh", list(file_path = file.path("/x/scratchpad/parity", f))), 2L, info = f
    )
  }
  expect_identical(s315_hook("guard-files.sh", list(file_path = "/x/scratchpad/parity/state.md")), 0L)
  expect_identical(
    s315_hook("guard-files.sh", list(file_path = "/x/tests/testthat/test-suite_baseline_x.R")), 0L
  )

  for (cmd in c("cp /tmp/x scratchpad/parity/suite_baseline.tsv",
                "echo abc > scratchpad/parity/suite_baseline.commit",
                "mv x /home/theo/cuplr/scratchpad/parity/suite_baseline.tsv",
                "sed -i s/a/b/ scratchpad/parity/suite_baseline.tsv")) {
    expect_identical(s315_hook("guard-bash.sh", list(command = cmd)), 2L, info = cmd)
  }
  for (cmd in c("cat scratchpad/parity/suite_baseline.tsv", "wc -l scratchpad/parity/suite_baseline.commit",
                "diff scratchpad/parity/suite_baseline.tsv /tmp/y")) {
    expect_identical(s315_hook("guard-bash.sh", list(command = cmd)), 0L, info = cmd)
  }
})
