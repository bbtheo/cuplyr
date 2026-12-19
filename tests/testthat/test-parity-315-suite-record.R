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
# real record.

p315s_root <- function() {
  normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
}

p315s_script <- function() file.path(p315s_root(), "tools", "suite-gate.R")

p315s_skip <- function() {
  root <- p315s_root()
  skip_if_not(file.exists(file.path(root, "DESCRIPTION")) &&
                dir.exists(file.path(root, "tools")),
              "source tree not available in this test context")
  skip_if(!nzchar(Sys.which("git")), "git not found")
}

p315s_git <- function(dir, ...) {
  out <- suppressWarnings(system2("git", c("-C", shQuote(dir), ...), stdout = TRUE, stderr = TRUE))
  if (!is.null(attr(out, "status")) && attr(out, "status") != 0L) {
    stop("git ", paste(c(...), collapse = " "), " failed: ", paste(out, collapse = "\n"), call. = FALSE)
  }
  out
}

p315s_write <- function(dir, path, lines) {
  full <- file.path(dir, path)
  dir.create(dirname(full), recursive = TRUE, showWarnings = FALSE)
  writeLines(lines, full)
}

# A repository with main at a base commit and HEAD detached on it, like the
# gate's worktree before the candidate's changes.
p315s_repo <- function(frame = parent.frame()) {
  dir <- withr::local_tempdir("cuplyr315s-", .local_envir = frame)
  p315s_git(dir, "init", "-q", "-b", "main")
  p315s_git(dir, "config", "user.name", "s315")
  p315s_git(dir, "config", "user.email", "s315@example.invalid")
  p315s_write(dir, "tests/testthat/test-a.R", 'test_that("a1", { expect_true(TRUE) })')
  p315s_write(dir, "tests/testthat/test-b.R", 'test_that("b1", { expect_true(TRUE) })')
  p315s_write(dir, "tests/testthat/helper-x.R", "x <- 1")
  p315s_write(dir, "tools/test-sorted0-exclude.txt", "# none")
  p315s_write(dir, "tools/test-serial.txt", "# none")
  p315s_write(dir, "tools/suite-known-skips.tsv", "file\ttest\treason")
  p315s_git(dir, "add", "-A")
  p315s_git(dir, "commit", "-q", "-m", "base")
  p315s_git(dir, "checkout", "-q", "--detach")
  dir
}

# The candidate changes `path` (a commit on the detached HEAD; main stays).
p315s_change <- function(dir, path, lines = "# changed") {
  p315s_write(dir, path, lines)
  p315s_git(dir, "add", "-A")
  p315s_git(dir, "commit", "-q", "-m", shQuote(paste("change", path)))
}

p315s_delete <- function(dir, path) {
  p315s_git(dir, "rm", "-q", path)
  p315s_git(dir, "commit", "-q", "-m", shQuote(paste("delete", path)))
}

p315s_rows <- function(...) {
  x <- list(...)
  data.frame(file = vapply(x, `[[`, "", 1L), test = vapply(x, `[[`, "", 2L),
             status = vapply(x, `[[`, "", 3L), stringsAsFactors = FALSE)
}

p315s_write_tsv <- function(df, path) {
  utils::write.table(df, path, sep = "\t", quote = FALSE, row.names = FALSE)
}

# A suite.tsv as tools/run-tests.R writes it.
p315s_suite_tsv <- function(rows, path) {
  if (nrow(rows) > 0L) {
    rows$seconds <- "0.1"
    rows$file_seconds <- "1"
    rows$shard <- "1"
  } else {
    rows <- data.frame(file = character(), test = character(), status = character(),
                       seconds = character(), file_seconds = character(), shard = character())
  }
  p315s_write_tsv(rows, path)
}

# Run the script in `repo`. `record` NULL = no record file; a character string
# is written verbatim; a data frame as a TSV. `known` NULL keeps the repo's
# header-only list; a data frame (file, test, reason) replaces it, uncommitted
# (the candidate's working copy is what the gate reads).
p315s_run <- function(repo, record, new, known = NULL, env = character()) {
  out <- tempfile("s315out-")
  dir.create(out)
  files <- tempfile("s315in-")
  dir.create(files)
  rec_path <- file.path(files, "suite_baseline.tsv")
  if (is.data.frame(record)) p315s_write_tsv(record, rec_path)
  if (is.character(record)) writeLines(record, rec_path)
  new_path <- file.path(files, "suite.tsv")
  p315s_suite_tsv(new, new_path)
  known_path <- file.path(repo, "tools", "suite-known-skips.tsv")
  if (!is.null(known)) p315s_write_tsv(known, known_path)
  rscript <- file.path(R.home("bin"), "Rscript")
  script <- p315s_script()
  vars <- c(CUPLYR_SUITE_RECORD_INIT = NA)
  vars[names(env)] <- env
  res <- withr::with_dir(repo, withr::with_envvar(vars, suppressWarnings(system2(
    rscript,
    c(shQuote(script), "--record", shQuote(rec_path), "--new", shQuote(new_path),
      "--out", shQuote(out), "--base-ref", "main", "--known", shQuote(known_path)),
    stdout = TRUE, stderr = TRUE))))
  read_list <- function(name) {
    p <- file.path(out, name)
    if (!file.exists(p)) return(NULL)
    x <- readLines(p, warn = FALSE)
    x[nzchar(x)]
  }
  list(status = as.integer(attr(res, "status") %||% 0L), output = as.character(res),
       regressions = read_list("suite_regressions.txt"),
       reclassified = read_list("suite_reclassified.txt"),
       accepted = read_list("suite_known_skips_accepted.txt"))
}

p315s_info <- function(r) paste(r$output, collapse = "\n")

p315s_base <- p315s_rows(
  c("test-a.R", "a1", "pass"),
  c("test-a.R", "a2", "pass"),
  c("test-b.R", "b1", "pass"),
  c("test-b.R", "b2", "skip")
)

test_that("#315: the script exists and an unchanged suite passes", {
  p315s_skip()
  expect_true(file.exists(p315s_script()))
  repo <- p315s_repo()
  r <- p315s_run(repo, p315s_base, p315s_base)
  expect_identical(r$status, 0L, info = p315s_info(r))
  expect_true(any(startsWith(r$output, "suite record: PASS")), info = p315s_info(r))
  expect_length(r$regressions, 0L)
})

test_that("#315: a test that passed and now skips, in an unchanged file, fails", {
  p315s_skip()
  repo <- p315s_repo()
  new <- p315s_base
  new$status[new$test == "a2"] <- "skip"
  r <- p315s_run(repo, p315s_base, new)
  expect_identical(r$status, 3L, info = p315s_info(r))
  expect_true(any(startsWith(r$output, "suite record: FAIL")), info = p315s_info(r))
  expect_identical(r$regressions, "test-a.R :: a2")
  expect_true(any(grepl("test-a.R :: a2", r$output, fixed = TRUE)), info = p315s_info(r))
})

test_that("#315: a test that passed and is gone, in an unchanged file, fails", {
  p315s_skip()
  repo <- p315s_repo()
  new <- p315s_base[p315s_base$test != "b1", ]
  r <- p315s_run(repo, p315s_base, new)
  expect_identical(r$status, 3L, info = p315s_info(r))
  expect_identical(r$regressions, "test-b.R :: b1")
})

test_that("#315: a whole file whose tests vanished without a change to it fails", {
  p315s_skip()
  repo <- p315s_repo()
  new <- p315s_base[p315s_base$file != "test-a.R", ]
  r <- p315s_run(repo, p315s_base, new)
  expect_identical(r$status, 3L, info = p315s_info(r))
  expect_setequal(r$regressions, c("test-a.R :: a1", "test-a.R :: a2"))
})

test_that("#315: duplicate test names are counted, not collapsed", {
  p315s_skip()
  repo <- p315s_repo()
  rec <- rbind(p315s_base, p315s_rows(c("test-a.R", "a1", "pass")))
  new <- rbind(p315s_base, p315s_rows(c("test-a.R", "a1", "skip")))
  r <- p315s_run(repo, rec, new)
  expect_identical(r$status, 3L, info = p315s_info(r))
  expect_identical(r$regressions, "test-a.R :: a1")
})

test_that("#315: new tests, skip -> pass and a skip that is gone are not regressions", {
  p315s_skip()
  repo <- p315s_repo()
  new <- p315s_base[p315s_base$test != "b2", ]
  new <- rbind(new, p315s_rows(c("test-c.R", "c1", "pass"), c("test-c.R", "c2", "skip")))
  r <- p315s_run(repo, p315s_base, new)
  expect_identical(r$status, 0L, info = p315s_info(r))
  rec <- p315s_base
  new2 <- p315s_base
  new2$status[new2$test == "b2"] <- "pass"
  r2 <- p315s_run(repo, rec, new2)
  expect_identical(r2$status, 0L, info = p315s_info(r2))
})

test_that("#315: a skip listed in the known list with a reason is accepted", {
  p315s_skip()
  repo <- p315s_repo()
  new <- p315s_base
  new$status[new$test == "a2"] <- "skip"
  known <- data.frame(file = "test-a.R", test = "a2", reason = "needs a package the gate machine dropped",
                      stringsAsFactors = FALSE)
  r <- p315s_run(repo, p315s_base, new, known = known)
  expect_identical(r$status, 0L, info = p315s_info(r))
  expect_identical(r$accepted, "test-a.R :: a2")
  expect_length(r$regressions, 0L)
})

test_that("#315: a known-list row without a reason is an error, not an acceptance", {
  p315s_skip()
  repo <- p315s_repo()
  new <- p315s_base
  new$status[new$test == "a2"] <- "skip"
  known <- data.frame(file = "test-a.R", test = "a2", reason = "", stringsAsFactors = FALSE)
  r <- p315s_run(repo, p315s_base, new, known = known)
  expect_false(r$status == 0L, info = p315s_info(r))
})

test_that("#315: a skip or a vanished test in a file the candidate changes is reclassified", {
  p315s_skip()
  repo <- p315s_repo()
  p315s_change(repo, "tests/testthat/test-a.R", 'test_that("a1 renamed", { expect_true(TRUE) })')
  new <- p315s_base[p315s_base$test != "a1", ]
  new$status[new$test == "a2"] <- "skip"
  new <- rbind(new, p315s_rows(c("test-a.R", "a1 renamed", "pass")))
  r <- p315s_run(repo, p315s_base, new)
  expect_identical(r$status, 0L, info = p315s_info(r))
  expect_setequal(r$reclassified, c("test-a.R :: a1", "test-a.R :: a2"))
  expect_length(r$regressions, 0L)
})

test_that("#315: a deleted test file's tests are reclassified", {
  p315s_skip()
  repo <- p315s_repo()
  p315s_delete(repo, "tests/testthat/test-b.R")
  new <- p315s_base[p315s_base$file != "test-b.R", ]
  r <- p315s_run(repo, p315s_base, new)
  expect_identical(r$status, 0L, info = p315s_info(r))
  expect_identical(r$reclassified, "test-b.R :: b1")
})

test_that("#315: a change to another file does not excuse a skip", {
  p315s_skip()
  repo <- p315s_repo()
  p315s_change(repo, "tests/testthat/test-b.R")
  new <- p315s_base
  new$status[new$test == "a2"] <- "skip"
  r <- p315s_run(repo, p315s_base, new)
  expect_identical(r$status, 3L, info = p315s_info(r))
  expect_identical(r$regressions, "test-a.R :: a2")
})

test_that("#315: @sorted0 rows follow their file and the zero shard's selection inputs", {
  p315s_skip()
  rec <- rbind(p315s_base, p315s_rows(c("test-a.R@sorted0", "a1", "pass"),
                                      c("test-b.R@sorted0", "b1", "pass")))
  gone <- rec[rec$file != "test-a.R@sorted0", ]

  # nothing changed: the zero run's rows vanishing is a regression
  repo <- p315s_repo()
  r <- p315s_run(repo, rec, gone)
  expect_identical(r$status, 3L, info = p315s_info(r))
  expect_identical(r$regressions, "test-a.R@sorted0 :: a1")

  # the file itself changed
  repo2 <- p315s_repo()
  p315s_change(repo2, "tests/testthat/test-a.R")
  r2 <- p315s_run(repo2, rec, gone)
  expect_identical(r2$status, 0L, info = p315s_info(r2))
  expect_identical(r2$reclassified, "test-a.R@sorted0 :: a1")

  # the exclusion list changed
  repo3 <- p315s_repo()
  p315s_change(repo3, "tools/test-sorted0-exclude.txt", "test-a.R  # excluded for a reason")
  r3 <- p315s_run(repo3, rec, gone)
  expect_identical(r3$status, 0L, info = p315s_info(r3))
  expect_identical(r3$reclassified, "test-a.R@sorted0 :: a1")

  # a helper changed (it can change which files call the oracle)
  repo4 <- p315s_repo()
  p315s_change(repo4, "tests/testthat/helper-x.R", "x <- 2")
  r4 <- p315s_run(repo4, rec, gone)
  expect_identical(r4$status, 0L, info = p315s_info(r4))

  # ... but a selection input never excuses the plain run's rows
  repo5 <- p315s_repo()
  p315s_change(repo5, "tools/test-sorted0-exclude.txt", "test-a.R  # excluded for a reason")
  plain_gone <- rec[!(rec$file == "test-a.R" & rec$test == "a1"), ]
  r5 <- p315s_run(repo5, rec, plain_gone)
  expect_identical(r5$status, 3L, info = p315s_info(r5))
  expect_identical(r5$regressions, "test-a.R :: a1")
})

test_that("#315: a missing record fails, unless this is the first recording", {
  p315s_skip()
  repo <- p315s_repo()
  r <- p315s_run(repo, NULL, p315s_base)
  expect_identical(r$status, 3L, info = p315s_info(r))
  expect_true(any(startsWith(r$output, "suite record: FAIL")), info = p315s_info(r))

  r2 <- p315s_run(repo, NULL, p315s_base, env = c(CUPLYR_SUITE_RECORD_INIT = "1"))
  expect_identical(r2$status, 0L, info = p315s_info(r2))
  expect_true(any(grepl("^suite record: .*first", r2$output)), info = p315s_info(r2))
})

test_that("#315: an empty or unreadable record is an error, even on a first recording", {
  p315s_skip()
  repo <- p315s_repo()
  for (txt in list(character(), "garbage without the columns")) {
    r <- p315s_run(repo, txt, p315s_base)
    expect_false(r$status == 0L, info = p315s_info(r))
    r2 <- p315s_run(repo, txt, p315s_base, env = c(CUPLYR_SUITE_RECORD_INIT = "1"))
    expect_false(r2$status == 0L, info = p315s_info(r2))
  }
})

test_that("#315: an empty new run is an error", {
  p315s_skip()
  repo <- p315s_repo()
  r <- p315s_run(repo, p315s_base, p315s_rows())
  expect_false(r$status == 0L, info = p315s_info(r))
})

test_that("#315: the repository's known-skips list exists and every row has a reason", {
  p315s_skip()
  path <- file.path(p315s_root(), "tools", "suite-known-skips.tsv")
  expect_true(file.exists(path))
  k <- utils::read.delim(path, sep = "\t", quote = "", stringsAsFactors = FALSE,
                         colClasses = "character", na.strings = character(), comment.char = "")
  expect_identical(names(k)[1:3], c("file", "test", "reason"))
  expect_true(all(nzchar(trimws(k$reason))))
})
