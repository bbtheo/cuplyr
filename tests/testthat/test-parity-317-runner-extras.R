# #317, round 2: details of the zero-threshold shard that the acceptance file
# (test-parity-317-sorted-zero-shard.R) leaves open.
#
#  - The selection reads code, not text: sorted0_files() takes a file for a real
#    use of expect_same_as_dplyr() / expect_same_as_dplyr_lazy() (a call, or the
#    name as a value), not for a comment or a string that names it; a file that
#    does not parse stays selected so the parse error shows in the zero run.
#    (Uses through a helper: test-parity-317-sorted0-helpers.R.)
#  - A zero-threshold run ends with one "sorted0 route hits: ..." line, the
#    routes' gpu_sorted_hits() summed over the files it ran, in every way to run
#    the zero shard (a sharded suite, --shards 1, file --sorted0); in --shards 1
#    the hits that files take at the defaults in the same process do not count.
#  - A child that dies in the zero run fails the run: the run still ends with a
#    RESULT line, the file is an error row with the "@sorted0" suffix, and the
#    exit status is not 0.
#
# Fixture test directories are written to a temp dir; runs reuse the library the
# enclosing run built (CUPLYR_TEST_BUILT), as test-parity-176-runner-details.R does.

p317r_root <- function() {
  normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
}

p317r_skip <- function(gpu = TRUE) {
  if (gpu) skip_if_no_gpu()
  root <- p317r_root()
  skip_if_not(
    file.exists(file.path(root, "tools", "run-tests.R")) &&
      file.exists(file.path(root, "tools", "run-tests-lib.R")) &&
      file.exists(file.path(root, "DESCRIPTION")) &&
      dir.exists(file.path(root, "inst", "binding", "src")),
    "source tree not available in this test context"
  )
}

p317r_lib <- function() {
  e <- new.env(parent = globalenv())
  sys.source(file.path(p317r_root(), "tools", "run-tests-lib.R"), envir = e)
  e
}

p317r_run <- function(args, env = character()) {
  gpu_free_for_child()
  vars <- c(CUPLYR_MEMORY_POOL = "0", CUPLYR_SORTED_MIN_ROWS = NA)
  vars[names(env)] <- env
  out <- withr::with_dir(p317r_root(), withr::with_envvar(
    vars,
    suppressWarnings(system2(file.path(R.home("bin"), "Rscript"),
                             c("tools/run-tests.R", args), stdout = TRUE, stderr = TRUE))
  ))
  list(status = as.integer(attr(out, "status") %||% 0L), output = as.character(out))
}

p317r_read_tsv <- function(path) {
  utils::read.delim(path, sep = "\t", quote = "", stringsAsFactors = FALSE,
                    colClasses = "character", na.strings = character())
}

# ---------------------------------------------------------------------------
# The selection reads code, not text
# ---------------------------------------------------------------------------

test_that("#317: sorted0_files() selects a file for a real use of the oracle, not for a mention", {
  p317r_skip(gpu = FALSE)
  lib <- p317r_lib()
  dir <- withr::local_tempdir("cuplyr317sel-")
  w <- function(name, lines) writeLines(lines, file.path(dir, paste0("test-", name, ".R")))
  # real uses
  w("call", 'test_that("a", { expect_same_as_dplyr(data.frame(x = 1), function(d) d) })')
  w("lazy", 'test_that("a", { expect_same_as_dplyr_lazy(data.frame(x = 1), function(d) d) })')
  w("dead", 'if (FALSE) expect_same_as_dplyr(data.frame(x = 1), function(d) d)')
  w("value", c('run <- if (TRUE) expect_same_as_dplyr_lazy else expect_same_as_dplyr',
               'test_that("a", { run(data.frame(x = 1), function(d) d) })'))
  w("pkg", 'test_that("a", { cuplyr:::expect_same_as_dplyr(data.frame(x = 1), identity) })')
  w("backquoted", 'test_that("a", { `expect_same_as_dplyr`(data.frame(x = 1), identity) })')
  # a file that does not parse stays selected, whether or not it names the oracle
  w("broken", c('test_that("a", {', '  expect_true(TRUE'))
  w("broken-plain", 'x <- (')
  # mentions only
  w("comment", c('# compared with dplyr through expect_same_as_dplyr()', 'test_that("a", { expect_true(TRUE) })'))
  w("string", 'test_that("expect_same_as_dplyr() is not used here", { expect_true(TRUE) })')
  w("text", c('test_that("a", {', '  # expect_same_as_dplyr_lazy(d, f) would be too slow',
              '  msg <- "expect_same_as_dplyr"', '  expect_true(nzchar(msg))', '})'))
  w("substring", 'test_that("a", { my_expect_same_as_dplyr_twice(1) })')
  w("plain", 'test_that("a", { expect_true(TRUE) })')
  w("empty", character())
  w("only-comments", c("# nothing", "# here"))
  files <- lib$sort_bytes(list.files(dir, pattern = "^test-.*\\.R$"))
  got <- lib$sorted0_files(dir, files, serial = character(), exclude = character())
  expect_identical(got, paste0("test-", c("backquoted", "broken-plain", "broken", "call", "dead", "lazy", "pkg", "value"), ".R") |>
                     lib$sort_bytes())
  # the serial list and the exclusions still apply
  got2 <- lib$sorted0_files(dir, files, serial = "test-call.R", exclude = c("test-dead.R" = "why"))
  expect_false(any(c("test-call.R", "test-dead.R") %in% got2))
  expect_true("test-broken.R" %in% got2)
})

test_that("#317: the selection of the real test directory takes the files that use the oracle", {
  p317r_skip(gpu = FALSE)
  lib <- p317r_lib()
  dir <- file.path(p317r_root(), "tests", "testthat")
  files <- lib$sort_bytes(list.files(dir, pattern = "^test-.*\\.R$"))
  got <- lib$sorted0_files(dir, files, serial = character(), exclude = character())
  for (f in c("test-dplyr-count.R", "test-dplyr-window-mutate.R", "test-fuzz-dplyr.R",
              "test-parity-317-sorted-cases.R")) {
    if (f %in% files) expect_true(f %in% got, info = f)
  }
})

# ---------------------------------------------------------------------------
# The route totals line
# ---------------------------------------------------------------------------

test_that("#317: sorted0_hits_line() sums the routes over the files and says when it cannot", {
  p317r_skip(gpu = FALSE)
  lib <- p317r_lib()
  h <- function(...) {
    v <- c(arrange = 0, window = 0, summarise = 0, distinct = 0, n_distinct = 0)
    set <- c(...)
    v[names(set)] <- set
    v
  }
  one <- list(h(arrange = 2, window = 1), NULL, h(arrange = 3, n_distinct = 1e6))
  expect_identical(lib$sorted0_hits_line(one),
                   "sorted0 route hits: arrange=5 window=1 summarise=0 distinct=0 n_distinct=1000000")
  expect_identical(lib$sorted0_hits_line(list(NULL)), "sorted0 route hits: not available")
  expect_identical(lib$sorted0_hits_line(list()), "sorted0 route hits: not available")
})

# A fixture file that runs one route (arrange on rows already in order: one
# "arrange" hit when the threshold is 0, none at the defaults, 10 rows) and
# names the oracle so the zero shard selects it. test-self0.R does not name the
# oracle (it never runs at 0 by the runner's hand) but sets the thresholds to 0
# itself and takes the same route once: the zero line must not count it, which
# is what tells the zero phase's own hits from the process's totals in a
# --shards 1 run (totals would say arrange=2).
p317r_hits_fixture <- function(base) {
  fix <- file.path(base, "tests")
  dir.create(fix)
  writeLines(c(
    'test_that("one arrange", {',
    '  g <- cuplyr::tbl_gpu(data.frame(x = 1:10), lazy = FALSE)',
    '  r <- dplyr::collect(dplyr::arrange(g, x))',
    '  expect_equal(nrow(r), 10L)',
    '})',
    'if (FALSE) expect_same_as_dplyr(data.frame(x = 1), function(d) d)'
  ), file.path(fix, "test-route.R"))
  writeLines(c(
    'test_that("a route taken at thresholds the file sets itself", {',
    '  old <- cuplyr:::gpu_sorted_min_rows(0L)',
    '  withr::defer(cuplyr:::gpu_sorted_min_rows(old))',
    '  before <- cuplyr:::gpu_sorted_hits()[["arrange"]]',
    '  g <- cuplyr::tbl_gpu(data.frame(x = 1:10), lazy = FALSE)',
    '  r <- dplyr::collect(dplyr::arrange(g, x))',
    '  expect_equal(cuplyr:::gpu_sorted_hits()[["arrange"]] - before, 1)',
    '})'
  ), file.path(fix, "test-self0.R"))
  writeLines('test_that("plain", { expect_true(TRUE) })', file.path(fix, "test-plain.R"))
  writeLines(character(), file.path(base, "serial.txt"))
  writeLines(character(), file.path(base, "exclude.txt"))
  fix
}

p317r_dirs <- function(base, fix) {
  c("--dir", fix, "--serial-list", file.path(base, "serial.txt"),
    "--durations", file.path(base, "none.tsv"), "--sorted0-exclude", file.path(base, "exclude.txt"))
}

p317r_hits_lines <- function(output) grep("^sorted0 route hits: ", output, value = TRUE)

test_that("#317: every way to run the zero shard ends with its route totals", {
  p317r_skip()
  base <- withr::local_tempdir("cuplyr317h-")
  fix <- p317r_hits_fixture(base)
  want <- "sorted0 route hits: arrange=1 window=0 summarise=0 distinct=0 n_distinct=0"

  # a sharded suite: the zero child prints it, the parent shows the child's log
  r <- p317r_run(c("suite", p317r_dirs(base, fix), "--shards", "2"))
  expect_identical(r$status, 0L, info = paste(r$output, collapse = "\n"))
  expect_identical(p317r_hits_lines(r$output), want, info = paste(r$output, collapse = "\n"))

  # the one-process suite: only the zero phase counts, not the hit test-self0.R
  # takes in the same process at the defaults (it passed, so the hit happened)
  out <- file.path(base, "one.tsv")
  r <- p317r_run(c("suite", p317r_dirs(base, fix), "--shards", "1", "--out", out))
  expect_identical(r$status, 0L, info = paste(r$output, collapse = "\n"))
  expect_identical(p317r_hits_lines(r$output), want, info = paste(r$output, collapse = "\n"))
  res <- p317r_read_tsv(out)
  expect_identical(res$status[res$file == "test-self0.R"], "pass")
  expect_false("test-self0.R@sorted0" %in% res$file)

  # file mode with --sorted0
  r <- p317r_run(c("file", "--sorted0", file.path(fix, "test-route.R"), file.path(fix, "test-plain.R")))
  expect_identical(r$status, 0L, info = paste(r$output, collapse = "\n"))
  expect_identical(p317r_hits_lines(r$output), want, info = paste(r$output, collapse = "\n"))

  # without --sorted0 there is no zero run and no line
  r <- p317r_run(c("file", file.path(fix, "test-route.R")))
  expect_identical(r$status, 0L, info = paste(r$output, collapse = "\n"))
  expect_length(p317r_hits_lines(r$output), 0L)
})

# ---------------------------------------------------------------------------
# A crash in the zero run
# ---------------------------------------------------------------------------

test_that("#317: a zero-run child that dies fails the run, with a RESULT line and the suffixed name", {
  p317r_skip()
  base <- withr::local_tempdir("cuplyr317c-")
  fix <- file.path(base, "tests")
  dir.create(fix)
  # passes at the defaults, takes its process down at threshold 0
  writeLines(c(
    'test_that("crash at 0", {',
    '  if (identical(getOption("cuplyr.sorted_min_rows"), 0)) quit(save = "no", status = 3L)',
    '  expect_true(TRUE)',
    '})',
    'if (FALSE) expect_same_as_dplyr(data.frame(x = 1), function(d) d)'
  ), file.path(fix, "test-crash.R"))
  # runs at 0 after the crash file: never started
  writeLines(c('test_that("after", { expect_true(TRUE) })',
               'if (FALSE) expect_same_as_dplyr(data.frame(x = 1), function(d) d)'),
             file.path(fix, "test-later.R"))
  writeLines('test_that("plain", { expect_true(TRUE) })', file.path(fix, "test-plain.R"))
  writeLines(character(), file.path(base, "serial.txt"))
  writeLines(character(), file.path(base, "exclude.txt"))
  out <- file.path(base, "r.tsv")
  r <- p317r_run(c("suite", p317r_dirs(base, fix), "--shards", "2", "--out", out))
  log <- paste(r$output, collapse = "\n")

  expect_identical(r$status, 1L, info = log)
  result <- grep("^RESULT: [0-9]+ pass, [0-9]+ fail, [0-9]+ error, [0-9]+ skip$", r$output, value = TRUE)
  expect_length(result, 1L)
  expect_match(result, "RESULT: [0-9]+ pass, 0 fail, 2 error, 0 skip")
  expect_true(any(grepl("[error] test-crash.R@sorted0 :: ", r$output, fixed = TRUE)), info = log)
  expect_true(any(grepl("[error] test-later.R@sorted0 :: ", r$output, fixed = TRUE)), info = log)
  expect_false(any(grepl("[error] test-crash.R :: ", r$output, fixed = TRUE)), info = log)

  res <- p317r_read_tsv(out)
  expect_identical(res$status[res$file == "test-crash.R"], "pass")
  expect_identical(res$status[res$file == "test-crash.R@sorted0"], "error")
  expect_identical(res$status[res$file == "test-later.R@sorted0"], "error")
  expect_identical(unique(res$shard[endsWith(res$file, "@sorted0")]), "sorted0")
  # the files do not appear twice under one name (the suffix keeps the rows apart)
  expect_identical(anyDuplicated(paste(res$file, res$test)), 0L)
  # no route totals line from a process that died
  expect_length(p317r_hits_lines(r$output), 0L)
})
