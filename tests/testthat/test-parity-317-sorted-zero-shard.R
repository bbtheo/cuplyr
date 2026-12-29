# The zero-threshold rerun of a suite run (#317, tools/run-tests.R): the parity tests
# and the fuzzer's quick subset run a second time with every sorted-route threshold
# at 0, in one more child process ("sorted0") beside the shards.
#
#  - The switch is the option cuplyr.sorted_min_rows or CUPLYR_SORTED_MIN_ROWS (the
#    option wins), read once when the GPU binding loads.
#  - The selection is sorted0_files() of tools/run-tests-lib.R: the files whose code
#    reaches the oracle, minus the serial list and tools/test-sorted0-exclude.txt.
#  - Rows of the rerun carry "@sorted0" after the file name and the shard "sorted0".
#
# Fixture test directories are written to a temp dir; runs reuse the library the
# enclosing run built (CUPLYR_TEST_BUILT), as test-parity-176-runner-details.R does.

rd317_root <- function() {
  normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
}

rd317_skip <- function(gpu = TRUE) {
  if (gpu) skip_if_no_gpu()
  root <- rd317_root()
  skip_if_not(
    file.exists(file.path(root, "tools", "run-tests.R")) &&
      file.exists(file.path(root, "tools", "run-tests-lib.R")) &&
      file.exists(file.path(root, "DESCRIPTION")) &&
      dir.exists(file.path(root, "inst", "binding", "src")),
    "source tree not available in this test context"
  )
}

rd317_lib <- function() {
  e <- new.env(parent = globalenv())
  sys.source(file.path(rd317_root(), "tools", "run-tests-lib.R"), envir = e)
  e
}

rd317_run <- function(args, env = character()) {
  gpu_free_for_child()
  vars <- c(CUPLYR_MEMORY_POOL = "0", CUPLYR_SORTED_MIN_ROWS = NA)
  vars[names(env)] <- env
  out <- withr::with_dir(rd317_root(), withr::with_envvar(
    vars,
    suppressWarnings(system2(file.path(R.home("bin"), "Rscript"),
                             c("tools/run-tests.R", args), stdout = TRUE, stderr = TRUE))
  ))
  list(status = as.integer(attr(out, "status") %||% 0L), output = as.character(out),
       log = paste(out, collapse = "\n"))
}

rd317_read_tsv <- function(path) {
  utils::read.delim(path, sep = "\t", quote = "", stringsAsFactors = FALSE,
                    colClasses = "character", na.strings = character())
}

# A fixture test file whose test records "<pid> <thresholds>" in $P317_STATE/<name>.
# `oracle` puts a call of expect_same_as_dplyr() in its code (never run).
rd317_file <- function(dir, name, oracle = FALSE, body = "expect_true(TRUE)") {
  lines <- c(
    sprintf('test_that("%s records", {', name),
    '  th <- cuplyr:::gpu_sorted_min_rows(NA_integer_)',
    sprintf('  cat(Sys.getpid(), paste(th, collapse = ","), "\\n", file = file.path(Sys.getenv("P317_STATE"), "%s"), append = TRUE)', name),
    paste0("  ", body),
    "})",
    if (oracle) 'if (FALSE) expect_same_as_dplyr(data.frame(x = 1), function(d) d)'
  )
  writeLines(lines, file.path(dir, paste0("test-", name, ".R")))
}

# list(pid, zero) per recorded run of fixture file `name`: zero is TRUE when every
# threshold was 0, FALSE when none was (the defaults), NA otherwise.
rd317_runs <- function(state, name) {
  path <- file.path(state, name)
  if (!file.exists(path)) return(list())
  lapply(readLines(path, warn = FALSE), function(l) {
    p <- strsplit(trimws(l), " ", fixed = TRUE)[[1]]
    th <- as.integer(strsplit(p[[2]], ",", fixed = TRUE)[[1]])
    list(pid = p[[1]], zero = if (all(th == 0L)) TRUE else if (all(th > 0L)) FALSE else NA)
  })
}

rd317_zero_flags <- function(state, name) {
  vapply(rd317_runs(state, name), function(r) r$zero, NA)
}

# o: oracle file; p: plain file; s: oracle file on the serial list; x: oracle
# file on the exclusion list; test-fuzz-dplyr.R: the fuzzer's quick subset.
rd317_fixture <- function(base) {
  fix <- file.path(base, "tests")
  state <- file.path(base, "state")
  dir.create(fix)
  dir.create(state)
  rd317_file(fix, "o", oracle = TRUE)
  rd317_file(fix, "p")
  rd317_file(fix, "s", oracle = TRUE)
  rd317_file(fix, "x", oracle = TRUE)
  rd317_file(fix, "fuzz-dplyr")
  writeLines("test-s.R  # fixture: times something", file.path(base, "serial.txt"))
  writeLines(c("# fixture exclusions", "test-x.R   # fixture: asserts a route did not run"),
             file.path(base, "exclude.txt"))
  list(fix = fix, state = state, base = base)
}

rd317_suite_args <- function(f, shards = "2", extra = character()) {
  c("suite", "--dir", f$fix, "--shards", shards,
    "--serial-list", file.path(f$base, "serial.txt"),
    "--durations", file.path(f$base, "none.tsv"),
    "--sorted0-exclude", file.path(f$base, "exclude.txt"), extra)
}

# --- The switch ------------------------------------------------------------------

rd317_child_thresholds <- function(opt = NULL, env = character()) {
  root <- rd317_root()
  # the child sees the variable only when `env` sets it
  withr::local_envvar(CUPLYR_SORTED_MIN_ROWS = NA)
  gpu_child_r(
    function(root, load, opt) {
      if (!is.null(opt)) options(cuplyr.sorted_min_rows = opt)
      warns <- character()
      th <- withCallingHandlers(
        {
          load(root)
          gpu_sorted_min_rows(NA_integer_)
        },
        warning = function(w) {
          warns <<- c(warns, class(w)[[1]])
          invokeRestart("muffleWarning")
        }
      )
      list(th = th, warns = warns)
    },
    args = list(root = root, load = cuplyr_child_loader(), opt = opt),
    env = env
  )
}

test_that("#317: CUPLYR_SORTED_MIN_ROWS sets every threshold when the binding loads", {
  rd317_skip()
  skip_if_no_source_tree()
  defaults <- rd317_child_thresholds()
  expect_true(all(defaults$th > 1000L), info = paste(defaults$th, collapse = " "))
  expect_length(defaults$warns, 0L)

  zero <- rd317_child_thresholds(env = c(CUPLYR_SORTED_MIN_ROWS = "0"))
  expect_identical(names(zero$th), names(defaults$th))
  expect_true(all(zero$th == 0L), info = paste(zero$th, collapse = " "))

  some <- rd317_child_thresholds(env = c(CUPLYR_SORTED_MIN_ROWS = "25"))
  expect_true(all(some$th == 25L), info = paste(some$th, collapse = " "))
})

test_that("#317: the option cuplyr.sorted_min_rows sets the thresholds and wins over the variable", {
  rd317_skip()
  skip_if_no_source_tree()
  opt <- rd317_child_thresholds(opt = 0L)
  expect_true(all(opt$th == 0L), info = paste(opt$th, collapse = " "))
  both <- rd317_child_thresholds(opt = 7, env = c(CUPLYR_SORTED_MIN_ROWS = "0"))
  expect_true(all(both$th == 7L), info = paste(both$th, collapse = " "))
})

test_that("#317: an invalid threshold warns and keeps the defaults", {
  rd317_skip()
  skip_if_no_source_tree()
  defaults <- rd317_child_thresholds()$th
  for (bad in c("abc", "-1", "2.5")) {
    r <- rd317_child_thresholds(env = c(CUPLYR_SORTED_MIN_ROWS = bad))
    expect_identical(r$th, defaults, info = bad)
    expect_true("cuplyr_warning_invalid_option" %in% r$warns,
                info = paste(bad, paste(r$warns, collapse = " ")))
  }
})

# --- The selection and the exclusion list ----------------------------------------

test_that("#317: sorted0_files() takes the oracle files and the fuzzer, minus serial and excluded", {
  rd317_skip()
  lib <- rd317_lib()
  base <- withr::local_tempdir("cuplyr317l-")
  f <- rd317_fixture(base)
  # a file that only calls the lazy twin counts too
  writeLines('if (FALSE) expect_same_as_dplyr_lazy(data.frame(x = 1), function(d) d)',
             file.path(f$fix, "test-lazy.R"))
  files <- lib$sort_bytes(list.files(f$fix, pattern = "^test-.*\\.R$"))
  excl <- lib$read_sorted0_exclude(file.path(base, "exclude.txt"))
  expect_identical(names(excl), "test-x.R")
  expect_match(excl[["test-x.R"]], "route did not run", fixed = TRUE)
  got <- lib$sorted0_files(f$fix, files, serial = "test-s.R", exclude = excl)
  expect_identical(got, c("test-fuzz-dplyr.R", "test-lazy.R", "test-o.R"))
  # only among `files`
  got2 <- lib$sorted0_files(f$fix, setdiff(files, "test-fuzz-dplyr.R"), serial = character(),
                            exclude = character())
  expect_identical(got2, c("test-lazy.R", "test-o.R", "test-s.R", "test-x.R"))
  # a missing list is empty
  expect_length(lib$read_sorted0_exclude(file.path(base, "no-such-list.txt")), 0L)
})

test_that("#317: an exclusion without a reason is an error", {
  rd317_skip()
  lib <- rd317_lib()
  base <- withr::local_tempdir("cuplyr317e-")
  path <- file.path(base, "exclude.txt")
  writeLines(c("test-a.R  # a reason", "test-b.R", "test-c.R  #   "), path)
  err <- tryCatch(lib$read_sorted0_exclude(path), error = function(e) e)
  expect_s3_class(err, "error")
  expect_match(conditionMessage(err), "test-b.R", fixed = TRUE)
  expect_match(conditionMessage(err), "test-c.R", fixed = TRUE)
  expect_match(conditionMessage(err), "reason", fixed = TRUE)

  # and a suite run with such a list stops before any test runs
  f <- rd317_fixture(withr::local_tempdir("cuplyr317f-"))
  writeLines("test-x.R", file.path(f$base, "exclude.txt"))
  r <- rd317_run(rd317_suite_args(f), env = c(P317_STATE = f$state))
  expect_false(identical(r$status, 0L))
  expect_true(any(grepl("reason", r$output, fixed = TRUE)), info = r$log)
  expect_length(list.files(f$state), 0L)
})

test_that("#317: the repository's exclusion list is declared with reasons and leaves most files in", {
  rd317_skip()
  lib <- rd317_lib()
  root <- rd317_root()
  dir <- file.path(root, "tests", "testthat")
  excl <- lib$read_sorted0_exclude(file.path(root, "tools", "test-sorted0-exclude.txt"))
  files <- lib$sort_bytes(list.files(dir, pattern = "^test-.*\\.R$"))
  serial <- lib$read_serial_list(file.path(root, "tools", "test-serial.txt"))
  # every entry names a test file that would otherwise be selected
  expect_identical(setdiff(names(excl), files), character(0))
  expect_identical(intersect(names(excl), serial), character(0))
  candidates <- lib$sorted0_files(dir, files, serial = serial, exclude = character())
  expect_identical(setdiff(names(excl), candidates), character(0))
  expect_true(all(nzchar(trimws(excl))))
  got <- lib$sorted0_files(dir, files, serial = serial, exclude = excl)
  expect_true("test-fuzz-dplyr.R" %in% got)
  expect_length(intersect(got, serial), 0L)
  expect_length(intersect(got, names(excl)), 0L)
  # exclusions are the exception: at least nine in ten candidates run at 0
  expect_gte(length(got), 0.9 * length(candidates))
})

# --- The run ---------------------------------------------------------------------

test_that("#317: a sharded suite runs the selection again in a sorted0 process with the thresholds at 0", {
  rd317_skip()
  f <- rd317_fixture(withr::local_tempdir("cuplyr317s-"))
  out <- file.path(f$base, "r.tsv")
  rec <- file.path(f$base, "rec.tsv")
  r <- rd317_run(rd317_suite_args(f, extra = c("--out", out, "--record-durations", rec)),
                 env = c(P317_STATE = f$state))
  expect_identical(r$status, 0L, info = r$log)

  # o and the fuzzer ran twice: once at the defaults, once at 0, in two processes
  for (name in c("o", "fuzz-dplyr")) {
    runs <- rd317_runs(f$state, name)
    expect_length(runs, 2L)
    expect_setequal(vapply(runs, function(x) x$zero, NA), c(FALSE, TRUE))
    expect_false(identical(runs[[1]]$pid, runs[[2]]$pid))
  }
  # the plain, serial and excluded files ran once, at the defaults
  for (name in c("p", "s", "x")) {
    expect_identical(rd317_zero_flags(f$state, name), FALSE, info = name)
  }
  # o and the fuzzer at 0 ran in the same process: one extra shard
  zero_pid <- function(name) Filter(function(x) isTRUE(x$zero), rd317_runs(f$state, name))[[1]]$pid
  expect_identical(zero_pid("o"), zero_pid("fuzz-dplyr"))

  res <- rd317_read_tsv(out)
  expect_setequal(res$file, c("test-fuzz-dplyr.R", "test-o.R", "test-p.R", "test-s.R", "test-x.R",
                              "test-fuzz-dplyr.R@sorted0", "test-o.R@sorted0"))
  expect_true(all(res$status == "pass"))
  expect_identical(unique(res$shard[endsWith(res$file, "@sorted0")]), "sorted0")
  expect_false(any(res$shard[!endsWith(res$file, "@sorted0")] == "sorted0"))
  expect_true(any(grepl("^\\[sorted0\\] started test-o\\.R$", r$output)), info = r$log)

  recorded <- rd317_lib()$read_durations(rec)
  expect_true(all(c("test-o.R", "test-o.R@sorted0", "test-fuzz-dplyr.R@sorted0") %in% names(recorded)),
              info = paste(names(recorded), collapse = " "))
})

test_that("#317: a failure at threshold 0 fails the suite and is named as such", {
  rd317_skip()
  f <- rd317_fixture(withr::local_tempdir("cuplyr317x-"))
  # o passes at the defaults and fails at 0
  rd317_file(f$fix, "o", oracle = TRUE,
             body = "expect_true(all(th > 0L))")
  out <- file.path(f$base, "r.tsv")
  r <- rd317_run(rd317_suite_args(f, extra = c("--out", out)), env = c(P317_STATE = f$state))
  expect_identical(r$status, 1L, info = r$log)
  expect_true(any(grepl("[fail] test-o.R@sorted0 :: o records", r$output, fixed = TRUE)), info = r$log)
  expect_false(any(grepl("[fail] test-o.R :: ", r$output, fixed = TRUE)), info = r$log)
  res <- rd317_read_tsv(out)
  expect_identical(res$status[res$file == "test-o.R"], "pass")
  expect_identical(res$status[res$file == "test-o.R@sorted0"], "fail")
})

test_that("#317: a one-process suite runs the selection at 0 too", {
  rd317_skip()
  f <- rd317_fixture(withr::local_tempdir("cuplyr317o-"))
  out <- file.path(f$base, "r.tsv")
  r <- rd317_run(rd317_suite_args(f, shards = "1", extra = c("--out", out)),
                 env = c(P317_STATE = f$state))
  expect_identical(r$status, 0L, info = r$log)
  expect_setequal(rd317_zero_flags(f$state, "o"), c(FALSE, TRUE))
  expect_setequal(rd317_zero_flags(f$state, "fuzz-dplyr"), c(FALSE, TRUE))
  expect_identical(rd317_zero_flags(f$state, "p"), FALSE)
  res <- rd317_read_tsv(out)
  expect_true(all(c("test-o.R", "test-o.R@sorted0", "test-fuzz-dplyr.R@sorted0") %in% res$file))
  expect_false("test-p.R@sorted0" %in% res$file)
})

test_that("#317: file mode runs once at the defaults, or at 0 with --sorted0", {
  rd317_skip()
  f <- rd317_fixture(withr::local_tempdir("cuplyr317m-"))
  o <- file.path(f$fix, "test-o.R")
  p <- file.path(f$fix, "test-p.R")

  out <- file.path(f$base, "plain.tsv")
  r <- rd317_run(c("file", o, p, "--out", out), env = c(P317_STATE = f$state))
  expect_identical(r$status, 0L, info = r$log)
  expect_identical(rd317_zero_flags(f$state, "o"), FALSE)
  expect_setequal(rd317_read_tsv(out)$file, c("test-o.R", "test-p.R"))

  # --sorted0 with files named: those files, at 0, whatever they contain
  unlink(list.files(f$state, full.names = TRUE))
  out0 <- file.path(f$base, "zero.tsv")
  r <- rd317_run(c("file", "--sorted0", o, p, "--out", out0), env = c(P317_STATE = f$state))
  expect_identical(r$status, 0L, info = r$log)
  expect_identical(rd317_zero_flags(f$state, "o"), TRUE)
  expect_identical(rd317_zero_flags(f$state, "p"), TRUE)
  expect_setequal(rd317_read_tsv(out0)$file, c("test-o.R@sorted0", "test-p.R@sorted0"))

  # --sorted0 with no file named: the selection of --dir
  unlink(list.files(f$state, full.names = TRUE))
  outs <- file.path(f$base, "sel.tsv")
  r <- rd317_run(c("file", "--sorted0", "--dir", f$fix,
                   "--serial-list", file.path(f$base, "serial.txt"),
                   "--sorted0-exclude", file.path(f$base, "exclude.txt"), "--out", outs),
                 env = c(P317_STATE = f$state))
  expect_identical(r$status, 0L, info = r$log)
  expect_setequal(rd317_read_tsv(outs)$file, c("test-fuzz-dplyr.R@sorted0", "test-o.R@sorted0"))
  expect_identical(rd317_zero_flags(f$state, "o"), TRUE)
  expect_length(rd317_runs(f$state, "p"), 0L)
  expect_length(rd317_runs(f$state, "s"), 0L)
  expect_length(rd317_runs(f$state, "x"), 0L)
})

# --- The selection reads code, not text ------------------------------------------

test_that("#317: sorted0_files() selects a file for a real use of the oracle, not for a mention", {
  rd317_skip(gpu = FALSE)
  lib <- rd317_lib()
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
  want <- c("backquoted", "broken-plain", "broken", "call", "dead", "lazy", "pkg", "value")
  expect_identical(got, lib$sort_bytes(paste0("test-", want, ".R")))
  # the serial list and the exclusions still apply
  got2 <- lib$sorted0_files(dir, files, serial = "test-call.R", exclude = c("test-dead.R" = "why"))
  expect_false(any(c("test-call.R", "test-dead.R") %in% got2))
  expect_true("test-broken.R" %in% got2)
})

test_that("#317: the selection of the real test directory takes the files that use the oracle", {
  rd317_skip(gpu = FALSE)
  lib <- rd317_lib()
  dir <- file.path(rd317_root(), "tests", "testthat")
  files <- lib$sort_bytes(list.files(dir, pattern = "^test-.*\\.R$"))
  got <- lib$sorted0_files(dir, files, serial = character(), exclude = character())
  for (f in c("test-dplyr-count.R", "test-dplyr-window-mutate.R", "test-fuzz-dplyr.R",
              "test-parity-317-sorted-cases.R")) {
    if (f %in% files) expect_true(f %in% got, info = f)
  }
})

# --- The route totals line -------------------------------------------------------

test_that("#317: sorted0_hits_line() sums the routes over the files and says when it cannot", {
  rd317_skip(gpu = FALSE)
  lib <- rd317_lib()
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
rd317_hits_fixture <- function(base) {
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
  list(fix = fix, base = base)
}

rd317_hits_lines <- function(output) grep("^sorted0 route hits: ", output, value = TRUE)

test_that("#317: every way to run the zero shard ends with its route totals", {
  rd317_skip()
  f <- rd317_hits_fixture(withr::local_tempdir("cuplyr317h-"))
  want <- "sorted0 route hits: arrange=1 window=0 summarise=0 distinct=0 n_distinct=0 collect_text=0 text_rank=0"

  # a sharded suite: the zero child prints it, the parent shows the child's log
  r <- rd317_run(rd317_suite_args(f, "2"))
  expect_identical(r$status, 0L, info = r$log)
  expect_identical(rd317_hits_lines(r$output), want, info = r$log)

  # the one-process suite: only the zero phase counts, not the hit test-self0.R
  # takes in the same process at the defaults (it passed, so the hit happened)
  out <- file.path(f$base, "one.tsv")
  r <- rd317_run(rd317_suite_args(f, "1", c("--out", out)))
  expect_identical(r$status, 0L, info = r$log)
  expect_identical(rd317_hits_lines(r$output), want, info = r$log)
  res <- rd317_read_tsv(out)
  expect_identical(res$status[res$file == "test-self0.R"], "pass")
  expect_false("test-self0.R@sorted0" %in% res$file)

  # file mode with --sorted0
  r <- rd317_run(c("file", "--sorted0", file.path(f$fix, "test-route.R"), file.path(f$fix, "test-plain.R")))
  expect_identical(r$status, 0L, info = r$log)
  expect_identical(rd317_hits_lines(r$output), want, info = r$log)

  # without --sorted0 there is no zero run and no line
  r <- rd317_run(c("file", file.path(f$fix, "test-route.R")))
  expect_identical(r$status, 0L, info = r$log)
  expect_length(rd317_hits_lines(r$output), 0L)
})

# --- A crash in the zero run -----------------------------------------------------

test_that("#317: a zero-run child that dies fails the run, with a RESULT line and the suffixed name", {
  rd317_skip()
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
  r <- rd317_run(rd317_suite_args(list(fix = fix, base = base), "2", c("--out", out)))

  expect_identical(r$status, 1L, info = r$log)
  result <- grep("^RESULT: [0-9]+ pass, [0-9]+ fail, [0-9]+ error, [0-9]+ skip$", r$output, value = TRUE)
  expect_length(result, 1L)
  expect_match(result, "RESULT: [0-9]+ pass, 0 fail, 2 error, 0 skip")
  expect_true(any(grepl("[error] test-crash.R@sorted0 :: ", r$output, fixed = TRUE)), info = r$log)
  expect_true(any(grepl("[error] test-later.R@sorted0 :: ", r$output, fixed = TRUE)), info = r$log)
  expect_false(any(grepl("[error] test-crash.R :: ", r$output, fixed = TRUE)), info = r$log)

  res <- rd317_read_tsv(out)
  expect_identical(res$status[res$file == "test-crash.R"], "pass")
  expect_identical(res$status[res$file == "test-crash.R@sorted0"], "error")
  expect_identical(res$status[res$file == "test-later.R@sorted0"], "error")
  expect_identical(unique(res$shard[endsWith(res$file, "@sorted0")]), "sorted0")
  # the files do not appear twice under one name (the suffix keeps the rows apart)
  expect_identical(anyDuplicated(paste(res$file, res$test)), 0L)
  # no route totals line from a process that died
  expect_length(rd317_hits_lines(r$output), 0L)
})

# --- the selection through helpers -----------------------------------------------

# A top-level `name <- function(...)` of a helper*.R or setup*.R file whose body
# reaches the oracle, directly or through another such function, counts as the oracle.

test_that("#317: a test file that calls the oracle only through helper wrappers is selected", {
  rd317_skip(gpu = FALSE)
  lib <- rd317_lib()
  dir <- withr::local_tempdir("cuplyr317w-")
  w <- function(name, lines) writeLines(lines, file.path(dir, name))
  # helper-a.R sorts before helper-wrap.R, so outermost() is read before the
  # outer() it calls is known to reach the oracle: one pass over the helpers
  # in file order would miss it
  w("helper-a.R", c(
    "# a wrapper of a wrapper of a wrapper, in a file before the one it calls",
    "outermost <- function(df) outer(df)"
  ))
  w("helper-wrap.R", c(
    "# inner() is the oracle with a fixed pipeline; outer() wraps inner()",
    "inner <- function(df) expect_same_as_dplyr(df, function(d) d)",
    "outer <- function(df) {",
    "  for (lazy in c(FALSE, TRUE)) inner(df)",
    "}",
    "# the lazy twin as a value, and the exact comparison",
    "pick <- function(lazy) if (lazy) expect_same_as_dplyr_lazy else expect_same_as_dplyr",
    "exact = function(a, b) oracle_expect_exact(a, b)"
  ))
  w("helper-plain.R", c(
    "# plain_check() is not expect_same_as_dplyr(): it never reaches the oracle",
    "plain_check <- function(x) {",
    "  msg <- \"expect_same_as_dplyr\"",
    "  expect_true(nzchar(msg) && x)",
    "}",
    "# a top-level call is not a definition",
    "invisible(inner)"
  ))
  w("test-outer.R", 'test_that("a", { outer(data.frame(x = 1)) })')
  w("test-outermost.R", 'test_that("a", { outermost(data.frame(x = 1)) })')
  w("test-inner.R", 'test_that("a", { inner(data.frame(x = 1)) })')
  w("test-pick.R", 'test_that("a", { pick(TRUE)(data.frame(x = 1), identity) })')
  w("test-exact.R", 'test_that("a", { exact(1, 1) })')
  w("test-plain.R", 'test_that("a", { plain_check(TRUE) })')
  w("test-mention.R", c("# outer() would be too slow here", 'test_that("outer", { expect_true(TRUE) })'))
  files <- lib$sort_bytes(list.files(dir, pattern = "^test-.*\\.R$"))

  got <- lib$sorted0_files(dir, files, serial = character(), exclude = character())
  expect_identical(got, lib$sort_bytes(paste0("test-", c("exact", "inner", "outer", "outermost", "pick"), ".R")))

  # the wrapper names found in the helpers
  expect_setequal(setdiff(lib$oracle_names(dir), lib$oracle_names(withr::local_tempdir("cuplyr317n-"))),
                  c("inner", "outer", "outermost", "pick", "exact"))
  # with no helpers, the oracle itself
  expect_setequal(lib$oracle_names(withr::local_tempdir("cuplyr317n-")),
                  c("expect_same_as_dplyr", "expect_same_as_dplyr_lazy", "oracle_expect_exact"))
})

test_that("#317: a helper that does not parse adds no wrappers and does not stop the selection", {
  rd317_skip(gpu = FALSE)
  lib <- rd317_lib()
  dir <- withr::local_tempdir("cuplyr317b-")
  writeLines(c("broken <- function(df) expect_same_as_dplyr(df, identity", ""),
             file.path(dir, "helper-broken.R"))
  writeLines('test_that("a", { broken(data.frame(x = 1)) })', file.path(dir, "test-broken-user.R"))
  writeLines('test_that("a", { expect_same_as_dplyr(data.frame(x = 1), identity) })',
             file.path(dir, "test-direct.R"))
  files <- lib$sort_bytes(list.files(dir, pattern = "^test-.*\\.R$"))
  expect_identical(lib$sorted0_files(dir, files, character(), character()), "test-direct.R")
})

test_that("#317: helpers are found by testthat's own file patterns", {
  rd317_skip(gpu = FALSE)
  lib <- rd317_lib()
  dir <- withr::local_tempdir("cuplyr317p-")
  w <- function(name, lines) writeLines(lines, file.path(dir, name))
  # testthat sources ^helper.*\.[rR]$ and ^setup.*\.[rR]$, not only helper-*.R
  w("helper_x.r", "underscore_lower <- function(df) expect_same_as_dplyr(df, identity)")
  w("helper.R", "bare <- function(df) expect_same_as_dplyr(df, identity)")
  w("setup-y.R", "from_setup <- function(df) expect_same_as_dplyr(df, identity)")
  # neither a helper nor a setup file: testthat never sources it
  w("utils-z.R", "not_sourced <- function(df) expect_same_as_dplyr(df, identity)")
  for (nm in c("underscore_lower", "bare", "from_setup", "not_sourced")) {
    w(paste0("test-", nm, ".R"), sprintf('test_that("a", { %s(data.frame(x = 1)) })', nm))
  }
  files <- lib$sort_bytes(list.files(dir, pattern = "^test-.*\\.R$"))
  expect_identical(lib$sorted0_files(dir, files, character(), character()),
                   lib$sort_bytes(paste0("test-", c("bare", "from_setup", "underscore_lower"), ".R")))
})

test_that("#317: the real test directory's helper wrappers select their users", {
  rd317_skip(gpu = FALSE)
  lib <- rd317_lib()
  dir <- file.path(rd317_root(), "tests", "testthat")
  nms <- lib$oracle_names(dir)
  # p74_native() (helper-parity-74.R) calls f124_check(), defined in a helper
  # that sorts after it
  expect_true(all(c("f48_check", "f67_check", "f124_check", "f26_check", "f35_expect_parity",
                    "expect_parquet_same_as_dplyr", "p74_native") %in% nms),
              info = paste(nms, collapse = ", "))
  files <- lib$sort_bytes(list.files(dir, pattern = "^test-.*\\.R$"))
  got <- lib$sorted0_files(dir, files, serial = character(), exclude = character())
  for (f in c("test-parity-F48-types.R", "test-parity-F67-negzero.R", "test-parity-F124-window.R",
              "test-parity-74-narm.R")) {
    expect_true(f %in% got, info = f)
  }
})

# --- the option's values ---------------------------------------------------------

# These read the option through the registry, with no binding loaded.
p317o_clean <- function(env = parent.frame()) {
  withr::local_options(cuplyr.sorted_min_rows = NULL, .local_envir = env)
  withr::local_envvar(CUPLYR_SORTED_MIN_ROWS = NA, .local_envir = env)
  rm(list = ls(cuplyr_opt_state, all.names = TRUE), envir = cuplyr_opt_state)
}

# The option's value and the warning classes raised reading it.
p317o_read <- function(value) {
  warns <- character()
  got <- withCallingHandlers(
    {
      options(cuplyr.sorted_min_rows = value)
      cuplyr_opt("sorted_min_rows")
    },
    warning = function(w) {
      warns <<- c(warns, class(w)[[1]])
      invokeRestart("muffleWarning")
    }
  )
  list(value = got, warns = warns)
}

test_that("#317: cuplyr.sorted_min_rows accepts one whole number, as a number or as digits", {
  p317o_clean()
  for (ok in list(0, 0L, 25, 7L, "0", "250", " 12 ")) {
    rm(list = ls(cuplyr_opt_state, all.names = TRUE), envir = cuplyr_opt_state)
    r <- p317o_read(ok)
    expect_identical(r$warns, character(), info = deparse(ok))
    expect_identical(r$value, as.numeric(trimws(ok)), info = deparse(ok))
  }
})

test_that("#317: cuplyr.sorted_min_rows refuses a logical, a vector or a factor and keeps the defaults", {
  p317o_clean()
  bad <- list(
    TRUE,
    FALSE,
    c(0, 5e6),
    c("0", "7"),
    factor("7"),
    list(3),
    integer(),
    NA_integer_,
    Inf,
    -1,
    2.5,
    "abc"
  )
  for (v in bad) {
    rm(list = ls(cuplyr_opt_state, all.names = TRUE), envir = cuplyr_opt_state)
    r <- p317o_read(v)
    label <- paste(deparse(v), collapse = " ")
    # unset-like values (NA, an empty vector) fall back silently, the rest warns
    unset_like <- length(v) == 0L || (length(v) == 1L && is.na(v))
    expect_true(is.na(r$value), info = label)
    if (!unset_like) {
      expect_identical(r$warns, "cuplyr_warning_invalid_option", info = label)
    }
  }
})
