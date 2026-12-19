# Acceptance tests for #317 (part 2 of 2): the parity tests and the fuzzer's quick
# subset run a second time with every sorted-route threshold at 0, as one extra
# shard of the suite (tools/run-tests.R suite).
#
# Contract:
#  - The switch. Option `cuplyr.sorted_min_rows`, environment variable
#    CUPLYR_SORTED_MIN_ROWS (the option wins), read once when the GPU binding
#    loads. A whole number >= 0 sets every route's threshold
#    (gpu_sorted_min_rows()); unset keeps the built-in defaults; an invalid
#    value warns (cuplyr_warning_invalid_option) and keeps the defaults.
#  - The selection (tools/run-tests-lib.R). sorted0_files(dir, files, serial,
#    exclude): the files among `files` whose text calls expect_same_as_dplyr()
#    or expect_same_as_dplyr_lazy(), plus test-fuzz-dplyr.R (the fuzzer's quick
#    subset), minus the serial-listed files (they time or measure memory) and
#    minus the declared exclusions, in byte order. read_sorted0_exclude(path):
#    the exclusion list (`file  # reason` per line, the default is
#    tools/test-sorted0-exclude.txt, --sorted0-exclude overrides it) as a named
#    character vector file -> reason; an entry with no reason is an error; a
#    missing list is empty. Entries that name files not in the test directory
#    are a note, as for the serial list.
#  - The run. In a sharded suite the selection runs in one more child process
#    next to the parallel shards, labelled "sorted0", with every threshold at 0
#    for the whole process. Its rows carry the file name with "@sorted0"
#    appended and shard "sorted0"; a failure there fails the run and is listed
#    under FAILING with that name; --record-durations records it under that
#    name. A --shards 1 run runs the selection too, with the thresholds at 0.
#  - `file` mode with --sorted0 runs the named files with every threshold at 0
#    (rows "@sorted0"); with no file named it runs the selection of --dir
#    (default tests/testthat). Without --sorted0, `file` mode runs once, at the
#    defaults.
#
# Fixture test directories are written to a temp dir; runs reuse the library the
# enclosing run built (CUPLYR_TEST_BUILT), as test-parity-176-runner-details.R does.

rd317_root <- function() {
  normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
}

rd317_skip <- function() {
  skip_if_no_gpu()
  root <- rd317_root()
  skip_if_not(
    file.exists(file.path(root, "tools", "run-tests.R")) &&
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

rd317_run <- function(args, env = character(), root = rd317_root()) {
  gpu_free_for_child()
  vars <- c(CUPLYR_MEMORY_POOL = "0", CUPLYR_SORTED_MIN_ROWS = NA)
  vars[names(env)] <- env
  out <- withr::with_dir(root, withr::with_envvar(
    vars,
    suppressWarnings(system2(file.path(R.home("bin"), "Rscript"),
                             c("tools/run-tests.R", args), stdout = TRUE, stderr = TRUE))
  ))
  list(status = as.integer(attr(out, "status") %||% 0L), output = as.character(out))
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

# ---------------------------------------------------------------------------
# The switch
# ---------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------
# The selection and the exclusion list
# ---------------------------------------------------------------------------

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
  expect_true(any(grepl("reason", r$output, fixed = TRUE)), info = paste(r$output, collapse = "\n"))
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

# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

test_that("#317: a sharded suite runs the selection again in a sorted0 process with the thresholds at 0", {
  rd317_skip()
  f <- rd317_fixture(withr::local_tempdir("cuplyr317s-"))
  out <- file.path(f$base, "r.tsv")
  rec <- file.path(f$base, "rec.tsv")
  r <- rd317_run(rd317_suite_args(f, extra = c("--out", out, "--record-durations", rec)),
                 env = c(P317_STATE = f$state))
  log <- paste(r$output, collapse = "\n")
  expect_identical(r$status, 0L, info = log)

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
  expect_true(any(grepl("^\\[sorted0\\] started test-o\\.R$", r$output)), info = log)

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
  log <- paste(r$output, collapse = "\n")
  expect_identical(r$status, 1L, info = log)
  expect_true(any(grepl("[fail] test-o.R@sorted0 :: o records", r$output, fixed = TRUE)), info = log)
  expect_false(any(grepl("[fail] test-o.R :: ", r$output, fixed = TRUE)), info = log)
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
  log <- paste(r$output, collapse = "\n")
  expect_identical(r$status, 0L, info = log)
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
  expect_identical(r$status, 0L, info = paste(r$output, collapse = "\n"))
  expect_identical(rd317_zero_flags(f$state, "o"), FALSE)
  expect_setequal(rd317_read_tsv(out)$file, c("test-o.R", "test-p.R"))

  # --sorted0 with files named: those files, at 0, whatever they contain
  unlink(list.files(f$state, full.names = TRUE))
  out0 <- file.path(f$base, "zero.tsv")
  r <- rd317_run(c("file", "--sorted0", o, p, "--out", out0), env = c(P317_STATE = f$state))
  expect_identical(r$status, 0L, info = paste(r$output, collapse = "\n"))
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
  expect_identical(r$status, 0L, info = paste(r$output, collapse = "\n"))
  expect_setequal(rd317_read_tsv(outs)$file, c("test-fuzz-dplyr.R@sorted0", "test-o.R@sorted0"))
  expect_identical(rd317_zero_flags(f$state, "o"), TRUE)
  expect_length(rd317_runs(f$state, "p"), 0L)
  expect_length(rd317_runs(f$state, "s"), 0L)
  expect_length(rd317_runs(f$state, "x"), 0L)
})
