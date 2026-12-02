# #241: the memory-resource benchmark reads its CSVs back with one fixed type
# per column, whatever the values. utils::read.csv() types a column from the
# values in the file, so `load1` (the load average) read as integer while
# every recorded load was whole and as double once one was not, and the same
# runs.csv read before and after an append gave different types (#219 fixed
# this for the byte columns only). No GPU needed: the rows are written by hand.
#
# bench/ is .Rbuildignore'd, so these skip outside a source checkout.

mr241_root <- function() {
  root <- testthat::test_path("..", "..")
  if (!file.exists(file.path(root, "DESCRIPTION"))) {
    testthat::skip("not in a source checkout; bench/ is not shipped")
  }
  normalizePath(root, mustWork = TRUE)
}

mr241_lib <- function() {
  path <- file.path(mr241_root(), "bench", "memory-resource-lib.R")
  testthat::expect_true(file.exists(path), label = "bench/memory-resource-lib.R exists")
  if (!file.exists(path)) testthat::skip("bench/memory-resource-lib.R missing (failure recorded)")
  e <- new.env(parent = globalenv())
  sys.source(path, envir = e)
  testthat::expect_true(is.function(e$mr_read_csv), label = "mr_read_csv() is defined")
  testthat::expect_true(is.function(e$mr_append_csv), label = "mr_append_csv() is defined")
  if (!is.function(e$mr_read_csv) || !is.function(e$mr_append_csv)) {
    testthat::skip("CSV helpers missing (failure recorded)")
  }
  e
}

# The type each column the driver (bench/memory-resource.R) writes must read
# back as. Counts and identifiers are integer, every measured quantity double.
mr241_types <- c(
  # integer: identifiers and counts, never fractional
  run = "integer", pair = "integer", rep = "integer", batch = "integer",
  calls = "integer", n_warnings = "integer",
  threads_before_io = "integer", threads_after_io = "integer",
  io_tests_run = "integer", io_tests_skipped = "integer", io_tests_failed = "integer",
  # double: measured quantities
  load1 = "double", seconds = "double", bytes = "double",
  load_seconds = "double", task_seconds = "double", io_seconds = "double",
  host_used_bytes_before = "double", host_used_bytes_after = "double",
  gpu_used_bytes_before = "double", gpu_used_bytes_after = "double",
  # character: labels and stamps
  config = "character", streams = "character", io = "character", task = "character",
  workload = "character", phase = "character", metric = "character",
  message = "character", resource = "character", git_head = "character",
  start = "character", end = "character",
  # logical
  debug_stream = "logical"
)

# A full runs.csv row as the driver writes it. `whole = TRUE` makes every
# measured value a whole number and every optional count NA, the values that
# plain read.csv() reads as integer or logical.
mr241_run <- function(run, whole) {
  data.frame(
    run = run, pair = (run + 1L) %/% 2L, rep = 1L, config = "async", streams = "debug",
    io = "light", task = "verbs", workload = "all", resource = "async",
    debug_stream = TRUE,
    git_head = if (whole) "0123456789" else "9f2c4e1ab07d",
    start = "2026-12-01T10:00:00", end = "2026-12-01T10:00:05",
    load1 = if (whole) 4 else 4.37,
    host_used_bytes_before = 9e9, host_used_bytes_after = 9e9,
    gpu_used_bytes_before = 1586495488, gpu_used_bytes_after = 1586495488,
    load_seconds = if (whole) 2 else 2.25,
    task_seconds = if (whole) 3 else 3.5,
    threads_before_io = if (whole) NA_integer_ else 41L,
    threads_after_io = if (whole) NA_integer_ else 57L,
    io_seconds = if (whole) NA_real_ else 1.5,
    io_tests_run = if (whole) NA_integer_ else 12L,
    io_tests_skipped = if (whole) NA_integer_ else 0L,
    io_tests_failed = if (whole) NA_integer_ else 0L,
    n_warnings = 0L, stringsAsFactors = FALSE)
}

mr241_expect_types <- function(d) {
  for (col in names(d)) {
    testthat::expect_identical(typeof(d[[col]]), mr241_types[[col]],
                               label = paste0("typeof(", col, ")"))
  }
}

test_that("a fractional load1 appended to whole-number rows leaves the earlier rows identical", {
  mr <- mr241_lib()
  f <- file.path(withr::local_tempdir(), "runs.csv")

  mr$mr_append_csv(mr241_run(1L, whole = TRUE), f)
  mr$mr_append_csv(mr241_run(2L, whole = TRUE), f)
  # plain read.csv() reads these values as integer: the cause of the flake
  expect_type(utils::read.csv(f)$load1, "integer")
  runs <- mr$mr_read_csv(f)
  expect_equal(nrow(runs), 2L)
  expect_type(runs$load1, "double")
  expect_identical(runs$load1, c(4, 4))

  mr$mr_append_csv(mr241_run(3L, whole = FALSE), f)
  runs2 <- mr$mr_read_csv(f)
  expect_equal(nrow(runs2), 3L)
  expect_identical(names(runs2), names(runs))
  expect_identical(runs2[seq_len(2), , drop = FALSE], runs)
  expect_identical(runs2$load1, c(4, 4, 4.37))
})

test_that("every runs.csv column reads with its own type, whatever its values", {
  mr <- mr241_lib()
  f <- file.path(withr::local_tempdir(), "runs.csv")

  # whole numbers, all-NA counts and a git_head of digits only
  mr$mr_append_csv(mr241_run(1L, whole = TRUE), f)
  a <- mr$mr_read_csv(f)
  expect_identical(names(a), names(mr241_run(1L, whole = TRUE)))
  mr241_expect_types(a)
  expect_identical(a$git_head, "0123456789")
  expect_identical(a$threads_before_io, NA_integer_)
  expect_identical(a$io_seconds, NA_real_)
  expect_identical(a$debug_stream, TRUE)

  # fractional values and counts appended later change nothing before them
  mr$mr_append_csv(mr241_run(2L, whole = FALSE), f)
  b <- mr$mr_read_csv(f)
  mr241_expect_types(b)
  expect_identical(b[1, , drop = FALSE], a)
  expect_identical(b$io_seconds, c(NA, 1.5))
  expect_identical(b$io_tests_run, c(NA, 12L))
  expect_identical(b$task_seconds, c(3, 3.5))
})

test_that("an all-NA column of any declared type reads as NA of that type", {
  mr <- mr241_lib()
  dir <- withr::local_tempdir()
  for (col in names(mr241_types)) {
    f <- file.path(dir, paste0(col, ".csv"))
    d <- data.frame(x = NA)
    names(d) <- col
    mr$mr_append_csv(d, f)
    got <- mr$mr_read_csv(f)
    expect_identical(typeof(got[[col]]), mr241_types[[col]], label = paste0("typeof(", col, ")"))
    expect_true(is.na(got[[col]]), label = paste0("is.na(", col, ")"))
  }
})

test_that("timings.csv, memory.csv and warnings.csv read with fixed types too", {
  mr <- mr241_lib()
  dir <- withr::local_tempdir()

  # timings.csv: a seconds value that happens to be whole, calls as a whole double
  f <- file.path(dir, "timings.csv")
  mr$mr_append_csv(data.frame(run = 1L, config = "pool", streams = "debug", io = "light",
                              task = "verbs", workload = "filter", phase = "fresh",
                              batch = 1L, seconds = 1, calls = 1e5,
                              stringsAsFactors = FALSE), f)
  t1 <- mr$mr_read_csv(f)
  mr241_expect_types(t1)
  expect_identical(t1$seconds, 1)
  expect_identical(t1$calls, 100000L)
  mr$mr_append_csv(data.frame(run = 2L, config = "pool", streams = "debug", io = "light",
                              task = "verbs", workload = "filter", phase = "fresh",
                              batch = 2L, seconds = 0.000125, calls = 40L,
                              stringsAsFactors = FALSE), f)
  t2 <- mr$mr_read_csv(f)
  mr241_expect_types(t2)
  expect_identical(t2[1, , drop = FALSE], t1)

  # memory.csv: workload and metric values that look numeric
  g <- file.path(dir, "memory.csv")
  mr$mr_append_csv(data.frame(run = 1L, pair = 1L, config = "pool", task = "memory",
                              workload = "1", metric = "2", bytes = 1048576,
                              stringsAsFactors = FALSE), g)
  m <- mr$mr_read_csv(g)
  mr241_expect_types(m)
  expect_identical(m$workload, "1")
  expect_identical(m$metric, "2")

  # warnings.csv: a message that looks logical
  h <- file.path(dir, "warnings.csv")
  mr$mr_append_csv(data.frame(run = 1L, message = "TRUE", stringsAsFactors = FALSE), h)
  w <- mr$mr_read_csv(h)
  mr241_expect_types(w)
  expect_identical(w$message, "TRUE")
})

test_that("a column without a declared type is refused, on read and on append", {
  mr <- mr241_lib()
  dir <- withr::local_tempdir()

  # append: nothing is written
  f <- file.path(dir, "runs.csv")
  d <- mr241_run(1L, whole = TRUE)
  d$mystery_col <- 1
  expect_error(mr$mr_append_csv(d, f), "mystery_col")
  expect_false(file.exists(f))

  # read: a file with such a column (written by something else)
  g <- file.path(dir, "other.csv")
  utils::write.csv(data.frame(run = 1L, mystery_col = 2.5), g, row.names = FALSE)
  expect_error(mr$mr_read_csv(g), "mystery_col")
})

test_that("a value that does not fit its column's type is an error naming the column", {
  mr <- mr241_lib()
  dir <- withr::local_tempdir()
  bad <- function(name, d) {
    f <- file.path(dir, name)
    utils::write.csv(d, f, row.names = FALSE)
    f
  }
  # not truncated to an integer
  expect_error(mr$mr_read_csv(bad("a.csv", data.frame(run = 1.5, seconds = 2))), "`run`")
  # not wrapped to NA past the integer range
  expect_error(mr$mr_read_csv(bad("b.csv", data.frame(calls = 2^31, seconds = 2))), "`calls`")
  # not read as NA when it is no number or logical
  expect_error(mr$mr_read_csv(bad("c.csv", data.frame(run = 1L, seconds = "fast"))), "`seconds`")
  expect_error(mr$mr_read_csv(bad("d.csv", data.frame(run = 1L, debug_stream = "maybe"))),
               "`debug_stream`")
})

test_that("an append with other declared columns than the file's is refused", {
  mr <- mr241_lib()
  f <- file.path(withr::local_tempdir(), "runs.csv")
  mr$mr_append_csv(mr241_run(1L, whole = TRUE), f)
  lines <- readLines(f)
  # every column has a declared type, but the set differs from the file's
  other <- mr241_run(2L, whole = TRUE)
  other$rep <- NULL
  expect_error(mr$mr_append_csv(other, f), "other columns")
  expect_identical(readLines(f), lines)
})

test_that("free text with quotes and commas reads back as written", {
  mr <- mr241_lib()
  f <- file.path(withr::local_tempdir(), "warnings.csv")
  msgs <- c('a "b, c" d', 'say "x", then "y, z"', "plain")
  mr$mr_append_csv(data.frame(run = 1L, message = msgs[1], stringsAsFactors = FALSE), f)
  mr$mr_append_csv(data.frame(run = 2:3, message = msgs[2:3], stringsAsFactors = FALSE), f)
  w <- mr$mr_read_csv(f)
  expect_identical(w$run, 1:3)
  expect_identical(w$message, msgs)
})

test_that("every column the driver writes has a declared type", {
  driver <- file.path(mr241_root(), "bench", "memory-resource.R")
  expect_true(file.exists(driver), label = "bench/memory-resource.R exists")
  skip_if_not(file.exists(driver))

  # The column names in every append_csv(<frame>, "<file>") call of the driver:
  # the argument names of data.frame() calls and the strings of x[c("a", "b")].
  cols <- character()
  # the arguments of a call, without the empty ones of x[, 1]
  args_of <- function(e) {
    l <- as.list(e)[-1L]
    keep <- vapply(seq_along(l), function(i) {
      !(is.symbol(l[[i]]) && !nzchar(as.character(l[[i]])))
    }, logical(1))
    l[keep]
  }
  frame_cols <- function(e) {
    if (!is.call(e)) return(character())
    out <- character()
    fn <- e[[1L]]
    if (identical(fn, quote(data.frame))) {
      nm <- names(as.list(e))[-1L]
      out <- c(out, setdiff(nm[nzchar(nm)], "stringsAsFactors"))
    }
    if (identical(fn, as.name("[")) && length(e) >= 3L && is.call(e[[3L]]) &&
        identical(e[[3L]][[1L]], quote(c))) {
      out <- c(out, unlist(Filter(is.character, as.list(e[[3L]])[-1L])))
    }
    for (a in args_of(e)) out <- c(out, frame_cols(a))
    out
  }
  n_calls <- 0L
  walk <- function(e) {
    if (is.call(e)) {
      if (identical(e[[1L]], quote(append_csv)) && length(e) >= 2L) {
        n_calls <<- n_calls + 1L
        cols <<- c(cols, frame_cols(e[[2L]]))
      }
      for (a in args_of(e)) walk(a)
    } else if (is.expression(e) || is.pairlist(e) || is.list(e)) {
      for (a in args_of(c(list(NULL), as.list(e)))) walk(a)
    }
  }
  walk(parse(driver, keep.source = FALSE))

  # timings, memory, fragment, warnings and runs
  expect_gte(n_calls, 5L)
  cols <- unique(cols)
  expect_true(all(c("load1", "run", "bytes", "seconds", "io_seconds") %in% cols),
              label = "the parse finds the driver's columns")
  expect_identical(setdiff(cols, names(mr241_types)), character(),
                   label = "driver columns with no declared type in this test")

  # and the lib reads each of them with that type
  mr <- mr241_lib()
  dir <- withr::local_tempdir()
  for (col in cols) {
    f <- file.path(dir, paste0(col, ".csv"))
    d <- data.frame(x = NA)
    names(d) <- col
    mr$mr_append_csv(d, f)
    expect_identical(typeof(mr$mr_read_csv(f)[[col]]), mr241_types[[col]],
                     label = paste0("typeof(", col, ")"))
  }
})
