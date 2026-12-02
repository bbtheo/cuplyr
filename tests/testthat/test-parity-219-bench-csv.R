# #219: the memory-resource benchmark reads its CSVs back with fixed column
# types. utils::read.csv() types a column from the values in the file, so a
# byte count above 2^31 - 1 in a later row used to turn an integer column into
# a double one, and the same file read before and after an append gave
# different types. No GPU needed: the rows are written by hand.
#
# bench/ is .Rbuildignore'd, so these skip outside a source checkout.

mr219_root <- function() {
  root <- testthat::test_path("..", "..")
  if (!file.exists(file.path(root, "DESCRIPTION"))) {
    testthat::skip("not in a source checkout; bench/ is not shipped")
  }
  normalizePath(root, mustWork = TRUE)
}

mr219_lib <- function() {
  path <- file.path(mr219_root(), "bench", "memory-resource-lib.R")
  testthat::expect_true(file.exists(path), label = "bench/memory-resource-lib.R exists")
  if (!file.exists(path)) testthat::skip("bench/memory-resource-lib.R missing (failure recorded)")
  e <- new.env(parent = globalenv())
  sys.source(path, envir = e)
  e
}

# A runs.csv-like row, with the byte columns the driver writes.
mr219_run <- function(run, gpu_after, host = 9e9) {
  data.frame(run = run, pair = (run + 1L) %/% 2L, config = "async", streams = "debug",
             load1 = 0.5,
             host_used_bytes_before = host, host_used_bytes_after = host,
             gpu_used_bytes_before = 1586495488, gpu_used_bytes_after = gpu_after,
             io_seconds = NA_real_, stringsAsFactors = FALSE)
}

mr219_byte_cols <- c("host_used_bytes_before", "host_used_bytes_after",
                     "gpu_used_bytes_before", "gpu_used_bytes_after")

test_that("a row above 2^31 - 1 bytes appended later leaves the earlier rows identical", {
  mr <- mr219_lib()
  expect_true(is.function(mr$mr_read_csv), label = "mr_read_csv() is defined")
  expect_true(is.function(mr$mr_append_csv), label = "mr_append_csv() is defined")
  skip_if_not(is.function(mr$mr_read_csv) && is.function(mr$mr_append_csv))
  f <- file.path(withr::local_tempdir(), "runs.csv")

  mr$mr_append_csv(mr219_run(1L, 1586495488), f)
  mr$mr_append_csv(mr219_run(2L, 1759510528), f)
  # these values fit in an integer and plain read.csv() reads them as one
  expect_type(utils::read.csv(f)$gpu_used_bytes_after, "integer")
  runs <- mr$mr_read_csv(f)
  expect_equal(nrow(runs), 2L)
  for (col in mr219_byte_cols) expect_type(runs[[col]], "double")

  big <- 2^31 + 1e6   # more than 2^31 - 1 bytes in use
  mr$mr_append_csv(mr219_run(3L, big), f)
  runs2 <- mr$mr_read_csv(f)
  expect_equal(nrow(runs2), 3L)
  for (col in mr219_byte_cols) expect_type(runs2[[col]], "double")
  expect_identical(runs2[seq_len(2), names(runs)], runs)
  expect_identical(runs2$gpu_used_bytes_after[3], big)
  # the other columns have the types mr_csv_types() declares for their names
  expect_type(runs2$run, "integer")
  expect_type(runs2$config, "character")
  expect_type(runs2$load1, "double")
})

test_that("a byte column that is all NA or holds a value of 2^31 - 1 or more reads as double", {
  mr <- mr219_lib()
  skip_if_not(is.function(mr$mr_read_csv) && is.function(mr$mr_append_csv))
  dir <- withr::local_tempdir()

  # memory.csv under "cuda": no pool to read, every `bytes` is NA
  f <- file.path(dir, "memory.csv")
  mr$mr_append_csv(data.frame(run = 1:2, pair = 1L, config = "cuda", task = "memory",
                              workload = "join", metric = c("peak_bytes", "reserved_bytes"),
                              bytes = NA_real_, stringsAsFactors = FALSE), f)
  m <- mr$mr_read_csv(f)
  expect_type(m$bytes, "double")
  expect_true(all(is.na(m$bytes)))
  expect_type(m$metric, "character")

  # exactly 2^31 - 1, then 2^31 in a later row
  g <- file.path(dir, "fragment.csv")
  mr$mr_append_csv(data.frame(run = 1L, pair = 1L, config = "pool", metric = "request_bytes",
                              bytes = 2^31 - 1, stringsAsFactors = FALSE), g)
  a <- mr$mr_read_csv(g)
  expect_identical(a$bytes, 2^31 - 1)
  mr$mr_append_csv(data.frame(run = 2L, pair = 1L, config = "pool", metric = "request_bytes",
                              bytes = 2^31, stringsAsFactors = FALSE), g)
  b <- mr$mr_read_csv(g)
  expect_identical(b$bytes, c(2^31 - 1, 2^31))
  expect_identical(b[1, , drop = FALSE], a)
})

test_that("mr_read_csv() gives NULL for a missing file and mr_append_csv() keeps one header", {
  mr <- mr219_lib()
  skip_if_not(is.function(mr$mr_read_csv) && is.function(mr$mr_append_csv))
  dir <- withr::local_tempdir()
  expect_null(mr$mr_read_csv(file.path(dir, "nothing.csv")))

  f <- file.path(dir, "runs.csv")
  mr$mr_append_csv(mr219_run(1L, 1e9), f)
  mr$mr_append_csv(mr219_run(2L, 3e9), f)
  lines <- readLines(f)
  expect_length(lines, 3L)
  expect_identical(sum(grepl("^\"?run\"?,", lines)), 1L)
  # a later version's columns are refused, and the file is left as it was
  other <- mr219_run(3L, 1e9)
  other$rep <- 1L
  expect_error(mr$mr_append_csv(other, f), "columns")
  expect_identical(readLines(f), lines)
})

test_that("the driver reads its CSVs back only through mr_read_csv()", {
  driver <- file.path(mr219_root(), "bench", "memory-resource.R")
  expect_true(file.exists(driver), label = "bench/memory-resource.R exists")
  skip_if_not(file.exists(driver))
  src <- readLines(driver)
  code <- src[!grepl("^[[:space:]]*#", src)]
  expect_false(any(grepl("read\\.csv\\(", code)),
               label = "the driver calls read.csv() itself")
  expect_true(any(grepl("mr_read_csv(", code, fixed = TRUE)),
              label = "the driver uses mr_read_csv()")
  expect_true(any(grepl("mr_append_csv(", code, fixed = TRUE)),
              label = "the driver uses mr_append_csv()")
})
