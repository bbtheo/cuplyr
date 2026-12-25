# Tests for tbl_gpu() and the basic S3 methods of a table. The columns' round
# trip is in test-collect.R.

# -----------------------------------------------------------------------------
# tbl_gpu(), is_tbl_gpu(), as_tbl_gpu()
# -----------------------------------------------------------------------------

test_that("tbl_gpu() creates a valid table whose data is on the GPU", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(mtcars)
  expect_valid_tbl_gpu(gpu_df)
  expect_equal(gpu_df$schema$names, names(mtcars))
  expect_data_on_gpu(gpu_df)

  validation <- validate_gpu_pointer(gpu_df$ptr)
  expect_true(validation$is_externalptr)
  expect_false(validation$is_null_ptr)
  expect_true(validation$can_get_dims)
  expect_true(validation$can_get_types)
})

test_that("tbl_gpu() R object is lightweight (no data copy)", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(data.frame(a = runif(10000), b = runif(10000), c = runif(10000)))
  expect_true(verify_no_r_copy(gpu_df))
  sizes <- compare_r_vs_gpu_size(gpu_df)
  expect_true(sizes$ratio > 10,
              info = sprintf("GPU data (%s) should be much larger than R object (%s)",
                             sizes$gpu_size_formatted, sizes$r_size_formatted))
})

test_that("tbl_gpu() maps each R type to its GPU type", {
  skip_if_no_gpu()
  df <- data.frame(
    d = c(1.5, 2.5, 3.5), i = 1:3, s = c("a", "b", "c"), l = c(TRUE, FALSE, TRUE),
    dt = as.Date(c("2024-01-01", "2024-01-02", NA)),
    ts = as.POSIXct(c("2024-01-01 00:00:00", "2024-01-02 12:34:56", NA), tz = "UTC"),
    f = factor(c("a", "b", "a"))
  )
  types <- c("FLOAT64", "INT32", "STRING", "BOOL8", "TIMESTAMP_DAYS", "TIMESTAMP_MICROSECONDS", "DICTIONARY32")
  expect_equal(unname(tbl_gpu(df)$schema$types), types)
  for (i in seq_along(df)) expect_equal(unname(tbl_gpu(df[i])$schema$types), types[[i]])
})

test_that("tbl_gpu() handles tables of no rows, one row and one column", {
  skip_if_no_gpu()
  empty <- tbl_gpu(data.frame(x = numeric(0), y = character(0)))
  expect_valid_tbl_gpu(empty)
  expect_equal(dim(empty), c(0L, 2L))
  expect_equal(dim(tbl_gpu(data.frame(x = 1, y = "a"))), c(1L, 2L))
  expect_equal(dim(tbl_gpu(data.frame(x = 1:10))), c(10L, 1L))
})

test_that("tbl_gpu() returns input if already tbl_gpu", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(mtcars)
  expect_identical(tbl_gpu(gpu_df)$ptr, gpu_df$ptr)
})

test_that("is_tbl_gpu() is TRUE for a tbl_gpu only", {
  for (x in list(mtcars, iris, tibble::as_tibble(mtcars), 1:10, "string", list(a = 1), NULL)) {
    expect_false(is_tbl_gpu(x), info = class(x)[1])
  }
  skip_if_no_gpu()
  expect_true(is_tbl_gpu(tbl_gpu(mtcars)))
})

test_that("as_tbl_gpu() converts data frames and tibbles", {
  skip_if_no_gpu()
  for (df in list(mtcars, tibble::tibble(x = 1:10, y = letters[1:10]))) {
    gpu_df <- as_tbl_gpu(df)
    expect_true(is_tbl_gpu(gpu_df))
    expect_data_on_gpu(gpu_df)
    expect_equal(dim(gpu_df), dim(df))
  }
})

# -----------------------------------------------------------------------------
# dim(), names(), print()
# -----------------------------------------------------------------------------

test_that("dim(), nrow() and ncol() give the table's dimensions, also after a filter", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(mtcars)
  expect_identical(dim(gpu_df), c(32L, 11L))
  expect_equal(nrow(gpu_df), 32L)
  expect_equal(ncol(gpu_df), 11L)
  expect_identical(dim(dplyr::filter(gpu_df, mpg > 20)), c(sum(mtcars$mpg > 20), 11L))
})

test_that("names() gives the column names as they are", {
  skip_if_no_gpu()
  expect_equal(names(tbl_gpu(mtcars)), names(mtcars))
  df <- data.frame(col_with_underscore = 1:3, CamelCase = 4:6, `spaced name` = 7:9, check.names = FALSE)
  expect_equal(names(tbl_gpu(df)), names(df))
})

test_that("names<- sets the names, NA and empty ones included, as on a data frame", {
  skip_if_no_gpu()
  for (new in list(c("new1", "new2", "new3"), c("a", NA, "c"), c("a", "", "c"))) {
    gpu_df <- tbl_gpu(mtcars[, 1:3])
    names(gpu_df) <- new
    expect_identical(names(gpu_df), new)
  }
  gpu_df <- tbl_gpu(mtcars)
  expect_error(names(gpu_df) <- c("a", "b", "c"), "length")
  gpu_df <- tbl_gpu(mtcars[, 1:3])
  expect_error(names(gpu_df) <- 1:3, "character")
})

test_that("print() shows the dimensions, the column types and some values", {
  skip_if_no_gpu()
  printed <- function(df) paste(capture.output(print(tbl_gpu(df))), collapse = "\n")
  output <- printed(mtcars)
  expect_match(output, "Rows:|32")
  expect_match(output, "Columns:|11")
  expect_match(output, "<dbl>|<int>|<chr>")
  expect_match(printed(data.frame(x = c(1.5, 2.5, 3.5))), "1\\.5|2\\.5|3\\.5")
  expect_gt(nchar(printed(data.frame(matrix(1:1000, ncol = 10)))), 0L)
})

# -----------------------------------------------------------------------------
# GPU memory
# -----------------------------------------------------------------------------

test_that("tbl_gpu() allocates GPU memory", {
  skip_if_no_gpu()
  gc_gpu()
  # Allocator level: bytes allocated from cuplyr's resource, which other
  # processes on the GPU don't move.
  before <- gpu_alloc_snapshot()
  gpu_df <- tbl_gpu(mtcars)
  after <- gpu_alloc_snapshot()
  # the data is 32 rows * 11 columns * 8 bytes
  expect_gte(gpu_memory_diff(before, after), 0.95 * 32 * 11 * 8)
})

test_that("tbl_gpu() GPU memory is freed on garbage collection", {
  skip_if_no_gpu()
  gc_gpu()
  before <- gpu_alloc_snapshot()
  local({
    gpu_df <- tbl_gpu(create_large_test_data(nrow = 100000, ncol = 5))
    expect_data_on_gpu(gpu_df)
  })
  gc_gpu()
  after <- gpu_alloc_snapshot()

  # Allocator readings don't carry other processes' memory, so the tolerance
  # only has to be tight enough to catch a leak of the 100000 x 5 doubles
  # (4 MB) table: usage is back to under half of it.
  diff <- after$used_memory - before$used_memory
  expect_true(
    diff < 100000 * 5 * 8 * 0.5,
    info = sprintf("Memory not freed after GC: before=%s, after=%s, diff=%s",
                   format_bytes(before$used_memory), format_bytes(after$used_memory), format_bytes(diff))
  )
})

test_that("Multiple tbl_gpu objects can coexist", {
  skip_if_no_gpu()
  tables <- lapply(list(mtcars, iris[, 1:4], cars), tbl_gpu)
  for (gpu_df in tables) expect_data_on_gpu(gpu_df)
  expect_false(identical(tables[[1]]$ptr, tables[[2]]$ptr))
  expect_false(identical(tables[[2]]$ptr, tables[[3]]$ptr))
})
