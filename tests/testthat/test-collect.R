# Tests for collect.tbl_gpu(): what comes back from the GPU, and that the
# result is a copy.

test_that("collect() returns a tibble, or the bare data.frame it came from", {
  skip_if_no_gpu()
  expect_identical(class(collect(tbl_gpu(tibble::as_tibble(mtcars)))), c("tbl_df", "tbl", "data.frame"))
  # a plain data.frame comes back as one, as it does through dplyr
  expect_identical(class(collect(tbl_gpu(mtcars))), "data.frame")
})

test_that("a table comes back with its dimensions, names, types and values", {
  skip_if_no_gpu()
  tables <- list(
    mtcars = mtcars,
    double = data.frame(x = c(1.5, 2.5, 3.5)),
    integer = data.frame(x = 1:3),
    logical = data.frame(x = c(TRUE, FALSE, TRUE)),
    character = data.frame(x = c("apple", "banana", "cherry")),
    `empty string` = data.frame(x = c("a", "", "c")),
    `long string` = data.frame(x = c(strrep("abcdefghij", 100L), "short")),
    Date = data.frame(x = as.Date(c("2024-01-01", "2024-01-02", NA))),
    POSIXct = data.frame(x = as.POSIXct(c("2024-01-01 00:00:00", "2024-01-02 12:34:56"), tz = "UTC")),
    factor = data.frame(x = factor(c("a", "b", "a", "c"))),
    `factor with custom levels` =
      data.frame(x = factor(c("low", "high", "medium"), levels = c("low", "medium", "high"))),
    `factor with NA` = data.frame(x = factor(c("a", NA, "b", NA, "a"))),
    `mixed types` = data.frame(i = 1:5, d = c(1.1, 2.2, 3.3, 4.4, 5.5), s = letters[1:5]),
    `NA double` = data.frame(a = c(1, NA, 3, NA, 5), b = c(NA, 2, NA, 4, NA)),
    `NA integer` = data.frame(x = c(1L, NA, 3L)),
    `NA character` = data.frame(x = c("a", NA, "c")),
    `all NA` = data.frame(x = rep(NA_real_, 5)),
    `no rows` = data.frame(x = numeric(0), y = character(0)),
    `one row` = data.frame(x = 42, y = "test"),
    `one column` = data.frame(x = 1:100),
    magnitudes = data.frame(small = c(1e-10, 2e-10, 3e-10), medium = c(1, 2, 3), large = c(1e10, 2e10, 3e10)),
    `special values` = data.frame(x = c(0, -0, Inf, -Inf))
  )
  for (case in names(tables)) {
    df <- tables[[case]]
    result <- collect(tbl_gpu(df))
    expect_identical(dim(result), dim(df), info = case)
    # (as.list(): the GPU holds no row names)
    expect_identical(as.list(result), as.list(df), info = case)
  }
})

test_that("collect() and gpu_head() keep the NAs of INT64 and FLOAT32 columns", {
  skip_if_no_gpu()
  for (type in c("INT64", "FLOAT32")) {
    ptr <- gpu_make_null_column(3L, type)
    gt <- new_tbl_gpu(ptr = ptr, schema = list(names = "x", types = type), lazy_ops = NULL,
                      groups = character(), exec_mode = "eager")
    expect_identical(is.na(collect(gt)$x), rep(TRUE, 3L), info = type)
    expect_identical(is.na(gpu_head(ptr, 3L, "x")$x), rep(TRUE, 3L), info = type)
  }
})

test_that("collect() after a chain of verbs matches dplyr in eager and lazy modes", {
  skip_if_no_gpu()
  expect_dplyr_both(mtcars, function(d) {
    d |> dplyr::filter(mpg > 20) |> dplyr::mutate(kpl = mpg * 0.425) |> dplyr::select(mpg, kpl, hp)
  })
  expect_dplyr_both(mtcars, function(d) {
    d |> dplyr::filter(mpg > 15) |> dplyr::select(mpg, cyl, hp) |> dplyr::mutate(hp_per_cyl = hp / cyl)
  })
})

test_that("collect() errors on NULL pointer", {
  skip_if_no_gpu()
  fake_gpu <- structure(
    list(
      ptr = NULL,
      schema = list(names = "x", types = "FLOAT64"),
      lazy_ops = list(),
      groups = character()
    ),
    class = c("tbl_gpu", "tbl_lazy", "tbl")
  )
  expect_error(collect(fake_gpu), "NULL|pointer")
})

test_that("collect() copies: it can be repeated, and changing a result changes nothing else", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(mtcars)
  first <- collect(gpu_df)
  second <- collect(gpu_df)
  expect_identical(first, second)
  expect_data_on_gpu(gpu_df)

  first$mpg[1] <- -999
  first$new_col <- seq_len(nrow(first))
  expect_false("new_col" %in% names(second))
  expect_identical(second$mpg[1], mtcars$mpg[1])
  expect_identical(collect(gpu_df), second)
})

test_that("collect() works with large datasets, before and after operations", {
  skip_if_no_gpu()
  skip_if_insufficient_gpu_memory(500 * 1024 * 1024)
  df <- create_large_test_data(nrow = 100000, ncol = 10)
  gpu_df <- tbl_gpu(df)
  expect_equal(as.list(collect(gpu_df)), as.list(df), tolerance = 1e-10)

  pipeline <- function(d) {
    d |> dplyr::filter(col1 > 0.5) |> dplyr::mutate(sum = col1 + col2) |> dplyr::select(col1, sum)
  }
  expect_equal(as.list(collect(pipeline(gpu_df))), as.list(pipeline(df)), tolerance = 1e-10)
})
