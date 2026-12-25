# Tests for select.tbl_gpu(): the columns it keeps, and that they stay on the GPU.

select_pipelines <- list(
  one = function(d) dplyr::select(d, mpg),
  several = function(d) dplyr::select(d, mpg, cyl, hp),
  reordered = function(d) dplyr::select(d, hp, mpg, wt),
  all = function(d) dplyr::select(d, mpg, cyl, disp, hp, drat, wt, qsec, vs, am, gear, carb),
  starts_with = function(d) dplyr::select(d, dplyr::starts_with("d")),
  ends_with = function(d) dplyr::select(d, dplyr::ends_with("t")),
  contains = function(d) dplyr::select(d, dplyr::contains("ar")),
  everything = function(d) dplyr::select(d, dplyr::everything()),
  name_and_helper = function(d) dplyr::select(d, mpg, dplyr::starts_with("c")),
  then_filter = function(d) d |> dplyr::select(mpg, cyl, hp) |> dplyr::filter(mpg > 20),
  after_filter = function(d) d |> dplyr::filter(mpg > 20) |> dplyr::select(mpg, cyl),
  then_mutate = function(d) d |> dplyr::select(mpg, hp, wt) |> dplyr::mutate(power_weight = hp / wt),
  twice = function(d) d |> dplyr::select(mpg, cyl, hp, wt) |> dplyr::select(mpg, hp),
  narrowing = function(d) d |> dplyr::select(mpg, cyl, hp, wt, gear) |> dplyr::select(mpg, hp) |> dplyr::select(mpg)
)

test_that("select() matches dplyr in eager and lazy modes, and its result is on the GPU", {
  skip_if_no_gpu()
  for (case in names(select_pipelines)) {
    pipeline <- select_pipelines[[case]]
    expect_dplyr_both(mtcars, pipeline, info = case)
    expect_data_on_gpu(pipeline(tbl_gpu(mtcars)))
  }
})

test_that("select() takes column names with dots and underscores", {
  skip_if_no_gpu()
  df <- data.frame(col.one = 1:3, col.two = 4:6, col_one = 7:9)
  expect_dplyr_both(df, function(d) dplyr::select(d, col.one))
  expect_dplyr_both(df, function(d) dplyr::select(d, col_one))
})

test_that("select() with no matching columns gives a zero-column table", {
  skip_if_no_gpu()
  expect_identical(dim(dplyr::select(tbl_gpu(mtcars), dplyr::starts_with("xyz"))), c(32L, 0L))
})

test_that("select() result holds no data in R, and a schema of its columns only", {
  skip_if_no_gpu()
  selected <- dplyr::select(tbl_gpu(mtcars), mpg, cyl, hp)
  expect_true(verify_no_r_copy(selected))
  expect_lightweight_r_object(selected)
  expect_equal(selected$schema$names, c("mpg", "cyl", "hp"))
  expect_length(selected$schema$types, 3L)
})

test_that("select() creates new GPU allocation", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.exec_mode = "eager")  # about the eager path
  gpu_df <- tbl_gpu(mtcars)
  selected <- dplyr::select(gpu_df, mpg, cyl)
  expect_false(identical(gpu_df$ptr, selected$ptr))
  # the input is unchanged
  expect_equal(ncol(gpu_df), 11)
  expect_data_on_gpu(gpu_df)
})

test_that("select() preserves column types", {
  skip_if_no_gpu()
  df <- data.frame(int_col = 1:3, dbl_col = c(1.1, 2.2, 3.3), chr_col = c("a", "b", "c"))
  selected <- dplyr::select(tbl_gpu(df), dbl_col, chr_col)
  expect_equal(unname(selected$schema$types), c("FLOAT64", "STRING"))
  expect_identical(as.list(collect(selected)), as.list(df[c("dbl_col", "chr_col")]))
})

test_that("select() of a factor column preserves factor_levels", {
  skip_if_no_gpu()
  df <- data.frame(f = factor(c("low", "high", "medium"), levels = c("low", "medium", "high")), x = 1:3)
  selected <- dplyr::select(tbl_gpu(df, lazy = FALSE), f, x)
  expect_equal(selected$schema$factor_levels, list(f = levels(df$f)))
  expect_identical(collect(selected)$f, df$f)
})

test_that("select() works with large datasets", {
  skip_if_no_gpu()
  skip_if_insufficient_gpu_memory(500 * 1024 * 1024)
  df <- create_large_test_data(nrow = 100000, ncol = 10)
  selected <- dplyr::select(tbl_gpu(df), col1, col5)
  expect_data_on_gpu(selected)
  expect_equal(as.list(collect(selected)), as.list(df[c("col1", "col5")]))
})

test_that("select() reduces memory footprint", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(create_large_test_data(nrow = 10000, ncol = 10))
  selected <- dplyr::select(gpu_df, col1, col2)
  # about 2/10 of the table
  expect_true(estimate_gpu_table_size(selected) < estimate_gpu_table_size(gpu_df) * 0.4)
})
