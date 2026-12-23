# Tests for filter.tbl_gpu(): comparison operators, constant and vector masks,
# data residency, errors and the fallback notifier. test-dplyr-filter.R has the
# parity tables on data with NAs.

test_dplyr_cases(mtcars,
  "filter() with > operator works" = function(d) dplyr::filter(d, mpg > 20),
  "filter() with >= operator works" = function(d) dplyr::filter(d, mpg >= 21),
  "filter() with < operator works" = function(d) dplyr::filter(d, mpg < 15),
  "filter() with <= operator works" = function(d) dplyr::filter(d, mpg <= 15),
  "filter() with == operator works" = function(d) dplyr::filter(d, cyl == 4),
  "filter() with != operator works" = function(d) dplyr::filter(d, cyl != 4),
  "filter() with decimal values works" = function(d) dplyr::filter(d, mpg > 21.4),
  "filter() with integer comparison value works" = function(d) dplyr::filter(d, cyl == 4L),
  "filter() with %in% works" = function(d) dplyr::filter(d, cyl %in% c(4, 6)),
  "filter() with between() works" = function(d) dplyr::filter(d, dplyr::between(mpg, 15, 20)),
  "filter() with a single & expression in one dot works" =
    function(d) dplyr::filter(d, mpg > 20 & cyl == 4),
  "filter() with a single | expression in one dot works" =
    function(d) dplyr::filter(d, cyl == 4 | cyl == 8),
  "filter() with no matching rows returns empty table" = function(d) dplyr::filter(d, mpg > 1000),
  "filter() with all matching rows returns all rows" = function(d) dplyr::filter(d, mpg > 0),
  "chained filter() operations work" =
    function(d) d |> dplyr::filter(mpg > 15) |> dplyr::filter(cyl == 4),
  "filter() matches dplyr in eager and lazy modes" =
    function(d) d |> dplyr::filter(mpg > 20) |> dplyr::filter(cyl == 4)
)

test_dplyr_cases(cars,
  "filter() with column-to-column comparison works" = function(d) dplyr::filter(d, dist < speed)
)

test_dplyr_cases(data.frame(a = c(1, 5, 3, 7), b = c(2, 3, 3, 4)),
  "filter() column-to-column with >" = function(d) dplyr::filter(d, a > b),
  "filter() column-to-column with >=" = function(d) dplyr::filter(d, a >= b),
  "filter() column-to-column with ==" = function(d) dplyr::filter(d, a == b)
)

test_dplyr_cases(data.frame(x = c(-5, -2, 0, 2, 5)),
  "filter() with negative values works" = function(d) dplyr::filter(d, x > -3),
  "filter() with zero comparison works" = function(d) dplyr::filter(d, x >= 0)
)

test_dplyr_cases(data.frame(x = 1:10),
  "filter() works with integer columns" = function(d) dplyr::filter(d, x > 5)
)

test_dplyr_cases(data.frame(x = c(1, NA, 3, NA, 5)),
  "filter() with is.na() works" = function(d) dplyr::filter(d, is.na(x))
)

test_dplyr_cases(
  data.frame(x = c(5, 3, 8, 1, 9, 4), y = c(2, 4, 1, 6, 3, 4), z = c(1, 10, 2, 3, 20, 5)),
  "filter() column-vs-column predicate chain matches dplyr" =
    function(d) dplyr::filter(d, x > y, z <= 5),
  "filter() combines multiple dots and a compound expression into one fused predicate" =
    function(d) dplyr::filter(d, x > y, z <= 5 | z > 15)
)

test_that("filter() with no conditions returns unchanged table", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(mtcars)
  expect_equal(dim(dplyr::filter(gpu_df)), dim(gpu_df))
})

test_that("filter() compares a number with a string like dplyr", {
  skip_if_no_gpu()
  # as character, on the CPU: "21" > "2" selects rows, "10.4" < "2" drops others
  want <- dplyr::filter(mtcars, mpg > "2")
  got <- collect(dplyr::filter(tbl_gpu(mtcars), mpg > "2"))
  expect_gt(nrow(want), 0L)
  expect_lt(nrow(want), nrow(mtcars))
  expect_equal(got$mpg, want$mpg)
  expect_equal(got$cyl, want$cyl)
})

test_that("filter() works with large datasets", {
  skip_if_no_gpu()
  skip_if_insufficient_gpu_memory(500 * 1024 * 1024)

  df <- create_large_test_data(nrow = 100000, ncol = 10)
  filtered <- dplyr::filter(tbl_gpu(df), col1 > 0.5)

  expect_data_on_gpu(filtered)
  expect_equal(dim(filtered)[1], sum(df$col1 > 0.5))
  expect_true(all(collect(filtered)$col1 > 0.5))
})

# --- constant and vector masks -------------------------------------------------

masks <- list(
  "scalar TRUE returns all rows" = list(function(d) dplyr::filter(d, TRUE), 32),
  "scalar FALSE returns no rows" = list(function(d) dplyr::filter(d, FALSE), 0),
  "vector of TRUE returns all rows" =
    list(function(d) dplyr::filter(d, rep(TRUE, nrow(mtcars))), 32),
  "vector of FALSE returns no rows" =
    list(function(d) dplyr::filter(d, rep(FALSE, nrow(mtcars))), 0)
)
for (name in names(masks)) for (lazy in c(FALSE, TRUE)) {
  test_that(paste0("filter() with ", name, if (lazy) " (lazy)"), {
    skip_if_no_gpu()
    filtered <- masks[[name]][[1]](tbl_gpu(mtcars, lazy = lazy))
    rows <- masks[[name]][[2]]

    expect_data_on_gpu(filtered)
    # FALSE is a predicate of the plan, a vector is computed at once
    if (lazy && name == "scalar FALSE returns no rows") expect_true(has_pending_ops(filtered))
    expect_equal(dim(filtered), c(rows, 11))
    expect_equal(collect(filtered), mtcars[seq_len(rows), ], ignore_attr = TRUE)
  })
}

# --- data residency --------------------------------------------------------------

test_that("filter() result stays on GPU", {
  skip_if_no_gpu()

  filtered <- dplyr::filter(tbl_gpu(mtcars), mpg > 20)

  expect_data_on_gpu(filtered)
  expect_true(verify_no_r_copy(filtered))
  expect_lightweight_r_object(filtered)
  expect_equal(names(filtered), names(mtcars))
})

test_that("filter() creates new GPU allocation (immutable)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.exec_mode = "eager")  # about the eager path

  gpu_df <- tbl_gpu(mtcars)
  filtered <- dplyr::filter(gpu_df, mpg > 20)

  expect_false(identical(gpu_df$ptr, filtered$ptr))
  expect_equal(dim(gpu_df)[1], 32)
  expect_data_on_gpu(gpu_df)
})

test_that("chained filters all stay on GPU, each with no more rows than the last", {
  skip_if_no_gpu()

  step1 <- dplyr::filter(tbl_gpu(mtcars), mpg > 15)
  step2 <- dplyr::filter(step1, cyl == 4)
  step3 <- dplyr::filter(step2, hp < 100)

  expect_data_on_gpu(step1)
  expect_data_on_gpu(step2)
  expect_data_on_gpu(step3)
  expect_true(dim(step1)[1] >= dim(step2)[1])
  expect_true(dim(step2)[1] >= dim(step3)[1])
})

# --- errors and the fallback notifier --------------------------------------------

test_that("filter() errors on non-existent column", {
  skip_if_no_gpu()
  expect_error(dplyr::filter(tbl_gpu(mtcars), nonexistent > 5), "not found")
})

test_that("filter() vector-mask fallback warns under cuplyr.fallback = 'warn'", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn")
  expect_warning(
    dplyr::filter(tbl_gpu(mtcars), rep(TRUE, nrow(mtcars))),
    "fell back to CPU evaluation"
  )
})

test_that("filter() vector-mask fallback errors under cuplyr.fallback = 'error'", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  expect_error(
    dplyr::filter(tbl_gpu(mtcars), rep(TRUE, nrow(mtcars))),
    "fell back to CPU evaluation"
  )
})

test_that("filter() vector-mask fallback is silent by default", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = NULL)
  expect_no_warning(dplyr::filter(tbl_gpu(mtcars), rep(TRUE, nrow(mtcars))))
})
