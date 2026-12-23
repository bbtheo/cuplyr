# A logical vector in filter() needs the row count of a lazy input, so its pending
# steps run early: a plan break, reported once.

test_that("a vector next to pending steps reports one plan break and stays lazy", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:6, y = 6:1)
  m <- c(TRUE, FALSE, TRUE, TRUE, TRUE)
  breaks <- conditions_of(
    res <- dplyr::filter(dplyr::filter(tbl_gpu(df, lazy = TRUE), x > 1L), y > 2L, m), "cuplyr_plan_break"
  )
  expect_length(breaks, 1L)
  expect_match(breaks[[1L]]$reason, "row count")
  expect_identical(.subset2(res, "exec_mode"), "lazy")
  expect_identical(collect(res), dplyr::filter(dplyr::filter(df, x > 1L), y > 2L, m))

  # nothing pending: no break
  breaks <- conditions_of(
    dplyr::filter(tbl_gpu(df, lazy = TRUE), c(TRUE, FALSE, TRUE, TRUE, TRUE, TRUE)), "cuplyr_plan_break"
  )
  expect_length(breaks, 0L)
})

# `pipeline` on a lazy table reports `n` plan breaks and gives dplyr's result.
f79_expect_breaks <- function(df, pipeline, n) {
  breaks <- conditions_of(res <- pipeline(tbl_gpu(df, lazy = TRUE)), "cuplyr_plan_break")
  expect_length(breaks, n)
  expect_identical(collect(res), pipeline(df))
}

test_that("a vector, an integer sum() and cur_group_id() report one plan break at most", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:6, y = 6:1)
  m <- c(TRUE, FALSE, TRUE, TRUE, FALSE, TRUE)
  m2 <- c(TRUE, FALSE, TRUE, TRUE, FALSE)
  pipe <- function(d) dplyr::filter(d, m, sum(x) > 0L, dplyr::cur_group_id() == 1L)
  pipe_nocg <- function(d) dplyr::filter(d, m, sum(x) > 0L)
  pending_cg <- function(d) dplyr::filter(dplyr::filter(d, x > 1L), m2, sum(x) > 0L, dplyr::cur_group_id() == 1L)
  pending_sum <- function(d) dplyr::filter(dplyr::filter(d, x > 1L), m2, sum(x) > 0L)

  # nothing pending: the helper column is the verb's own, so no break
  f79_expect_breaks(df, pipe, 0L)
  f79_expect_breaks(df, pipe_nocg, 0L)

  # one pending step: exactly one break, with or without the helper
  f79_expect_breaks(df, pending_cg, 1L)
  f79_expect_breaks(df, pending_sum, 1L)
})

test_that("both logical-vector routes signal the same fallback notice, once", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:4)
  m <- c(TRUE, FALSE, TRUE, TRUE)
  m2 <- c(TRUE, TRUE, FALSE, TRUE)
  all_true <- rep(TRUE, 4L)
  for (lazy in c(FALSE, TRUE)) {
    notices <- function(expr) conditions_of(expr, "cuplyr_cpu_fallback")
    gt <- tbl_gpu(df, lazy = lazy)
    # (mask only, then mixed, then a mixed call whose mask keeps every row)
    only <- notices(dplyr::filter(gt, m))
    expect_length(only, 1L)
    mixed <- notices(dplyr::filter(gt, x > 0L, m))
    expect_length(mixed, 1L)
    expect_identical(mixed[[1L]]$reason, only[[1L]]$reason)
    expect_match(conditionMessage(mixed[[1L]]), "Nothing was collected", fixed = TRUE)
    kept <- notices(dplyr::filter(gt, x > 0L, all_true))
    expect_length(kept, 1L)
    expect_identical(kept[[1L]]$reason, only[[1L]]$reason)
    expect_length(notices(dplyr::filter(gt, x > 0L, m, m2)), 1L)
    expect_length(notices(dplyr::filter(gt, m, x > mean(x))), 1L)
    # a native call and a scalar constant say nothing
    expect_length(notices(dplyr::filter(gt, x > 0L, TRUE)), 0L)

    withr::local_options(cuplyr.fallback = "error")
    expect_error(dplyr::filter(gt, m), class = "cuplyr_error_fallback")
    expect_error(dplyr::filter(gt, x > 0L, m), class = "cuplyr_error_fallback")
    expect_error(dplyr::filter(gt, x > 0L, all_true), class = "cuplyr_error_fallback")
    withr::local_options(cuplyr.fallback = "silent")
  }
})
