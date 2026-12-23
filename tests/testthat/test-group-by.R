# Tests for group_by.tbl_gpu() and ungroup(): grouping is metadata on the same
# GPU table. test-dplyr-group-data.R has computed groups and group_data().

test_that("group_by() sets, replaces and adds to the groups", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(mtcars)
  by_cyl <- dplyr::group_by(gpu_df, cyl)
  grouped <- list(
    list(by_cyl, "cyl"),
    list(dplyr::group_by(gpu_df, cyl, gear), c("cyl", "gear")),
    list(dplyr::group_by(gpu_df, cyl, vs, am, gear, carb), c("cyl", "vs", "am", "gear", "carb")),
    list(dplyr::group_by(gpu_df), character(0)),
    # a repeated column counts once
    list(dplyr::group_by(gpu_df, cyl, cyl), "cyl"),
    list(dplyr::group_by(by_cyl, gear), "gear"),
    list(dplyr::group_by(by_cyl, gear, .add = TRUE), c("cyl", "gear")),
    list(dplyr::group_by(tbl_gpu(data.frame(x = 1, y = 2)), x), "x")
  )
  for (case in grouped) expect_identical(dplyr::group_vars(case[[1]]), case[[2]])
  expect_equal(dim(dplyr::group_by(gpu_df)), dim(gpu_df))
})

test_that("group_by() matches dplyr in eager and lazy modes", {
  skip_if_no_gpu()
  expect_dplyr_both(mtcars, function(d) {
    d |> dplyr::group_by(cyl) |> dplyr::summarise(avg_mpg = mean(mpg)) |> dplyr::arrange(cyl)
  })
})

test_that("ungroup() removes all groups, and leaves an ungrouped table alone", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(mtcars)
  for (tbl in list(dplyr::group_by(gpu_df, cyl, gear), gpu_df)) {
    result <- dplyr::ungroup(tbl)
    expect_identical(dplyr::group_vars(result), character(0))
    expect_equal(dim(result), dim(gpu_df))
    expect_data_on_gpu(result)
  }
})

test_that("groups() returns list of symbols", {
  skip_if_no_gpu()
  grouped <- dplyr::group_by(tbl_gpu(mtcars), cyl, gear)
  expect_identical(dplyr::groups(grouped), list(quote(cyl), quote(gear)))
})

test_that("filter() and a select() of the group columns preserve groups", {
  skip_if_no_gpu()
  grouped <- dplyr::group_by(tbl_gpu(mtcars), cyl)
  expect_equal(dplyr::group_vars(dplyr::filter(grouped, mpg > 20)), "cyl")
  expect_equal(dplyr::group_vars(dplyr::select(grouped, cyl, mpg)), "cyl")
})

test_that("group_by() of a missing column gives dplyr's error, naming the column", {
  skip_if_no_gpu()
  # (dplyr's text, without a list of the available columns: see test-parity-13-*)
  expect_error(dplyr::group_by(tbl_gpu(mtcars), bad_column), "Column `bad_column` is not found")
})

test_that("group_by() and ungroup() share the table's pointer (no copy)", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(mtcars)
  grouped <- dplyr::group_by(gpu_df, cyl)
  expect_data_on_gpu(grouped)
  expect_true(verify_no_r_copy(grouped))
  expect_identical(grouped$ptr, gpu_df$ptr)
  expect_identical(dplyr::ungroup(grouped)$ptr, gpu_df$ptr)
})
