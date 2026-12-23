# cross_join() compared with dplyr 1.2.1: left-major row order, x's columns
# before y's, a suffix on every shared name (there are no keys), and x's groups
# kept when their names survive.

cross_x <- data.frame(id = 1:2, val = c("a", "b"))
cross_y <- data.frame(id = 10:12, val = c("x", "y", "z"))

test_that("cross_join() basic row order matches dplyr (left-major)", {
  skip_if_no_gpu()
  expect_join_same(cross_x, data.frame(id = 10:12, val2 = c("x", "y", "z")), dplyr::cross_join)
})

test_that("cross_join() suffixes EVERY common column name, not just keys", {
  skip_if_no_gpu()
  x <- cbind(cross_x, extra = c("p", "q"))
  y <- data.frame(id = 10:11, val = c("m", "n"), extra = c("r", "s"))
  expected <- expect_join_same(x, y, dplyr::cross_join)
  expect_equal(names(expected), c("id.x", "val.x", "extra.x", "id.y", "val.y", "extra.y"))
})

test_that("cross_join() with a custom suffix matches dplyr", {
  skip_if_no_gpu()
  expected <- expect_join_same(cross_x, cross_y, dplyr::cross_join, suffix = c("_L", "_R"))
  expect_equal(names(expected), c("id_L", "val_L", "id_R", "val_R"))
})

test_that("cross_join() with 0-row and 1-row inputs matches dplyr", {
  skip_if_no_gpu()
  expect_join_same(cross_x[0, ], cross_y, dplyr::cross_join, info = "0-row left")
  expect_join_same(cross_x, cross_y[0, ], dplyr::cross_join, info = "0-row right")
  expect_join_same(cross_x[1, ], cross_y[1, ], dplyr::cross_join, info = "1-row both")
})

test_that("cross_join() works on 0-column inputs like dplyr", {
  skip_if_no_gpu()
  x <- data.frame(id = 1:2)
  y <- data.frame(id = 10:12)
  expect_identical(
    collect(dplyr::cross_join(tbl_gpu(x[, 0, drop = FALSE]), tbl_gpu(y))),
    data.frame(id = rep(10:12, 2))
  )
  expect_identical(
    collect(dplyr::cross_join(tbl_gpu(x), tbl_gpu(y[, 0, drop = FALSE]))),
    data.frame(id = rep(1:2, each = 3))
  )
  expect_identical(
    dim(dplyr::cross_join(tbl_gpu(x[, 0, drop = FALSE]), tbl_gpu(y[, 0, drop = FALSE]))),
    c(6L, 0L)
  )
})

# expect_same_as_dplyr() compares group_vars() before collect().
test_that("cross_join() keeps the groups of x whose names survive the suffixes", {
  skip_if_no_gpu()
  grouped_x <- data.frame(g = c(1, 1, 2), id = c(1, 2, 3))
  expect_groups <- function(y, groups) {
    cross <- function(d) dplyr::cross_join(dplyr::group_by(d, g, id), like_table(d, y))
    expect_equal(dplyr::group_vars(cross(tibble::as_tibble(grouped_x))), groups)
    expect_same_both_modes(grouped_x, cross)
  }
  expect_groups(data.frame(k = 1:2), c("g", "id"))
  expect_groups(data.frame(id = c(5, 6)), "g")
  expect_groups(data.frame(g = c(9, 9), id = c(5, 6)), character(0))
})

test_that("cross_join() never uses y's grouping (only x's own is the template)", {
  skip_if_no_gpu()
  expect_same_both_modes(data.frame(id = 1:2), function(d) {
    y <- like_table(d, data.frame(k = c(1, 1, 2)))
    dplyr::cross_join(d, dplyr::group_by(y, k))
  })
})

test_that("cross_join() takes a plain data.frame y only with copy = TRUE", {
  skip_if_no_gpu()
  y <- data.frame(k = 1:2)
  result <- collect(dplyr::cross_join(tbl_gpu(cross_x), y, copy = TRUE))
  expect_equal(as.data.frame(result), dplyr::cross_join(cross_x, y))
  expect_error(dplyr::cross_join(tbl_gpu(cross_x), y), "must share the same src")
})

test_that("cross_join() warns when the estimated output exceeds free GPU memory", {
  skip_if_no_gpu()
  x <- data.frame(id = 1:100)
  y <- data.frame(k = 1:100)
  free_bytes <- 1
  testthat::local_mocked_bindings(
    gpu_memory_state = function() list(available = TRUE, free_bytes = free_bytes),
    .package = "cuplyr"
  )
  # two uploaded tables have known row counts, eager or lazy
  for (lazy in list(c(FALSE, FALSE), c(TRUE, TRUE), c(FALSE, TRUE))) {
    expect_warning(
      dplyr::cross_join(tbl_gpu(x, lazy = lazy[[1]]), tbl_gpu(y, lazy = lazy[[2]])),
      "estimated at"
    )
  }
  # a side with pending steps has no row count before its plan runs
  x_pending <- dplyr::filter(tbl_gpu(x, lazy = TRUE), id > 0L)
  y_pending <- dplyr::filter(tbl_gpu(y, lazy = TRUE), k > 0L)
  expect_no_warning(dplyr::cross_join(x_pending, tbl_gpu(y, lazy = TRUE)))
  expect_no_warning(dplyr::cross_join(tbl_gpu(x, lazy = TRUE), y_pending))

  free_bytes <- 1e12
  expect_no_warning(dplyr::cross_join(tbl_gpu(x), tbl_gpu(y)))
})
