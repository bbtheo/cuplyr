# #269 acceptance tests: bind_rows() of a factor with no levels.
#
# `factor(NA)` has no levels. Binding it to a factor with levels unions the
# levels, so the zero-level side's codes are remapped onto the union. The remap
# gathered row 0 of an empty lookup column without a bounds check, which is a
# CUDA illegal address: the R process's GPU context is lost and every later GPU
# call fails with `cuplyr_error_gpu_fatal`.
#
# Cases here can fault the GPU context on a build without the fix, so this file
# holds only them (no unrelated tests) and ends with a check that the session
# still works. The bind must stay on the GPU: a CPU fallback would hide the bug.

p269b_y <- function(t, y_df) {
  if (inherits(t, "tbl_gpu")) tbl_gpu(y_df, lazy = identical(t$exec_mode, "lazy")) else y_df
}

p269b_native <- function(df, pipeline, ...) {
  withr::with_options(list(cuplyr.fallback = "error"), {
    expect_same_as_dplyr(df, pipeline, ...)
    expect_same_as_dplyr_lazy(df, pipeline, ...)
  })
}

p269b_none <- function() tibble::tibble(f = factor(NA), x = 1L)
p269b_a <- function() tibble::tibble(f = factor("a"), x = 2L)
p269b_bc <- function() tibble::tibble(f = factor(c("c", NA, "b"), levels = c("c", "b")), x = 3:5)

test_that("both sides zero-level", {
  skip_if_no_gpu()
  p269b_native(p269b_none(), function(t) bind_rows(t, p269b_y(t, p269b_none())))
})

test_that("a zero-level ordered factor against an ordered factor with levels", {
  skip_if_no_gpu()
  none <- tibble::tibble(f = factor(NA, ordered = TRUE))
  some <- tibble::tibble(f = factor("a", levels = c("b", "a"), ordered = TRUE))
  # dplyr (vctrs) has no common type for two ordered factors whose levels
  # differ: the same error class on the GPU.
  expect_error(dplyr::bind_rows(none, some), class = "vctrs_error_incompatible_type")
  for (lazy in c(FALSE, TRUE)) {
    expect_error(
      bind_rows(tbl_gpu(none, lazy = lazy), tbl_gpu(some, lazy = lazy)),
      class = "vctrs_error_incompatible_type"
    )
  }
  # both zero-level ordered: one common type, all NA
  p269b_native(none, function(t) bind_rows(t, p269b_y(t, none)))
})

test_that("ordered factors: same levels in another order, and factor next to ordered", {
  skip_if_no_gpu()
  ab <- tibble::tibble(f = factor(c("a", "b"), levels = c("a", "b"), ordered = TRUE))
  ba <- tibble::tibble(f = factor("a", levels = c("b", "a"), ordered = TRUE))
  plain <- tibble::tibble(f = factor("a"))
  plain_none <- tibble::tibble(f = factor(NA))
  ord_a <- tibble::tibble(f = factor("a", ordered = TRUE))
  pairs <- list(list(ab, ba), list(plain, ord_a), list(ord_a, plain), list(plain_none, ord_a))
  for (k in seq_along(pairs)) {
    x <- pairs[[k]][[1]]
    y <- pairs[[k]][[2]]
    expect_error(dplyr::bind_rows(x, y), class = "vctrs_error_incompatible_type")
    for (lazy in c(FALSE, TRUE)) {
      expect_error(
        bind_rows(tbl_gpu(x, lazy = lazy), tbl_gpu(y, lazy = lazy)),
        class = "vctrs_error_incompatible_type",
        info = sprintf("pair %d, lazy = %s", k, lazy)
      )
    }
  }
  # same ordered levels: one common type
  p269b_native(ab, function(t) bind_rows(t, p269b_y(t, ab)))
})

test_that("a zero-row zero-level factor", {
  skip_if_no_gpu()
  empty <- tibble::tibble(f = factor(), x = integer())
  p269b_native(empty, function(t) bind_rows(t, p269b_y(t, p269b_a())))
  p269b_native(p269b_a(), function(t) bind_rows(t, p269b_y(t, empty)))
  p269b_native(empty, function(t) bind_rows(t, p269b_y(t, p269b_none())))
  # a zero-row factor with levels is remapped too (an empty code column)
  empty_xy <- tibble::tibble(f = factor(character(), levels = c("x", "y")), x = integer())
  p269b_native(empty_xy, function(t) bind_rows(t, p269b_y(t, p269b_a())))
  p269b_native(p269b_a(), function(t) bind_rows(t, p269b_y(t, empty_xy)))
})

test_that("a zero-level factor column next to a missing column", {
  skip_if_no_gpu()
  only_x <- tibble::tibble(x = 9L)
  p269b_native(p269b_none(), function(t) {
    bind_rows(t, p269b_y(t, only_x), p269b_y(t, p269b_a()))
  })
})

test_that("a zero-level factor first, then one with levels", {
  skip_if_no_gpu()
  p269b_native(p269b_none(), function(t) bind_rows(t, p269b_y(t, p269b_a())))
})

test_that("a zero-level factor second, after one with levels", {
  skip_if_no_gpu()
  p269b_native(p269b_a(), function(t) bind_rows(t, p269b_y(t, p269b_none())))
})

test_that("as.factor(NA_character_) and a several-row all-NA factor", {
  skip_if_no_gpu()
  none <- tibble::tibble(f = as.factor(rep(NA_character_, 4)), x = 1:4)
  p269b_native(none, function(t) bind_rows(t, p269b_y(t, p269b_bc())))
  p269b_native(p269b_bc(), function(t) bind_rows(t, p269b_y(t, none)))
})

test_that("more than two tables, zero-level in the middle and at the end", {
  skip_if_no_gpu()
  p269b_native(p269b_a(), function(t) {
    bind_rows(t, p269b_y(t, p269b_none()), p269b_y(t, p269b_bc()))
  })
  p269b_native(p269b_none(), function(t) {
    bind_rows(t, p269b_y(t, p269b_bc()), p269b_y(t, p269b_a()), p269b_y(t, p269b_none()))
  })
})

test_that(".id names the inputs next to a zero-level factor", {
  skip_if_no_gpu()
  p269b_native(p269b_none(), function(t) {
    bind_rows(t, p269b_y(t, p269b_a()), .id = "src")
  })
  p269b_native(p269b_a(), function(t) {
    bind_rows(list(one = t, two = p269b_y(t, p269b_none())), .id = "src")
  })
})

test_that("a grouped input keeps its groups", {
  skip_if_no_gpu()
  none <- tibble::tibble(f = factor(c(NA, NA)), x = c(1L, 2L))
  p269b_native(none, function(t) bind_rows(group_by(t, x), p269b_y(t, p269b_a())))
  p269b_native(none, function(t) bind_rows(group_by(t, f), p269b_y(t, p269b_bc())))
})

test_that("the GPU session still works after the binds above", {
  skip_if_no_gpu()
  expect_equal(collect(tbl_gpu(data.frame(x = 1:3)))$x, 1:3)
})
