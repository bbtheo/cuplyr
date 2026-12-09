# #269 acceptance tests: set operations on a factor with no levels.
#
# union(), union_all(), intersect(), setdiff(), symdiff() and setequal() align
# both inputs to one schema the way bind_rows() does (align_set_op_side() ->
# align_to_schema()), so a zero-level factor next to a factor with levels goes
# through the same factor-code remap. Without the fix that remap reads past an
# empty lookup column and the GPU context is lost.
#
# Cases here can fault the GPU context on a build without the fix, so this file
# holds only them and ends with a check that the session still works. The set
# operations must stay on the GPU: a CPU fallback would hide the bug.

p269s_y <- function(t, y_df) {
  if (inherits(t, "tbl_gpu")) tbl_gpu(y_df, lazy = identical(t$exec_mode, "lazy")) else y_df
}

p269s_native <- function(df, pipeline, ...) {
  withr::with_options(list(cuplyr.fallback = "error"), {
    expect_same_as_dplyr(df, pipeline, ...)
    expect_same_as_dplyr_lazy(df, pipeline, ...)
  })
}

p269s_ops <- list(
  union = dplyr::union, union_all = dplyr::union_all,
  intersect = dplyr::intersect, setdiff = dplyr::setdiff,
  symdiff = dplyr::symdiff
)

# x: the zero-level factor; y: a factor with levels. (NA, 2) is in both.
p269s_x <- function() tibble::tibble(f = factor(c(NA, NA)), n = c(1L, 2L))
p269s_y_df <- function() tibble::tibble(f = factor(c("a", NA, "b")), n = c(1L, 2L, 3L))

test_that("set operations with both sides zero-level", {
  skip_if_no_gpu()
  other <- tibble::tibble(f = factor(NA), n = 2L)
  for (fn in p269s_ops) {
    p269s_native(p269s_x(), function(t) fn(t, p269s_y(t, other)))
  }
})

test_that("a zero-level ordered factor against an ordered factor with levels", {
  skip_if_no_gpu()
  none <- tibble::tibble(f = factor(NA, ordered = TRUE))
  some <- tibble::tibble(f = factor("a", levels = c("b", "a"), ordered = TRUE))
  # dplyr: "`x` and `y` are not compatible." (no common type for two ordered
  # factors whose levels differ)
  for (fn in c(p269s_ops, setequal = dplyr::setequal)) {
    expect_error(fn(none, some), "not compatible")
    for (lazy in c(FALSE, TRUE)) {
      expect_error(fn(tbl_gpu(none, lazy = lazy), tbl_gpu(some, lazy = lazy)), "not compatible")
    }
  }
  # both zero-level ordered: compatible, all NA
  for (fn in p269s_ops) {
    p269s_native(none, function(t) fn(t, p269s_y(t, none)))
  }
})

test_that("ordered factors: same levels in another order, and factor next to ordered", {
  skip_if_no_gpu()
  ab <- tibble::tibble(f = factor(c("a", "b"), levels = c("a", "b"), ordered = TRUE))
  ba <- tibble::tibble(f = factor("a", levels = c("b", "a"), ordered = TRUE))
  plain <- tibble::tibble(f = factor("a"))
  ord_a <- tibble::tibble(f = factor("a", ordered = TRUE))
  pairs <- list(list(ab, ba), list(plain, ord_a), list(ord_a, plain))
  for (k in seq_along(pairs)) {
    x <- pairs[[k]][[1]]
    y <- pairs[[k]][[2]]
    for (fn in c(p269s_ops, setequal = dplyr::setequal)) {
      expect_error(fn(x, y), "not compatible")
      for (lazy in c(FALSE, TRUE)) {
        expect_error(fn(tbl_gpu(x, lazy = lazy), tbl_gpu(y, lazy = lazy)), "not compatible",
                     info = sprintf("pair %d, lazy = %s", k, lazy))
      }
    }
  }
})

for (op in names(p269s_ops)) {
  local({
    op_name <- op
    fn <- p269s_ops[[op]]

    test_that(paste0(op_name, "(): zero-level factor in x, levels in y"), {
      skip_if_no_gpu()
      p269s_native(p269s_x(), function(t) fn(t, p269s_y(t, p269s_y_df())))
    })

    test_that(paste0(op_name, "(): levels in x, zero-level factor in y"), {
      skip_if_no_gpu()
      p269s_native(p269s_y_df(), function(t) fn(t, p269s_y(t, p269s_x())))
    })

    test_that(paste0(op_name, "(): single-column factor(NA) against factor('a')"), {
      skip_if_no_gpu()
      none <- tibble::tibble(f = factor(NA))
      some <- tibble::tibble(f = factor("a"))
      p269s_native(none, function(t) fn(t, p269s_y(t, some)))
      p269s_native(some, function(t) fn(t, p269s_y(t, none)))
    })
  })
}

test_that("set operations with a zero-row zero-level factor", {
  skip_if_no_gpu()
  empty <- tibble::tibble(f = factor(), n = integer())
  for (fn in p269s_ops) {
    p269s_native(empty, function(t) fn(t, p269s_y(t, p269s_y_df())))
    p269s_native(p269s_y_df(), function(t) fn(t, p269s_y(t, empty)))
  }
})

test_that("a grouped x keeps its groups", {
  skip_if_no_gpu()
  for (fn in p269s_ops) {
    p269s_native(p269s_x(), function(t) fn(group_by(t, n), p269s_y(t, p269s_y_df())))
  }
})

test_that("setequal() with a zero-level factor", {
  skip_if_no_gpu()
  withr::local_options(list(cuplyr.fallback = "error"))
  cases <- list(
    list(p269s_x(), p269s_y_df()),
    list(p269s_y_df(), p269s_x()),
    list(tibble::tibble(f = factor(NA)), tibble::tibble(f = factor(NA_character_, levels = "a"))),
    list(tibble::tibble(f = factor(NA)), tibble::tibble(f = factor("a")))
  )
  for (k in seq_along(cases)) {
    x <- cases[[k]][[1]]
    y <- cases[[k]][[2]]
    expected <- dplyr::setequal(x, y)
    for (lazy in c(FALSE, TRUE)) {
      expect_identical(
        dplyr::setequal(tbl_gpu(x, lazy = lazy), tbl_gpu(y, lazy = lazy)),
        expected,
        info = sprintf("case %d, lazy = %s", k, lazy)
      )
    }
  }
})

test_that("the GPU session still works after the set operations above", {
  skip_if_no_gpu()
  expect_equal(collect(tbl_gpu(data.frame(x = 1:3)))$x, 1:3)
})
