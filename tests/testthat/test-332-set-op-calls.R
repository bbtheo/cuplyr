# #332: every "`x` and `y` are not compatible." error of a set operation
# reports the verb as its call, as dplyr's does: a non-data-frame `y`, a
# different number of columns and different column names (the type errors are
# covered by the acceptance tests).

set_op_332_verbs <- list(
  union = function(x, y) dplyr::union(x, y),
  union_all = function(x, y) dplyr::union_all(x, y),
  intersect = function(x, y) dplyr::intersect(x, y),
  setdiff = function(x, y) dplyr::setdiff(x, y),
  symdiff = function(x, y) dplyr::symdiff(x, y),
  setequal = function(x, y) dplyr::setequal(x, y)
)

expect_set_op_call_like_dplyr <- function(x, y) {
  for (verb in names(set_op_332_verbs)) {
    f <- set_op_332_verbs[[verb]]
    want <- tryCatch(f(x, y), error = identity)
    expect_s3_class(want, "error")
    for (lazy in c(FALSE, TRUE)) {
      info <- paste0(verb, "(), lazy = ", lazy)
      got <- tryCatch(f(tbl_gpu(x, lazy = lazy), y), error = identity)
      expect_s3_class(got, "error")
      expect_identical(conditionMessage(got), conditionMessage(want), info = info)
      expect_identical(rlang::call_name(conditionCall(got)),
                       rlang::call_name(conditionCall(want)), info = info)
      expect_identical(rlang::call_name(conditionCall(got)), verb, info = info)
    }
  }
}

test_that("the error of a set operation with a non-data-frame y names the verb", {
  skip_if_no_gpu()
  expect_set_op_call_like_dplyr(tibble::tibble(a = 1L), 1:3)
})

test_that("the column-count error of a set operation names the verb", {
  skip_if_no_gpu()
  expect_set_op_call_like_dplyr(tibble::tibble(a = 1L, b = 2L),
                                tibble::tibble(a = 1L))
})

test_that("the column-name error of a set operation names the verb", {
  skip_if_no_gpu()
  expect_set_op_call_like_dplyr(tibble::tibble(a = 1L, b = 2L),
                                tibble::tibble(a = 1L, c = 2L))
})
