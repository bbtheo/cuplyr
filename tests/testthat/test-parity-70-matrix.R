# A matrix column with more than one column
# has no GPU form. Wherever a CPU value would go to the GPU (tbl_gpu() itself,
# or the result of a verb that ran on the CPU), cuplyr raises a classed error
# that names the column, never a raw cuDF error and never a result with the
# wrong number of rows. List and data frame columns get the same classed error
# at tbl_gpu(). (A one-column matrix such as scale()'s still uploads as a plain
# column; keeping its dim is #21.)

p70m_df <- tibble::tibble(a = rep(1:3, each = 2), b = as.double(1:6))

# `f(tbl)` must fail with a classed error naming the column `m`, eager and lazy.
p70m_expect_error <- function(f) {
  for (lazy in c(FALSE, TRUE)) {
    expect_error(collect(f(tbl_gpu(p70m_df, lazy = lazy))), "`m`", fixed = TRUE,
                 class = "cuplyr_error_unsupported_result_class", info = paste("lazy =", lazy))
  }
}

test_that("tbl_gpu() names a column it can't upload, with a hint for its kind", {
  skip_if_no_gpu()
  cases <- list(
    list(matrix(1:4, ncol = 2), "one plain column per matrix column"),
    list(array(1:8, c(2, 2, 2)), NULL),
    list(tibble::tibble(x = 1:2), "tidyr::unpack()"),
    list(list(1, "x"), "Make a list column atomic"),
    list(complex(2), NULL),
    list(as.raw(1:2), NULL)
  )
  for (case in cases) {
    for (lazy in c(FALSE, TRUE)) {
      err <- expect_error(tbl_gpu(tibble::tibble(a = 1:2, col = case[[1]]), lazy = lazy), "`col`",
                          fixed = TRUE, class = "cuplyr_error_unsupported_class")
      # the error is not a GPU failure
      expect_false(inherits(err, "cuplyr_error_gpu"))
      if (!is.null(case[[2]])) expect_match(conditionMessage(err), case[[2]], fixed = TRUE)
      if (is.list(case[[1]])) expect_no_match(conditionMessage(err), "matrix column", fixed = TRUE)
    }
  }
})

test_that("mutate() with a matrix result raises a classed error naming the column", {
  skip_if_no_gpu()
  p70m_expect_error(function(d) mutate(d, m = cbind(a, b)))
  p70m_expect_error(function(d) mutate(group_by(d, a), m = cbind(a, b)))
  p70m_expect_error(function(d) mutate(rowwise(d), m = cbind(a, b)))
  p70m_expect_error(function(d) mutate(d, m = as.matrix(data.frame(a, b))))
  p70m_expect_error(function(d) mutate(d, m = array(1:12, c(6, 1, 2))))
  p70m_expect_error(function(d) mutate(d, m = matrix(1:12, ncol = 2)))
})

test_that("transmute(), summarise() and reframe() never return the matrix's cells as rows", {
  skip_if_no_gpu()
  p70m_expect_error(function(d) transmute(d, m = cbind(a, b)))
  p70m_expect_error(function(d) summarise(d, m = matrix(1:2, ncol = 2)))
  p70m_expect_error(function(d) summarise(group_by(d, a), m = matrix(c(min(b), max(b)), ncol = 2)))
  p70m_expect_error(function(d) reframe(d, m = matrix(1:4, ncol = 2)))
})

test_that("one-column matrices still work as before", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    out <- collect(mutate(tbl_gpu(p70m_df, lazy = lazy), b = scale(b)))
    expect_equal(as.vector(out$b), as.vector(scale(p70m_df$b)))
    out <- collect(mutate(group_by(tbl_gpu(p70m_df, lazy = lazy), a), b = scale(b)))
    expected <- mutate(group_by(p70m_df, a), b = scale(b))
    expect_equal(as.vector(out$b), as.vector(expected$b))
    out <- collect(tbl_gpu(tibble::tibble(a = 1:2, m = matrix(1:2, ncol = 1)), lazy = lazy))
    expect_equal(as.vector(out$m), 1:2)
  }
})
