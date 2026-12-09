# The fallback reasons of the #272 value casts: a lossy constant, a constant
# of a type vctrs can't cast, and a column whose cast depends on the data are
# named apart.

# The `reason` of every cuplyr_cpu_fallback condition `expr` signals (the
# result is collected so a lazy plan runs).
cast_reasons <- function(expr) {
  reasons <- character()
  # dplyr's own error (the cast cases) is not what is looked at here
  tryCatch(
    withCallingHandlers(
      {
        out <- expr
        if (inherits(out, "tbl_gpu")) collect(out)
      },
      cuplyr_cpu_fallback = function(c) reasons <<- c(reasons, c$reason)
    ),
    error = function(e) NULL
  )
  reasons
}

test_that("value-cast fallbacks name lossy and incompatible casts apart", {
  skip_if_no_gpu()
  df <- data.frame(s = c("a", "b"), i = 1:2, l = c(TRUE, FALSE), f = c(1.5, 2))
  lossy <- cast_reasons(mutate(tbl_gpu(df, lazy = FALSE), y = dplyr::lag(i, default = 1.5)))
  expect_true(any(grepl("without loss", lossy)))
  incompatible <- cast_reasons(mutate(tbl_gpu(df, lazy = FALSE), y = dplyr::lag(s, default = 0)))
  expect_true(any(grepl("has a type vctrs can't cast", incompatible)))
  expect_false(any(grepl("without loss", incompatible)))
  column <- cast_reasons(mutate(tbl_gpu(df, lazy = FALSE), y = na_if(l, i)))
  expect_true(any(grepl("`y` is integer and `x` is logical", column, fixed = TRUE)))
})
