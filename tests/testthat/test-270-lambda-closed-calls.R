# across()/if_any() lambdas: dplyr replaces the lambda's argument everywhere in
# its body except inside a quosure, a one-sided formula or a `function` call
# (node_walk_replace(), dplyr R/utils.R). A lambda that names its argument
# there goes to dplyr whole; one that does not stays on the GPU. Plus the
# fallback reasons of the #272 value casts.

# The `reason` of every cuplyr_cpu_fallback condition `expr` signals (the
# result is collected so a lazy plan runs).
lcc_reasons <- function(expr) {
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

test_that("a nested function naming the lambda's argument keeps dplyr's meaning", {
  skip_if_no_gpu()
  df <- data.frame(x = c(10, 20, 30), a = c(1, 2, 3), b = c(4, 5, 6))
  # dplyr replaces the outer `x` only: the inner one is the column `x`
  pipeline <- function(d) {
    mutate(d, across(c(a, b), function(x) sapply(x, function(y) y + mean(x))))
  }
  expect_same_as_dplyr(df, pipeline)
  expect_same_as_dplyr_lazy(df, pipeline)
  reasons <- lcc_reasons(pipeline(tbl_gpu(df, lazy = FALSE)))
  expect_true(any(grepl("named inside a quosure or a nested lambda", reasons)))
})

test_that("an injected quosure naming no lambda argument stays on the GPU", {
  skip_if_no_gpu()
  df <- data.frame(x = c(10, 20, 30), a = c(1, 2, 3), b = c(4, 5, 6))
  k <- rlang::quo(x)
  withr::local_options(cuplyr.fallback = "error")
  expect_same_as_dplyr(df, function(d) mutate(d, across(c(a, b), function(v) v * !!k)))
  expect_same_as_dplyr_lazy(df, function(d) filter(d, if_any(c(a, b), ~ .x > !!k / 10)))
  # cur_column() is still replaced inside a quosure
  expect_same_as_dplyr(df, function(d) {
    mutate(d, across(c(a, b), ~ .x + !!rlang::quo(nchar(dplyr::cur_column()))))
  })
})

test_that("a quosure as the whole lambda body names the argument: dplyr's result", {
  skip_if_no_gpu()
  df <- data.frame(x = c(10, 20, 30), a = c(1, 2, 3), b = c(4, 5, 6))
  q <- rlang::quo(.x * 2)
  expect_same_as_dplyr(df, function(d) mutate(d, across(c(a, b), ~ !!q)))
  expect_same_as_dplyr_lazy(df, function(d) mutate(d, across(c(a, b), ~ !!q)))
})

test_that("value-cast fallbacks name lossy and incompatible casts apart", {
  skip_if_no_gpu()
  df <- data.frame(s = c("a", "b"), i = 1:2, l = c(TRUE, FALSE), f = c(1.5, 2))
  lossy <- lcc_reasons(mutate(tbl_gpu(df, lazy = FALSE), y = dplyr::lag(i, default = 1.5)))
  expect_true(any(grepl("without loss", lossy)))
  incompatible <- lcc_reasons(mutate(tbl_gpu(df, lazy = FALSE), y = dplyr::lag(s, default = 0)))
  expect_true(any(grepl("has a type vctrs can't cast", incompatible)))
  expect_false(any(grepl("without loss", incompatible)))
  column <- lcc_reasons(mutate(tbl_gpu(df, lazy = FALSE), y = na_if(l, i)))
  expect_true(any(grepl("`y` is integer and `x` is logical", column, fixed = TRUE)))
})
