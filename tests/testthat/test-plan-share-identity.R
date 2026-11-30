# plan_share() (R/plan-share.R) shares a plan object a plan holds more than
# once, and only that: a node is named by its address and the pointer its
# lowering falls back to, and nothing is compared by content.

p110_scan <- function() {
  ast_source(list(names = c("k", "v"), types = c("INT32", "FLOAT64")),
             scan = list(paths = "a.parquet"))
}

test_that("one plan object under both sides is shared, a copy of it is not", {
  skip_if_no_gpu()
  p <- .subset2(tbl_gpu(data.frame(k = 1:2), lazy = TRUE), "ptr")
  s <- p110_scan()

  both <- plan_share(ast_join("inner", s, s, by = list(), left_ptr = p, right_ptr = p))
  expect_length(both$defs, 1L)
  expect_identical(both$fallbacks[[1L]], p)
  expect_identical(.subset2(.subset2(both$main, "left"), "shared"), 1L)
  expect_identical(.subset2(.subset2(both$main, "right"), "shared"), 1L)

  # equal content, two objects (a separately built scan): two evaluations
  s2 <- p110_scan()
  expect_identical(s, s2)
  expect_false(rlang::is_reference(s, s2))
  expect_null(plan_share(ast_join("inner", s, s2, by = list(), left_ptr = p, right_ptr = p)))
})

test_that("the same object under another fallback pointer is another evaluation", {
  skip_if_no_gpu()
  p <- .subset2(tbl_gpu(data.frame(k = 1:2), lazy = TRUE), "ptr")
  q <- .subset2(tbl_gpu(data.frame(k = 1:2), lazy = TRUE), "ptr")
  s <- p110_scan()

  expect_null(plan_share(ast_join("inner", s, s, by = list(), left_ptr = p, right_ptr = q)))
  # a side without a pointer of its own falls back to the one in effect
  one <- plan_share(ast_join("inner", s, s, by = list(), left_ptr = p), fallback = p)
  expect_length(one$defs, 1L)
  expect_null(plan_share(ast_join("inner", s, s, by = list(), left_ptr = p), fallback = q))
})

test_that("a source that does no work is never shared", {
  skip_if_no_gpu()
  t <- tbl_gpu(data.frame(k = 1:2), lazy = TRUE)
  expect_null(plan_share(.subset2(inner_join(t, t, by = "k"), "lazy_ops")))
})

test_that("a join side is the plan object its table holds", {
  skip_if_no_gpu()
  t <- tbl_gpu(data.frame(k = 1:3, a = 1:3), lazy = TRUE)
  x <- mutate(t, b = a + 1L)
  j <- .subset2(inner_join(x, x, by = "k"), "lazy_ops")
  expect_true(rlang::is_reference(.subset2(j, "left"), .subset2(x, "lazy_ops")))
  expect_true(rlang::is_reference(.subset2(j, "left"), .subset2(j, "right")))

  y <- mutate(t, b = a + 1L)
  j2 <- .subset2(inner_join(x, y, by = "k"), "lazy_ops")
  expect_false(rlang::is_reference(.subset2(j2, "left"), .subset2(j2, "right")))
  expect_null(plan_share(j2, .subset2(t, "ptr")))
})

# (the acceptance test of the same case writes a bare `lag()`, which is
# stats::lag() where dplyr is not attached; this one names dplyr's)
test_that("steps that differ only in the sign of a zero are two evaluations", {
  skip_if_no_gpu()
  df <- tibble::tibble(k = 1:3, v = c(1.5, 2.5, 3.5))
  pipe <- function(t) {
    dplyr::inner_join(dplyr::mutate(t, l = dplyr::lag(v, default = -0)),
                      dplyr::mutate(t, l = dplyr::lag(v, default = 0)), by = "k")
  }
  want <- pipe(df)
  expect_identical(1 / want$l.x[[1L]], -Inf)
  expect_identical(1 / want$l.y[[1L]], Inf)
  for (lazy in c(TRUE, FALSE)) {
    got <- collect(pipe(tbl_gpu(df, lazy = lazy)))
    expect_identical(1 / got$l.x[[1L]], -Inf, info = paste("lazy:", lazy))
    expect_identical(1 / got$l.y[[1L]], Inf, info = paste("lazy:", lazy))
  }
})
