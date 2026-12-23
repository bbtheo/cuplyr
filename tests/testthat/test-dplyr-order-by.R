# order_by(), with_order() and the `order_by =` argument of lag()/lead() and
# first()/last()/nth(), inside mutate(). As in dplyr 1.2.1:
# - order_by(o, call) evaluates `call` as if the rows were sorted by `o` (or
#   desc(o)) and puts the result back in the original row order;
#   with_order(o, fun, x) is order_by(o, fun(x)), and lag(x, order_by = o) is
#   order_by(o, lag(x)).
# - Around a function that returns one value (mean(), first(), n(), ...) both are
#   an error.
# - Around row_number(x) the order breaks ties; around min_rank(), dense_rank(),
#   percent_rank() and cume_dist(), which don't break ties by position, it has no
#   effect.

order_by_df <- data.frame(x = c(3, 1, 4, 1, 5, 9, 2, 6), y = c(8, 7, 6, 5, 4, 3, 2, 1))
order_by_grouped_df <- data.frame(
  g = c("a", "a", "a", "b", "b", "b"),
  x = c(3, 1, 4, 1, 5, 9),
  y = c(6, 5, 4, 3, 2, 1)
)

test_that("order_by() matches dplyr", {
  skip_if_no_gpu()
  df <- order_by_df
  expect_dplyr_both(df, function(d) dplyr::mutate(d, cs = dplyr::order_by(x, cumsum(x))))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, cs = dplyr::order_by(dplyr::desc(x), cumsum(x))))
  df <- order_by_grouped_df
  expect_dplyr_both(df, function(d) d |> dplyr::group_by(g) |> dplyr::mutate(cs = dplyr::order_by(y, cumsum(x))))
  # a window function of another one
  df$y <- c(3, 1, 2, 6, 4, 5)
  expect_dplyr_both(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::mutate(z = dplyr::order_by(y, dplyr::lag(cumsum(x))))
  })
})

test_that("order_by() has no effect on min_rank(), dense_rank(), percent_rank() and cume_dist()", {
  skip_if_no_gpu()
  df <- data.frame(g = c("a", "a", "a"), x = c(3, 1, 4), y = c(6, 5, 4))
  expect_dplyr_both(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::mutate(
      mr = dplyr::order_by(y, dplyr::min_rank(x)),
      dr = dplyr::order_by(y, dplyr::dense_rank(x)),
      pr = dplyr::order_by(y, dplyr::percent_rank(x)),
      cd = dplyr::order_by(y, dplyr::cume_dist(x))
    )
  })
})

test_that("order_by() around a function that returns one value is an error, as in dplyr", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1, 1, 2), x = c(1, 2, 3), y = c(3, 1, 2))
  oracle_both_error(df, function(d) dplyr::mutate(d, z = dplyr::order_by(y, mean(x))), at_verb = TRUE)
  oracle_both_error(df, function(d) dplyr::mutate(d, z = dplyr::order_by(y, first(x))), at_verb = TRUE)
  oracle_both_error(df, function(d) dplyr::mutate(d, z = dplyr::order_by(y, n())), at_verb = TRUE)
  oracle_both_error(df, function(d) d |> dplyr::group_by(g) |> dplyr::mutate(z = dplyr::order_by(y, mean(x))), at_verb = TRUE)
})

test_that("order_by() wrapping row_number(x) with ties runs on the GPU and matches dplyr", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1, 1, 1, 2, 2), y = c(3, 1, 2, 5, 4))
  expect_dplyr_native(df, function(d) dplyr::mutate(d, z = dplyr::order_by(y, dplyr::row_number(x))))
})

test_that("order_by() wrapping a call with another column argument falls back and works end-to-end", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn")
  df <- data.frame(x = c(1, 1, 1, 2, 2), y = c(3, 1, 2, 5, 4))
  pipeline <- function(d) dplyr::mutate(d, z = dplyr::order_by(y, cumsum(x) + y))
  expect_warning(expect_same_as_dplyr(df, pipeline), "fell back to CPU evaluation")
})

test_that("with_order() matches dplyr", {
  skip_if_no_gpu()
  expect_dplyr_both(order_by_df, function(d) dplyr::mutate(d, cs = dplyr::with_order(x, cumsum, x)))
  expect_dplyr_both(order_by_grouped_df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::mutate(lg = dplyr::with_order(dplyr::desc(y), dplyr::lag, x))
  })
})

test_that("lag() and lead() with order_by = match dplyr", {
  skip_if_no_gpu()
  expect_dplyr_both(order_by_df, function(d) dplyr::mutate(d, l = dplyr::lag(x, order_by = x)))
  expect_dplyr_both(order_by_df, function(d) dplyr::mutate(d, l = dplyr::lag(x, order_by = dplyr::desc(y))))
  expect_dplyr_both(order_by_grouped_df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::mutate(l = dplyr::lag(x, n = 2, order_by = y, default = 0))
  })
  expect_dplyr_both(order_by_grouped_df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::mutate(ld = dplyr::lead(x, order_by = y))
  })
})

test_that("first(x, order_by = y)/last()/nth() match dplyr, grouped", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1, 1, 1, 2, 2), x = c(30, 10, 20, 5, 1), y = c(3, 1, 2, 2, 1))
  expect_dplyr_both(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::mutate(
      f = dplyr::first(x, order_by = y),
      l = dplyr::last(x, order_by = y),
      n2 = dplyr::nth(x, 2, order_by = y)
    )
  })
})
