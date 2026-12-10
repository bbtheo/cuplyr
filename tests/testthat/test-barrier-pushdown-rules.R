# #15: the cases where a filter must stay after a barrier, and the splitting of
# a filter over a window's temp column. (The acceptance tests are
# test-parity-15-barrier-pushdown.R.)

plan_lines <- function(p) trimws(utils::capture.output(show_query(p)))

test_that("min/max/quantile aggregations and a double key keep the filter after the summarise", {
  skip_if_no_gpu()
  d <- tbl_gpu(data.frame(g = c(1L, 1L, 2L), k = c(0, 1, 1), x = c(1, 2, 3)), lazy = TRUE)
  after <- function(p) {
    l <- plan_lines(p)
    which(startsWith(l, "filter(")) > which(startsWith(l, "summarise("))
  }
  expect_true(after(d |> dplyr::group_by(g) |> dplyr::summarise(m = max(x)) |> dplyr::filter(g > 1L)))
  expect_true(after(d |> dplyr::group_by(g) |> dplyr::summarise(m = stats::quantile(x, 0.5)) |> dplyr::filter(g > 1L)))
  expect_true(after(d |> dplyr::group_by(k) |> dplyr::summarise(m = mean(x)) |> dplyr::filter(k > 0)))
})

test_that("a filter over a window's temp column splits: key predicates go below, others stay", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L, 2L, 3L), x = c(1, 2, 3, 4, 5))
  d <- tbl_gpu(df, lazy = TRUE)
  p <- d |> dplyr::group_by(g) |> dplyr::mutate(c = cumsum(x)) |> dplyr::filter(g > 1L, c > 3)
  l <- plan_lines(p)
  expect_lt(which(startsWith(l, "filter(g"))[1L], which(grepl("cumsum", l, fixed = TRUE))[1L])
  expect_equal(tibble::as_tibble(dplyr::collect(p)),
               df |> dplyr::group_by(g) |> dplyr::mutate(c = cumsum(x)) |> dplyr::filter(g > 1L, c > 3) |> dplyr::ungroup())
  old <- barrier_filter_pushdown(FALSE)
  on.exit(barrier_filter_pushdown(old), add = TRUE)
  l_off <- plan_lines(p)
  expect_true(any(grepl("filter(g > 1L, c > 3)", l_off, fixed = TRUE)))
})
