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

test_that("a filter that crossed an arrange leaves head() on it as a top-k slice", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(5, 3, 9, 1, 7, 2, 8, 4), y = c(1L, 5L, 2L, 6L, 3L, 4L, 7L, 8L))
  p <- tbl_gpu(df, lazy = TRUE) |>
    dplyr::arrange(x) |> dplyr::filter(y > 2L) |> utils::head(3L)
  node <- optimize_ast(.subset2(p, "lazy_ops"))
  # (as test-parity-F98-topk.R recognises it: a rank slice straight on the filter)
  expect_identical(node$type, "slice")
  expect_identical(node$mode, "rank")
  expect_true(isTRUE(node$top_k))
  expect_identical(node$order_col, "x")
  expect_identical(node$input$type, "filter")
  expect_equal(tibble::as_tibble(dplyr::collect(p)),
               df |> dplyr::arrange(x) |> dplyr::filter(y > 2L) |> utils::head(3L))

  # with the switch off the plan is the old one: sort, then filter, then slice
  old <- barrier_filter_pushdown(FALSE)
  on.exit(barrier_filter_pushdown(old), add = TRUE)
  off <- optimize_ast(.subset2(p, "lazy_ops"))
  expect_false(identical(off$mode, "rank"))
  expect_identical(off$input$type, "filter")
})
