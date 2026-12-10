# #15: the cases where a filter must stay after a barrier, where a filter over a
# mutate is split (only over a window's temp column or a mutate on an arrange)
# and where it is not, the columns a crossed barrier no longer carries, and the
# top-k after a crossing. (The acceptance tests are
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

# The optimized plans of `p` with the switch on and off
plans_on_off <- function(p) {
  on <- optimize_ast(.subset2(p, "lazy_ops"))
  old <- barrier_filter_pushdown(FALSE)
  on.exit(barrier_filter_pushdown(old), add = TRUE)
  list(on = on, off = optimize_ast(.subset2(p, "lazy_ops")))
}

# The first node of type `type` walking down `node`'s inputs
find_node <- function(node, type) {
  while (!is.null(node) && !identical(.subset2(node, "type"), type)) node <- .subset2(node, "input")
  node
}

test_that("a filter over a mutate is not split when no barrier below pays for it", {
  skip_if_no_gpu()
  df <- tibble::tibble(id = 1:8, g = rep(1:2, 4), x = c(0.1, 0.9, 0.4, 0.7, 0.2, 0.8, 0.3, 0.6))
  dy <- tibble::tibble(id = 1:8, v = c(8, 7, 6, 5, 4, 3, 2, 1))
  pipes <- list(
    # no barrier at all
    function(t, y) t |> dplyr::mutate(w = x * 2) |> dplyr::filter(id <= 4L, w > 1),
    # a window whose max() keeps the key predicate above it
    function(t, y) t |> dplyr::group_by(g) |> dplyr::mutate(m = max(x)) |> dplyr::filter(g > 1L, m > 0.5),
    # a distinct below the mutate (a split there gains nothing)
    function(t, y) t |> dplyr::distinct(id, g, x) |> dplyr::mutate(w = x * 2) |> dplyr::filter(g > 1L, w > 1),
    # a join below the mutate
    function(t, y) t |> dplyr::inner_join(y, by = "id") |> dplyr::mutate(w = x * v) |> dplyr::filter(id > 2L, w > 1)
  )
  for (i in seq_along(pipes)) {
    p <- pipes[[i]](tbl_gpu(df, lazy = TRUE), tbl_gpu(dy, lazy = TRUE))
    pl <- plans_on_off(p)
    expect_identical(ast_to_string(pl$on), ast_to_string(pl$off), info = paste("case", i))
    # (by id: a join's row order is not the point here)
    expect_equal(dplyr::arrange(tibble::as_tibble(dplyr::collect(p)), id),
                 dplyr::arrange(dplyr::ungroup(pipes[[i]](df, dy)), id), info = paste("case", i))
  }
  # (the filter of the first stays one node over the mutate, as before #15)
  l <- plan_lines(pipes[[1]](tbl_gpu(df, lazy = TRUE), NULL))
  expect_identical(sum(startsWith(l, "filter(")), 1L)
})

test_that("a filter over a mutate on an arrange splits: the part that crosses goes below", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 2L, 1L, 2L, 3L, 3L), x = c(5, 3, 1, 4, 2, 6), y = 6:1)
  pipe <- function(t) t |> dplyr::arrange(x) |> dplyr::mutate(w = x * 2) |> dplyr::filter(y > 2L, w > 3)
  p <- pipe(tbl_gpu(df, lazy = TRUE))
  l <- plan_lines(p)
  f <- which(startsWith(l, "filter("))
  s <- which(startsWith(l, "arrange("))[1L]
  expect_identical(length(f), 2L, info = paste(l, collapse = "\n"))
  expect_true(f[[1L]] < s && f[[2L]] > s, info = paste(l, collapse = "\n"))
  expect_equal(tibble::as_tibble(dplyr::collect(p)), pipe(df))

  # (over a summarise the second filter pass costs more than the aggregation
  # saves: the filter stays whole above the mutate, as before #15)
  spipe <- function(t) t |> dplyr::group_by(g) |> dplyr::summarise(m = mean(x)) |>
    dplyr::mutate(r = m * 2) |> dplyr::filter(g > 1L, r > 6)
  sp <- spipe(tbl_gpu(df, lazy = TRUE))
  pl <- plans_on_off(sp)
  expect_identical(ast_to_string(pl$on), ast_to_string(pl$off))
  expect_equal(tibble::as_tibble(dplyr::collect(sp)), spipe(df))
})

test_that("a mutate that holds a checked integer keeps the whole filter above it, split or not", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L), x = c(1, 2, 3), y = c(2000000000L, 1L, 1L))
  pipe <- function(t) t |> dplyr::arrange(x) |> dplyr::mutate(z = y * 2L) |> dplyr::filter(g > 1L, x > z)
  pl <- plans_on_off(pipe(tbl_gpu(df, lazy = TRUE)))
  expect_identical(ast_to_string(pl$on), ast_to_string(pl$off))
})

test_that("a column only a moved predicate reads is not carried through the arrange", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(5, 3, 9, 1, 7), y = c(1L, 5L, 2L, 6L, 3L), z = c("a", "b", "c", "d", "e"))
  pipes <- list(
    function(t) t |> dplyr::arrange(x) |> dplyr::filter(y > 2L) |> dplyr::select(x),
    function(t) t |> dplyr::arrange(x) |> dplyr::filter(y > 2L) |> dplyr::select(z, x),
    function(t) dplyr::select(dplyr::filter(dplyr::arrange(t, x), y > 2L), x, z)
  )
  for (i in seq_along(pipes)) {
    p <- pipes[[i]](tbl_gpu(df, lazy = TRUE))
    arr <- find_node(optimize_ast(.subset2(p, "lazy_ops")), "arrange")
    expect_false("y" %in% infer_schema(arr)$names, info = paste("case", i))
    expect_identical(find_node(arr, "filter")$type, "filter")
    expect_equal(tibble::as_tibble(dplyr::collect(p)), pipes[[i]](df), info = paste("case", i))
  }
  # (with the switch off, y is sorted along as before)
  old <- barrier_filter_pushdown(FALSE)
  on.exit(barrier_filter_pushdown(old), add = TRUE)
  arr <- find_node(optimize_ast(.subset2(pipes[[1]](tbl_gpu(df, lazy = TRUE)), "lazy_ops")), "arrange")
  expect_true("y" %in% infer_schema(arr)$names)
})

test_that("a rename by positions (duplicated names) keeps the filter above it", {
  schema <- list(names = c("a", "a", "b"), types = c("FLOAT64", "FLOAT64", "INT32"))
  source <- ast_source(schema)
  renamed <- ast_rename(source, old_names = "a", new_names = "z", positions = 1L)
  out_schema <- list(names = c("z", "a", "b"), types = c("FLOAT64", "FLOAT64", "INT32"))
  pred <- make_predicate(ir_call(">", list(ir_col("z"), ir_lit(1, "FLOAT64"))), out_schema)
  filter <- ast_filter(renamed, list(pred))

  optimized <- optimize_ast(filter)
  expect_identical(optimized$type, "filter")
  expect_identical(optimized$input$type, "rename")
  expect_identical(optimized$input$input$type, "source")
  expect_null(cross_barrier_filters(ast_filter(ast_source(out_schema), list(pred)), renamed))
})
