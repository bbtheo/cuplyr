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
    # a distinct below the mutate (no filter crosses a distinct)
    function(t, y) t |> dplyr::distinct(id, g, x) |> dplyr::mutate(w = x * 2) |> dplyr::filter(g > 1L, w > 1),
    # a join below the mutate
    function(t, y) t |> dplyr::inner_join(y, by = "id") |> dplyr::mutate(w = x * v) |> dplyr::filter(id > 2L, w > 1)
  )
  for (i in seq_along(pipes)) {
    p <- pipes[[i]](tbl_gpu(df, lazy = TRUE), tbl_gpu(dy, lazy = TRUE))
    pl <- plans_on_off(p)
    expect_identical(plan_node_block(pl$on, TRUE)$text, plan_node_block(pl$off, TRUE)$text, info = paste("case", i))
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
  expect_identical(plan_node_block(pl$on, TRUE)$text, plan_node_block(pl$off, TRUE)$text)
  expect_equal(tibble::as_tibble(dplyr::collect(sp)), spipe(df))
})

test_that("a mutate that holds a checked integer keeps the whole filter above it, split or not", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L), x = c(1, 2, 3), y = c(2000000000L, 1L, 1L))
  pipe <- function(t) t |> dplyr::arrange(x) |> dplyr::mutate(z = y * 2L) |> dplyr::filter(g > 1L, x > z)
  pl <- plans_on_off(pipe(tbl_gpu(df, lazy = TRUE)))
  expect_identical(plan_node_block(pl$on, TRUE)$text, plan_node_block(pl$off, TRUE)$text)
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
    expect_false("y" %in% node_schema(arr)$names, info = paste("case", i))
    expect_identical(find_node(arr, "filter")$type, "filter")
    expect_equal(tibble::as_tibble(dplyr::collect(p)), pipes[[i]](df), info = paste("case", i))
  }
  # (with the switch off, y is sorted along as before)
  old <- barrier_filter_pushdown(FALSE)
  on.exit(barrier_filter_pushdown(old), add = TRUE)
  arr <- find_node(optimize_ast(.subset2(pipes[[1]](tbl_gpu(df, lazy = TRUE)), "lazy_ops")), "arrange")
  expect_true("y" %in% node_schema(arr)$names)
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

# Collect `expr`, recording its warnings' messages.
rules_warnings_of <- function(expr) {
  msgs <- character()
  value <- withCallingHandlers(expr, warning = function(w) {
    msgs <<- c(msgs, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  list(value = value, warnings = msgs)
}

# The types of the nodes above the first node of type `type` in `node`, top first
types_above <- function(node, type) {
  out <- character()
  while (!is.null(node) && !identical(.subset2(node, "type"), type)) {
    out <- c(out, .subset2(node, "type"))
    node <- .subset2(node, "input")
  }
  out
}

test_that("a key predicate crosses a summarise and the filter left above it no longer carries the key", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L, 2L, 3L, 4L), x = c(5, 6, 4, 5, 7, 1), h = letters[1:6], y = 1:6)
  pipe <- function(t) t |> dplyr::group_by(g) |> dplyr::summarise(m = mean(x), n = n()) |>
    dplyr::filter(g >= 2L, m > 3) |> dplyr::select(n)
  expect_same_as_dplyr_lazy(df, pipe)
  p <- pipe(tbl_gpu(df, lazy = TRUE))
  l <- plan_lines(p)
  info <- paste(l, collapse = "\n")
  expect_true(match("filter(g >= 2L)", l) < which(startsWith(l, "summarise("))[1L], info = info)
  expect_true(which(startsWith(l, "summarise("))[1L] < match("filter(m > 3)", l), info = info)
  plan <- optimize_ast(.subset2(p, "lazy_ops"))
  # (the filter that stays reads m from a select of m and n: g goes no further)
  expect_identical(node_schema(find_node(plan, "filter")$input)$names, c("m", "n"))
  expect_identical(find_node(find_node(plan, "summarise"), "filter")$predicates[[1L]]$cols, "g")
})

test_that("a filter crossing an arrange(.by_group = TRUE) leaves the column it alone reads below the sort", {
  skip_if_no_gpu()
  df <- tibble::tibble(h = c("a", "b", "a", "b", "b", "a"), x = c(3, 6, 5, 2, 4, 1),
                       y = c(2L, 3L, 4L, 5L, 6L, 1L), w = 1:6 / 2)
  pipe <- function(t) t |> dplyr::group_by(h) |> dplyr::arrange(dplyr::desc(x), .by_group = TRUE) |>
    dplyr::filter(y > 1L) |> dplyr::select(h, x)
  expect_same_as_dplyr_lazy(df, pipe)
  p <- pipe(tbl_gpu(df, lazy = TRUE))
  pl <- plans_on_off(p)
  arr <- find_node(pl$on, "arrange")
  expect_identical(node_schema(arr$input)$names, c("h", "x"))
  expect_identical(find_node(arr, "filter")$type, "filter")
  expect_false("filter" %in% types_above(pl$on, "arrange"))
  # (with the switch off, y is sorted along and filtered after the sort)
  arr_off <- find_node(pl$off, "arrange")
  expect_true("y" %in% node_schema(arr_off$input)$names)
  expect_null(find_node(arr_off, "filter"))
})

test_that("a staying predicate that warns keeps the whole filter over a mutate on an arrange", {
  skip_if_no_gpu()
  # (z * 2L overflows on the row x > 1 drops: split, the warning would go)
  df <- tibble::tibble(x = c(2, 1), y = c(1L, .Machine$integer.max))
  pipe <- function(t) t |> dplyr::arrange(x) |> dplyr::mutate(z = y) |> dplyr::filter(x > 1, z * 2L > 0L)
  want <- rules_warnings_of(pipe(df))
  got <- rules_warnings_of(dplyr::collect(pipe(tbl_gpu(df, lazy = TRUE))))
  expect_equal(tibble::as_tibble(got$value), want$value)
  expect_true(any(grepl("integer overflow", want$warnings)))
  expect_true(any(grepl("integer overflow", got$warnings)), info = paste(got$warnings, collapse = "; "))
  pl <- plans_on_off(pipe(tbl_gpu(df, lazy = TRUE)))
  expect_identical(plan_node_block(pl$on, TRUE)$text, plan_node_block(pl$off, TRUE)$text)
  expect_identical(types_above(pl$on, "arrange"), c("filter", "mutate"))
  expect_length(find_node(pl$on, "filter")$predicates, 2L)
  # (with a staying predicate that cannot warn, x > 1 goes below the sort)
  ok <- tbl_gpu(df, lazy = TRUE) |> dplyr::arrange(x) |> dplyr::mutate(z = y) |> dplyr::filter(x > 1, z > 0L)
  arr <- find_node(optimize_ast(.subset2(ok, "lazy_ops")), "arrange")
  expect_identical(arr$input$type, "filter")
})

test_that("a staying predicate that warns keeps the whole filter over a grouped window mutate", {
  skip_if_no_gpu()
  # (z * 2L overflows in group g = 1, which g > 1L drops)
  df <- tibble::tibble(g = c(1L, 2L), v = c(1, 2), y = c(.Machine$integer.max, 1L))
  pipe <- function(t) t |> dplyr::group_by(g) |> dplyr::mutate(c = cumsum(v), z = y) |>
    dplyr::filter(g > 1L, z * 2L > 0L, c > 0)
  want <- rules_warnings_of(pipe(df))
  got <- rules_warnings_of(dplyr::collect(pipe(tbl_gpu(df, lazy = TRUE))))
  expect_equal(tibble::as_tibble(got$value), tibble::as_tibble(want$value))
  expect_identical(dplyr::group_vars(got$value), dplyr::group_vars(want$value))
  expect_true(any(grepl("integer overflow", want$warnings)))
  expect_true(any(grepl("integer overflow", got$warnings)), info = paste(got$warnings, collapse = "; "))
  pl <- plans_on_off(pipe(tbl_gpu(df, lazy = TRUE)))
  expect_identical(plan_node_block(pl$on, TRUE)$text, plan_node_block(pl$off, TRUE)$text)
  win <- find_node(pl$on, "window")
  expect_null(find_node(win, "filter"))
  expect_length(find_node(pl$on, "filter")$predicates, 3L)
  # (with a staying predicate that cannot warn, g > 1L goes below the window)
  ok <- tbl_gpu(df, lazy = TRUE) |> dplyr::group_by(g) |> dplyr::mutate(c = cumsum(v), z = y) |>
    dplyr::filter(g > 1L, z > 0L, c > 0)
  win <- find_node(optimize_ast(.subset2(ok, "lazy_ops")), "window")
  expect_identical(win$input$type, "filter")
})

test_that("a predicate that warns crosses a rename whole and still warns", {
  skip_if_no_gpu()
  df <- tibble::tibble(b = c(1L, 2L, .Machine$integer.max, 3L), s = c("p", "q", "x", "r"), w = c(0.5, 1.5, 2.5, 3.5))
  pipe <- function(t) t |> dplyr::rename(k = b) |> dplyr::filter(k * 2L > 0L) |> dplyr::select(s)
  want <- rules_warnings_of(pipe(df))
  got <- rules_warnings_of(dplyr::collect(pipe(tbl_gpu(df, lazy = TRUE))))
  expect_equal(tibble::as_tibble(got$value), want$value)
  expect_true(any(grepl("integer overflow", want$warnings)))
  expect_true(any(grepl("integer overflow", got$warnings)), info = paste(got$warnings, collapse = "; "))
  pl <- plans_on_off(pipe(tbl_gpu(df, lazy = TRUE)))
  # (the filter reads b under the rename; above it only the select of s is left)
  expect_identical(types_above(pl$on, "rename"), c("select", "select"))
  moved <- find_node(find_node(pl$on, "rename"), "filter")
  expect_identical(moved$predicates[[1L]]$cols, "b")
  expect_true("filter" %in% types_above(pl$off, "rename"))
})
