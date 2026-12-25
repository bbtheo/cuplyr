# R/execute.R: input_node(), current_schema(), push_op(), propagate_groups(),
# cuplyr_fallback_notify() and auto_name_dots()

exec_df <- data.frame(x = 1:5, y = 5:1)

# =============================================================================
# input_node() and current_schema()
# =============================================================================

test_that("input_node() attaches source_ptr in eager mode", {
  skip_if_no_gpu()
  tbl <- tbl_gpu(exec_df, lazy = FALSE)
  node <- input_node(tbl)
  expect_s3_class(node, "ast_source")
  expect_null(node$input)
  expect_identical(node$source_ptr, tbl$ptr)
  expect_equal(node$schema, tbl$schema)
})

test_that("input_node() builds a bare source node in lazy mode with no pending ops", {
  skip_if_no_gpu()
  tbl <- tbl_gpu(exec_df, lazy = TRUE)
  expect_false(has_pending_ops(tbl))
  node <- input_node(tbl)
  expect_s3_class(node, "ast_source")
  expect_null(node$input)
  expect_null(node$source_ptr)
  expect_equal(node$schema, tbl$schema)
})

test_that("input_node() returns the existing AST when lazy ops are pending", {
  skip_if_no_gpu()
  tbl <- tbl_gpu(exec_df, lazy = TRUE) |> dplyr::filter(x > 1)
  expect_true(has_pending_ops(tbl))
  node <- input_node(tbl)
  expect_identical(node, tbl$lazy_ops)
  expect_s3_class(node, "ast_filter")
})

test_that("current_schema() is the table's schema, or the pending AST's", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    tbl <- tbl_gpu(exec_df, lazy = lazy)
    expect_equal(current_schema(tbl), tbl$schema)
  }
  pending <- tbl_gpu(exec_df, lazy = TRUE) |> dplyr::select(x)
  expect_equal(current_schema(pending)$names, "x")
  expect_equal(current_schema(pending), node_schema(pending$lazy_ops))
})

# =============================================================================
# push_op()
# =============================================================================

test_that("push_op() on eager tbl_gpu materializes a hand-built ast_select node", {
  skip_if_no_gpu()
  df <- data.frame(x = 1:5, y = c(5.5, 4.5, 3.5, 2.5, 1.5))
  tbl <- tbl_gpu(df, lazy = FALSE)
  result <- push_op(tbl, ast_select(input_node(tbl), c("y", "x")))

  expect_valid_tbl_gpu(result)
  expect_data_on_gpu(result)
  expect_identical(result$exec_mode, "eager")
  expect_null(result$lazy_ops)
  expect_false(identical(result$ptr, tbl$ptr))
  expect_equal(result$schema$names, c("y", "x"))
  expect_equal(unname(result$schema$types), c("FLOAT64", "INT32"))

  collected <- collect(result)
  expect_equal(names(collected), c("y", "x"))
  expect_equal(collected$x, df$x)
  expect_equal(collected$y, df$y)
})

test_that("push_op() on lazy tbl_gpu stores the node without executing", {
  skip_if_no_gpu()
  tbl <- tbl_gpu(data.frame(exec_df, z = c("a", "b", "c", "d", "e")), lazy = TRUE)
  node <- ast_select(input_node(tbl), c("z", "x"))
  result <- push_op(tbl, node)

  expect_identical(result$exec_mode, "lazy")
  expect_true(has_pending_ops(result))
  expect_identical(result$lazy_ops, node)
  # no GPU work: still the input's pointer
  expect_identical(result$ptr, tbl$ptr)
  expect_data_on_gpu(result)
  expect_equal(result$schema$names, c("z", "x"))
  expect_equal(result$schema, node_schema(node))
})

test_that("push_op() keeps the factor_levels of selected columns only", {
  skip_if_no_gpu()
  df <- data.frame(
    f = factor(c("low", "high", "medium"), levels = c("low", "medium", "high")),
    x = 1:3
  )
  tbl <- tbl_gpu(df, lazy = FALSE)
  expect_equal(names(tbl$schema$factor_levels), "f")

  kept <- push_op(tbl, ast_select(input_node(tbl), c("f", "x")))
  expect_equal(kept$schema$factor_levels, list(f = levels(df$f)))
  expect_identical(collect(kept)$f, df$f)

  dropped <- push_op(tbl, ast_select(input_node(tbl), "x"))
  expect_null(dropped$schema$factor_levels)
})

# =============================================================================
# propagate_groups()
# =============================================================================

test_that("propagate_groups() keeps the group columns that are still in the schema", {
  gx <- list(names = c("g", "x"), types = c("INT32", "FLOAT64"))
  only_x <- list(names = "x", types = "FLOAT64")
  for (type in c("select", "filter", "mutate", "arrange", "join")) {
    node <- list(type = type)
    expect_equal(propagate_groups(node, "g", gx), "g", info = type)
    expect_equal(propagate_groups(node, c("g", "x"), gx), c("g", "x"), info = type)
    expect_equal(propagate_groups(node, c("g", "x", "gone"), gx), c("g", "x"), info = type)
    expect_equal(propagate_groups(node, "g", only_x), character(), info = type)
    expect_equal(propagate_groups(node, c("g", "x"), only_x), "x", info = type)
    expect_equal(propagate_groups(node, character(), gx), character(), info = type)
  }
})

test_that("propagate_groups() reads summarise's retained groups from node$result_groups", {
  # the input groups are ignored: they are the grouping before summarise()
  schema <- list(names = c("g", "x"), types = c("INT32", "FLOAT64"))
  drop_node <- list(type = "summarise", result_groups = character())
  keep_node <- list(type = "summarise", result_groups = "g")
  expect_equal(propagate_groups(drop_node, "g", schema), character())
  expect_equal(propagate_groups(keep_node, "g", schema), "g")

  stale_node <- list(type = "summarise", result_groups = c("g", "x"))
  expect_equal(propagate_groups(stale_node, character(), list(names = "g", types = "INT32")), "g")
})

# =============================================================================
# cuplyr_fallback_notify() and auto_name_dots()
# =============================================================================

test_that("cuplyr_fallback_notify() follows options(cuplyr.fallback = )", {
  for (quiet in list(NULL, "silent")) {
    withr::local_options(cuplyr.fallback = quiet)
    expect_no_warning(cuplyr_fallback_notify("filter", "some_fn(x)"))
  }
  withr::local_options(cuplyr.fallback = "warn")
  expect_warning(
    cuplyr_fallback_notify("filter", "some_fn(x)"),
    "cuplyr: filter\\(\\) fell back to CPU evaluation for: some_fn\\(x\\)"
  )
  withr::local_options(cuplyr.fallback = "error")
  expect_error(
    cuplyr_fallback_notify("summarise", "sum(x > 3)"),
    "cuplyr: summarise\\(\\) fell back to CPU evaluation for: sum\\(x > 3\\)"
  )
})

test_that("auto_name_dots() leaves already-named dots untouched", {
  expect_no_warning(result <- auto_name_dots(rlang::quos(a = x + 1, b = y * 2), "mutate"))
  expect_equal(names(result), c("a", "b"))
})

test_that("auto_name_dots() names unnamed dots from expression text and warns", {
  expect_warning(
    result <- auto_name_dots(rlang::quos(a = x + 1, mpg * 2, b = z - 1), "mutate"),
    "Unnamed mutate expression 'mpg \\* 2' will use expression as column name"
  )
  expect_equal(names(result), c("a", "mpg * 2", "b"))
  expect_warning(
    result <- auto_name_dots(rlang::quos(mean(mpg)), "summarise"),
    "Unnamed summarise expression 'mean\\(mpg\\)' will use expression as column name"
  )
  expect_equal(names(result), "mean(mpg)")
})
