# A table computed before the plan runs (at a filtering join's verb, or by a
# CPU join route) is reused by every side that is that table or holds its plan,
# so its steps run once (#110).

reuse_capture <- function(expr) {
  ws <- character()
  value <- withCallingHandlers(expr, warning = function(w) {
    ws <<- c(ws, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  list(value = value, warnings = ws)
}

test_that("plan_replace() swaps one plan object under one fallback pointer", {
  skip_if_no_gpu()
  t <- tbl_gpu(data.frame(k = 1:3, a = 1:3), lazy = TRUE)
  u <- tbl_gpu(data.frame(k = 1:3, a = 1:3), lazy = TRUE)
  x <- mutate(t, b = a + 1L)
  xo <- .subset2(x, "lazy_ops")
  new <- ast_source(current_schema(x), source_ptr = .subset2(t, "ptr"))

  # a step on x: its input is replaced, the step itself is rebuilt
  y <- select(x, k, b)
  got <- plan_replace(.subset2(y, "lazy_ops"), .subset2(y, "ptr"), xo, .subset2(x, "ptr"), new)
  expect_true(rlang::is_reference(.subset2(got, "input"), new))
  expect_identical(infer_schema_full(got), current_schema(y))

  # the same object under another table's pointer is another evaluation
  j <- .subset2(inner_join(x, x, by = "k"), "lazy_ops")
  same <- plan_replace(j, NULL, xo, .subset2(u, "ptr"), new)
  expect_true(rlang::is_reference(same, j))
  both <- plan_replace(j, NULL, xo, .subset2(x, "ptr"), new)
  expect_true(rlang::is_reference(.subset2(both, "left"), new))
  expect_true(rlang::is_reference(.subset2(both, "right"), new))
})

test_that("a .drop = FALSE filtering join of x with a step on x keeps y's schema", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.check_schema_cache = TRUE)
  df <- tibble::tibble(k = 1:4, f = factor(c("a", "b", "a", "b"), levels = c("a", "b", "z")),
                       a = c(1L, 2L, .Machine$integer.max, 4L))
  pipe <- function(t) {
    x <- group_by(t, f, .drop = FALSE) |> mutate(b = a + 1L)
    anti_join(x, mutate(select(x, k, b), c = b * 2L), by = "k")
  }
  want <- reuse_capture(pipe(df))
  got <- reuse_capture(pipe(tbl_gpu(df, lazy = TRUE)))
  res <- reuse_capture(collect(got$value))
  expect_identical(length(got$warnings) + length(res$warnings), length(want$warnings))
  expect_equal(tibble::as_tibble(dplyr::ungroup(res$value)), tibble::as_tibble(dplyr::ungroup(want$value)))
  expect_identical(dplyr::group_vars(res$value), dplyr::group_vars(want$value))
})

test_that("a CPU join of a table with itself keeps the input's history in explain()", {
  skip_if_no_gpu()
  df <- tibble::tibble(k = 1:4, v = c(0.5, 2, 1, 3), a = c(1L, 2L, .Machine$integer.max, 4L))
  x <- mutate(tbl_gpu(df, lazy = TRUE), b = a + 1L)
  r <- reuse_capture(left_join(x, x, by = dplyr::join_by(closest(k > k), v < v)))
  expect_length(r$warnings, 1L)
  out <- paste(capture.output(explain(r$value)), collapse = "\n")
  expect_match(out, "mutate(b = a + 1L)", fixed = TRUE)
})

test_that("a CPU join of a table with itself and of x with a step on x", {
  skip_if_no_gpu()
  df <- tibble::tibble(k = 1:4, v = c(0.5, 2, 1, 3), a = c(1L, 2L, .Machine$integer.max, 4L))
  n <- 0L
  orig <- compute_plan
  local_mocked_bindings(compute_plan = function(...) {
    n <<- n + 1L
    orig(...)
  })
  x <- mutate(tbl_gpu(df, lazy = TRUE), b = a + 1L)
  # the same table with other groups is still the same run
  suppressWarnings(nest_join(x, group_by(x, k), by = "k"))
  expect_identical(n, 1L)
  # a step on x is another table there: x runs for each side
  n <- 0L
  suppressWarnings(nest_join(x, filter(x, k > 1L), by = "k"))
  expect_identical(n, 2L)
})

test_that("a zero-column join of a table with itself runs its plan once", {
  skip_if_no_gpu()
  # (a zero-column select runs the steps under it at the verb, so the only
  # pending plan a zero-column table can hold is a collapse() barrier)
  t <- tbl_gpu(data.frame(k = 1:3, a = c(1L, 2L, 3L)), lazy = TRUE)
  z <- collapse(select(t, -everything()))
  expect_true(has_pending_ops(z))
  n <- 0L
  orig <- compute_plan
  local_mocked_bindings(compute_plan = function(...) {
    n <<- n + 1L
    orig(...)
  })
  r <- collect(cross_join(z, z))
  expect_identical(n, 1L)
  expect_identical(nrow(r), 9L)
  expect_identical(ncol(r), 0L)
})

test_that("plan_share_plan() leaves a parquet scan filtered on every side unshared", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.parquet_pushdown = TRUE)
  df <- tibble::tibble(k = 1:5, v = c(1.5, 2, -2, 0, 3.25))
  path <- pq_write(df)
  x <- read_parquet_gpu(path, lazy = TRUE)
  ops <- function(t) .subset2(t, "lazy_ops")
  # each side's filter goes into its own read
  expect_null(plan_share_plan(ops(inner_join(filter(x, k > 1L), filter(x, k < 5L), by = "k"))))
  # one side reads every row: one read
  expect_length(plan_share_plan(ops(inner_join(x, filter(x, k > 1L), by = "k")))$defs, 1L)
  # a filter the reader takes no predicate of (a double compared, a grouped
  # filter) reads every row anyway: one read
  expect_length(plan_share_plan(ops(inner_join(filter(x, k > 1L), filter(x, v > 0), by = "k")))$defs, 1L)
  g <- filter(group_by(x, k), v == max(v))
  expect_length(plan_share_plan(ops(inner_join(filter(x, k > 1L), ungroup(g), by = "k")))$defs, 1L)
  # with the pushdown off nothing goes into a read: one read
  withr::local_options(cuplyr.parquet_pushdown = FALSE)
  expect_length(plan_share_plan(ops(inner_join(filter(x, k > 1L), filter(x, k < 5L), by = "k")))$defs, 1L)
})

test_that("plan_share_plan() keeps a filtered-everywhere parquet scan shared when its read may round", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.parquet_pushdown = TRUE)
  ops <- function(t) .subset2(t, "lazy_ops")
  # `t` is a nanosecond timestamp: each read of it would warn, so one read
  x <- read_parquet_gpu(pq_fixture("arrow_ts_subus.parquet"), lazy = TRUE)
  expect_length(plan_share_plan(ops(inner_join(filter(x, id >= 0L), filter(x, id < 1000000L),
                                               by = "id")))$defs, 1L)
  # no use reads `t`: the reads can't round, each side reads with its own filter
  expect_null(plan_share_plan(ops(inner_join(select(filter(x, id >= 0L), id),
                                             select(filter(x, id < 1000000L), id), by = "id"))))

  # a DECIMAL column (the footer type of `v` stands in for one: nothing is read)
  df <- tibble::tibble(k = 1:5, v = c(1.5, 2, -2, 0, 3.25))
  y <- read_parquet_gpu(pq_write(df), lazy = TRUE)
  expect_null(plan_share_plan(ops(inner_join(filter(y, k > 1L), filter(y, k < 5L), by = "k"))))
  for (dec in c("DECIMAL32", "DECIMAL64", "DECIMAL128")) {
    node <- .subset2(y, "lazy_ops")
    node$scan$file_types[[match("v", node$scan$file_names)]] <- dec
    yd <- set_tbl_gpu_field(y, "lazy_ops", node)
    expect_length(plan_share_plan(ops(inner_join(filter(yd, k > 1L), filter(yd, k < 5L),
                                                 by = "k")))$defs, 1L)
    expect_null(plan_share_plan(ops(inner_join(select(filter(yd, k > 1L), k),
                                               select(filter(yd, k < 5L), k), by = "k"))))
  }
})

test_that("parquet_scan_may_round() reads the footer types of the columns a scan reads", {
  skip_if_no_gpu()
  scan <- .subset2(read_parquet_gpu(pq_fixture("arrow_precision.parquet"), lazy = TRUE), "lazy_ops")$scan
  expect_true(parquet_scan_may_round(scan))
  expect_true(parquet_scan_may_round(modifyList(scan, list(columns = "dec"))))
  expect_true(parquet_scan_may_round(modifyList(scan, list(columns = "t"))))
  plain <- .subset2(read_parquet_gpu(pq_write(tibble::tibble(k = 1:2, d = as.Date("2020-01-01") + 0:1)),
                                     lazy = TRUE), "lazy_ops")$scan
  expect_false(parquet_scan_may_round(plain))
})
