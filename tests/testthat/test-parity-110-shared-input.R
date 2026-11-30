# #110: a lazy plan used more than once in one pipeline (a self-join, or a
# table joined again further up) runs once when the pipeline is collected, as
# dplyr evaluates such a table once. Its warnings come once, the GPU work is not
# repeated, a parquet scan is read once (with its column and filter pushdown),
# and the results are dplyr's.

p110_df <- function() {
  tibble::tibble(
    k = c(1L, 2L, 3L, NA, 5L),
    g = c("a", "b", "a", "b", "c"),
    a = c(1L, 2L, .Machine$integer.max, 4L, NA),
    v = c(1.5, NA, -2, NA, 3.25)
  )
}

# Run `expr`, recording its warnings (muffled) as "<message>" strings.
p110_capture <- function(expr) {
  ws <- character()
  value <- withCallingHandlers(expr, warning = function(w) {
    ws <<- c(ws, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  list(value = value, warnings = ws)
}

# `pipeline` (a function of one table) on the tibble and on tbl_gpu(df), lazy
# and eager: the same rows, groups and number of warnings (the lazy table's
# warnings counted over the verbs and collect() together; dplyr words a warning
# raised inside a verb differently, so only the count is compared).
p110_same <- function(df, pipeline, arrange_by = NULL, info = NULL) {
  oracle <- p110_capture(pipeline(df))
  oracle_tbl <- oracle_normalize(oracle$value, arrange_by)
  oracle_groups <- oracle_group_vars(oracle$value)

  for (lazy in c(TRUE, FALSE)) {
    lbl <- paste(c(info, if (lazy) "lazy" else "eager"), collapse = " / ")
    built <- p110_capture(pipeline(tbl_gpu(df, lazy = lazy)))
    expect_equal(oracle_group_vars(built$value), oracle_groups, info = lbl)
    got <- p110_capture(collect(built$value))
    expect_identical(length(c(built$warnings, got$warnings)), length(oracle$warnings), info = lbl)
    got_tbl <- oracle_normalize(got$value, arrange_by)
    expect_equal(names(got_tbl), names(oracle_tbl), info = lbl)
    expect_equal(got_tbl, oracle_tbl, info = lbl)
  }
  invisible(oracle)
}

overflow_msg <- "NAs produced by integer overflow"

test_that("the issue's self-join warns once, at collect(), with dplyr's rows", {
  skip_if_no_gpu()
  df <- data.frame(k = 1:3, a = c(1L, 2L, .Machine$integer.max))
  x <- tbl_gpu(df, lazy = TRUE) |> mutate(b = a + 1L)
  j <- p110_capture(inner_join(x, x, by = "k"))
  expect_identical(j$warnings, character())
  res <- p110_capture(collect(j$value))
  expect_identical(res$warnings, overflow_msg)

  y <- suppressWarnings(dplyr::mutate(df, b = a + 1L))
  expect_equal(tibble::as_tibble(res$value), tibble::as_tibble(dplyr::inner_join(y, y, by = "k")))
})

test_that("every join type of a lazy table with itself warns once", {
  skip_if_no_gpu()
  df <- p110_df()
  shared <- function(t) mutate(t, b = a + 1L)
  o <- p110_same(df, function(t) { x <- shared(t); inner_join(x, x, by = "k") },
                 info = "inner")
  expect_length(o$warnings, 1L)
  p110_same(df, function(t) { x <- shared(t); left_join(x, x, by = "k") }, info = "left")
  p110_same(df, function(t) { x <- shared(t); right_join(x, x, by = "k") }, info = "right")
  p110_same(df, function(t) { x <- shared(t); full_join(x, x, by = "k") }, info = "full")
  p110_same(df, function(t) { x <- shared(t); semi_join(x, x, by = "k") }, info = "semi")
  p110_same(df, function(t) { x <- shared(t); anti_join(x, x, by = "k") }, info = "anti")
  p110_same(df, function(t) { x <- shared(t); cross_join(x, x) }, info = "cross")
  p110_same(df, function(t) { x <- shared(t); inner_join(x, x, by = dplyr::join_by(k < k)) },
            info = "non-equi")
  p110_same(df, function(t) { x <- shared(t); inner_join(x, x, by = "k", na_matches = "never") },
            info = "na_matches never")
})

test_that("a shared input read differently by each side runs once", {
  skip_if_no_gpu()
  df <- p110_df()
  # different steps on each side, over the same table
  p110_same(df, function(t) {
    x <- mutate(t, b = a + 1L)
    inner_join(filter(x, k > 1L), select(x, k, b), by = "k")
  }, info = "filter / select per side")
  # only some columns are read after the join (pruned differently per side)
  p110_same(df, function(t) {
    x <- mutate(t, b = a + 1L)
    inner_join(x, x, by = "k") |> select(k, b.x)
  }, info = "select after the join")
  # a filter after the join on one side's columns
  p110_same(df, function(t) {
    x <- mutate(t, b = a + 1L)
    inner_join(x, x, by = "k") |> filter(a.x > 1L)
  }, info = "filter after the join")
  # a mutate after the join on top of the shared columns
  p110_same(df, function(t) {
    x <- mutate(t, b = a + 1L)
    left_join(x, x, by = "g") |> mutate(s = v.x + v.y) |> arrange(k.x, k.y)
  }, info = "mutate after a many-to-many join")
})

test_that("a table joined again further up the plan runs once", {
  skip_if_no_gpu()
  df <- p110_df()
  p110_same(df, function(t) {
    x <- mutate(t, b = a + 1L)
    y <- mutate(t, c = v * 2)
    inner_join(inner_join(x, y, by = "k"), x, by = "k")
  }, info = "x under two joins")
  p110_same(df, function(t) {
    x <- mutate(t, b = a + 1L)
    j <- inner_join(x, x, by = "k")
    inner_join(j, j, by = "k")
  }, info = "a self-join joined with itself")
  p110_same(df, function(t) {
    x <- mutate(t, b = a + 1L)
    j <- left_join(x, select(x, k, b), by = "k")
    semi_join(j, filter(x, k > 2L), by = "k")
  }, info = "x three times")
})

test_that("grouped, empty and all-missing shared inputs", {
  skip_if_no_gpu()
  df <- p110_df()
  p110_same(df, function(t) {
    x <- group_by(t, g) |> mutate(b = a + 1L)
    left_join(x, x, by = "k")
  }, info = "grouped")
  p110_same(df, function(t) {
    x <- filter(t, k > 100L) |> mutate(b = a + 1L)
    full_join(x, x, by = "k")
  }, info = "no rows")
  p110_same(df, function(t) {
    x <- mutate(t, b = a + 1L) |> mutate(k = NA_integer_)
    inner_join(x, x, by = "k")
  }, info = "all keys missing")
})

test_that("a min()/max() warning of a shared input comes once", {
  skip_if_no_gpu()
  df <- p110_df()
  o <- p110_same(df, function(t) {
    x <- group_by(t, g) |> summarise(m = max(v, na.rm = TRUE)) |> filter(m > -1)
    inner_join(x, x, by = "g")
  }, arrange_by = "g", info = "summarise max over an all-NA group")
  expect_length(o$warnings, 1L)
  p110_same(df, function(t) {
    x <- group_by(t, g) |> mutate(m = min(v, na.rm = TRUE)) |> ungroup()
    left_join(x, x, by = "k")
  }, info = "window min over an all-NA group")
})

test_that("two separately built plans are two evaluations, as in dplyr", {
  skip_if_no_gpu()
  df <- p110_df()
  # the same text twice is two evaluations in dplyr: two warnings
  o <- p110_same(df, function(t) {
    inner_join(mutate(t, b = a + 1L), mutate(t, b = a + 1L), by = "k")
  }, info = "same text twice")
  expect_length(o$warnings, 2L)
  # different plans over the same table are never merged
  p110_same(df, function(t) {
    inner_join(mutate(t, b = a + 1L), mutate(t, b = a * 2L), by = "k")
  }, info = "different expressions")
  p110_same(df, function(t) {
    inner_join(filter(t, k > 1L), filter(t, k > 2L), by = "k")
  }, info = "different filters")
})

test_that("steps written twice stay two evaluations whatever the verb", {
  skip_if_no_gpu()
  df <- p110_df()
  # a window step (cumsum() overflows at the third row)
  o <- p110_same(df, function(t) {
    inner_join(mutate(t, cs = cumsum(a)), mutate(t, cs = cumsum(a)), by = "k")
  }, info = "cumsum twice")
  expect_length(o$warnings, 2L)
  o <- p110_same(df, function(t) {
    x <- mutate(t, cs = cumsum(a))
    inner_join(x, x, by = "k")
  }, info = "cumsum shared")
  expect_length(o$warnings, 1L)
  # min(na.rm = TRUE) over an all-NA group
  p110_same(df, function(t) {
    inner_join(mutate(group_by(t, g), m = min(v, na.rm = TRUE)),
               mutate(group_by(t, g), m = min(v, na.rm = TRUE)), by = "k")
  }, info = "grouped min twice")
  # a many-to-many join (dplyr's advisory warning), written twice and shared
  mm <- function(t) left_join(t, select(t, g, w = v), by = "g")
  p110_same(df, function(t) inner_join(mm(t), mm(t), by = c("k", "w")),
            info = "many-to-many twice")
  p110_same(df, function(t) { m <- mm(t); inner_join(m, m, by = c("k", "w")) },
            info = "many-to-many shared")
})

test_that("steps that differ only in the sign of a zero are not merged", {
  skip_if_no_gpu()
  df <- tibble::tibble(k = 1:3, v = c(1.5, 2.5, 3.5))
  pipe <- function(t) {
    inner_join(mutate(t, l = dplyr::lag(v, default = -0)), mutate(t, l = dplyr::lag(v, default = 0)), by = "k")
  }
  want <- pipe(df)
  expect_identical(1 / want$l.x[[1L]], -Inf)
  for (lazy in c(TRUE, FALSE)) {
    got <- collect(pipe(tbl_gpu(df, lazy = lazy)))
    expect_identical(1 / got$l.x[[1L]], -Inf, info = paste("lazy:", lazy))
    expect_identical(1 / got$l.y[[1L]], Inf, info = paste("lazy:", lazy))
  }
})

test_that("a shared input holding a collapse() barrier", {
  skip_if_no_gpu()
  df <- p110_df()
  o <- p110_same(df, function(t) {
    x <- mutate(t, b = a + 1L) |> collapse() |> filter(k > 1L)
    inner_join(x, select(x, k, v), by = "k")
  }, info = "collapse inside")
  expect_length(o$warnings, 1L)
})

test_that("the shared steps are lowered once", {
  skip_if_no_gpu()
  df <- p110_df()
  n <- 0L
  orig <- lower_mutate
  local_mocked_bindings(lower_mutate = function(...) {
    n <<- n + 1L
    orig(...)
  })

  x <- tbl_gpu(df, lazy = TRUE) |> mutate(b = a + 1L)
  suppressWarnings(collect(inner_join(x, x, by = "k")))
  expect_identical(n, 1L)

  n <- 0L
  j <- inner_join(x, x, by = "k")
  suppressWarnings(collect(inner_join(j, x, by = "k")))
  expect_identical(n, 1L)

  # two separate mutate() calls are two steps
  n <- 0L
  t <- tbl_gpu(df, lazy = TRUE)
  suppressWarnings(collect(inner_join(mutate(t, b = a + 1L), mutate(t, b = a + 1L), by = "k")))
  expect_identical(n, 2L)
})

test_that("compute() of a self-join and a plan on top of it", {
  skip_if_no_gpu()
  df <- p110_df()
  x <- tbl_gpu(df, lazy = TRUE) |> mutate(b = a + 1L)
  r <- p110_capture(compute(inner_join(x, x, by = "k")))
  expect_identical(r$warnings, overflow_msg)
  expect_false(has_pending_ops(r$value))
  y <- suppressWarnings(dplyr::mutate(df, b = a + 1L))
  expect_equal(tibble::as_tibble(collect(r$value)),
               dplyr::inner_join(y, y, by = "k"))
  # the plan still prints
  expect_no_error(capture.output(explain(inner_join(x, x, by = "k"))))
  expect_no_error(capture.output(show_query(inner_join(x, x, by = "k"))))
})

test_that("a lazy parquet scan joined with itself is read once", {
  skip_if_no_gpu()
  df <- p110_df()
  path <- pq_write(df)
  reads <- 0L
  orig <- lower_scan
  local_mocked_bindings(lower_scan = function(...) {
    reads <<- reads + 1L
    orig(...)
  })
  y <- suppressWarnings(dplyr::mutate(df, b = a + 1L))

  x <- read_parquet_gpu(path, lazy = TRUE)
  r <- pq_run(inner_join(x, x, by = "k"))
  expect_identical(reads, 1L)
  expect_equal(tibble::as_tibble(r$result), dplyr::inner_join(df, df, by = "k"))

  # a step on the scan that warns: one read, one warning
  reads <- 0L
  xm <- mutate(x, b = a + 1L)
  w <- p110_capture(collect(left_join(xm, xm, by = "k")))
  expect_identical(reads, 1L)
  expect_identical(w$warnings, overflow_msg)
  expect_equal(tibble::as_tibble(w$value), dplyr::left_join(y, y, by = "k"))

  # columns read after the join: the read keeps the columns either side needs
  reads <- 0L
  r <- pq_run(inner_join(x, x, by = "k") |> select(k, v.x))
  expect_identical(reads, 1L)
  expect_setequal(r$read$columns, c("k", "v"))
  expect_equal(tibble::as_tibble(r$result),
               dplyr::inner_join(df, df, by = "k") |> dplyr::select(k, v.x))
})

test_that("a filter inside a shared parquet plan is still pushed into the read", {
  skip_if_no_gpu()
  df <- p110_df()
  path <- pq_write(df)
  xf <- filter(read_parquet_gpu(path, lazy = TRUE), k > 1L)
  alone <- pq_run(xf)$read$predicates
  expect_true(length(alone) > 0L)

  reads <- 0L
  orig <- lower_scan
  local_mocked_bindings(lower_scan = function(...) {
    reads <<- reads + 1L
    orig(...)
  })
  r <- pq_run(inner_join(xf, xf, by = "k"))
  expect_identical(reads, 1L)
  expect_identical(r$read$predicates, alone)
  dff <- dplyr::filter(df, k > 1L)
  expect_equal(tibble::as_tibble(r$result), dplyr::inner_join(dff, dff, by = "k"))
})

test_that("a parquet scan whose sides filter differently gives dplyr's rows", {
  skip_if_no_gpu()
  df <- p110_df()
  for (pushdown in c(TRUE, FALSE)) {
    withr::local_options(cuplyr.parquet_pushdown = pushdown)
    path <- pq_write(df)
    x <- read_parquet_gpu(path, lazy = TRUE)
    got <- collect(inner_join(filter(x, k > 1L), filter(x, v > 0), by = "k"))
    want <- dplyr::inner_join(dplyr::filter(df, k > 1L), dplyr::filter(df, v > 0), by = "k")
    expect_equal(tibble::as_tibble(got), want, info = paste("pushdown:", pushdown))
    got <- collect(left_join(x, filter(x, g == "a"), by = "k") |> filter(v.x > 0))
    want <- dplyr::left_join(df, dplyr::filter(df, g == "a"), by = "k") |> dplyr::filter(v.x > 0)
    expect_equal(tibble::as_tibble(got), want, info = paste("pushdown:", pushdown))
  }
})

test_that("two separate reads of the same file are two reads", {
  skip_if_no_gpu()
  df <- p110_df()
  path <- pq_write(df)
  reads <- 0L
  orig <- lower_scan
  local_mocked_bindings(lower_scan = function(...) {
    reads <<- reads + 1L
    orig(...)
  })
  got <- collect(inner_join(read_parquet_gpu(path, lazy = TRUE),
                            read_parquet_gpu(path, lazy = TRUE), by = "k"))
  expect_identical(reads, 2L)
  expect_equal(tibble::as_tibble(got), dplyr::inner_join(df, df, by = "k"))
})

test_that("an out-of-memory retry of a self-join does not reuse a released table", {
  skip_if_no_gpu()
  df <- p110_df()
  x <- tbl_gpu(df, lazy = TRUE) |> mutate(b = a + 1L)
  armed <- TRUE
  orig <- gpu_inner_join
  # the join kernel runs after both sides are lowered: fail its first
  # allocation once, so compute() retries the whole plan
  local_mocked_bindings(gpu_inner_join = function(...) {
    if (armed) {
      armed <<- FALSE
      gpu_oom_inject(1L)
    }
    orig(...)
  })
  withr::defer(gpu_oom_inject(0L))
  r <- p110_capture(collect(inner_join(x, x, by = "k")))
  expect_false(armed)
  expect_identical(r$warnings, overflow_msg)
  y <- suppressWarnings(dplyr::mutate(df, b = a + 1L))
  expect_equal(tibble::as_tibble(r$value), dplyr::inner_join(y, y, by = "k"))
})

test_that("no table of a self-join run outlives collect()", {
  skip_if_no_gpu()
  df <- p110_df()
  x <- tbl_gpu(df, lazy = TRUE) |> mutate(b = a + 1L)
  invisible(gc())
  before <- gpu_alloc_used_bytes()
  for (i in 1:3) {
    res <- suppressWarnings(collect(inner_join(x, x, by = "k")))
  }
  rm(res)
  invisible(gc())
  expect_lte(gpu_alloc_used_bytes(), before)
})

test_that("a grouped .drop = FALSE filtering join of a table with itself warns once", {
  skip_if_no_gpu()
  df <- p110_df()
  df$f <- factor(df$g, levels = c("a", "b", "c", "z"))
  # the filtering join computes x at the verb to keep its empty groups; y is the
  # same table, or a step on it
  p110_same(df, function(t) {
    x <- group_by(t, f, .drop = FALSE) |> mutate(b = a + 1L)
    semi_join(x, x, by = "k")
  }, info = "semi")
  p110_same(df, function(t) {
    x <- group_by(t, f, .drop = FALSE) |> mutate(b = a + 1L)
    anti_join(x, x, by = "k")
  }, info = "anti")
  p110_same(df, function(t) {
    x <- group_by(t, f, .drop = FALSE) |> mutate(b = a + 1L)
    semi_join(x, select(x, k), by = "k")
  }, info = "semi on a select of x")
})

test_that("a join that runs on the CPU warns once for a table joined with itself", {
  skip_if_no_gpu()
  df <- tibble::tibble(k = 1:4, v = c(0.5, 2, 1, 3), a = c(1L, 2L, .Machine$integer.max, 4L))
  o <- p110_same(df, function(t) {
    x <- mutate(t, b = a + 1L)
    nest_join(x, x, by = "k")
  }, info = "nest_join")
  expect_length(o$warnings, 1L)
  p110_same(df, function(t) {
    x <- mutate(t, b = a + 1L)
    left_join(x, x, by = dplyr::join_by(closest(k > k), v < v))
  }, info = "closest() with an inequality")
})

test_that("a parquet scan filtered on every side keeps each side's pushdown", {
  skip_if_no_gpu()
  df <- p110_df()
  path <- pq_write(df)
  preds <- list()
  orig <- lower_scan
  local_mocked_bindings(lower_scan = function(scan, ...) {
    preds[[length(preds) + 1L]] <<- vapply(scan$predicates, function(p) p$text, character(1))
    orig(scan, ...)
  })
  withr::local_options(cuplyr.parquet_pushdown = TRUE)
  x <- read_parquet_gpu(path, lazy = TRUE)

  # each side reads only what its filter keeps: two reads, each with its filter
  got <- collect(inner_join(filter(x, k > 1L), filter(x, k < 5L), by = "k"))
  want <- dplyr::inner_join(dplyr::filter(df, k > 1L), dplyr::filter(df, k < 5L), by = "k")
  expect_equal(tibble::as_tibble(got), want)
  expect_length(preds, 2L)
  expect_true(all(lengths(preds) >= 1L))

  # one side reads every row: one read serves both
  preds <- list()
  got <- collect(inner_join(x, filter(x, k > 1L), by = "k"))
  want <- dplyr::inner_join(df, dplyr::filter(df, k > 1L), by = "k")
  expect_equal(tibble::as_tibble(got), want)
  expect_length(preds, 1L)
})

test_that("a filtered parquet self-join whose read warns gives the warning once", {
  skip_if_no_gpu()
  # `t` holds nanoseconds finer than a microsecond: every read of it warns
  path <- pq_fixture("arrow_ts_subus.parquet")
  withr::local_options(cuplyr.parquet_pushdown = TRUE)
  x <- read_parquet_gpu(path, lazy = TRUE)
  alone <- p110_capture(collect(x))
  expect_true(length(alone$warnings) >= 1L)

  got <- p110_capture(collect(inner_join(filter(x, id >= 0L), filter(x, id < 1000000L), by = "id")))
  expect_identical(length(got$warnings), length(alone$warnings))
  xa <- alone$value
  want <- dplyr::inner_join(dplyr::filter(xa, id >= 0L), dplyr::filter(xa, id < 1000000L), by = "id")
  expect_equal(tibble::as_tibble(got$value), tibble::as_tibble(want))
})
