# Eager results share unchanged input columns instead of deep-copying them, and
# an eager window mutate() executes as one result table.
#
# - A verb that passes a column through unchanged (select, relocate, rename,
#   the untouched columns of mutate/transmute, a bare copy `a = x`, the input
#   columns of a window mutate, bind_cols) shares it: no device allocation.
#   `mutate(r = f(x))` allocates only `r` (plus scratch).
# - An eager window mutate() holds only what its result needs once it returns.
# - Sharing never lets one table change another: columns are immutable, and a
#   result stays valid after its source table is freed.
#
# Allocations are measured at the RMM allocator with gpu_alloc_tracking(),
# which is exact and independent of the pool.

f57_col <- 8e6  # one FLOAT64 column at 1e6 rows
f57_small <- 64 * 1024

f57_big <- function(n = 1e6) {
  set.seed(57)
  data.frame(
    g = sample.int(10L, n, replace = TRUE),
    x = runif(n), y = runif(n), z = runif(n), w = runif(n)
  )
}

f57_same <- function(gpu, expected) {
  expect_equal(tibble::as_tibble(collect(gpu)), tibble::as_tibble(expected))
}

# `verb` on `df` as a tbl_gpu gives dplyr's result, allocates less than
# `allocated` bytes and leaves less than `held` bytes allocated.
f57_bounded <- function(df, verb, allocated = Inf, held = Inf, lazy = FALSE) {
  input <- tbl_gpu(df, lazy = lazy)
  gc_gpu()
  tracked <- gpu_alloc_tracking(verb(input))
  expect_lt(tracked$allocated_bytes, allocated)
  expect_lt(tracked$held_bytes, held)
  f57_same(tracked$value, verb(df))
  invisible(tracked)
}

# Small table with every type the sharing has to carry, NAs included.
f57_mixed <- function(n = 40L) {
  set.seed(5757)
  x <- runif(n)
  x[c(3, 9)] <- NA
  y <- sample.int(4L, n, replace = TRUE)
  y[c(5, 17)] <- NA
  s <- sprintf("s%02d", sample.int(30L, n, replace = TRUE))
  s[c(2, 11)] <- NA
  data.frame(
    x = x,
    y = y,
    s = s,
    f = factor(sample(c("lo", "mid", "hi"), n, replace = TRUE), levels = c("lo", "mid", "hi")),
    d = as.Date("2024-01-01") + sample.int(100L, n, replace = TRUE),
    b = sample(c(TRUE, FALSE, NA), n, replace = TRUE),
    stringsAsFactors = FALSE
  )
}

# --- allocator-level bounds ----------------------------------------------------

test_that("eager select(), relocate() and rename() allocate nothing", {
  skip_if_no_gpu()
  df <- f57_big()
  f57_bounded(df, function(t) select(t, x, y), allocated = f57_small)
  f57_bounded(df, function(t) relocate(t, w, .before = 1), allocated = f57_small)
  f57_bounded(df, function(t) rename(t, xx = x), allocated = f57_small)
})

test_that("eager mutate() allocates only the column it computes", {
  skip_if_no_gpu()
  df <- f57_big()
  add <- f57_bounded(df, function(t) mutate(t, r = x + 1), allocated = 1.5 * f57_col, held = 1.5 * f57_col)
  expect_gte(add$held_bytes, f57_col)
  f57_bounded(df, function(t) mutate(t, x = x + 1), allocated = 1.5 * f57_col)
  f57_bounded(df, function(t) mutate(t, a = x, b = y), allocated = f57_small)
  f57_bounded(df, function(t) transmute(t, r = x * 2, y), held = 1.5 * f57_col)
  f57_bounded(df, function(t) mutate(t, r = x + y, .keep = "unused"), held = 1.5 * f57_col)
})

test_that("an eager window mutate() holds only its result", {
  skip_if_no_gpu()
  df <- f57_big()
  f57_bounded(df, function(t) mutate(t, r = cumsum(x)), allocated = 4 * f57_col, held = 1.5 * f57_col)
  f57_bounded(df, function(t) mutate(t, r = dplyr::lag(x)), held = 1.5 * f57_col)
  f57_bounded(df, function(t) mutate(t, a = cumsum(x), b = dplyr::lead(y)), held = 2.5 * f57_col)
  # A window call inside arithmetic: the bound allows for the window temp
  # column, which is not the output.
  f57_bounded(df, function(t) mutate(t, r = x - dplyr::lag(x)), held = 2.5 * f57_col)
})

test_that("a grouped eager window mutate() holds only its result", {
  skip_if_no_gpu()
  df <- f57_big()
  f57_bounded(df, function(t) mutate(group_by(t, g), r = cumsum(x)), held = 1.5 * f57_col)
  f57_bounded(df, function(t) mutate(t, r = mean(x), .by = g), held = 1.5 * f57_col)
})

test_that("lazy compute() shares the columns it passes through", {
  skip_if_no_gpu()
  df <- f57_big()
  f57_bounded(df, function(t) {
    t |> mutate(a = x + 1) |> mutate(b = a * 2) |> select(g, x, a, b) |> compute()
  }, held = 2.5 * f57_col, lazy = TRUE)
  f57_bounded(df, function(t) compute(mutate(t, r = cumsum(x))), held = 1.5 * f57_col, lazy = TRUE)
})

test_that("bind_cols() of GPU tables shares their columns", {
  skip_if_no_gpu()
  f57_bounded(f57_big(), function(t) bind_cols(select(t, x), select(t, y, z)), allocated = f57_small)
})

test_that("string, factor and Date columns are shared too", {
  skip_if_no_gpu()
  n <- 2e5
  set.seed(1)
  df <- data.frame(
    s = sprintf("string-%07d", sample.int(n)),
    f = factor(sample(letters, n, replace = TRUE), levels = letters),
    d = as.Date("2020-01-01") + sample.int(5000L, n, replace = TRUE),
    x = runif(n),
    stringsAsFactors = FALSE
  )
  f57_bounded(df, function(t) select(t, s, f, d), allocated = f57_small)
  f57_bounded(df, function(t) mutate(t, y = x * 2), allocated = 1.5 * n * 8)
  f57_bounded(df, function(t) mutate(t, s2 = s, f2 = f), allocated = f57_small)
})

# --- lifetime and immutability -------------------------------------------------

test_that("results stay valid after the table they share columns with is freed", {
  skip_if_no_gpu()
  df <- f57_mixed(5000L)
  g <- tbl_gpu(df, lazy = FALSE)

  a <- mutate(g, z = x * 2)
  b <- select(g, s, x, f)
  c <- mutate(g, r = cumsum(dplyr::coalesce(x, 0)), .keep = "unused")
  d <- bind_cols(select(g, d), select(g, y))
  rm(g)
  gc_gpu()
  gc_gpu()

  f57_same(a, dplyr::mutate(df, z = x * 2))
  f57_same(b, dplyr::select(df, s, x, f))
  f57_same(c, dplyr::mutate(df, r = cumsum(dplyr::coalesce(x, 0)), .keep = "unused"))
  f57_same(d, dplyr::bind_cols(dplyr::select(df, d), dplyr::select(df, y)))

  rm(a)
  gc_gpu()
  f57_same(b, dplyr::select(df, s, x, f))
  f57_same(c, dplyr::mutate(df, r = cumsum(dplyr::coalesce(x, 0)), .keep = "unused"))
})

test_that("verbs on a derived table never change the columns it shares", {
  skip_if_no_gpu()
  df <- f57_mixed(200L)
  df$x[c(20, 21)] <- NaN
  g <- tbl_gpu(df, lazy = FALSE)
  original <- tibble::as_tibble(collect(g))
  shared <- mutate(g, k = 1L)

  battery <- list(
    function(t) filter(t, is.na(x)),
    function(t) arrange(t, desc(x), s),
    function(t) mutate(t, x = dplyr::if_else(is.na(x), 0, x)),
    function(t) mutate(t, x = dplyr::coalesce(x, -1), s = dplyr::coalesce(s, "none")),
    function(t) mutate(t, x = dplyr::na_if(x, 0), y = y + 1L),
    function(t) summarise(t, m = mean(x, na.rm = TRUE), n = n()),
    function(t) summarise(group_by(t, y), s = sum(x, na.rm = TRUE), mx = max(x, na.rm = TRUE)),
    function(t) mutate(group_by(t, f), r = cumsum(dplyr::coalesce(x, 0)), l = dplyr::lag(s)),
    function(t) slice(t, 2:5),
    function(t) distinct(t, y, f),
    function(t) left_join(t, distinct(select(t, y, k)), by = c("y", "k")),
    function(t) bind_rows(t, t),
    function(t) select(t, -x),
    function(t) rename(t, xx = x),
    function(t) relocate(t, s),
    function(t) transmute(t, x = x * 2)
  )
  for (fn in battery) {
    res <- fn(shared)
    invisible(collect(res))
  }

  expect_equal(tibble::as_tibble(collect(g)), original)
  expect_equal(tibble::as_tibble(collect(shared)), dplyr::mutate(original, k = 1L))
})

test_that("a column copied to two names changes through one name only", {
  skip_if_no_gpu()
  df <- f57_mixed()
  pipeline <- function(t) {
    t |>
      mutate(a = x, b = x, s2 = s) |>
      mutate(a = a + 1, s2 = paste0(s2, "!")) |>
      select(x, a, b, s, s2)
  }
  expect_dplyr_both(df, pipeline)

  g <- tbl_gpu(df, lazy = FALSE)
  m <- mutate(g, a = x, b = x)
  m2 <- mutate(m, a = a + 1)
  invisible(collect(m2))
  f57_same(m, dplyr::mutate(df, a = x, b = x))
  f57_same(g, df)
})

# --- parity with dplyr, eager and lazy, incl. 0 rows ----------------------------

test_that("pass-through verbs match dplyr eager and lazy, with and without rows", {
  skip_if_no_gpu()
  df <- f57_mixed()
  pipelines <- list(
    function(t) select(t, s, x, f),
    function(t) mutate(t, r = x + 1, x = y),
    function(t) mutate(t, r = x + 1, .before = 1),
    function(t) mutate(t, r = cumsum(dplyr::coalesce(x, 0)), .keep = "unused"),
    function(t) mutate(t, r = x - dplyr::lag(x), n = dplyr::row_number()),
    function(t) t |> group_by(y) |> mutate(r = dplyr::lag(x), n = dplyr::row_number()) |> ungroup(),
    function(t) t |> group_by(f) |> mutate(m = mean(x, na.rm = TRUE)),
    function(t) transmute(t, s, r = x * 2),
    function(t) relocate(t, s, .before = 1) |> rename(xx = x),
    function(t) t |> mutate(f2 = f, d2 = d + 1) |> select(f2, d2, f),
    function(t) mutate(t, b2 = !b, .keep = "none")
  )
  for (p in pipelines) {
    expect_dplyr_both(df, p)
    expect_dplyr_both(df[0, ], p)
  }
})

test_that("an eager window mutate() still warns once and still retries an integer sum overflow", {
  skip_if_no_gpu()
  big <- data.frame(v = c(.Machine$integer.max, 1L, 2L), x = c(1, 2, 3))
  g <- tbl_gpu(big, lazy = FALSE)

  n_warn <- 0L
  res <- withCallingHandlers(
    mutate(g, r = cumsum(v)),
    warning = function(w) {
      n_warn <<- n_warn + 1L
      invokeRestart("muffleWarning")
    }
  )
  expect_identical(n_warn, 1L)
  expect_identical(collect(res)$r, suppressWarnings(cumsum(big$v)))

  # sum() leaves the integer range: dplyr returns a double; the eager GPU path
  # reruns on the CPU (retry_on_sum_overflow()).
  expect_same_as_dplyr(big, function(t) mutate(t, s = sum(v), r = x * 2))
})

# --- the pieces behind it: chains, alias slots, set operations -------------------

test_that("set_union()/set_diff()/set_intersect() equal base R on plain vectors", {
  cases <- list(
    list(character(), character()),
    list(c("a", "b", "a"), c("b", "c")),
    list(c(x = "a", y = "b"), c(z = "b", w = "c")),
    list(NULL, c("a", "b")),
    list(c("a", "b"), NULL),
    list(NULL, NULL),
    list(1:5, c(2, 4, 6)),
    list(c(1.5, 2), 2L),
    list(c(TRUE, NA), c(NA, FALSE)),
    list(c("a", NA, "b"), c(NA, "c"))
  )
  for (cs in cases) {
    x <- cs[[1]]
    y <- cs[[2]]
    expect_identical(set_union(x, y), base::union(x, y))
    expect_identical(set_diff(x, y), base::setdiff(x, y))
    expect_identical(set_intersect(x, y), base::intersect(x, y))
  }
  # Not plain: the original (dplyr/base) call decides.
  f1 <- factor(c("a", "b"))
  f2 <- factor(c("b", "c"))
  expect_identical(set_union(f1, f2), base::union(f1, f2))
  expect_identical(set_diff(f1, f2), base::setdiff(f1, f2))
  expect_identical(set_intersect(f1, f2), base::intersect(f1, f2))
  expect_identical(set_union(list("a", 1), list(1, "b")), base::union(list("a", 1), list(1, "b")))
})

test_that("mutate_needs_select() only skips the select when it is a no-op", {
  e <- function(out) list(list(output_col = out))
  with_order <- function(ex, order) {
    attr(ex, "dot_order") <- order
    ex
  }
  nq <- null_quo
  ok <- function(ex, keep = "all", drop = character(), dropped = character(), before = nq) {
    mutate_needs_select(c("a", "b"), ex, keep, before, nq, drop, dropped)
  }
  expect_false(ok(with_order(c(e("c"), e("a")), c("c", "a"))))
  expect_false(ok(with_order(e("a"), "a")))
  expect_true(ok(with_order(e("c"), "c"), keep = "used"))
  expect_true(ok(with_order(e("c"), "c"), drop = "..tmp.."))
  expect_true(ok(with_order(e("c"), "c"), dropped = "b"))
  expect_true(ok(with_order(e("c"), "c"), before = rlang::quo(a)))
  # `d = NULL` first, then `c`, then `d` again: dplyr puts d before c
  expect_true(ok(with_order(c(e("c"), e("d")), c("d", "c"))))
})

test_that("bare copies in mutate() are shared slots that later dots read and overwrite", {
  skip_if_no_gpu()
  df <- data.frame(
    x = c(1, NA, 3, 4), y = c(5, 6, NA, 8), s = c("a", NA, "c", "d"),
    stringsAsFactors = FALSE
  )
  pipelines <- list(
    function(t) mutate(t, a = x, b = a, c = b),
    function(t) mutate(t, a = x, b = a + 1),
    function(t) mutate(t, a = x, x = 2),
    function(t) mutate(t, x = y, y = x),
    function(t) mutate(t, a = x, a = a * 2),
    function(t) mutate(t, a = x, b = x, a = a + b),
    function(t) mutate(t, s2 = s, s3 = s2, x = x + 1),
    function(t) mutate(t, a = x, .keep = "none"),
    function(t) mutate(t, a = x, b = y, .before = 1),
    function(t) transmute(t, a = x, b = a, y),
    function(t) mutate(t, a = x) |> mutate(a = a + 1) |> select(x, a)
  )
  for (p in pipelines) expect_dplyr_both(df, p)
})

test_that("an eager chain keeps groups, attributes and schema metadata", {
  skip_if_no_gpu()
  df <- data.frame(
    g = c(1L, 1L, 2L, 2L), x = c(1, 2, 3, 4),
    f = factor(c("u", "v", "u", "v")),
    t = as.POSIXct("2024-03-01 12:00:00", tz = "America/New_York") + 0:3
  )
  attr(df, "note") <- "kept"

  gt <- tbl_gpu(df, lazy = FALSE)
  res <- mutate(gt, r = cumsum(x), f2 = f, t2 = t)
  expect_identical(attr(res, "note"), "kept")
  expect_identical(.subset2(res, "exec_mode"), "eager")
  expect_null(.subset2(res, "lazy_ops"))
  out <- collect(res)
  expect_identical(attr(out, "note"), "kept")
  expect_s3_class(out$f2, "factor")
  expect_identical(attr(out$t2, "tzone"), "America/New_York")
  expect_equal(out$r, cumsum(df$x))

  # grouped: the groups survive, no attributes cross from a grouped input
  gg <- group_by(gt, g)
  rg <- mutate(gg, r = cumsum(x), .keep = "used")
  expect_identical(group_vars(rg), "g")
  expect_identical(.subset2(rg, "exec_mode"), "eager")
  expect_equal(tibble::as_tibble(collect(rg)),
               tibble::as_tibble(dplyr::mutate(dplyr::group_by(df, g), r = cumsum(x), .keep = "used")))
})

test_that("push_chain() on a table it can't run reports the chain it ran", {
  skip_if_no_gpu()
  gt <- tbl_gpu(data.frame(x = c(1, 2, 3)), lazy = FALSE)
  # Schema work in push_op() doesn't see the missing column; lowering fails on
  # the second select, and the error names both nodes of the chain.
  bad <- function(t) {
    t1 <- push_op(t, ast_select(input_node(t), "x"), carry = FALSE)
    push_op(t1, ast_select(input_node(t1), c("x", "nope")), carry = FALSE)
  }
  expect_error(push_chain(gt, bad), "'select\\+select' failed")
})

test_that("a lazy plan around an eager chain gives the same result", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1L, 2L, 1L, 2L, 1L), x = c(5, 3, 8, 1, 9))
  p <- function(t) t |> mutate(r = dplyr::lag(x), s = x * 2, .keep = "unused") |> filter(!is.na(r))
  expect_dplyr_both(df, p)
  q <- function(t) t |> group_by(g) |> mutate(r = cumsum(x), m = mean(x)) |> ungroup()
  expect_dplyr_both(df, q)
})

test_that("gpu_gc() reports a freed amount and a message under every resource", {
  skip_if_no_gpu()
  g <- tbl_gpu(data.frame(x = runif(1e6)), lazy = FALSE)
  rm(g)
  res <- gpu_gc(verbose = FALSE)
  expect_true(is.numeric(res$freed_bytes))
  expect_equal(res$freed_gb, res$freed_bytes / 1e9)
  expect_true(all(c("resource", "pool_bytes", "pool_used_bytes") %in% names(res$after)))
})
