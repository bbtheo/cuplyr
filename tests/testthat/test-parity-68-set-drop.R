# union() and union_all() keep x's `.drop = FALSE` (#68), as dplyr's
# dplyr_reconstruct() does. intersect()/setdiff()/symdiff(), bind_rows() and
# rows_*() already kept it; they are covered here so they stay that way.

p68_df <- function() {
  data.frame(g = factor(c("a", "a", NA), levels = c("a", "b")), v = c(1, 1, 2))
}

# a second table with other levels, in the same mode as `d`
p68_other <- function(d, df) {
  if (inherits(d, "tbl_gpu")) {
    tbl_gpu(df, lazy = identical(d$exec_mode, "lazy"))
  } else {
    tibble::as_tibble(df)
  }
}

p68_df_c <- function() {
  data.frame(g = factor(c("a", "c"), levels = c("a", "c")), v = c(1, 3))
}

# group_by_drop_default() of the verb's result, of its collect() and of its
# compute(), on the GPU (eager and lazy) and in dplyr
p68_expect_drop <- function(df, pipeline, info) {
  want <- dplyr::group_by_drop_default(pipeline(tibble::as_tibble(df)))
  for (lazy in c(FALSE, TRUE)) {
    got <- pipeline(tbl_gpu(df, lazy = lazy))
    lbl <- paste(info, if (lazy) "lazy" else "eager")
    expect_identical(dplyr::group_by_drop_default(got), want, info = lbl)
    expect_identical(dplyr::group_by_drop_default(collect(got)), want,
                     info = paste(lbl, "collect()"))
    expect_identical(dplyr::group_by_drop_default(compute(got)), want,
                     info = paste(lbl, "compute()"))
  }
}

p68_same <- function(df, pipeline, ...) {
  expect_same_as_dplyr(df, pipeline, ...)
  expect_same_as_dplyr_lazy(df, pipeline, ...)
}

test_that("union() keeps .drop = FALSE (#68)", {
  skip_if_no_gpu()
  x <- function(d) group_by(d, g, .drop = FALSE)
  p68_expect_drop(p68_df(), function(d) union(x(d), x(d)), "union")
  p68_same(p68_df(), function(d) union(x(d), x(d)) |> summarise(n = n()))
  p68_same(p68_df(), function(d) union(x(d), x(d)) |> count())
  p68_same(p68_df(), function(d) union(x(d), x(d)) |> count(g))
  p68_same(p68_df(), function(d) union(x(d), d) |> summarise(s = sum(v)))
})

test_that("union() and union_all() of tables with other factor levels keep .drop = FALSE (#68)", {
  skip_if_no_gpu()
  x <- function(d) group_by(d, g, .drop = FALSE)
  y <- function(d) p68_other(d, p68_df_c())
  p68_expect_drop(p68_df(), function(d) union_all(x(d), y(d)), "union_all levels")
  p68_expect_drop(p68_df(), function(d) union(x(d), y(d)), "union levels")
  p68_same(p68_df(), function(d) union_all(x(d), y(d)) |> summarise(n = n()))
  p68_same(p68_df(), function(d) union(x(d), y(d)) |> summarise(n = n()))
  p68_same(p68_df(), function(d) union_all(x(d), y(d)) |> count())
  p68_same(p68_df(), function(d) union(x(d), y(d)) |> count())
})

test_that("union_all() of tables with the same levels keeps .drop = FALSE (#68)", {
  skip_if_no_gpu()
  x <- function(d) group_by(d, g, .drop = FALSE)
  p68_expect_drop(p68_df(), function(d) union_all(x(d), x(d)), "union_all")
  p68_same(p68_df(), function(d) union_all(x(d), d) |> summarise(n = n()))
})

test_that("union() and union_all() of 0-row tables keep .drop = FALSE (#68)", {
  skip_if_no_gpu()
  x0 <- function(d) group_by(filter(d, v > 100), g, .drop = FALSE)
  p68_expect_drop(p68_df(), function(d) union(x0(d), x0(d)), "union 0 rows")
  p68_same(p68_df(), function(d) union(x0(d), x0(d)) |> summarise(n = n()))
  p68_same(p68_df(), function(d) union_all(x0(d), x0(d)) |> summarise(n = n()))
  p68_same(p68_df(), function(d) union(x0(d), p68_other(d, p68_df_c())) |> summarise(n = n()))
})

test_that("union() and union_all() take .drop from x, not y (#68)", {
  skip_if_no_gpu()
  df <- p68_df()
  # x with the default, y with .drop = FALSE: TRUE, as in dplyr
  p68_expect_drop(df, function(d) union(group_by(d, g), group_by(d, g, .drop = FALSE)), "union x default")
  p68_expect_drop(df, function(d) union_all(group_by(d, g), group_by(d, g, .drop = FALSE)), "union_all x default")
  p68_same(df, function(d) union(group_by(d, g), group_by(d, g, .drop = FALSE)) |> summarise(n = n()))
  # x with .drop = FALSE, y with the default: FALSE
  p68_same(df, function(d) union(group_by(d, g, .drop = FALSE), group_by(d, g)) |> summarise(n = n()))
  # ungrouped x stays ungrouped
  p68_expect_drop(df, function(d) union(d, group_by(d, g, .drop = FALSE)), "union ungrouped x")
})

test_that("union() with .drop = FALSE and two group columns (#68)", {
  skip_if_no_gpu()
  df <- data.frame(g = factor(c("a", "b"), levels = c("a", "b", "z")),
                   h = factor(c("p", "q"), levels = c("p", "q")), v = 1:2)
  x <- function(d) group_by(d, g, h, .drop = FALSE)
  p68_expect_drop(df, function(d) union(x(d), x(d)), "union two keys")
  p68_same(df, function(d) union(x(d), x(d)) |> summarise(n = n(), .groups = "drop"))
})

test_that("union() and union_all() of .drop = FALSE tables stay on the GPU (#68)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  for (lazy in c(FALSE, TRUE)) {
    x <- group_by(tbl_gpu(p68_df(), lazy = lazy), g, .drop = FALSE)
    y <- tbl_gpu(p68_df_c(), lazy = lazy)
    expect_no_error(collect(union(x, x)))
    expect_no_error(collect(union_all(x, y)))
  }
})

test_that("the other set operations, bind_rows() and rows_*() keep .drop = FALSE (#68)", {
  skip_if_no_gpu()
  x <- function(d) group_by(d, g, .drop = FALSE)
  df <- p68_df()
  ops <- list(
    intersect = function(d) intersect(x(d), d),
    setdiff = function(d) setdiff(x(d), filter(d, v > 1)),
    symdiff = function(d) symdiff(x(d), filter(d, v > 1)),
    bind_rows = function(d) bind_rows(x(d), d),
    bind_rows_levels = function(d) bind_rows(x(d), p68_other(d, p68_df_c())),
    rows_append = function(d) rows_append(x(d), d),
    rows_insert = function(d) rows_insert(x(d), mutate(d, v = v + 10), by = "v", conflict = "ignore"),
    rows_update = function(d) rows_update(x(d), distinct(d, v, .keep_all = TRUE), by = "v"),
    rows_patch = function(d) rows_patch(x(d), distinct(d, v, .keep_all = TRUE), by = "v"),
    rows_upsert = function(d) rows_upsert(x(d), distinct(d, v, .keep_all = TRUE), by = "v"),
    rows_delete = function(d) rows_delete(x(d), distinct(select(d, v)), by = "v")
  )
  for (nm in names(ops)) {
    op <- ops[[nm]]
    p68_expect_drop(df, op, nm)
    expect_same_as_dplyr(df, function(d) op(d) |> summarise(n = n()), info = nm)
    expect_same_as_dplyr_lazy(df, function(d) op(d) |> summarise(n = n()), info = nm)
  }
})
