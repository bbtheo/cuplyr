# Verbs that end with zero columns return a valid zero-column tbl_gpu with
# dplyr's row count, eager and lazy; verbs that can't take a zero-column input with
# rows raise a clear error, never return a wrong row count.

f14z_df <- function() {
  data.frame(
    x = c(1L, 2L, 2L, NA, 5L),
    s = c("a", "b", "b", NA, "a"),
    v = c(1.5, NA, 2.5, 2.5, 0),
    stringsAsFactors = FALSE
  )
}

# Parity on values plus dim(): expect_equal() alone is lax about 0-column
# tibbles' row counts on some paths, so check dim() explicitly.
f14z_parity <- function(df, pipeline, lazy = TRUE) {
  r <- expect_same_as_dplyr(df, pipeline)
  expect_identical(dim(r$gpu), dim(r$oracle), info = "dim differs (eager)")
  if (lazy) {
    r <- expect_same_as_dplyr_lazy(df, pipeline)
    expect_identical(dim(r$gpu), dim(r$oracle), info = "dim differs (lazy)")
  }
}

# A zero-column tbl_gpu reports its row count without collecting.
f14z_expect_shape <- function(x, n) {
  expect_true(is_tbl_gpu(x))
  expect_identical(dim(x), c(as.integer(n), 0L))
  expect_identical(nrow(x), as.integer(n))
  out <- collect(x)
  expect_identical(dim(out), c(as.integer(n), 0L))
}

# --- select() -----------------------------------------------------------------

test_that("select() can drop every column and keeps the row count", {
  skip_if_no_gpu()
  df <- f14z_df()
  f14z_parity(df, function(d) select(d, -everything()))
  f14z_parity(df, function(d) select(d))
  f14z_parity(df, function(d) select(d, -x, -s, -v))
  f14z_parity(df, function(d) select(d, any_of(character())))
  f14z_parity(df, function(d) select(d, where(is.list)))
  f14z_parity(df[0, ], function(d) select(d, -everything()))
})

test_that("select() to zero columns after pending lazy ops counts their rows", {
  skip_if_no_gpu()
  df <- f14z_df()
  f14z_parity(df, function(d) d |> filter(x > 1L) |> select(-everything()))
  f14z_parity(df, function(d) d |> mutate(w = v * 2) |> filter(w > 1) |> select())
  f14z_parity(df, function(d) d |> arrange(v) |> slice(1:2) |> select(-everything()))
})

test_that("zero-column select() keeps the exec mode and reports its size", {
  skip_if_no_gpu()
  df <- f14z_df()
  e <- select(tbl_gpu(df, lazy = FALSE), -everything())
  f14z_expect_shape(e, 5)
  expect_identical(e$exec_mode, "eager")
  l <- tbl_gpu(df, lazy = TRUE) |> filter(x > 1L) |> select(-everything())
  expect_identical(l$exec_mode, "lazy")
  f14z_expect_shape(l, 3)
  expect_identical(group_vars(select(tbl_gpu(df, lazy = FALSE), -everything())), character())
})

test_that("select()/relocate() on a zero-column table keep its rows", {
  skip_if_no_gpu()
  df <- f14z_df()
  f14z_parity(df, function(d) d |> select(-everything()) |> select())
  f14z_parity(df, function(d) d |> select(-everything()) |> select(everything()))
  f14z_parity(df, function(d) d |> select(-everything()) |> relocate())
  f14z_parity(data.frame(row.names = 1:4), function(d) select(d, everything()))
})

test_that("relocate() on a zero-column table still validates its selection", {
  skip_if_no_gpu()
  z <- tbl_gpu(data.frame(a = 1:3))[, 0]
  expect_error(relocate(z, nope), class = "vctrs_error_subscript_oob")
  expect_equal(nrow(collect(relocate(z))), 3L)
})

# --- transmute() --------------------------------------------------------------

test_that("transmute() with no expressions keeps the row count", {
  skip_if_no_gpu()
  df <- f14z_df()
  f14z_parity(df, function(d) transmute(d))
  f14z_parity(df[0, ], function(d) transmute(d))
  f14z_parity(df, function(d) d |> filter(!is.na(x)) |> transmute())
  f14z_parity(df, function(d) d |> select(-everything()) |> transmute())
})

test_that("transmute() with no expressions on grouped data keeps the groups", {
  skip_if_no_gpu()
  df <- f14z_df()
  f14z_parity(df, function(d) d |> group_by(s) |> transmute())
  f14z_parity(df, function(d) d |> group_by(s, x) |> transmute())
})

test_that("the conformance transmute() no-args case works", {
  skip_if_no_gpu()
  df <- data.frame(x = 1, y = 2)
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(df, lazy = lazy)
    expect_equal(collect(transmute(g)), collect(g[integer()]))
    f14z_expect_shape(transmute(g), 1)
    gf <- group_by(g, x)
    expect_equal(collect(transmute(gf)), collect(gf[1L]))
  }
})

# --- distinct() ---------------------------------------------------------------

test_that("distinct() on a zero-column table gives one row (none if empty)", {
  skip_if_no_gpu()
  df <- f14z_df()
  f14z_parity(df, function(d) d |> select(-everything()) |> distinct())
  f14z_parity(df[0, ], function(d) d |> select(-everything()) |> distinct())
  f14z_parity(data.frame(row.names = 1:3), function(d) distinct(d))
  f14z_parity(data.frame(), function(d) distinct(d))
})

test_that("distinct() with only NULL keys gives one row", {
  skip_if_no_gpu()
  df <- f14z_df()
  f14z_parity(df, function(d) distinct(d, NULL))
  f14z_parity(df[0, ], function(d) distinct(d, NULL))
  f14z_parity(df, function(d) d |> group_by(s) |> distinct(NULL))
  f14z_parity(df, function(d) distinct(d, s, NULL))
  f14z_parity(df, function(d) distinct(d, NULL, x, .keep_all = TRUE))
})

test_that("the conformance distinct() zero-column cases work", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(data.frame(x = 1:10), lazy = lazy) |> select(-x)
    dd <- distinct(g)
    expect_identical(ncol(dd), 0L)
    f14z_expect_shape(dd, 1)

    d2 <- select(tbl_gpu(data.frame(x = c(1, 1)), lazy = lazy), any_of(character(0)))
    expect_identical(nrow(distinct(d2)), 1L)
    expect_identical(nrow(distinct(tbl_gpu(tibble::tibble(), lazy = lazy))), 0L)
  }
})

test_that("unique() of a tbl_gpu is distinct() over all columns", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1, 1, 1, 1), y = c(1, 1, 2, 2), z = c(1, 2, 1, 1))
  f14z_parity(df, function(d) unique(d))
  f14z_parity(df, function(d) unique(d[, "x", drop = FALSE]))
  f14z_parity(df, function(d) d |> group_by(y) |> unique())
})

test_that("unique() rejects the arguments it can't honour", {
  skip_if_no_gpu()
  u <- data.frame(k = c(1, 2, 1), w = c(5, 6, 5))
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(u, lazy = lazy)
    expect_error(unique(g, fromLast = TRUE), "fromLast")
    expect_error(unique(g, incomparables = 5), "incomparables")
    expect_error(unique(g, bogus = 1), "only supports")
    expect_equal(collect(unique(g, fromLast = FALSE)), unique(u))
  }
})

# --- `[` with an empty column subscript ---------------------------------------

test_that("`[` can return zero columns", {
  skip_if_no_gpu()
  df <- f14z_df()
  f14z_parity(df, function(d) d[, 0])
  f14z_parity(df, function(d) d[0])
  f14z_parity(df, function(d) d[character()])
  f14z_parity(df, function(d) d[integer()])
  f14z_parity(df, function(d) d[, FALSE])
  f14z_parity(df, function(d) d[1:2, 0])
  f14z_parity(df, function(d) d[d$x > 1 & !is.na(d$x), integer()], lazy = FALSE)
  f14z_parity(df, function(d) group_by(d, s)[integer()])
  f14z_parity(df, function(d) d |> filter(v > 1) |> (\(t) t[, 0])())
})

test_that("x[i, 0] counts the selected rows", {
  skip_if_no_gpu()
  g <- tbl_gpu(data.frame(a = 1:5, b = letters[1:5]))
  expect_equal(dim(collect(g[c(1, 3, 3, 9), 0])), dim(tibble::tibble(a = 1:5)[c(1, 3, 3, 9), 0]))
  expect_equal(nrow(collect(g[c(TRUE, FALSE, TRUE, FALSE, TRUE), 0])), 3L)
})

test_that("x[i, ] on a zero-column table keeps the selected row count", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    z <- select(tbl_gpu(data.frame(a = 1:5), lazy = lazy), -everything())
    expect_identical(dim(collect(z[-1, 0])), c(4L, 0L))
    expect_identical(dim(collect(z[-(1:2), character()])), c(3L, 0L))
    expect_identical(dim(collect(z[c(TRUE, FALSE, TRUE, FALSE, TRUE), 0])), c(3L, 0L))
    expect_identical(dim(collect(z[2:3, ])), c(2L, 0L))
    expect_identical(dim(collect(z[TRUE, ])), c(5L, 0L))
  }
})

# --- Verbs that don't support a zero-column input: error or correct, never wrong ---

test_that("other verbs on a zero-column table with rows error clearly or match dplyr", {
  skip_if_no_gpu()
  df <- f14z_df()
  pipelines <- list(
    function(d) mutate(d, k = 1),
    function(d) arrange(d),
    function(d) count(d),
    function(d) filter(d, dplyr::row_number() > 2L)
  )
  for (p in pipelines) {
    expected <- p(select(tibble::as_tibble(df), -everything()))
    for (lazy in c(FALSE, TRUE)) {
      z <- select(tbl_gpu(df, lazy = lazy), -everything())
      res <- tryCatch(collect(p(z)), error = function(e) e)
      if (inherits(res, "error")) {
        expect_match(conditionMessage(res), "no columns")
      } else {
        expect_identical(dim(res), dim(expected))
        expect_equal(tibble::as_tibble(dplyr::ungroup(res)), expected)
      }
    }
  }
})
