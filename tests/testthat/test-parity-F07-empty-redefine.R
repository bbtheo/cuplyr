# summarise() on 0 rows, and summarise() that redefines an existing column, as in
# dplyr:
# - 0 rows, ungrouped: one row of base R's reductions of an empty vector;
# - 0 rows, grouped: every grouping column with its type, and min()/max() of an
#   integer column is double (min(integer(0)) is Inf);
# - an aggregate named like a grouping column replaces it in place, and
#   group_vars() keeps the name;
# - a later dot that names an earlier dot's output sees the new value.

f07e_empty <- function() {
  data.frame(
    g = character(), h = integer(), x = integer(), y = double(), l = logical(),
    f = factor(character(), levels = c("u", "v")),
    stringsAsFactors = FALSE
  )
}

test_that("F07: 0-row ungrouped summarise() returns one row of empty-vector reductions", {
  skip_if_no_gpu()
  df <- f07e_empty()

  expect_dplyr_muffled(df, function(d) {
    dplyr::summarise(
      d,
      n = dplyr::n(), m = mean(y), s = sum(y), md = median(y), sdv = sd(y),
      nd = dplyr::n_distinct(x), fx = dplyr::first(x), a = any(l), al = all(l)
    )
  })
})

test_that("F07: 0-row ungrouped min()/max() return Inf/-Inf as double (integer and double input)", {
  skip_if_no_gpu()
  df <- f07e_empty()

  expect_dplyr_muffled(df, function(d) {
    dplyr::summarise(d, mnx = min(x), mxx = max(x), mny = min(y), mxy = max(y))
  })
  expect_dplyr_muffled(df, function(d) {
    dplyr::summarise(d, mnx = min(x, na.rm = TRUE), mxy = max(y, na.rm = TRUE))
  })
})

test_that("F07: 0-row ungrouped min() warns like dplyr", {
  skip_if_no_gpu()
  gpu <- tbl_gpu(f07e_empty())

  expect_warning(
    collect(dplyr::summarise(gpu, mn = min(x))),
    "no non-missing arguments to min; returning Inf"
  )
  expect_warning(
    collect(dplyr::summarise(as_lazy(gpu), mx = max(y))),
    "no non-missing arguments to max; returning -Inf"
  )
})

test_that("F07: 0-row grouped summarise() keeps grouping columns with their types", {
  skip_if_no_gpu()
  df <- f07e_empty()

  expect_dplyr_muffled(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::summarise(n = dplyr::n(), m = mean(y))
  })
  expect_dplyr_muffled(df, function(d) {
    d |> dplyr::group_by(f) |> dplyr::summarise(n = dplyr::n(), s = sum(y))
  })
  expect_dplyr_muffled(df, function(d) d |> dplyr::group_by(g, h) |> dplyr::summarise(n = dplyr::n()))
  expect_dplyr_muffled(df, function(d) {
    d |> dplyr::group_by(h, f) |> dplyr::summarise(m = mean(y), .groups = "keep")
  })
})

test_that("F07: 0-row grouped and .by min()/max() over an integer column are typed double", {
  skip_if_no_gpu()
  df <- f07e_empty()

  expect_dplyr_muffled(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::summarise(mn = min(x), mx = max(x, na.rm = TRUE))
  })
  expect_dplyr_muffled(df, function(d) dplyr::summarise(d, mn = min(x), .by = g))
})

test_that("F07: 0-row after a lazy filter keeps grouping columns", {
  skip_if_no_gpu()
  df <- data.frame(g = c("a", "b"), y = c(1, 2), stringsAsFactors = FALSE)

  expect_dplyr_muffled(df, function(d) {
    d |>
      dplyr::filter(y > 100) |>
      dplyr::group_by(g) |>
      dplyr::summarise(m = mean(y), n = dplyr::n())
  })
})

# --- Redefining a grouping column -----------------------------------------------

f07e_df <- function() {
  data.frame(
    g = c("a", "a", "b", "b", "c"),
    h = c(1L, 1L, 2L, 2L, 3L),
    x = c(10L, 20L, 30L, NA, 50L),
    y = c(1.5, 2.5, 3.5, 4.5, 5.5),
    f = factor(c("u", "u", "v", "w", "w"), levels = c("w", "v", "u")),
    stringsAsFactors = FALSE
  )
}

test_that("F07: summarise() redefining the only grouping column replaces it in place", {
  skip_if_no_gpu()
  df <- f07e_df()

  expect_dplyr_muffled(df, function(d) {
    d |> dplyr::group_by(h) |> dplyr::summarise(h = max(x, na.rm = TRUE))
  }, arrange_by = "h")
})

test_that("F07: a redefined grouping column keeps its position before the other aggregates", {
  skip_if_no_gpu()
  df <- f07e_df()

  expect_dplyr_muffled(df, function(d) {
    d |> dplyr::group_by(h) |> dplyr::summarise(n = dplyr::n(), h = max(y))
  }, arrange_by = "h")
  expect_dplyr_muffled(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::summarise(m = mean(y), g = min(y), n = dplyr::n())
  }, arrange_by = "g")
})

test_that("F07: redefining a non-last grouping column changes its type and keeps group_vars", {
  skip_if_no_gpu()
  df <- f07e_df()

  # g is character; max(y) is double.
  expect_dplyr_muffled(df, function(d) {
    d |> dplyr::group_by(g, h) |> dplyr::summarise(g = max(y), s = sum(y))
  }, arrange_by = "g")
  expect_dplyr_muffled(df, function(d) {
    d |> dplyr::group_by(g, h) |> dplyr::summarise(g = max(y), .groups = "keep")
  }, arrange_by = "g")
  expect_dplyr_muffled(df, function(d) {
    d |> dplyr::group_by(g, h) |> dplyr::summarise(h = mean(y), .groups = "drop")
  }, arrange_by = "h")
})

test_that("F07: redefining a factor grouping column drops its factor levels", {
  skip_if_no_gpu()
  df <- f07e_df()

  expect_dplyr_muffled(df, function(d) {
    d |> dplyr::group_by(f) |> dplyr::summarise(f = dplyr::n(), m = mean(y))
  }, arrange_by = "m")
  expect_dplyr_muffled(df, function(d) {
    d |> dplyr::group_by(f) |> dplyr::summarise(n = dplyr::n(), f = max(y))
  }, arrange_by = "f")
  expect_dplyr_muffled(df, function(d) {
    d |> dplyr::group_by(f) |> dplyr::summarise(f = max(y))
  }, arrange_by = "f")
})

test_that("F07: summarise(.by =) redefining a .by column replaces it in place", {
  skip_if_no_gpu()
  df <- f07e_df()

  # .by order is first-appearance, which dplyr defines: no arrange_by.
  expect_dplyr_muffled(df, function(d) dplyr::summarise(d, h = max(y), n = dplyr::n(), .by = h))
  expect_dplyr_muffled(df, function(d) dplyr::summarise(d, n = dplyr::n(), g = min(y), .by = c(g, h)))
})

test_that("F07: redefining a grouping column after pending lazy ops", {
  skip_if_no_gpu()
  df <- f07e_df()

  expect_dplyr_muffled(df, function(d) {
    d |>
      dplyr::filter(y > 2) |>
      dplyr::mutate(z = y * 2) |>
      dplyr::group_by(h) |>
      dplyr::summarise(h = sum(z), n = dplyr::n())
  }, arrange_by = "h")
})

# --- Later dots see redefined columns -------------------------------------------

test_that("F07: a later dot referencing a redefined grouping column sees the new value", {
  skip_if_no_gpu()
  df <- f07e_df()

  expect_dplyr_muffled(df, function(d) {
    d |> dplyr::group_by(h) |> dplyr::summarise(h = max(y), m = mean(h))
  }, arrange_by = "h")
})

test_that("F07: a later dot referencing a redefined non-grouping column sees the new value", {
  skip_if_no_gpu()
  df <- f07e_df()

  expect_dplyr_muffled(df, function(d) dplyr::summarise(d, y = mean(x, na.rm = TRUE), z = max(y)))
  expect_dplyr_muffled(df, function(d) dplyr::summarise(d, y = max(y), w = min(y)))
  expect_dplyr_muffled(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::summarise(y = max(y), w = sum(y))
  }, arrange_by = "g")
})

test_that("F07: two dots with the same name: the later one wins, like dplyr", {
  skip_if_no_gpu()
  df <- f07e_df()

  expect_dplyr_muffled(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::summarise(m = mean(y), m = max(y))
  }, arrange_by = "g")
})

test_that("F07: a later dot reading a redefined column through the .data pronoun sees the new value", {
  skip_if_no_gpu()
  df <- data.frame(g = c("a", "a", "b"), x = c(1, 2, 4), stringsAsFactors = FALSE)

  expect_dplyr_muffled(df, function(d) dplyr::summarise(d, x = max(x), y = min(.data[["x"]])))
  expect_dplyr_muffled(df, function(d) dplyr::summarise(d, x = max(x), y = min(.data$x)))
  expect_dplyr_muffled(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::summarise(x = max(x), y = min(.data[["x"]]))
  }, arrange_by = "g")
})

test_that("F07: dots naming an earlier dot's output go through the CPU fallback and see the new value", {
  skip_if_no_gpu()
  df <- data.frame(g = c("a", "a", "b"), x = c(1, 2, 4))

  res <- suppressMessages(
    tbl_gpu(df) |> dplyr::summarise(x = max(x), y = min(x)) |> collect()
  )
  expect_identical(res$y, 4)
})

test_that("F07: .data pronoun reads of an earlier dot count as references", {
  skip_if_no_gpu()
  q <- function(...) rlang::enquos(...)
  expect_true(summarise_dots_are_sequential(q(x = max(x), y = min(.data[["x"]]))))
  expect_true(summarise_dots_are_sequential(q(x = max(x), y = min(.data$x))))
  expect_true(summarise_dots_are_sequential(q(x = max(x), y = min(abs(.data[["x"]])))))
  expect_false(summarise_dots_are_sequential(q(x = max(x), y = min(.data[["z"]]))))
  expect_false(summarise_dots_are_sequential(q(x = max(x), y = min(z[, 1]))))
})
