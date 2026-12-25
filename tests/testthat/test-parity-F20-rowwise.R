# F20/F49: rowwise() semantics on tbl_gpu.
#
# Contract:
# - rowwise() of a tbl_gpu is a rowwise tbl_gpu, and every verb after it matches
#   dplyr exactly: collect() gives dplyr's rowwise_df.
# - No path silently turns a rowwise_df into a GPU table that is grouped by
#   the rowwise vars or that quietly drops rowwise-ness:
#   * tbl_gpu()/as_tbl_gpu() of a rowwise_df upload it as a rowwise tbl_gpu;
#   * a rowwise_df on the "other side" of a two-table verb (join y, set-op y,
#     a non-first bind input) is uploaded silently and ungrouped, since dplyr
#     ignores y's grouping there;
#   * bind_rows()/bind_cols() whose FIRST input is a rowwise_df return what
#     dplyr returns: a rowwise_df with its rowwise vars.

f20_df <- tibble::tibble(
  id = 1:5,
  g = c("a", "a", "b", "b", "b"),
  a = c(1L, NA, 3L, 4L, 5L),
  b = c(2.5, 1, NA, 0, -1),
  c = c(10L, 20L, 30L, 40L, 50L),
  f = factor(c("x", "y", "x", "z", "y")),
  d = as.Date("2020-01-01") + 0:4
)

# The same class, group_vars() and data INCLUDING the grouping structure.
expect_rowwise_equal <- function(got, want) {
  if (is_tbl_gpu(got)) {
    expect_identical(dplyr::group_vars(got), dplyr::group_vars(want))
    got <- collect(got)
  }
  expect_identical(class(got), class(want))
  expect_identical(dplyr::group_vars(got), dplyr::group_vars(want))
  expect_equal(got, want)
}

# `pipeline` on a data frame and on a tbl_gpu, eager and lazy.
expect_same_rowwise <- function(df, pipeline) {
  want <- pipeline(df)
  for (lazy in c(FALSE, TRUE)) {
    expect_rowwise_equal(pipeline(tbl_gpu(df, lazy = lazy)), want)
  }
}

# ---------------------------------------------------------------------------
# Upload of a rowwise_df
# ---------------------------------------------------------------------------

test_that("tbl_gpu(<rowwise_df>) uploads a rowwise tbl_gpu without a warning (F49)", {
  skip_if_no_gpu()
  for (rdf in list(dplyr::rowwise(f20_df, g), dplyr::rowwise(f20_df), dplyr::rowwise(f20_df, id, g))) {
    expect_no_warning(gt <- tbl_gpu(rdf))
    expect_true(is_tbl_gpu(gt))
    expect_rowwise_equal(gt, rdf)
  }
})

test_that("tbl_gpu(<rowwise_df>, lazy = TRUE) and as_tbl_gpu() follow the same rule (F49)", {
  skip_if_no_gpu()
  rdf <- dplyr::rowwise(f20_df, g)

  expect_no_warning(gl <- tbl_gpu(rdf, lazy = TRUE))
  expect_identical(gl$exec_mode, "lazy")
  expect_rowwise_equal(gl, rdf)

  expect_no_warning(ga <- as_tbl_gpu(rdf))
  expect_true(is_tbl_gpu(ga))
  expect_rowwise_equal(ga, rdf)
})

test_that("an uploaded rowwise_df computes per row, not per rowwise-var group", {
  skip_if_no_gpu()
  withr::local_options(dplyr.summarise.inform = FALSE)
  rdf <- dplyr::rowwise(f20_df, g)
  expect_same_rowwise(rdf, function(x) dplyr::mutate(x, m = mean(c), n = dplyr::n()))
  expect_same_rowwise(rdf, function(x) dplyr::summarise(x, total = sum(c)))
})

test_that("a grouped (non-rowwise) upload still keeps its groups, without the warning", {
  skip_if_no_gpu()
  expect_no_warning(gt <- tbl_gpu(dplyr::group_by(f20_df, g)))
  expect_identical(dplyr::group_vars(gt), "g")
})

# ---------------------------------------------------------------------------
# rowwise_df on the other side of a two-table verb: silent, ungrouped
# ---------------------------------------------------------------------------

test_that("a rowwise_df on the other side is uploaded silently and the result matches dplyr", {
  skip_if_no_gpu()
  isg <- dplyr::select(f20_df, id, g, c)
  row_y <- dplyr::rowwise(tibble::tibble(id = 6L, g = "c", c = 60L), g)
  join_y <- dplyr::rowwise(tibble::tibble(g = c("a", "b"), w = c(1.5, 2.5)), g)
  col_y <- dplyr::rowwise(tibble::tibble(k = 5:1))

  # `verb(x)` with the data frame and with the tbl_gpu
  expect_silent_ungrouped <- function(verb, df) {
    want <- verb(df)
    for (lazy in c(FALSE, TRUE)) {
      expect_no_warning(got <- verb(tbl_gpu(df, lazy = lazy)))
      expect_true(is_tbl_gpu(got))
      expect_identical(dplyr::group_vars(got), character())
      expect_equal(collect(got), want)
    }
  }
  expect_silent_ungrouped(function(x) dplyr::left_join(x, join_y, by = "g", copy = TRUE), f20_df)
  expect_silent_ungrouped(function(x) dplyr::inner_join(x, join_y, by = "g", copy = TRUE), f20_df)
  expect_silent_ungrouped(function(x) dplyr::union(x, row_y), isg)
  expect_silent_ungrouped(function(x) cuplyr::bind_rows(x, row_y), isg)
  expect_silent_ungrouped(function(x) cuplyr::bind_cols(x, col_y), isg)
})

# ---------------------------------------------------------------------------
# rowwise_df as the FIRST bind input: dplyr's rowwise_df result
# ---------------------------------------------------------------------------

test_that("bind_rows() and bind_cols() with a rowwise_df first input return dplyr's rowwise_df", {
  skip_if_no_gpu()
  x <- dplyr::rowwise(dplyr::select(f20_df, id, g, c), g)
  more_rows <- tibble::tibble(id = 6:7, g = c("c", "d"), c = c(60L, 70L))
  more_cols <- tibble::tibble(k = 5:1, w = c(0.5, 1.5, NA, 3.5, 4.5))

  for (lazy in c(FALSE, TRUE)) {
    expect_rowwise_equal(cuplyr::bind_rows(x, tbl_gpu(more_rows, lazy = lazy)), dplyr::bind_rows(x, more_rows))
    expect_rowwise_equal(cuplyr::bind_cols(x, tbl_gpu(more_cols, lazy = lazy)), dplyr::bind_cols(x, more_cols))
  }
})

# ---------------------------------------------------------------------------
# rowwise() of a tbl_gpu, and verbs after it
# ---------------------------------------------------------------------------

test_that("rowwise() of a tbl_gpu collects to dplyr's rowwise_df (eager and lazy)", {
  skip_if_no_gpu()
  expect_same_rowwise(f20_df, function(x) dplyr::rowwise(x))
  expect_same_rowwise(f20_df, function(x) dplyr::rowwise(x, g))
  expect_same_rowwise(f20_df, function(x) dplyr::rowwise(x, id, f))
  # a pending op before rowwise()
  expect_same_rowwise(f20_df, function(x) {
    x |> dplyr::filter(id > 1) |> dplyr::mutate(e = c * 2L) |> dplyr::rowwise(g)
  })
})

test_that("rowwise mutate with dplyr::c_across() matches dplyr, NAs included", {
  skip_if_no_gpu()
  expect_same_rowwise(f20_df, function(x) {
    x |> dplyr::rowwise() |> dplyr::mutate(s = sum(dplyr::c_across(c(a, c))))
  })
  expect_same_rowwise(f20_df, function(x) {
    x |> dplyr::rowwise(id) |>
      dplyr::mutate(
        s = sum(dplyr::c_across(a:c), na.rm = TRUE),
        m = mean(dplyr::c_across(c(a, b))),
        mx = max(a, c, na.rm = TRUE),
        mn = min(c(a, b, c))
      )
  })
})

test_that("rowwise summarise matches dplyr's grouped/rowwise result and message", {
  skip_if_no_gpu()
  expect_same_rowwise(f20_df, function(x) {
    x |> dplyr::rowwise(id) |> dplyr::summarise(t = sum(dplyr::c_across(c(a, c))), .groups = "keep")
  })
  expect_same_rowwise(f20_df, function(x) {
    x |> dplyr::rowwise(id, g) |> dplyr::summarise(t = mean(c(a, b)), .groups = "drop")
  })
  expect_same_rowwise(f20_df, function(x) x |> dplyr::rowwise() |> dplyr::summarise(t = a + c))
  expect_same_rowwise(f20_df, function(x) {
    suppressMessages(x |> dplyr::rowwise(f) |> dplyr::summarise(dd = d + 1))
  })
  # rowwise -> grouped_df conversion message, as dplyr emits it (asked for:
  # dplyr only informs on its own when the caller's top environment is the
  # global one, which it isn't under the check).
  withr::local_options(dplyr.summarise.inform = TRUE)
  expect_message(
    tbl_gpu(f20_df) |> dplyr::rowwise(g) |> dplyr::summarise(t = a + c),
    "converted the output from a rowwise data frame to a grouped"
  )
})

test_that("rowwise filter, n() and cur_group_id() match dplyr", {
  skip_if_no_gpu()
  expect_same_rowwise(f20_df, function(x) {
    x |> dplyr::rowwise() |> dplyr::filter(sum(dplyr::c_across(a:b), na.rm = TRUE) > 3)
  })
  expect_same_rowwise(f20_df, function(x) {
    x |> dplyr::rowwise(g) |> dplyr::mutate(n = dplyr::n(), k = dplyr::cur_group_id())
  })
})

test_that("group_by() then rowwise() keeps the group vars; re-grouping errors like dplyr", {
  skip_if_no_gpu()
  expect_same_rowwise(f20_df, function(x) {
    x |> dplyr::group_by(g) |> dplyr::rowwise() |> dplyr::mutate(s = a + c)
  })
  expect_error(
    tbl_gpu(f20_df) |> dplyr::group_by(g) |> dplyr::rowwise(id),
    "Can't re-group when creating rowwise data"
  )
})

test_that("rowwise() on zero rows matches dplyr", {
  skip_if_no_gpu()
  expect_same_rowwise(f20_df[0, ], function(x) {
    x |> dplyr::rowwise(g) |> dplyr::mutate(s = sum(dplyr::c_across(c(a, c))))
  })
  expect_same_rowwise(f20_df, function(x) {
    x |> dplyr::filter(id > 99) |> dplyr::rowwise() |> dplyr::mutate(s = a + c)
  })
})

test_that("ungroup() after rowwise() gives dplyr's plain tibble", {
  skip_if_no_gpu()
  expect_same_rowwise(f20_df, function(x) {
    x |> dplyr::rowwise() |> dplyr::mutate(s = sum(dplyr::c_across(c(a, c)))) |> dplyr::ungroup()
  })
})

test_that("summarise(.groups = \"rowwise\") on a tbl_gpu collects to dplyr's rowwise_df", {
  skip_if_no_gpu()
  expect_same_rowwise(f20_df, function(x) dplyr::summarise(x, t = sum(c), .groups = "rowwise"))
  expect_same_rowwise(f20_df, function(x) {
    x |> dplyr::group_by(g) |> dplyr::summarise(t = sum(c), .groups = "rowwise")
  })
})

test_dplyr_both("the oracle helper agrees on the data of a rowwise pipeline",
  f20_df, function(x) {
    x |> dplyr::rowwise(id) |> dplyr::mutate(s = sum(dplyr::c_across(c(a, c)), na.rm = TRUE))
  })
