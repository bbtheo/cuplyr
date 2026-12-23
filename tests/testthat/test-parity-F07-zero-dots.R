# summarise() with zero dots, and the zero-column tbl_gpu it returns when
# ungrouped, as in dplyr:
# - ungrouped: a 1 x 0 table, also for 0-row and 0-column input;
# - grouped: one row per group in group_by()'s order, the grouping columns only,
#   one layer peeled unless .groups says otherwise;
# - .by: the distinct combinations in order of first appearance, ungrouped.
# A zero-column table keeps its row count (`$nrow`) through every verb, or the
# verb errors: a missing count is never read as 0.

f07z_df <- function() {
  data.frame(
    s = c("b", "B", "a", NA, "b", "a"),
    l = c(TRUE, FALSE, NA, TRUE, FALSE, TRUE),
    f = factor(c("z", "y", "z", NA, "y", "z"), levels = c("z", "y", "x")),
    i = c(3L, NA, 1L, 3L, 2L, 1L),
    v = c(1.5, 2.5, NA, 4, 5, 6),
    stringsAsFactors = FALSE
  )
}

# --- Ungrouped zero dots -> 1 x 0 -----------------------------------------------

test_that("F07: ungrouped summarise() with zero dots returns one row, zero columns", {
  skip_if_no_gpu()
  df <- f07z_df()

  expect_dplyr_both(df, function(d) dplyr::summarise(d))
  expect_dplyr_both(df, function(d) dplyr::summarise(d, !!!list()))

  res <- dplyr::summarise(tbl_gpu(df))
  expect_true(is_tbl_gpu(res))
  expect_identical(dim(res), c(1L, 0L))
  expect_no_error(utils::capture.output(print(res)))
})

test_dplyr_both("F07: ungrouped zero-dot summarise() on 0-row input still returns one row",
                f07z_df()[0, ],
                function(d) dplyr::summarise(d))

test_dplyr_both("F07: lazy zero-dot summarise() after pending ops returns 1 x 0",
                f07z_df(),
                function(d) {
                  d |> dplyr::filter(v > 2) |> dplyr::mutate(e = v * 2) |> dplyr::summarise()
                })

test_that("F07: ungrouped .groups= is a no-op with zero dots, like dplyr", {
  skip_if_no_gpu()
  df <- f07z_df()

  expect_dplyr_both(df, function(d) dplyr::summarise(d, .groups = "drop"))
  expect_dplyr_both(df, function(d) dplyr::summarise(d, .groups = "keep"))
})

# --- Grouped zero dots -> sorted distinct group keys ----------------------------

test_dplyr_both("F07: grouped zero-dot summarise() returns sorted keys (character, C locale, NA last)",
                f07z_df(), function(d) d |> dplyr::group_by(s) |> dplyr::summarise())

test_dplyr_both("F07: grouped zero-dot summarise() sorts integer keys with NA last",
                f07z_df(), function(d) d |> dplyr::group_by(i) |> dplyr::summarise())

test_dplyr_both("F07: grouped zero-dot summarise() sorts logical keys FALSE, TRUE, NA",
                f07z_df(), function(d) d |> dplyr::group_by(l) |> dplyr::summarise())

test_dplyr_both("F07: grouped zero-dot summarise() on a factor key keeps level order and all levels",
                f07z_df(), function(d) d |> dplyr::group_by(f) |> dplyr::summarise())

test_that("F07: grouped zero-dot summarise() with two keys sorts lexicographically and peels one layer", {
  skip_if_no_gpu()
  df <- f07z_df()

  expect_dplyr_both(df, function(d) d |> dplyr::group_by(i, s) |> dplyr::summarise())
  expect_dplyr_both(df, function(d) d |> dplyr::group_by(f, l) |> dplyr::summarise())
})

test_that("F07: grouped zero-dot summarise() honours every .groups value", {
  skip_if_no_gpu()
  df <- f07z_df()

  for (g in c("drop_last", "drop", "keep")) {
    expect_dplyr_both(df, function(d) {
      d |> dplyr::group_by(i, s) |> dplyr::summarise(.groups = g)
    })
  }
})

test_that("F07: repeated zero-dot summarise() peels groups one layer at a time", {
  skip_if_no_gpu()
  df <- data.frame(x = rep(1:4, each = 4), y = rep(1:2, each = 8), z = seq_len(16) / 3)

  expect_dplyr_both(df, function(d) d |> dplyr::group_by(x, y) |> dplyr::summarise())
  expect_dplyr_both(df, function(d) {
    d |> dplyr::group_by(x, y) |> dplyr::summarise() |> dplyr::summarise()
  })
})

test_that("F07: grouped zero-dot summarise() validates .groups like dplyr", {
  skip_if_no_gpu()
  gpu <- tbl_gpu(f07z_df()) |> dplyr::group_by(s)

  expect_error(dplyr::summarise(gpu, .groups = "bogus"))
})

test_that("F07: grouped zero-dot summarise() emits the regroup message when asked", {
  skip_if_no_gpu()
  withr::local_options(dplyr.summarise.inform = TRUE)
  gpu <- tbl_gpu(f07z_df()) |> dplyr::group_by(i, s)

  expect_message(dplyr::summarise(gpu), "regrouped")
  expect_no_message(dplyr::summarise(gpu, .groups = "drop_last"))
})

test_that("F07: grouped zero-dot summarise() on 0-row input keeps the key columns and types", {
  skip_if_no_gpu()
  df <- f07z_df()[0, ]

  expect_dplyr_both(df, function(d) d |> dplyr::group_by(s) |> dplyr::summarise())
  expect_dplyr_both(df, function(d) d |> dplyr::group_by(f, i) |> dplyr::summarise())
})

test_dplyr_both("F07: lazy grouped zero-dot summarise() after pending ops",
                f07z_df(),
                function(d) {
                  d |>
                    dplyr::filter(!is.na(v)) |>
                    dplyr::mutate(k = i * 2L) |>
                    dplyr::group_by(k, s) |>
                    dplyr::summarise(.groups = "drop")
                })

test_dplyr_both("F07: grouped zero-dot summarise() result composes with later verbs",
                f07z_df(),
                function(d) {
                  d |>
                    dplyr::group_by(i) |>
                    dplyr::summarise() |>
                    dplyr::mutate(j = i + 1L)
                })

# --- .by zero dots -> first-appearance order ------------------------------------

test_that("F07: summarise(.by =) with zero dots returns distinct keys in first-appearance order", {
  skip_if_no_gpu()
  df <- f07z_df()

  expect_dplyr_both(df, function(d) dplyr::summarise(d, .by = s))
  expect_dplyr_both(df, function(d) dplyr::summarise(d, .by = c(l, f)))
  expect_dplyr_both(df, function(d) dplyr::summarise(d, .by = c(i, s)))
})

test_dplyr_both("F07: summarise(.by =) with zero dots on 0-row input",
                f07z_df()[0, ],
                function(d) dplyr::summarise(d, .by = s))

# --- Zero-column tbl_gpu --------------------------------------------------------

test_that("F07: a zero-column data frame uploads with its row count", {
  skip_if_no_gpu()
  df <- tibble::tibble(.rows = 10L)

  gpu <- tbl_gpu(df)
  expect_identical(dim(gpu), c(10L, 0L))
  expect_identical(nrow(gpu), 10L)
  expect_identical(collect(gpu), tibble::tibble(.rows = 10L))
  expect_no_error(utils::capture.output(print(gpu)))
})

test_that("F07: summarise() on a zero-column tbl_gpu matches dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(.rows = 10L)

  expect_dplyr_both(df, function(d) dplyr::summarise(d))
  expect_dplyr_both(df, function(d) dplyr::summarise(d, n = dplyr::n()))
})

test_dplyr_both("F07: summarise() result of zero columns feeds summarise(n = n())",
                f07z_df(), function(d) dplyr::summarise(dplyr::summarise(d), n = dplyr::n()))

# The table `expected`, or an error: never a silently wrong row count.
f07z_error_or_equal <- function(expr, expected) {
  res <- tryCatch({
    r <- expr
    if (is_tbl_gpu(r)) collect(r) else r
  }, error = function(e) NULL)
  if (is.null(res)) {
    succeed()
  } else {
    expect_identical(dim(res), dim(expected))
    expect_identical(tibble::as_tibble(res), tibble::as_tibble(expected))
  }
}

test_that("F07: ungroup() and empty group_by() keep a zero-column table's row count", {
  skip_if_no_gpu()
  df <- tibble::tibble(.rows = 5L)

  expect_dplyr_both(df, function(d) dplyr::summarise(dplyr::ungroup(d), n = dplyr::n()))
  expect_dplyr_both(df, function(d) dplyr::summarise(dplyr::group_by(d), n = dplyr::n()))
  expect_dplyr_both(df, function(d) dplyr::ungroup(d))
  expect_dplyr_both(df, function(d) dplyr::group_by(d))
  expect_dplyr_both(f07z_df(), function(d) dplyr::ungroup(dplyr::summarise(d)))
})

test_that("F07: zero-dot ungrouped summarise() after a lazy join returns 1 x 0", {
  skip_if_no_gpu()
  jx <- data.frame(k = 1:3, a = c(4, 5, 6))
  jy <- data.frame(k = 1:3, b = c(7, 8, 9))

  for (lazy in c(FALSE, TRUE)) {
    res <- dplyr::left_join(tbl_gpu(jx, lazy = lazy), tbl_gpu(jy, lazy = lazy), by = "k") |>
      dplyr::summarise() |>
      collect()
    expect_identical(res, dplyr::summarise(dplyr::left_join(jx, jy, by = "k")))
  }
})

test_that("F07: slice() family on a zero-column tbl_gpu returns the right row count", {
  skip_if_no_gpu()
  df <- tibble::tibble(.rows = 10L)

  expect_dplyr_both(df, function(d) dplyr::slice(d, 1))
  expect_dplyr_both(df, function(d) dplyr::slice(d, c(1, 3)))
  expect_dplyr_both(df, function(d) dplyr::slice(d, -1))
  expect_dplyr_both(df, function(d) dplyr::slice(d, 20))
  expect_dplyr_both(df, function(d) dplyr::slice_head(d, n = 3))
  expect_dplyr_both(df, function(d) dplyr::slice_tail(d, n = 2))
  expect_dplyr_both(data.frame(x = numeric()), function(d) dplyr::slice(d, 1))
})

test_that("F07: by = character() joins with a zero-column side are right or a loud error", {
  skip_if_no_gpu()
  x2 <- tibble::tibble(a = 1:2)
  z5 <- tibble::tibble(.rows = 5L)

  for (lazy in c(FALSE, TRUE)) {
    gx <- tbl_gpu(x2, lazy = lazy)
    gz <- tbl_gpu(z5, lazy = lazy)
    for (j in list(dplyr::left_join, dplyr::full_join, dplyr::inner_join,
                   dplyr::semi_join, dplyr::anti_join)) {
      f07z_error_or_equal(
        suppressWarnings(j(gx, gz, by = character())),
        suppressWarnings(j(x2, z5, by = character()))
      )
    }
    f07z_error_or_equal(
      suppressWarnings(dplyr::right_join(gz, gx, by = character())),
      suppressWarnings(dplyr::right_join(z5, x2, by = character()))
    )
  }
})

test_that("F07: vctrs sizes a zero-column tbl_gpu correctly or errors loudly", {
  skip_if_no_gpu()

  for (lazy in c(FALSE, TRUE)) {
    g5 <- tbl_gpu(tibble::tibble(.rows = 5L), lazy = lazy)
    sz <- tryCatch(vctrs::vec_size(g5), error = function(e) NULL)
    if (!is.null(sz)) expect_identical(sz, 5L) else succeed()
    ls <- tryCatch(vctrs::list_sizes(list(g5)), error = function(e) NULL)
    if (!is.null(ls)) expect_identical(ls, 5L) else succeed()
  }
})

test_that("F07: lazy zero-dot summarise() still runs pending ops that error", {
  skip_if_no_gpu()
  kx <- data.frame(k = 1:3)
  ky <- data.frame(k = 1:2)

  for (lazy in c(FALSE, TRUE)) {
    expect_error(
      dplyr::inner_join(tbl_gpu(kx, lazy = lazy), tbl_gpu(ky, lazy = lazy),
                        by = "k", unmatched = "error") |>
        dplyr::summarise() |>
        collect()
    )
  }
})

test_that("F07: push_op() verbs on a zero-column table with rows keep the row count (filter)", {
  skip_if_no_gpu()
  gpu <- tbl_gpu(tibble::tibble(.rows = 4L))

  expect_identical(dim(dplyr::filter(gpu, FALSE)), c(0L, 0L))
  expect_identical(dim(dplyr::filter(gpu, dplyr::row_number() > 1)), c(3L, 0L))
  expect_dplyr_both(tibble::tibble(.rows = 4L), function(d) dplyr::mutate(d, z = 1L))
  expect_identical(dim(as_lazy(gpu)), c(4L, 0L))
  expect_identical(collect(compute(as_lazy(gpu))), tibble::tibble(.rows = 4L))
})

test_that("F07: a zero-column, zero-row data frame round-trips", {
  skip_if_no_gpu()
  gpu <- tbl_gpu(tibble::tibble())

  expect_identical(dim(gpu), c(0L, 0L))
  expect_identical(collect(gpu), tibble::tibble())
})

test_that("F07: collect() and dim() never invent a row count for a zero-column table", {
  skip_if_no_gpu()
  gpu <- tbl_gpu(tibble::tibble(.rows = 4L))
  gpu$nrow <- NULL

  expect_identical(dim(gpu), c(NA_integer_, 0L))
  expect_error(collect(gpu), "row count is unknown")
  expect_error(dplyr::mutate(gpu, z = 1L), "unknown number of rows")
})

test_that("F07: bind_rows()/bind_cols()/literal-mask filter() on zero-column tables count rows right", {
  skip_if_no_gpu()
  t2 <- tbl_gpu(tibble::tibble(.rows = 2L))
  t3 <- tbl_gpu(tibble::tibble(.rows = 3L))

  expect_identical(dim(cuplyr::bind_rows(t2, t3)), c(5L, 0L))
  one_row <- dplyr::summarise(tbl_gpu(f07z_df()))
  expect_identical(dim(cuplyr::bind_rows(one_row, one_row)), c(2L, 0L))
  expect_identical(dim(cuplyr::bind_cols(t3, t3)), c(3L, 0L))
  # dplyr (vctrs) reports the size mismatch, labelled by position.
  expect_error(cuplyr::bind_cols(t2, t3), "Can't recycle `..1` (size 2) to match `..2` (size 3)", fixed = TRUE)
  expect_identical(collect(dplyr::filter(t3, c(TRUE, FALSE, NA))), tibble::tibble(.rows = 1L))
  expect_identical(collect(dplyr::filter(t3, TRUE)), tibble::tibble(.rows = 3L))

  # As in dplyr, a zero-column table pads with NA in bind_rows() and adds no
  # columns in bind_cols(); neither is an error.
  real <- tbl_gpu(data.frame(x = 1:3))
  expect_identical(collect(cuplyr::bind_rows(real, t3))$x, c(1L, 2L, 3L, NA, NA, NA))
  expect_identical(collect(cuplyr::bind_cols(real, t3))$x, 1:3)
})

test_that("F07: dplyr_row_slice() on a zero-column table keeps the sliced row count", {
  skip_if_no_gpu()
  gpu <- tbl_gpu(tibble::tibble(.rows = 5L))
  expect_identical(dim(dplyr::dplyr_row_slice(gpu, c(2L, 4L))), c(2L, 0L))
  expect_error(dplyr::dplyr_row_slice(gpu, 9L), "out-of-range")
})

test_that("F07: slice() family on a lazy zero-column table with pending ops computes first", {
  skip_if_no_gpu()
  lz <- dplyr::collapse(tbl_gpu(tibble::tibble(.rows = 5L), lazy = TRUE))
  expect_true(has_pending_ops(lz))
  expect_identical(dim(collect(dplyr::slice(lz, 1:2))), c(2L, 0L))
  expect_identical(dim(collect(dplyr::slice_head(lz, n = 3))), c(3L, 0L))
  expect_identical(dim(collect(dplyr::slice_tail(lz, n = -1))), c(4L, 0L))
})

test_that("F07: a user column named `nrow` does not shadow the zero-column row count", {
  skip_if_no_gpu()
  g <- tbl_gpu(data.frame(nrow = 1:3))
  expect_identical(dim(g), c(3L, 1L))
  expect_identical(collect(g)$nrow, 1:3)
  expect_identical(dim(dplyr::summarise(g)), c(1L, 0L))
  expect_identical(dim(collect(tbl_gpu(tibble::tibble(.rows = 4L)))), c(4L, 0L))
})

test_that("F07: `$<-`/`[[<-` on a zero-column table with rows builds every row", {
  skip_if_no_gpu()
  z5 <- tibble::tibble(.rows = 5L)
  values <- list(NA, NA_real_, as.Date("2024-01-01"), factor("u"), 1:5, 2.5, "s")
  for (lazy in c(FALSE, TRUE)) {
    for (v in values) {
      g <- tbl_gpu(z5, lazy = lazy)
      g$a <- v
      want <- z5
      want$a <- v
      expect_identical(dim(g), c(5L, 1L))
      expect_identical(tibble::as_tibble(collect(g)), want)

      g <- tbl_gpu(z5, lazy = lazy)
      g[["a"]] <- v
      expect_identical(tibble::as_tibble(collect(g)), want)
    }
    # tibble rejects a length-0 (or wrong-length) value for 5 rows.
    g <- tbl_gpu(z5, lazy = lazy)
    expect_error(g$a <- integer())
    expect_error(g[["a"]] <- integer())
    expect_error(g[["a"]] <- 1:2)
  }
  # A count known only after pending ops (lazy zero-dot summarise: one row).
  s <- dplyr::summarise(tbl_gpu(data.frame(x = 1:3), lazy = TRUE))
  s$a <- NA
  expect_identical(tibble::as_tibble(collect(s)), tibble::tibble(a = NA))
})

test_that("F07: gpu_object_info() reports a zero-column table's row count", {
  skip_if_no_gpu()
  info <- gpu_object_info(tbl_gpu(tibble::tibble(.rows = 5L)))
  expect_identical(info$nrow, 5L)
  expect_identical(info$ncol, 0L)
})
