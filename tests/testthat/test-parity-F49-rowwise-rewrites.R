# Aggregates over a row (sum, mean, min, max and prod of c_across(), c() or
# several columns, single columns, n(), cur_group_id(), length()) of a rowwise
# tbl_gpu run on the GPU, with dplyr's values, NA rules and result types. Shapes
# without a native form fall back and still match dplyr.

# Rows that are entirely NA in the numeric/logical columns (row 1), or
# partly NA.
row_na_df <- function() {
  tibble::tibble(
    id = 1:3,
    i1 = c(NA, 1L, NA),
    i2 = c(NA, NA, 2L),
    d1 = c(NA, 1.5, NA),
    d2 = c(NA, NA, -1),
    l1 = c(NA, TRUE, NA)
  )
}

# --- sum/mean/min/max/prod over several columns, natively -----------------------

test_that("aggregates of c_across() match dplyr natively (values, NAs, types)", {
  skip_if_no_gpu()
  df <- rowwise_df()
  for (vars in list(character(), "id")) {
    expect_rowwise(df, function(x) {
      dplyr::rowwise(x, dplyr::all_of(vars)) |>
        dplyr::mutate(
          s_int = sum(dplyr::c_across(i1:i2)),
          s_mix = sum(dplyr::c_across(c(i1, d1, l1))),
          s_rm = sum(dplyr::c_across(c(i1, i2, d2)), na.rm = TRUE),
          s_int_rm = sum(dplyr::c_across(c(i1, i2)), na.rm = TRUE),
          m_int = mean(dplyr::c_across(c(i1, i2))),
          m_rm = mean(dplyr::c_across(c(d1, d2, i1)), na.rm = TRUE),
          mn_int = min(dplyr::c_across(c(i1, i2))),
          mx_dbl = max(dplyr::c_across(c(d1, d2))),
          mn_dbl_rm = min(dplyr::c_across(c(d1, d2, i2)), na.rm = TRUE),
          mx_mix = max(dplyr::c_across(c(i1, d2))),
          p = prod(dplyr::c_across(c(i1, d2))),
          p_int = prod(dplyr::c_across(c(i1, i2)))
        )
    })
  }
})

test_that("aggregates of c() and of several column arguments match dplyr natively", {
  skip_if_no_gpu()
  df <- rowwise_df()
  expect_rowwise(df, function(x) {
    dplyr::rowwise(x) |>
      dplyr::mutate(
        a = sum(c(i1, i2)),
        b = mean(c(i1, d1, d2)),
        c = max(c(i1, l1)),
        d = min(i1, i2),
        e = max(d1, d2, na.rm = TRUE),
        f2 = sum(i1, i2, d1, na.rm = TRUE),
        h = prod(i1, i2),
        k = sum(c(l1, l2)),
        m = mean(c(l1, l2), na.rm = TRUE),
        n2 = max(c(l1, l2))
      )
  })
})

test_that("integer min()/max(na.rm = TRUE) without an all-NA row stay integer", {
  skip_if_no_gpu()
  df <- rowwise_df()
  # rows of (i1, i2) are never both NA here, so dplyr returns integers
  pipe <- function(x) {
    dplyr::rowwise(x, id) |>
      dplyr::mutate(
        mn = min(dplyr::c_across(c(i1, i2)), na.rm = TRUE),
        mx = max(i1, i2, l1, na.rm = TRUE)
      )
  }
  expect_rowwise(df, pipe, lazy = FALSE)
  expect_rowwise(df, pipe, lazy = TRUE, native = FALSE)
})

test_that("aggregates of one column per row are the column with dplyr's type", {
  skip_if_no_gpu()
  df <- rowwise_df()
  expect_rowwise(df, function(x) {
    dplyr::rowwise(x, g) |>
      dplyr::mutate(
        s_i = sum(i1),
        s_l = sum(l1),
        s_d_rm = sum(d1, na.rm = TRUE),
        m_i = mean(i1),
        m_d_rm = mean(d1, na.rm = TRUE),
        mn_d = min(d1),
        mx_l = max(l1),
        mx_i = max(i1),
        p_i = prod(i1)
      )
  })
  # mean(<NA>, na.rm = TRUE) of one row is NaN, not NA
  got <- collect(dplyr::mutate(dplyr::rowwise(tbl_gpu(df)), m = mean(d1, na.rm = TRUE)))
  expect_true(is.nan(got$m[2]))
})

test_that("c_across() resolves tidyselect like dplyr, never selecting the rowwise vars", {
  skip_if_no_gpu()
  df <- rowwise_df()
  expect_rowwise(df, function(x) {
    dplyr::rowwise(x, id) |>
      dplyr::mutate(
        a = sum(dplyr::c_across(dplyr::where(is.numeric))),
        b = max(dplyr::c_across(dplyr::num_range("d", 1:2)), na.rm = TRUE),
        c = mean(dplyr::c_across(i1:d2), na.rm = TRUE),
        d = sum(dplyr::c_across(c(-g, -s, -f, -dt, -l1, -l2)))
      )
  })
  # without vars, where(is.numeric) includes id
  expect_rowwise(df, function(x) {
    dplyr::rowwise(x) |> dplyr::mutate(a = sum(dplyr::c_across(dplyr::where(is.numeric))))
  })
})

test_that("n(), cur_group_id() and length() of a row are constants/row numbers natively", {
  skip_if_no_gpu()
  df <- rowwise_df()
  for (vars in list(character(), "g")) {
    expect_rowwise(df, function(x) {
      dplyr::rowwise(x, dplyr::all_of(vars)) |>
        dplyr::mutate(
          n = dplyr::n(),
          k = dplyr::cur_group_id(),
          len = length(dplyr::c_across(i1:d2)),
          len2 = length(c(i1, i2)),
          r = d1 / dplyr::n()
        )
    })
  }
})

test_that("rewritten aggregates compose with elementwise expressions and later dots", {
  skip_if_no_gpu()
  df <- rowwise_df()
  expect_rowwise(df, function(x) {
    dplyr::rowwise(x, g) |>
      dplyr::mutate(
        z = sum(dplyr::c_across(i1:i2)) * 2L + id,
        big = dplyr::if_else(max(c(d1, d2)) > 1, "big", "small"),
        s = sum(c(i1, i2), na.rm = TRUE),
        t = s / 2,
        above = mean(c(i1, i2)) > 2,
        w = abs(min(d1, d2, na.rm = TRUE))
      )
  })
})

# --- filter() / summarise() with rewrites ---------------------------------------

test_that("filter()/filter_out() with row aggregates match dplyr natively", {
  skip_if_no_gpu()
  df <- rowwise_df()
  for (vars in list(character(), "g")) {
    r <- function(x) dplyr::rowwise(x, dplyr::all_of(vars))
    expect_rowwise(df, function(x) dplyr::filter(r(x), sum(dplyr::c_across(i1:i2), na.rm = TRUE) > 3))
    expect_rowwise(df, function(x) dplyr::filter(r(x), max(d1, d2) > 1))
    expect_rowwise(df, function(x) dplyr::filter(r(x), dplyr::n() == 1, mean(c(d1, d2)) < 3))
    expect_rowwise(df, function(x) dplyr::filter_out(r(x), mean(c(i1, i2)) < 3))
  }
})

test_that("summarise() with row aggregates matches dplyr natively", {
  skip_if_no_gpu()
  df <- rowwise_df()
  for (groups in list(NULL, "keep", "drop", "rowwise")) {
    expect_rowwise(df, function(x) {
      dplyr::summarise(
        dplyr::rowwise(x, id),
        t = sum(dplyr::c_across(c(i1, d1))),
        m = mean(c(i1, i2), na.rm = TRUE),
        mx = max(d1, d2),
        .groups = groups
      )
    })
  }
  expect_rowwise(df, function(x) {
    dplyr::summarise(dplyr::rowwise(x), t = sum(dplyr::c_across(i1:d2), na.rm = TRUE), n = dplyr::n())
  })
})

# --- NA edge cases: all-NA rows, data-dependent types, overflow -----------------

test_that("sum/mean(na.rm = TRUE) of an all-NA row give 0 and NaN, natively", {
  skip_if_no_gpu()
  df <- row_na_df()
  got <- expect_rowwise(df, function(x) {
    dplyr::rowwise(x) |>
      dplyr::mutate(
        s_int = sum(c(i1, i2), na.rm = TRUE),
        s_dbl = sum(dplyr::c_across(c(d1, d2)), na.rm = TRUE),
        s_lgl = sum(c(l1, i1), na.rm = TRUE),
        s_na = sum(c(i1, i2)),
        m = mean(c(d1, d2), na.rm = TRUE),
        m_int = mean(dplyr::c_across(c(i1, i2)), na.rm = TRUE)
      )
  })
  expect_identical(got$s_int[1], 0L)
  expect_true(is.nan(got$m[1]))
  expect_true(is.nan(got$m_int[1]))
})

test_that("double min()/max(na.rm = TRUE) of an all-NA row give -Inf/Inf with dplyr's warning", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- row_na_df()
  pipes <- list(
    min = function(x) dplyr::mutate(dplyr::rowwise(x), r = min(c(d1, d2), na.rm = TRUE)),
    max = function(x) dplyr::mutate(dplyr::rowwise(x), r = max(d1, d2, na.rm = TRUE))
  )
  for (fn in names(pipes)) {
    want <- suppressWarnings(pipes[[fn]](df))
    expect_identical(want$r[1], if (fn == "min") Inf else -Inf)
    for (lazy in c(FALSE, TRUE)) {
      expect_warning(got <- collect(pipes[[fn]](tbl_gpu(df, lazy = lazy))),
                     paste("no non-missing arguments to", fn))
      expect_same_table(got, want)
    }
  }
})

test_that("integer min()/max(na.rm = TRUE) with an all-NA row become double like dplyr", {
  skip_if_no_gpu()
  df <- row_na_df()
  pipe <- function(x) {
    dplyr::rowwise(x) |>
      dplyr::mutate(mn = min(c(i1, i2), na.rm = TRUE), mx = max(dplyr::c_across(c(i1, l1)), na.rm = TRUE))
  }
  want <- suppressWarnings(pipe(df))
  expect_type(want$mn, "double")
  for (lazy in c(FALSE, TRUE)) {
    # eager must stay native; lazy may take the CPU route, but must match dplyr
    withr::local_options(cuplyr.fallback = if (lazy) "silent" else "error")
    expect_warning(got <- collect(pipe(tbl_gpu(df, lazy = lazy))), "no non-missing arguments")
    expect_same_table(got, want)
  }
})

test_that("an integer row sum that leaves the integer range is double, like dplyr", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  df <- tibble::tibble(i1 = c(.Machine$integer.max, 1L, NA), i2 = c(1L, 2L, 3L))
  pipe <- function(x) dplyr::rowwise(x) |> dplyr::mutate(s = sum(dplyr::c_across(c(i1, i2))))
  want <- pipe(df)
  expect_type(want$s, "double")
  expect_no_warning(got <- collect(pipe(tbl_gpu(df, lazy = FALSE))))
  expect_same_table(got, want)
  # lazy: dplyr's result, or a loud failure because the lazy schema is fixed
  got <- tryCatch(collect(pipe(tbl_gpu(df, lazy = TRUE))),
                  cuplyr_error_sum_overflow = function(e) NULL)
  if (!is.null(got)) expect_same_table(got, want)
  # no overflow: stays integer
  expect_rowwise(tibble::tibble(i1 = c(.Machine$integer.max - 1L, -5L), i2 = c(1L, 2L)), pipe)
})

# --- Shapes without a native form: dplyr's result or dplyr's error --------------

test_that("non-numeric selections and other aggregates fall back to dplyr's result", {
  skip_if_no_gpu()
  df <- rowwise_df()
  # Date min/max keep the Date class
  expect_rowwise(df, function(x) dplyr::mutate(dplyr::rowwise(x), z = max(c(dt, dt + 1))), native = FALSE)
  # mean(a, b) is mean(a, trim = b), not a row mean
  expect_rowwise(df, function(x) dplyr::mutate(dplyr::rowwise(x), z = mean(id, id)), native = FALSE)
  # aggregates with no rewrite
  expect_rowwise(df, function(x) {
    dplyr::mutate(dplyr::rowwise(x), md = stats::median(dplyr::c_across(c(i1, i2))), sdv = stats::sd(c(d1, d2)))
  }, native = FALSE)
})

test_that("invalid selections raise dplyr's errors", {
  skip_if_no_gpu()
  df <- rowwise_df()
  expect_rowwise_error(df, function(x) dplyr::mutate(dplyr::rowwise(x), z = sum(dplyr::c_across(c(i1, s)))))
  expect_rowwise_error(df, function(x) dplyr::mutate(dplyr::rowwise(x), z = sum(dplyr::c_across(c(i1, f)))))
  expect_rowwise_error(df, function(x) dplyr::mutate(dplyr::rowwise(x), z = sum(c(i1, s))))
  expect_rowwise_error(
    df, function(x) dplyr::mutate(dplyr::rowwise(x, g), z = sum(dplyr::c_across(c(g, i1))))
  )
  expect_rowwise_error(df, function(x) dplyr::mutate(dplyr::rowwise(x), z = sum(dplyr::c_across(nope))))
})

# --- Speed: no per-row R evaluation -------------------------------

test_that("a 1e5-row rowwise sum/mean runs natively and in well under the CPU time", {
  skip_if_no_gpu()
  set.seed(49)
  n <- 1e5
  df <- tibble::tibble(a = stats::runif(n), b = stats::runif(n), c = stats::runif(n),
                       d = stats::runif(n), e = stats::runif(n))
  df$c[seq(1, n, by = 7)] <- NA
  withr::local_options(cuplyr.fallback = "error")
  gt <- tbl_gpu(df)
  # dplyr's CPU route takes ~20 s for this; the GPU route must not loop in R
  elapsed <- system.time({
    out <- gt |>
      dplyr::rowwise() |>
      dplyr::mutate(s = sum(dplyr::c_across(a:e)), m = mean(c(a, b, c), na.rm = TRUE)) |>
      collect()
  })[["elapsed"]]
  if (timing_enabled()) expect_lt(elapsed, 5)
  expect_s3_class(out, "rowwise_df")
  expect_equal(out$s, df$a + df$b + df$c + df$d + df$e)
  cnt <- (!is.na(df$a)) + (!is.na(df$b)) + (!is.na(df$c))
  expect_equal(out$m, (df$a + df$b + ifelse(is.na(df$c), 0, df$c)) / cnt)
})
