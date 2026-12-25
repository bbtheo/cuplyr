# summarise() against dplyr: NA handling, median/quantile/n_distinct/first/last/
# nth/any/all, `.groups =`, and window calls inside an aggregation.
#
# dplyr's mean()/sum()/min()/max()/sd()/var() default to na.rm = FALSE, so one NA
# makes the whole group's result NA, while cudf's groupby aggregations always
# exclude nulls. gpu_summarise() (inst/binding/src/ops_groupby.cpp) puts the NAs back.

# =============================================================================
# na.rm = FALSE (default) and na.rm = TRUE
# =============================================================================

# group 3 is entirely NA
summarise_na_df <- data.frame(g = c(1, 1, 2, 2, 3, 3), x = c(1, NA, 3, 4, NA, NA))

# every group has a value
summarise_na_rm_df <- data.frame(g = c(1, 1, 2, 2, 3, 3), x = c(1, NA, 3, 4, 5, NA))

test_dplyr_both(
  "summarise() mean/sum/min/max/sd/var honor na.rm=FALSE (grouped)",
  summarise_na_df,
  function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(
        m = mean(x), s = sum(x), mn = min(x), mx = max(x),
        sd = sd(x), v = var(x), cnt = dplyr::n(),
        .groups = "drop"
      )
  },
  arrange_by = "g"
)

test_dplyr_both(
  "summarise() mean/sum/min/max/sd/var honor na.rm=FALSE (ungrouped)",
  summarise_na_df,
  function(d) {
    dplyr::summarise(
      d,
      m = mean(x), s = sum(x), mn = min(x), mx = max(x),
      sd = sd(x), v = var(x), cnt = dplyr::n()
    )
  }
)

test_dplyr_both(
  "summarise() with no NAs in any group is unaffected by na.rm=FALSE handling",
  data.frame(g = c(1, 1, 2, 2), x = c(1, 2, 3, 4)),
  function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(m = mean(x), s = sum(x), mn = min(x), mx = max(x), .groups = "drop")
  },
  arrange_by = "g"
)

test_dplyr_both(
  "summarise() mean/sum/min/max with na.rm=TRUE excludes NAs (grouped)",
  summarise_na_rm_df,
  function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(
        m = mean(x, na.rm = TRUE), s = sum(x, na.rm = TRUE),
        mn = min(x, na.rm = TRUE), mx = max(x, na.rm = TRUE),
        .groups = "drop"
      )
  },
  arrange_by = "g"
)

test_dplyr_both(
  "summarise() mean/sum/min/max with na.rm=TRUE excludes NAs (ungrouped)",
  summarise_na_rm_df,
  function(d) {
    dplyr::summarise(
      d,
      m = mean(x, na.rm = TRUE), s = sum(x, na.rm = TRUE),
      mn = min(x, na.rm = TRUE), mx = max(x, na.rm = TRUE)
    )
  }
)

test_dplyr_both(
  "summarise() na.rm=FALSE is accepted explicitly (no-op vs default)",
  summarise_na_df,
  function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(m = mean(x, na.rm = FALSE), s = sum(x, na.rm = FALSE), .groups = "drop")
  },
  arrange_by = "g"
)

# gpu_summarise() adds a null-indicator request for every na.rm = FALSE
# aggregation, which shifts the later aggregations' positions in cudf's request
# vector: each result must still go to its own output column.
test_dplyr_both(
  "na.rm=TRUE and na.rm=FALSE aggregations on the SAME column in one summarise() call don't cross-contaminate",
  summarise_na_rm_df,
  function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(
        s_keep = sum(x), s_drop = sum(x, na.rm = TRUE),
        m_keep = mean(x), m_drop = mean(x, na.rm = TRUE),
        .groups = "drop"
      )
  },
  arrange_by = "g"
)

# =============================================================================
# na.rm = TRUE over an entirely-NA group: R's empty-vector values
#
# sum() is 0, mean() NaN, min()/max() Inf/-Inf (with a warning, covered in
# test-parity-F07-minmax.R), sd()/var()/median() NA. cudf returns null for all
# of them. The lazy warning fires at collect(), so suppressWarnings() goes around
# the whole check.
# =============================================================================

test_that("summarise() na.rm=TRUE identity values match base R for an entirely-NA FLOAT64 group", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1, 1), x = c(NA_real_, NA_real_))
  suppressWarnings(expect_dplyr_both(df, function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(
        s = sum(x, na.rm = TRUE), m = mean(x, na.rm = TRUE),
        mn = min(x, na.rm = TRUE), mx = max(x, na.rm = TRUE),
        sdv = sd(x, na.rm = TRUE), v = var(x, na.rm = TRUE),
        md = median(x, na.rm = TRUE),
        .groups = "drop"
      )
  }, arrange_by = "g"))
})

test_that("summarise() na.rm=TRUE identity values only apply to the group(s) that are entirely NA", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1, 1, 2, 2), x = c(NA_real_, NA_real_, 5, 6))
  suppressWarnings(expect_dplyr_both(df, function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(
        s = sum(x, na.rm = TRUE), m = mean(x, na.rm = TRUE),
        mn = min(x, na.rm = TRUE), mx = max(x, na.rm = TRUE),
        .groups = "drop"
      )
  }, arrange_by = "g"))
})

test_that("summarise() na.rm=TRUE identity values work ungrouped (whole table entirely NA)", {
  skip_if_no_gpu()
  df <- data.frame(x = c(NA_real_, NA_real_, NA_real_))
  suppressWarnings(expect_dplyr_both(df, function(d) {
    dplyr::summarise(
      d,
      s = sum(x, na.rm = TRUE), m = mean(x, na.rm = TRUE),
      mn = min(x, na.rm = TRUE), mx = max(x, na.rm = TRUE)
    )
  }))
})

test_dplyr_both(
  "summarise() sum()'s na.rm=TRUE identity (0) holds over an INTEGER column",
  data.frame(g = c(1, 1), x = c(NA_integer_, NA_integer_)),
  function(d) {
    d |> dplyr::group_by(g) |> dplyr::summarise(s = sum(x, na.rm = TRUE), .groups = "drop")
  },
  arrange_by = "g"
)

# dplyr promotes the whole column to double as soon as one group needs Inf/-Inf
test_that("min()/max() na.rm=TRUE on an all-NA INTEGER group promote to double Inf/-Inf, like dplyr", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1, 1), x = c(NA_integer_, NA_integer_))
  res <- suppressWarnings(expect_dplyr_both(df, function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(mn = min(x, na.rm = TRUE), mx = max(x, na.rm = TRUE), .groups = "drop")
  }))
  expect_identical(res$gpu$mn, Inf)
  expect_identical(res$gpu$mx, -Inf)
})

# =============================================================================
# median(), quantile(), n_distinct(), first()/last()/nth(), any()/all()
# =============================================================================

# --- median() ---

test_dplyr_both(
  "summarise() median() honors na.rm=FALSE (grouped)",
  summarise_na_df,
  function(d) d |> dplyr::group_by(g) |> dplyr::summarise(m = median(x), .groups = "drop"),
  arrange_by = "g"
)

test_dplyr_both(
  "summarise() median() honors na.rm=FALSE (ungrouped)",
  summarise_na_df,
  function(d) dplyr::summarise(d, m = median(x))
)

test_dplyr_both(
  "summarise() median() with na.rm=TRUE excludes NAs (grouped)",
  summarise_na_rm_df,
  function(d) {
    d |> dplyr::group_by(g) |> dplyr::summarise(m = median(x, na.rm = TRUE), .groups = "drop")
  },
  arrange_by = "g"
)

test_dplyr_both(
  "summarise() median() over a sub-expression works",
  data.frame(g = c(1, 1, 1, 2, 2), x = c(1, 2, 3, 4, 5)),
  function(d) d |> dplyr::group_by(g) |> dplyr::summarise(m = median(x + 1), .groups = "drop"),
  arrange_by = "g"
)

# --- quantile() ---

summarise_quantile_df <- data.frame(g = rep(c(1, 2), each = 5), x = c(1:5, 6:10))

# cudf's interpolation::LINEAR is R's default `type = 7`
test_that("summarise() quantile() matches R's own type=7 default at several probabilities", {
  skip_if_no_gpu()
  for (p in c(0, 0.1, 0.25, 0.5, 0.75, 0.9, 1)) {
    expect_dplyr_both(summarise_quantile_df, function(d) {
      d |>
        dplyr::group_by(g) |>
        dplyr::summarise(q = stats::quantile(x, !!p, names = FALSE), .groups = "drop")
    }, arrange_by = "g", info = paste("p =", p))
  }
})

test_dplyr_both(
  "summarise() quantile() works ungrouped",
  summarise_quantile_df,
  function(d) dplyr::summarise(d, q = stats::quantile(x, 0.5, names = FALSE))
)

test_that("summarise() quantile() with na.rm=FALSE (default) errors when NA is present", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(data.frame(g = c(1, 1, 2), x = c(1, 2, NA)))
  expect_error(
    dplyr::group_by(gpu_df, g) |> dplyr::summarise(q = stats::quantile(x, 0.5)) |> collect(),
    "na.rm"
  )
})

test_dplyr_both(
  "summarise() quantile() with na.rm=TRUE excludes NAs",
  data.frame(g = c(1, 1, 2), x = c(1, 2, NA)),
  function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(q = stats::quantile(x, 0.5, na.rm = TRUE, names = FALSE), .groups = "drop")
  },
  arrange_by = "g"
)

test_that("summarise() quantile() of a probability vector is dplyr's own error (CPU)", {
  skip_if_no_gpu()
  expect_error(
    dplyr::summarise(tbl_gpu(summarise_quantile_df), q = stats::quantile(x, c(0.25, 0.75))),
    "size 1"
  )
})

test_dplyr_both(
  "summarise() quantile() with type != 7 gives dplyr's value (CPU)",
  summarise_quantile_df,
  function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(q = stats::quantile(x, 0.4, type = 6, names = FALSE), .groups = "drop")
  }
)

# --- n_distinct() ---

test_dplyr_both(
  "summarise() n_distinct() counts NA as its own distinct value by default (grouped)",
  data.frame(g = c(1, 1, 1, 2, 2), x = c(1, 2, NA, 2, 2)),
  function(d) d |> dplyr::group_by(g) |> dplyr::summarise(nd = dplyr::n_distinct(x), .groups = "drop"),
  arrange_by = "g"
)

test_dplyr_both(
  "summarise() n_distinct() with na.rm=TRUE excludes NA from the distinct count",
  data.frame(g = c(1, 1, 1, 2, 2), x = c(1, 2, NA, 2, 2)),
  function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(nd = dplyr::n_distinct(x, na.rm = TRUE), .groups = "drop")
  },
  arrange_by = "g"
)

test_dplyr_both(
  "summarise() n_distinct() works on a STRING column, ungrouped",
  data.frame(g = c(1, 1, 2), s = c("a", "b", "a")),
  function(d) dplyr::summarise(d, nd = dplyr::n_distinct(s))
)

# --- first()/last()/nth() ---

summarise_nth_df <- data.frame(g = c(1, 1, 1, 2, 2), x = c(NA, 2, 3, 4, NA))

test_dplyr_both(
  "summarise() first()/last()/nth() default na_rm=FALSE (may return NA) (grouped)",
  summarise_nth_df,
  function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(
        f = dplyr::first(x), l = dplyr::last(x),
        n2 = dplyr::nth(x, 2), nlast = dplyr::nth(x, -1),
        .groups = "drop"
      )
  },
  arrange_by = "g"
)

test_dplyr_both(
  "summarise() first()/last()/nth() with na_rm=TRUE skip NA values",
  summarise_nth_df,
  function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(
        f = dplyr::first(x, na_rm = TRUE), l = dplyr::last(x, na_rm = TRUE),
        n2 = dplyr::nth(x, 2, na_rm = TRUE),
        .groups = "drop"
      )
  },
  arrange_by = "g"
)

test_dplyr_both(
  "summarise() nth() returns NA for an out-of-range position",
  data.frame(g = c(1, 1, 1), x = c(1, 2, 3)),
  function(d) dplyr::summarise(d, n5 = dplyr::nth(x, 5))
)

test_dplyr_both(
  "summarise() first()/last()/nth() with na_rm=TRUE on an all-NA group returns NA",
  data.frame(g = c(1, 1), x = c(NA_real_, NA_real_)),
  function(d) {
    dplyr::summarise(
      d,
      f = dplyr::first(x, na_rm = TRUE), l = dplyr::last(x, na_rm = TRUE),
      n1 = dplyr::nth(x, 1, na_rm = TRUE)
    )
  }
)

test_dplyr_both(
  "summarise() first()/last() work on a STRING column",
  data.frame(g = c(1, 1, 1, 2, 2), s = c("a", "b", "a", "c", "c")),
  function(d) {
    d |> dplyr::group_by(g) |> dplyr::summarise(f = dplyr::first(s), l = dplyr::last(s), .groups = "drop")
  },
  arrange_by = "g"
)

test_dplyr_both(
  "summarise() nth() with order_by= gives dplyr's value (CPU)",
  summarise_nth_df,
  function(d) dplyr::summarise(d, n1 = dplyr::nth(x, 2, order_by = g))
)

test_dplyr_both(
  "summarise() nth() with n = 0 gives dplyr's value (CPU)",
  summarise_nth_df,
  function(d) dplyr::summarise(d, n0 = dplyr::nth(x, 0))
)

# --- any()/all() ---

# group 1: TRUE, NA and FALSE; group 2: no TRUE, one NA; group 3: no NA
summarise_any_all_df <- data.frame(
  g = c(1, 1, 1, 2, 2, 2, 3, 3),
  x = c(TRUE, NA, FALSE, FALSE, NA, FALSE, TRUE, FALSE)
)

test_dplyr_both(
  "summarise() any()/all() implement R's three-valued logic with na.rm=FALSE (grouped)",
  summarise_any_all_df,
  function(d) d |> dplyr::group_by(g) |> dplyr::summarise(a = any(x), al = all(x), .groups = "drop"),
  arrange_by = "g"
)

test_dplyr_both(
  "summarise() any()/all() with na.rm=TRUE drop NA first",
  summarise_any_all_df,
  function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(a = any(x, na.rm = TRUE), al = all(x, na.rm = TRUE), .groups = "drop")
  },
  arrange_by = "g"
)

test_dplyr_both(
  "summarise() any()/all() on an all-NA group: na.rm=TRUE is FALSE/TRUE (empty-vector identity)",
  data.frame(g = c(1, 1), x = c(NA, NA)),
  function(d) dplyr::summarise(d, a = any(x, na.rm = TRUE), al = all(x, na.rm = TRUE))
)

test_dplyr_both(
  "summarise() any()/all() work ungrouped",
  summarise_any_all_df,
  function(d) dplyr::summarise(d, a = any(x), al = all(x))
)

test_dplyr_both(
  "summarise() any()/all() work over comparison sub-expressions",
  data.frame(g = c(1, 1, 2, 2), x = c(1, 5, 2, 2)),
  function(d) d |> dplyr::group_by(g) |> dplyr::summarise(a = any(x > 3), al = all(x > 1), .groups = "drop"),
  arrange_by = "g"
)

test_that("summarise() any()/all() of a non-logical column give dplyr's result (CPU)", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1, 2, 3))
  # base R coerces the number to logical and warns; so must the fallback
  expect_warning(want <- dplyr::summarise(df, a = any(x)), "coercing argument")
  expect_warning(got <- dplyr::summarise(tbl_gpu(df), a = any(x)), "coercing argument")
  expect_equal(tibble::as_tibble(got), tibble::as_tibble(want))
})

# --- median()/n_distinct() as window functions ---

test_dplyr_both(
  "mutate() median() works as a window function (grouped)",
  summarise_na_df,
  function(d) d |> dplyr::group_by(g) |> dplyr::mutate(m = median(x))
)

test_dplyr_both(
  "mutate() median() works as a window function (ungrouped)",
  summarise_na_df,
  function(d) dplyr::mutate(d, m = median(x))
)

test_dplyr_both(
  "mutate() n_distinct() works as a window function (grouped)",
  data.frame(g = c(1, 1, 1, 2, 2), x = c(1, 2, 1, 3, 3)),
  function(d) d |> dplyr::group_by(g) |> dplyr::mutate(nd = dplyr::n_distinct(x))
)

test_dplyr_both(
  "filter() n_distinct() works as a window predicate",
  data.frame(g = c(1, 1, 1, 2, 2), x = c(1, 2, 1, 3, 3)),
  function(d) d |> dplyr::group_by(g) |> dplyr::filter(x == dplyr::n_distinct(x))
)

test_that("mutate() median(x, na.rm=TRUE) falls back (rather than erroring) as a window function", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn")
  for (same in list(expect_same_as_dplyr, expect_same_as_dplyr_lazy)) {
    expect_warning(
      same(summarise_na_df, function(d) {
        d |> dplyr::group_by(g) |> dplyr::mutate(m = median(x, na.rm = TRUE))
      }),
      "fell back to CPU evaluation"
    )
  }
})

# =============================================================================
# `.groups =`: "drop_last" (the default), "keep", "drop", "rowwise", the regroup
# message and chained summarise() calls. The oracle compares group_vars().
#
# dplyr's regroup message depends on the calling environment unless
# `dplyr.summarise.inform` is set, so the message tests set the option.
# =============================================================================

summarise_groups_df <- local({
  base <- expand.grid(a = 1:2, b = 1:2, c = 1:2)
  rbind(data.frame(base, x = 1:8), data.frame(base, x = 1:8 + 100))
})

for (n_keys in 1:3) {
  keys <- c("a", "b", "c")[seq_len(n_keys)]

  test_dplyr_both(
    sprintf("summarise() default .groups (drop_last) matches dplyr: %d group var(s)", n_keys),
    summarise_groups_df,
    function(d) d |> dplyr::group_by(!!!rlang::syms(keys)) |> dplyr::summarise(m = mean(x)),
    arrange_by = keys
  )

  for (groups in c("keep", "drop", "drop_last")) {
    test_dplyr_both(
      sprintf("summarise(.groups = '%s') matches dplyr: %d group var(s)", groups, n_keys),
      summarise_groups_df,
      function(d) {
        d |>
          dplyr::group_by(!!!rlang::syms(keys)) |>
          dplyr::summarise(m = mean(x), .groups = groups)
      },
      arrange_by = keys
    )
  }
}

test_that("summarise() group order after drop_last is the group_by() order minus the last column", {
  skip_if_no_gpu()
  # not alphabetical: drop_last peels the last-supplied column
  gpu_df <- tbl_gpu(summarise_groups_df) |> dplyr::group_by(c, a, b)
  result <- suppressMessages(dplyr::summarise(gpu_df, m = mean(x)))
  expect_equal(result$groups, c("c", "a"))
})

test_that("summarise() regroup message fires only for >1 group vars with .groups unset, like dplyr (option-forced)", {
  skip_if_no_gpu()
  withr::local_options(dplyr.summarise.inform = TRUE)
  gpu_df <- tbl_gpu(summarise_groups_df)

  for (d in list(gpu_df, dplyr::as_tibble(summarise_groups_df))) {
    expect_message(dplyr::group_by(d, a, b) |> dplyr::summarise(m = mean(x)), "regroup")
  }
  expect_no_message(dplyr::group_by(gpu_df, a) |> dplyr::summarise(m = mean(x)))
  for (groups in c("drop_last", "keep", "drop")) {
    expect_no_message(dplyr::group_by(gpu_df, a, b) |> dplyr::summarise(m = mean(x), .groups = groups))
  }
})

test_that("summarise() regroup message is suppressed by dplyr.summarise.inform = FALSE", {
  skip_if_no_gpu()
  withr::local_options(dplyr.summarise.inform = FALSE)
  expect_no_message(
    dplyr::group_by(tbl_gpu(summarise_groups_df), a, b) |> dplyr::summarise(m = mean(x))
  )
})

test_that("summarise(.groups = 'rowwise') on a grouped tbl_gpu collects to dplyr's rowwise_df", {
  skip_if_no_gpu()
  pipeline <- function(d) {
    d |> dplyr::group_by(a, b) |> dplyr::summarise(m = mean(x), .groups = "rowwise")
  }
  got <- pipeline(tbl_gpu(summarise_groups_df))
  expect_true(is_tbl_gpu(got))
  got <- collect(got)
  expect_s3_class(got, "rowwise_df")
  expect_identical(dplyr::group_vars(got), c("a", "b"))
  expect_equal(
    dplyr::arrange(dplyr::ungroup(got), a, b),
    dplyr::arrange(dplyr::ungroup(pipeline(dplyr::as_tibble(summarise_groups_df))), a, b)
  )
})

test_that("summarise(.groups = 'rowwise') on an ungrouped tbl_gpu collects to dplyr's rowwise_df", {
  skip_if_no_gpu()
  pipeline <- function(d) dplyr::summarise(d, m = mean(x), .groups = "rowwise")
  got <- pipeline(tbl_gpu(summarise_groups_df))
  expected <- pipeline(dplyr::as_tibble(summarise_groups_df))
  expect_true(is_tbl_gpu(got))
  expect_identical(class(collect(got)), class(expected))
  expect_equal(collect(got), expected)
})

test_that("summarise(.groups = 'rowwise') runs natively", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  gpu_df <- tbl_gpu(data.frame(g = c(1L, 1L, 2L), c = c(1, 2, 3)))

  expect_no_error(out <- dplyr::summarise(gpu_df, t = sum(c), .groups = "rowwise"))
  expect_true(is_tbl_gpu(out))
  expect_s3_class(collect(out), "rowwise_df")
  expect_no_error(out <- dplyr::summarise(dplyr::group_by(gpu_df, g), t = sum(c), .groups = "rowwise"))
  expect_identical(dplyr::group_vars(out), "g")
  expect_s3_class(collect(out), "rowwise_df")
})

test_that("summarise(.groups = <invalid>) errors when .data is grouped", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(summarise_groups_df) |> dplyr::group_by(a, b)
  expect_error(dplyr::summarise(gpu_df, m = mean(x), .groups = "bogus"), "can't be")
})

test_dplyr_both(
  "summarise(.groups = <invalid>) is a silent no-op on ungrouped .data, as in dplyr",
  summarise_groups_df,
  function(d) dplyr::summarise(d, m = mean(x), .groups = "bogus")
)

test_that("summarise(.by=, .groups=) errors -- both cannot be supplied at once", {
  skip_if_no_gpu()
  expect_error(
    dplyr::summarise(tbl_gpu(summarise_groups_df), m = mean(x), .by = a, .groups = "drop"),
    "both"
  )
})

test_that("summarise(.by=) is always ungrouped, unaffected by .groups semantics: 2 and 3 by-columns", {
  skip_if_no_gpu()
  expect_dplyr_both(summarise_groups_df, function(d) dplyr::summarise(d, m = mean(x), .by = c(a, b)))
  expect_dplyr_both(summarise_groups_df, function(d) dplyr::summarise(d, m = mean(x), .by = c(a, b, c)))
})

test_dplyr_both(
  "chained summarise() peels one more grouping level each time (classic peeling)",
  summarise_groups_df,
  function(d) {
    d |>
      dplyr::group_by(a, b, c) |>
      dplyr::summarise(m = mean(x)) |>
      dplyr::summarise(m2 = sum(m)) |>
      dplyr::summarise(m3 = sum(m2)) |>
      suppressMessages()
  },
  arrange_by = "a"
)

test_that("chained summarise() intermediate group_vars() match dplyr's own peeling exactly", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(summarise_groups_df) |> dplyr::group_by(a, b, c)
  r1 <- suppressMessages(dplyr::summarise(gpu_df, m = mean(x)))
  expect_equal(r1$groups, c("a", "b"))
  r2 <- suppressMessages(dplyr::summarise(r1, m2 = sum(m)))
  expect_equal(r2$groups, "a")
  r3 <- suppressMessages(dplyr::summarise(r2, m3 = sum(m2)))
  expect_equal(r3$groups, character(0))
})

# =============================================================================
# Window calls inside an aggregation: the window runs per group in row order,
# then the aggregation reduces its result (last(cumsum(v)) of 3, 1, 2 is 6)
# =============================================================================

# v is not sorted within a group, so a cumsum() depends on the row order
summarise_window_df <- data.frame(g = c(1, 1, 1, 2, 2), v = c(3, 1, 2, 10, 20))

test_dplyr_both(
  "summarise() last(cumsum(v)) computes the window per-group then reduces (grouped)",
  summarise_window_df,
  function(d) d |> dplyr::group_by(g) |> dplyr::summarise(z = dplyr::last(cumsum(v)), .groups = "drop"),
  arrange_by = "g"
)

test_that("summarise() sum(cumsum(v)) works (grouped and ungrouped)", {
  skip_if_no_gpu()
  expect_dplyr_both(summarise_window_df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::summarise(z = sum(cumsum(v)), .groups = "drop")
  }, arrange_by = "g")
  expect_dplyr_both(summarise_window_df, function(d) dplyr::summarise(d, z = sum(cumsum(v))))
})

test_dplyr_both(
  "summarise() sum(v - lag(v, default = 0)) works (window call nested in arithmetic)",
  summarise_window_df,
  function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(z = sum(v - dplyr::lag(v, default = 0)), .groups = "drop")
  },
  arrange_by = "g"
)

test_dplyr_both(
  "summarise() first(row_number()) works (rank-family window inside an aggregation)",
  summarise_window_df,
  function(d) {
    d |> dplyr::group_by(g) |> dplyr::summarise(z = dplyr::first(dplyr::row_number()), .groups = "drop")
  },
  arrange_by = "g"
)

test_dplyr_both(
  "summarise() mean(cumsum(v) - lag(cumsum(v), default = 0)) works (two window calls sharing a CSE'd subexpression)",
  summarise_window_df,
  function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(z = mean(cumsum(v) - dplyr::lag(cumsum(v), default = 0)), .groups = "drop")
  },
  arrange_by = "g"
)

test_dplyr_both(
  "summarise() window-inside-aggregation combined with an ordinary bare-column aggregation in the same call",
  summarise_window_df,
  function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(z = dplyr::last(cumsum(v)), m = mean(v), .groups = "drop")
  },
  arrange_by = "g"
)

test_dplyr_both(
  "summarise() window-inside-aggregation works with .by=",
  summarise_window_df,
  function(d) dplyr::summarise(d, z = dplyr::last(cumsum(v)), .by = g),
  arrange_by = "z"
)

test_dplyr_native(
  "combining two SEPARATE aggregation calls at the dot level runs on the GPU (#22)",
  summarise_window_df,
  function(d) {
    d |> dplyr::group_by(g) |> dplyr::summarise(z = sum(cumsum(v)) - mean(v), .groups = "drop")
  },
  arrange_by = "g"
)
