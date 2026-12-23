# summarise(): the basic aggregations, expressions inside an aggregation, result
# structure, CPU fallback and NA group keys. test-dplyr-summarise.R has the NA
# rules, the other aggregation functions and `.groups =`.

# =============================================================================
# Basic aggregations, ungrouped and grouped
# =============================================================================

for (case in list(
  list("sum()", c(1, 2, 3, 4, 5), function(d) dplyr::summarise(d, total = sum(x))),
  list("mean()", c(2, 4, 6, 8, 10), function(d) dplyr::summarise(d, avg = mean(x))),
  list("min()", c(5, 2, 8, 1, 9), function(d) dplyr::summarise(d, minimum = min(x))),
  list("max()", c(5, 2, 8, 1, 9), function(d) dplyr::summarise(d, maximum = max(x))),
  list("multiple aggregations", c(1, 2, 3, 4, 5), function(d) {
    dplyr::summarise(d, total = sum(x), avg = mean(x), min_val = min(x), max_val = max(x))
  })
)) {
  test_dplyr_both(paste("summarise() with", case[[1]], "works ungrouped"),
                  data.frame(x = case[[2]]), case[[3]])
}

test_dplyr_both("summarise() with n() works ungrouped", mtcars,
                function(d) dplyr::summarise(d, count = n()))

test_that("eager summarise result has no pending lazy ops", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.exec_mode = "eager")
  out <- tbl_gpu(data.frame(x = 1:5)) |> dplyr::summarise(total = sum(x))
  expect_null(out$lazy_ops)
  expect_false(has_pending_ops(out))
})

test_dplyr_both(
  "summarise() then arrange() matches dplyr in eager and lazy modes",
  mtcars,
  function(d) {
    d |>
      dplyr::group_by(cyl) |>
      dplyr::summarise(total_hp = sum(hp), avg_mpg = mean(mpg)) |>
      dplyr::arrange(cyl)
  }
)

# cudf's groupby count is INT32 grouped; the ungrouped scalar column is built as INT32
test_that("summarise(n = n()) declares a schema type matching the actual GPU column type", {
  skip_if_no_gpu()
  df <- data.frame(g = rep(1:2, 5), x = 1:10)

  for (lazy in c(FALSE, TRUE)) {
    tbl <- tbl_gpu(df, lazy = lazy)
    for (input in list(tbl, dplyr::group_by(tbl, g))) {
      info <- sprintf("lazy = %s, groups = '%s'", lazy, paste(input$groups, collapse = ""))
      res <- compute(dplyr::summarise(input, count = n()))
      idx <- match("count", res$schema$names)
      expect_equal(unname(res$schema$types[idx]), "INT32", info = info)
      expect_equal(unname(gpu_col_types(res$ptr)[idx]), "int", info = info)
      expect_type(collect(res)$count, "integer")
    }
  }
})

test_that("summarise(n = n()) matches dplyr's integer type exactly, ungrouped and grouped", {
  skip_if_no_gpu()
  df <- data.frame(g = rep(1:2, 5), x = 1:10)
  expect_dplyr_both(df, function(d) dplyr::summarise(d, count = dplyr::n()))
  expect_dplyr_both(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::summarise(count = dplyr::n(), .groups = "drop")
  }, arrange_by = "g")
})

# grouped by cyl
grouped_cases <- list(
  "single group" = function(d) dplyr::summarise(d, avg_mpg = mean(mpg)),
  "n() grouped" = function(d) dplyr::summarise(d, count = n()),
  "sum() grouped" = function(d) dplyr::summarise(d, total_hp = sum(hp)),
  "min() and max() grouped" = function(d) {
    dplyr::summarise(d, min_mpg = min(mpg), max_mpg = max(mpg))
  },
  "multiple aggregations grouped" = function(d) {
    dplyr::summarise(d, avg_mpg = mean(mpg), total_hp = sum(hp), count = n())
  },
  "sd() and var() grouped" = function(d) dplyr::summarise(d, sd_mpg = sd(mpg), var_hp = var(hp)),
  "comparison expression sum(col != value)" = function(d) dplyr::summarise(d, not_auto = sum(am != 0)),
  "comparison expression sum(col > value)" = function(d) dplyr::summarise(d, high_mpg = sum(mpg > 20)),
  "mean of comparison expression" = function(d) dplyr::summarise(d, pct_auto = mean(am == 1)),
  "arithmetic expression" = function(d) dplyr::summarise(d, avg_hp_per_cyl = mean(hp / cyl)),
  "min/max of arithmetic expressions" = function(d) {
    dplyr::summarise(d, min_hp_wt = min(hp / wt), max_mpg_10 = max(mpg * 10))
  }
)
for (nm in names(grouped_cases)) {
  test_dplyr_both(paste("summarise() with", nm, "works"), mtcars,
                  function(d) grouped_cases[[nm]](dplyr::group_by(d, cyl)), arrange_by = "cyl")
}

test_dplyr_both(
  "summarise() with multiple groups works",
  mtcars,
  function(d) d |> dplyr::group_by(cyl, gear) |> dplyr::summarise(avg_mpg = mean(mpg)),
  arrange_by = c("cyl", "gear")
)

test_dplyr_both(
  "summarise() with multiple expression aggregations works",
  mtcars,
  function(d) {
    d |>
      dplyr::group_by(vs) |>
      dplyr::summarise(count = n(), min_am = min(am), n_carb_4 = sum(carb == 4))
  },
  arrange_by = "vs"
)

test_dplyr_both(
  "summarise() with n(), max of expression, and sum of comparison works",
  mtcars,
  function(d) {
    d |>
      dplyr::group_by(vs) |>
      dplyr::summarise(n = n(), max_am_100 = max(am * 100), n_carb_4 = sum(carb == 4))
  },
  arrange_by = "vs"
)

test_dplyr_both(
  "summarise() with comparison expression sum(col == value) works",
  mtcars,
  function(d) d |> dplyr::group_by(vs) |> dplyr::summarise(n_carb_4 = sum(carb == 4)),
  arrange_by = "vs"
)

test_dplyr_both("summarise() ungrouped with expression works", mtcars,
                function(d) dplyr::summarise(d, n_6cyl = sum(cyl == 6)))

test_dplyr_both(
  "summarise() with column-to-column comparison works",
  data.frame(
    group = rep(c("A", "B"), each = 5),
    x = c(1, 2, 3, 4, 5, 5, 4, 3, 2, 1),
    y = c(2, 2, 3, 3, 4, 4, 4, 4, 4, 4)
  ),
  function(d) d |> dplyr::group_by(group) |> dplyr::summarise(x_lt_y = sum(x < y)),
  arrange_by = "group"
)

# --- namespaced calls and expression arguments, ungrouped and grouped ---

ungrouped_and_grouped_cases <- list(
  "sd()" = function(d) dplyr::summarise(d, sd_mpg = sd(mpg)),
  "var()" = function(d) dplyr::summarise(d, var_mpg = var(mpg)),
  "dplyr::n() (namespaced call)" = function(d) dplyr::summarise(d, count = dplyr::n()),
  "stats::sd() (namespaced call)" = function(d) dplyr::summarise(d, sd_mpg = stats::sd(mpg)),
  "a compound logical sub-expression (sum(x > 3 & y < 2))" = function(d) {
    dplyr::summarise(d, high_carb_light = sum(carb > 3 & wt < 4))
  },
  "a math-function sub-expression (mean(sqrt(x)))" = function(d) {
    dplyr::summarise(d, mean_sqrt_hp = mean(sqrt(hp)))
  },
  "a modulo comparison sub-expression (sum(x %% 2 == 0))" = function(d) {
    dplyr::summarise(d, even_carb = sum(carb %% 2 == 0))
  },
  "a column-vs-column arithmetic sub-expression (mean(x / y))" = function(d) {
    dplyr::summarise(d, power_weight = mean(hp / wt))
  }
)
for (nm in names(ungrouped_and_grouped_cases)) {
  test_dplyr_both(paste("summarise() accepts", nm, "ungrouped"), mtcars,
                  ungrouped_and_grouped_cases[[nm]])
  test_dplyr_both(paste("summarise() accepts", nm, "grouped"), mtcars,
                  function(d) ungrouped_and_grouped_cases[[nm]](dplyr::group_by(d, cyl)),
                  arrange_by = "cyl")
}

test_dplyr_both(
  "lazy summarise() with sum() of a comparison expression matches dplyr (temp-column path)",
  mtcars,
  function(d) {
    d |>
      dplyr::filter(mpg > 0) |>
      dplyr::group_by(cyl) |>
      dplyr::summarise(high_carb = sum(carb > 3), .groups = "drop")
  },
  arrange_by = "cyl"
)

test_that("lazy summarise() temp-column path stays in the plan; an integer sum() breaks it", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn", cuplyr.plan_break = "warn")
  gpu_df <- tbl_gpu(transform(mtcars, ic = as.integer(carb)), lazy = TRUE) |>
    dplyr::filter(mpg > 0) |>
    dplyr::group_by(cyl)

  expect_no_warning(result <- gpu_df |> dplyr::summarise(m = mean(carb * 2)) |> collect())
  expect_equal(nrow(result), 3)

  # an integer sum() has a data-dependent result type: it runs at the verb
  expect_warning(
    result <- gpu_df |> dplyr::summarise(high_carb = sum(ic + 1L)) |> collect(),
    class = "cuplyr_warning_plan_break"
  )
  expect_equal(nrow(result), 3)
})

# =============================================================================
# CPU fallback and errors
# =============================================================================

test_that("summarise() falls back for an unsupported reducer function", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn")
  expect_warning(
    result <- dplyr::summarise(tbl_gpu(mtcars), result = cor(mpg, wt)) |> collect(),
    "fell back to CPU evaluation"
  )
  expect_equal(result$result, cor(mtcars$mpg, mtcars$wt))
})

test_that("summarise() falls back for an unparseable or non-scalar dot, and the error is dplyr's own", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn")
  gpu_df <- tbl_gpu(mtcars)
  expect_warning(
    expect_error(dplyr::summarise(gpu_df, x = sum(paste0(carb))), "invalid 'type' \\(character\\)"),
    "fell back to CPU evaluation"
  )
  expect_warning(
    expect_error(dplyr::summarise(gpu_df, result = mpg + 1), "must be size 1"),
    "fell back to CPU evaluation"
  )
})

test_that("summarise() errors on non-existent column", {
  skip_if_no_gpu()
  expect_error(dplyr::summarise(tbl_gpu(mtcars), avg = mean(nonexistent)), "not found")
})

# =============================================================================
# Unnamed expressions
# =============================================================================

test_that("summarise() warns and auto-names an unnamed aggregation", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    expect_warning(
      result <- dplyr::summarise(tbl_gpu(mtcars, lazy = lazy), mean(mpg)),
      "Unnamed summarise expression 'mean\\(mpg\\)' will use expression as column name"
    )
    expect_equal(collect(result)[["mean(mpg)"]], mean(mtcars$mpg))
  }
  expect_warning(
    summarise(tbl_gpu(data.frame(x = 1:3)), sum(x)),
    "will use expression as column name"
  )
})

test_that("summarise(): unnamed splice that falls back does not warn", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1, 2, 3))
  expect_no_warning(
    out <- collect(summarise(tbl_gpu(df), tibble::tibble(y = sum(x) * 2, z = 3)))
  )
  expect_equal(out$y, 12)
  expect_equal(out$z, 3)
})

test_that("nested reducer inside another window of the argument matches dplyr", {
  skip_if_no_gpu()
  df <- data.frame(g = c(1, 1, 2, 2, 2), n = c(1L, 2L, 3L, 4L, 5L))
  for (pipe in list(
    function(d) d |> summarise(a = sum(dplyr::consecutive_id(mean(n)))),
    function(d) d |> summarise(a = sum(cumsum(mean(n)))),
    function(d) d |> summarise(a = sum(dplyr::percent_rank(mean(n)))),
    function(d) d |> summarise(a = sum(n - sum(mean(n))))
  )) {
    expect_dplyr_both(df, pipe)
  }
})

# =============================================================================
# Result structure
# =============================================================================

test_that("summarise() returns an ungrouped result on the GPU, which collects to a data frame", {
  skip_if_no_gpu()
  result <- tbl_gpu(mtcars) |> dplyr::group_by(cyl) |> dplyr::summarise(avg = mean(mpg))
  expect_equal(dplyr::group_vars(result), character(0))
  expect_data_on_gpu(result)
  expect_s3_class(collect(result), "data.frame")
})

test_that("summarise() with no expressions returns a 1 x 0 table, like dplyr", {
  skip_if_no_gpu()
  res <- dplyr::summarise(tbl_gpu(mtcars))
  expect_identical(dim(res), c(1L, 0L))
  expect_identical(collect(res), dplyr::summarise(mtcars))
})

test_dplyr_both(
  "summarize() is alias for summarise()",
  mtcars,
  function(d) d |> dplyr::group_by(cyl) |> dplyr::summarize(avg = mean(mpg)),
  arrange_by = "cyl"
)

# =============================================================================
# After other verbs, and on more rows
# =============================================================================

test_dplyr_both(
  "filter() then summarise() works",
  mtcars,
  function(d) {
    d |> dplyr::filter(mpg > 20) |> dplyr::group_by(cyl) |> dplyr::summarise(avg_hp = mean(hp))
  },
  arrange_by = "cyl"
)

test_dplyr_both(
  "mutate() then summarise() works",
  mtcars,
  function(d) {
    d |>
      dplyr::mutate(hp_per_cyl = hp / cyl) |>
      dplyr::group_by(cyl) |>
      dplyr::summarise(avg_hpc = mean(hp_per_cyl))
  },
  arrange_by = "cyl"
)

test_dplyr_both(
  "select() then summarise() works",
  mtcars,
  function(d) {
    d |> dplyr::select(cyl, mpg, hp) |> dplyr::group_by(cyl) |> dplyr::summarise(avg_mpg = mean(mpg))
  },
  arrange_by = "cyl"
)

test_that("summarise() works with large datasets", {
  skip_if_no_gpu()
  skip_if_insufficient_gpu_memory(200 * 1024 * 1024)
  n <- 100000
  df <- data.frame(group = rep(1:100, each = n / 100), value = rnorm(n))
  expect_dplyr_both(df, function(d) {
    d |> dplyr::group_by(group) |> dplyr::summarise(avg = mean(value))
  }, arrange_by = "group")
})

# =============================================================================
# NA group keys and .drop = FALSE
# =============================================================================

# cudf's groupby drops the rows whose key is null by default (null_policy::EXCLUDE)
test_dplyr_both(
  "summarise() keeps an NA group key as its own group (not dropped)",
  data.frame(g = c(1, NA, NA, 2, NA), x = c(1, 2, 3, 4, 5)),
  function(d) d |> dplyr::group_by(g) |> dplyr::summarise(n = dplyr::n(), .groups = "drop"),
  arrange_by = "g"
)

drop_false_df <- data.frame(
  f = factor(c("a", "a", "c", "a"), levels = c("a", "b", "c")),
  g = factor(c("x", "y", "x", "x"), levels = c("x", "y", "z")),
  v = 1:4
)

test_that("zero-dots .drop = FALSE summarise after pending lazy ops matches dplyr", {
  skip_if_no_gpu()
  pipeline <- function(d) {
    d |> dplyr::filter(v > 1) |> dplyr::group_by(f, g, .drop = FALSE) |>
      dplyr::summarise(.groups = "drop_last")
  }
  expected <- pipeline(drop_false_df)
  for (lazy in c(FALSE, TRUE)) {
    got <- collect(pipeline(tbl_gpu(drop_false_df, lazy = lazy)))
    expect_equal(as.data.frame(got), as.data.frame(expected), ignore_attr = TRUE)
  }
})

test_that("a lazy .drop = FALSE summarise/count with pending ops gives no fallback notice", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  lz <- tbl_gpu(drop_false_df, lazy = TRUE) |> dplyr::filter(v > 1) |> dplyr::group_by(f, .drop = FALSE)
  expect_no_error(collect(dplyr::count(lz)))
  expect_no_error(collect(dplyr::summarise(lz)))
})

test_that("zero-dots .drop = FALSE result is ungrouped (drop = TRUE) with .groups = 'drop'", {
  skip_if_no_gpu()
  res <- tbl_gpu(drop_false_df) |> dplyr::group_by(f, .drop = FALSE) |> dplyr::summarise()
  expect_equal(nrow(collect(res)), 3L)
  expect_true(isTRUE(res$group_drop))
})

# =============================================================================
# The ungrouped path builds one constant group key per call: every aggregation
# kind, NA handling, one row and zero rows
# =============================================================================

ungrouped_df <- function(n = 5000L, seed = 614L) {
  set.seed(seed)
  data.frame(
    x = c(runif(n - 3L), NA, 0.5, -1),
    i = c(sample.int(1000L, n - 1L, TRUE), NA),
    l = sample(c(TRUE, FALSE, NA), n, TRUE),
    s = sample(c(letters, NA), n, TRUE)
  )
}

test_dplyr_native(
  "ungrouped summarise() with many aggregations of every kind matches dplyr",
  ungrouped_df(),
  function(t) {
    dplyr::summarise(t,
      n = dplyr::n(),
      sx = sum(x), sxr = sum(x, na.rm = TRUE), mx = mean(x, na.rm = TRUE),
      mn = min(i, na.rm = TRUE), mxi = max(i, na.rm = TRUE), si = sum(i, na.rm = TRUE),
      sd = sd(x, na.rm = TRUE), v = var(x, na.rm = TRUE),
      med = median(x, na.rm = TRUE), q = quantile(x, 0.25, na.rm = TRUE, names = FALSE),
      a = any(l), al = all(l, na.rm = TRUE),
      nd = dplyr::n_distinct(s), f = dplyr::first(s), la = dplyr::last(x)
    )
  }
)

test_that("ungrouped summarise() NA propagation and identities without na.rm", {
  skip_if_no_gpu()
  expect_dplyr_native(ungrouped_df(), function(t) {
    dplyr::summarise(t, sx = sum(x), mi = min(i), ma = max(x), me = mean(i),
                     a = any(l), al = all(l), med = median(x))
  })
  all_na <- data.frame(x = c(NA_real_, NA_real_), i = c(NA_integer_, NA_integer_))
  expect_dplyr_native(all_na, function(t) {
    dplyr::summarise(t, sx = sum(x, na.rm = TRUE), mx = mean(x, na.rm = TRUE),
                     si = sum(i, na.rm = TRUE), n = dplyr::n(), s2 = sum(x))
  })
})

test_that("ungrouped summarise() on one row and on zero rows", {
  skip_if_no_gpu()
  expect_dplyr_native(ungrouped_df()[2, ], function(t) {
    dplyr::summarise(t, n = dplyr::n(), sx = sum(x), sd = sd(x), med = median(x),
                     q = quantile(x, 0.5, names = FALSE), mi = min(i), a = any(l, na.rm = TRUE))
  })
  expect_dplyr_native(ungrouped_df()[0, ], function(t) {
    dplyr::summarise(t, n = dplyr::n(), sx = sum(x), si = sum(i), a = any(l), al = all(l))
  })
})

test_dplyr_both(
  "ungrouped summarise() over expressions and after a lazy filter",
  ungrouped_df(),
  function(t) {
    t |>
      dplyr::filter(!is.na(i), i > 10L) |>
      dplyr::summarise(n = dplyr::n(), big = sum(x > 0.5, na.rm = TRUE),
                       m = mean(x * 2, na.rm = TRUE), s = sum(i * 2L),
                       q = quantile(i, 0.9, names = FALSE))
  }
)
