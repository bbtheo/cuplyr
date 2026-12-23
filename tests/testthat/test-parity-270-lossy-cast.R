# The `default` of lag()/lead(), the `y` of na_if() and the replacement values of
# replace_when()/replace_values() are cast to the type of `x` as vctrs casts them
# (#272): dplyr runs `vctrs::vec_cast(value, x)`.
#
# A cast that loses information (`0.5` or `3e9` into an integer, `5` into a
# logical, a fractional double column into an integer) is `vctrs_error_cast_lossy`;
# one between incompatible types is `vctrs_error_incompatible_type`; both at the
# verb. A constant or column vctrs always casts (`2` into an integer, a logical
# column into an integer `x`) is computed on the GPU. A column whose cast may be
# lossy (a double column into an integer `x`) gives dplyr's value or error.

use_dplyr("mutate", "filter", "group_by", "lag", "lead", "na_if",
          "replace_when", "replace_values", "if_else", "summarise", "transmute",
          "rowwise", "first")

p272_df <- function() {
  data.frame(g = c(1, 1, 2), i = 1:3, l = c(TRUE, FALSE, TRUE), x = c(1.5, 2, 2.5),
             w = c(1, 5, 3), s = c("a", "b", "c"), stringsAsFactors = FALSE)
}

test_that("a lossy lag()/lead() default is dplyr's error", {
  skip_if_no_gpu()
  df <- p272_df()
  same_error(df, function(d) mutate(d, y = lag(i, default = 0.5)))
  same_error(df, function(d) mutate(d, y = lead(i, default = 0.5)))
  same_error(df, function(d) mutate(d, y = lag(i, default = 0.5), z = lead(i, default = 0.5)))
  same_error(df, function(d) mutate(d, y = lag(l, default = 5)))
  same_error(df, function(d) mutate(d, y = lag(i, default = 3e9)))
  same_error(df, function(d) mutate(d, y = lead(i, n = 2L, default = -0.25)))
})

test_that("a lossy default is dplyr's error on grouped tables, .by, filter() and 0 rows", {
  skip_if_no_gpu()
  df <- p272_df()
  same_error(df, function(d) d |> group_by(g) |> mutate(y = lag(i, default = 0.5)))
  same_error(df, function(d) d |> group_by(g) |> mutate(y = lead(l, default = 2)))
  same_error(df, function(d) mutate(d, y = lag(i, default = 0.5), .by = g))
  same_error(df, function(d) filter(d, lag(i, default = 0.5) > 1L))
  same_error(df[0, ], function(d) mutate(d, y = lag(i, default = 0.5)))
})

test_that("a lag()/lead() default of an incompatible type is dplyr's error", {
  skip_if_no_gpu()
  df <- p272_df()
  same_error(df, function(d) mutate(d, y = lag(s, default = 0)))
  same_error(df, function(d) mutate(d, y = lag(x, default = "a")))
  same_error(df, function(d) mutate(d, y = lead(l, default = "a")))
  same_error(df, function(d) mutate(d, y = lag(i, default = NA_character_)))
  same_error(df, function(d) d |> group_by(g) |> mutate(y = lag(s, default = 0)))
})

test_that("a default vctrs casts without loss stays on the GPU", {
  skip_if_no_gpu()
  df <- p272_df()
  same_native(df, function(d) mutate(d, y = lag(i, default = 2)))
  same_native(df, function(d) mutate(d, y = lag(x, default = 1L)))
  same_native(df, function(d) mutate(d, y = lag(i, default = TRUE)))
  same_native(df, function(d) mutate(d, y = lead(l, default = 1)))
  same_native(df, function(d) mutate(d, y = lag(l, default = 0L)))
  same_native(df, function(d) mutate(d, y = lag(x, default = 0.5)))
  same_native(df, function(d) mutate(d, y = lag(i, default = NA)))
  same_native(df, function(d) mutate(d, y = lag(i, default = NA_real_)))
  same_native(df, function(d) d |> group_by(g) |> mutate(y = lead(i, default = 2)))
  same_native(df, function(d) mutate(d, y = lag(i, default = -2), .by = g))
})

test_that("na_if() with a lossy or incompatible constant `y` is dplyr's error", {
  skip_if_no_gpu()
  df <- p272_df()
  same_error(df, function(d) mutate(d, y = na_if(i, 2.5)))
  same_error(df, function(d) mutate(d, y = na_if(l, 2)))
  same_error(df, function(d) mutate(d, y = na_if(i, 3e9)))
  same_error(df, function(d) mutate(d, y = na_if(i, -2.5)))
  same_error(df, function(d) d |> group_by(g) |> mutate(y = na_if(i, 2.5)))
  same_error(df, function(d) filter(d, !is.na(na_if(i, 2.5))))
})

test_that("na_if() with a column `y` gives dplyr's value or error", {
  skip_if_no_gpu()
  df <- p272_df()
  # a double column into an integer `x`: lossy at rows 1 and 3
  same_error(df, function(d) mutate(d, y = na_if(i, x)))
  # ... and lossless when every value is whole
  same_value(df, function(d) mutate(d, y = na_if(i, w)))
  # an integer column into a logical `x`: 2 and 3 are lossy
  same_error(df, function(d) mutate(d, y = na_if(l, i)))
  same_value(df[0, ], function(d) mutate(d, y = na_if(i, x)))
})

test_that("na_if() with a `y` vctrs casts without loss stays on the GPU", {
  skip_if_no_gpu()
  df <- p272_df()
  same_native(df, function(d) mutate(d, y = na_if(i, 2)))
  same_native(df, function(d) mutate(d, y = na_if(i, -2)))
  same_native(df, function(d) mutate(d, y = na_if(x, 2L)))
  same_native(df, function(d) mutate(d, y = na_if(l, 0)))
  same_native(df, function(d) mutate(d, y = na_if(i, l)))
  same_native(df, function(d) mutate(d, y = na_if(x, i)))
  same_native(df, function(d) mutate(d, y = na_if(i, NA_real_)))
  same_native(df, function(d) d |> group_by(g) |> mutate(y = na_if(i, 2)))
})

test_that("replace_when() with a lossy replacement is dplyr's error", {
  skip_if_no_gpu()
  df <- p272_df()
  same_error(df, function(d) mutate(d, y = replace_when(i, i > 1L ~ 2.5)))
  same_error(df, function(d) mutate(d, y = replace_when(l, i > 1L ~ 5)))
  same_error(df, function(d) mutate(d, y = replace_when(i, i > 1L ~ 2L, i > 2L ~ 0.5)))
  same_error(df, function(d) mutate(d, y = replace_when(i, i > 1L ~ -2.5)))
  same_error(df, function(d) d |> group_by(g) |> mutate(y = replace_when(i, i > 1L ~ 2.5)))
  # a double column: lossy at row 3 (x = 2.5)
  same_error(df, function(d) mutate(d, y = replace_when(i, i > 1L ~ x)))
  # ... lossless when every value is whole
  same_value(df, function(d) mutate(d, y = replace_when(i, i > 1L ~ w)))
})

test_that("replace_values() with a lossy replacement is dplyr's error", {
  skip_if_no_gpu()
  df <- p272_df()
  same_error(df, function(d) mutate(d, y = replace_values(i, 1L ~ 2.5)))
  same_error(df, function(d) mutate(d, y = replace_values(l, TRUE ~ 5)))
  same_error(df, function(d) mutate(d, y = replace_values(i, 1L ~ 2L, 3L ~ 0.5)))
  same_error(df, function(d) mutate(d, y = replace_values(i, 1L ~ x)))
  same_value(df, function(d) mutate(d, y = replace_values(i, 1L ~ w)))
  same_error(df, function(d) mutate(d, y = replace_values(i, 1L ~ 2.5), .by = g))
})

test_that("replace_when()/replace_values() with values vctrs casts without loss stay on the GPU", {
  skip_if_no_gpu()
  df <- p272_df()
  same_native(df, function(d) mutate(d, y = replace_when(i, i > 1L ~ 2)))
  same_native(df, function(d) mutate(d, y = replace_when(i, i > 1L ~ l)))
  same_native(df, function(d) mutate(d, y = replace_when(x, i > 1L ~ i)))
  same_native(df, function(d) mutate(d, y = replace_when(l, i > 1L ~ 0)))
  same_native(df, function(d) mutate(d, y = replace_when(i, i > 1L ~ -2)))
  same_native(df, function(d) mutate(d, y = replace_values(i, 1L ~ -2)))
  same_native(df, function(d) mutate(d, y = replace_values(i, 1L ~ 2)))
  same_native(df, function(d) mutate(d, y = replace_values(l, TRUE ~ 0)))
  same_native(df, function(d) mutate(d, y = replace_values(x, 2 ~ 1L)))
  same_native(df, function(d) d |> group_by(g) |> mutate(y = replace_when(i, i > 1L ~ 2)))
})

test_that("an integer64 `x` keeps dplyr's values", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- p272_df()
  df$i64 <- bit64::as.integer64(c(1, 2, 3))
  # vctrs casts any number into an integer64 (bit64 truncates 0.5 and 2.5):
  # dplyr gives a value, not an error
  same_value(df, function(d) mutate(d, y = lag(i64, default = 0.5)))
  same_value(df, function(d) mutate(d, y = na_if(i64, 2.5)))
  same_value(df, function(d) mutate(d, y = lag(i64, default = 2)))
  # an integer default for an integer64 `x` already runs on the GPU
  same_native(df, function(d) mutate(d, y = lag(i64, default = 2L)))
})

test_that("under cuplyr.fallback = 'error' a lossy cast reports like the other dplyr-error routes", {
  skip_if_no_gpu()
  df <- p272_df()
  withr::local_options(cuplyr.fallback = "error")
  # as for values vctrs can't combine
  ref <- tryCatch(mutate(tbl_gpu(df, lazy = FALSE), y = if_else(x > 1, "a", 1)), error = identity)
  expect_s3_class(ref, "cuplyr_error_fallback")
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(df, lazy = lazy)
    for (run in list(
      function() mutate(g, y = lag(i, default = 0.5)),
      function() mutate(g, y = na_if(i, 2.5)),
      function() mutate(g, y = replace_when(i, i > 1L ~ 2.5)),
      function() mutate(g, y = replace_values(i, 1L ~ 2.5))
    )) {
      expect_error(run(), class = "cuplyr_error_fallback")
    }
  }
})

test_that("a NaN constant (also negated) is cast as vctrs casts it", {
  skip_if_no_gpu()
  df <- data.frame(i = c(0L, 1L, 2L), l = c(TRUE, FALSE, TRUE))
  # vctrs casts NaN into an integer or logical `x` as NA
  same_value(df, function(d) mutate(d, y = replace_values(l, TRUE ~ -NaN), z = is.na(y)))
  same_value(df, function(d) mutate(d, y = replace_when(i, i > 0L ~ -NaN), z = is.na(y)))
  same_value(df, function(d) mutate(d, y = na_if(l, -NaN)))
  same_value(df, function(d) mutate(d, y = lag(i, default = -NaN), z = is.na(y)))
  same_value(df, function(d) mutate(d, y = replace_values(l, TRUE ~ NaN), z = is.na(y)))
})

test_that("a lossy cast is dplyr's error in transmute(), summarise() and on a rowwise table", {
  skip_if_no_gpu()
  df <- p272_df()
  same_error(df, function(d) transmute(d, y = lag(i, default = 0.5)))
  same_error(df, function(d) transmute(d, y = na_if(i, 2.5)))
  same_error(df, function(d) d |> group_by(g) |> summarise(y = na_if(first(i), 2.5)))
  same_error(df, function(d) summarise(d, y = sum(replace_when(i, i > 1L ~ 2.5))))
  same_error(df, function(d) d |> rowwise() |> mutate(y = na_if(i, 2.5)))
  same_error(df, function(d) d |> rowwise() |> mutate(y = replace_values(l, TRUE ~ 5)))
})

test_that("a factor default of lag()/lead() gives dplyr's value or error", {
  skip_if_no_gpu()
  df <- p272_df()
  df$f <- factor(c("a", "b", "a"))
  same_value(df, function(d) mutate(d, y = lag(f, default = "a")))
  same_error(df, function(d) mutate(d, y = lag(f, default = "z")))
  same_value(df, function(d) mutate(d, y = lead(f, default = factor("a"))))
  same_error(df, function(d) mutate(d, y = lag(f, default = factor("z"))))
  same_error(df, function(d) mutate(d, y = lag(i, default = factor("z"))))
  same_value(df, function(d) mutate(d, y = lag(s, default = factor("z"))))
  same_error(df, function(d) mutate(d, y = lag(f, default = 1L)))
})

# --- the fallback reasons --------------------------------------------------------

# The `reason` of every cuplyr_cpu_fallback condition `expr` signals (the
# result is collected so a lazy plan runs).
cast_reasons <- function(expr) {
  reasons <- character()
  # dplyr's own error (the cast cases) is not what is looked at here
  tryCatch(
    withCallingHandlers(
      {
        out <- expr
        if (inherits(out, "tbl_gpu")) collect(out)
      },
      cuplyr_cpu_fallback = function(c) reasons <<- c(reasons, c$reason)
    ),
    error = function(e) NULL
  )
  reasons
}

test_that("value-cast fallbacks name lossy and incompatible casts apart", {
  skip_if_no_gpu()
  df <- data.frame(s = c("a", "b"), i = 1:2, l = c(TRUE, FALSE), f = c(1.5, 2))
  lossy <- cast_reasons(mutate(tbl_gpu(df, lazy = FALSE), y = dplyr::lag(i, default = 1.5)))
  expect_true(any(grepl("without loss", lossy)))
  incompatible <- cast_reasons(mutate(tbl_gpu(df, lazy = FALSE), y = dplyr::lag(s, default = 0)))
  expect_true(any(grepl("has a type vctrs can't cast", incompatible)))
  expect_false(any(grepl("without loss", incompatible)))
  column <- cast_reasons(mutate(tbl_gpu(df, lazy = FALSE), y = na_if(l, i)))
  expect_true(any(grepl("`y` is integer and `x` is logical", column, fixed = TRUE)))
})
