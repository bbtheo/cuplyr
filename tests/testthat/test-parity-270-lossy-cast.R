# Acceptance tests for #272: the `default` of lag()/lead(), the `y` of
# na_if() and the replacement values of replace_when()/replace_values() are
# cast to the type of `x` as vctrs casts them.
#
# Contract (dplyr 1.2.1: R/lead-lag.R shift(), R/na-if.R na_if(),
# R/replace-when.R / R/replace-values.R): each of these values goes through
# `vctrs::vec_cast(value, x)`. A cast that loses information (`0.5` or `3e9`
# into an integer, `5` into a logical, a fractional double column into an
# integer) is vctrs' `vctrs_error_cast_lossy`; a cast between incompatible
# types (a number into a character `x`, a string into a double `x`) is
# `vctrs_error_incompatible_type`. dplyr raises it at the verb, eager or lazy.
# A cast vctrs accepts (`2` into an integer, `1L` into a double, `TRUE` into
# an integer, `1` into a logical, a logical column into an integer `x`) gives
# the value, and cuplyr computes it on the GPU (checked with
# `cuplyr.fallback = "error"`). A column whose cast may or may not be lossy
# (a double column into an integer `x`) gives dplyr's value or error.

for (p272_fn in c("mutate", "filter", "group_by", "lag", "lead", "na_if",
                  "replace_when", "replace_values", "if_else", "summarise", "transmute",
                  "rowwise", "first")) {
  assign(p272_fn, getExportedValue("dplyr", p272_fn))
}
rm(p272_fn)

p272_df <- function() {
  data.frame(g = c(1, 1, 2), i = 1:3, l = c(TRUE, FALSE, TRUE), x = c(1.5, 2, 2.5),
             w = c(1, 5, 3), s = c("a", "b", "c"), stringsAsFactors = FALSE)
}

# Runs `pipeline(x)`; a tbl_gpu result is collected afterwards. Returns the
# value or the error, where the error was raised ("verb" or "collect"), and
# every warning, in order.
p272_run <- function(x, pipeline) {
  warns <- list()
  stage <- "verb"
  value <- tryCatch(
    withCallingHandlers(
      {
        out <- pipeline(x)
        if (inherits(out, "tbl_gpu")) {
          stage <- "collect"
          out <- collect(out)
        }
        out
      },
      warning = function(w) {
        warns[[length(warns) + 1L]] <<- w
        invokeRestart("muffleWarning")
      }
    ),
    error = function(e) e
  )
  list(value = value, stage = stage, warnings = warns)
}

p272_call <- function(e) {
  if (is.null(e$call)) NA_character_ else rlang::format_error_call(e$call)
}

p272_warning_text <- function(ws) {
  vapply(ws, function(w) paste(c(class(w), conditionMessage(w)), collapse = " | "), "")
}

# dplyr on a tibble and cuplyr (eager and lazy) give the same value (types and
# groups included) or the same error (class, message, call, and the parent's
# class, message and call), raised at the verb, and the same warnings. `error`
# says whether dplyr itself errors. `native = TRUE` runs the GPU side under
# `cuplyr.fallback = "error"`: the call must not leave the GPU.
p272_same <- function(df, pipeline, error, native = FALSE) {
  cpu <- p272_run(tibble::as_tibble(df), pipeline)
  expect_identical(inherits(cpu$value, "error"), error,
                   info = if (inherits(cpu$value, "error")) conditionMessage(cpu$value) else "dplyr gave a value")
  for (lazy in c(FALSE, TRUE)) {
    mode <- if (lazy) "lazy" else "eager"
    gpu <- withr::with_options(
      list(cuplyr.fallback = if (native) "error" else "silent"),
      p272_run(tbl_gpu(df, lazy = lazy), pipeline)
    )
    if (error) {
      e <- gpu$value
      expect_true(inherits(e, "error"), info = sprintf("GPU side errors (%s)", mode))
      if (!inherits(e, "error")) next
      c0 <- cpu$value
      expect_identical(gpu$stage, "verb", info = sprintf("error raised at the verb (%s)", mode))
      expect_identical(class(e), class(c0), info = sprintf("error class (%s): %s", mode, conditionMessage(e)))
      expect_identical(conditionMessage(e), conditionMessage(c0), info = sprintf("error message (%s)", mode))
      expect_identical(p272_call(e), p272_call(c0), info = sprintf("error call (%s)", mode))
      expect_identical(class(e$parent), class(c0$parent), info = sprintf("parent class (%s)", mode))
      if (!is.null(c0$parent) && !is.null(e$parent)) {
        expect_identical(conditionMessage(e$parent), conditionMessage(c0$parent),
                         info = sprintf("parent message (%s)", mode))
        expect_identical(p272_call(e$parent), p272_call(c0$parent), info = sprintf("parent call (%s)", mode))
      }
    } else {
      expect_false(inherits(gpu$value, "error"),
                   info = sprintf("GPU side (%s) errors: %s", mode,
                                  if (inherits(gpu$value, "error")) conditionMessage(gpu$value) else ""))
      if (inherits(gpu$value, "error")) next
      expect_identical(dplyr::group_vars(gpu$value), dplyr::group_vars(cpu$value),
                       info = sprintf("group vars (%s)", mode))
      expect_equal(dplyr::ungroup(tibble::as_tibble(gpu$value)),
                   dplyr::ungroup(tibble::as_tibble(cpu$value)),
                   info = sprintf("value (%s)", mode))
      expect_identical(lapply(gpu$value, class), lapply(cpu$value, class),
                       info = sprintf("column classes (%s)", mode))
    }
    expect_identical(p272_warning_text(gpu$warnings), p272_warning_text(cpu$warnings),
                     info = sprintf("warnings (%s)", mode))
  }
  invisible(cpu)
}

test_that("a lossy lag()/lead() default is dplyr's error", {
  skip_if_no_gpu()
  df <- p272_df()
  p272_same(df, function(d) mutate(d, y = lag(i, default = 0.5)), error = TRUE)
  p272_same(df, function(d) mutate(d, y = lead(i, default = 0.5)), error = TRUE)
  p272_same(df, function(d) mutate(d, y = lag(i, default = 0.5), z = lead(i, default = 0.5)), error = TRUE)
  p272_same(df, function(d) mutate(d, y = lag(l, default = 5)), error = TRUE)
  p272_same(df, function(d) mutate(d, y = lag(i, default = 3e9)), error = TRUE)
  p272_same(df, function(d) mutate(d, y = lead(i, n = 2L, default = -0.25)), error = TRUE)
})

test_that("a lossy default is dplyr's error on grouped tables, .by, filter() and 0 rows", {
  skip_if_no_gpu()
  df <- p272_df()
  p272_same(df, function(d) d |> group_by(g) |> mutate(y = lag(i, default = 0.5)), error = TRUE)
  p272_same(df, function(d) d |> group_by(g) |> mutate(y = lead(l, default = 2)), error = TRUE)
  p272_same(df, function(d) mutate(d, y = lag(i, default = 0.5), .by = g), error = TRUE)
  p272_same(df, function(d) filter(d, lag(i, default = 0.5) > 1L), error = TRUE)
  p272_same(df[0, ], function(d) mutate(d, y = lag(i, default = 0.5)), error = TRUE)
})

test_that("a lag()/lead() default of an incompatible type is dplyr's error", {
  skip_if_no_gpu()
  df <- p272_df()
  p272_same(df, function(d) mutate(d, y = lag(s, default = 0)), error = TRUE)
  p272_same(df, function(d) mutate(d, y = lag(x, default = "a")), error = TRUE)
  p272_same(df, function(d) mutate(d, y = lead(l, default = "a")), error = TRUE)
  p272_same(df, function(d) mutate(d, y = lag(i, default = NA_character_)), error = TRUE)
  p272_same(df, function(d) d |> group_by(g) |> mutate(y = lag(s, default = 0)), error = TRUE)
})

test_that("a default vctrs casts without loss stays on the GPU", {
  skip_if_no_gpu()
  df <- p272_df()
  p272_same(df, function(d) mutate(d, y = lag(i, default = 2)), error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = lag(x, default = 1L)), error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = lag(i, default = TRUE)), error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = lead(l, default = 1)), error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = lag(l, default = 0L)), error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = lag(x, default = 0.5)), error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = lag(i, default = NA)), error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = lag(i, default = NA_real_)), error = FALSE, native = TRUE)
  p272_same(df, function(d) d |> group_by(g) |> mutate(y = lead(i, default = 2)),
            error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = lag(i, default = -2), .by = g), error = FALSE, native = TRUE)
})

test_that("na_if() with a lossy or incompatible constant `y` is dplyr's error", {
  skip_if_no_gpu()
  df <- p272_df()
  p272_same(df, function(d) mutate(d, y = na_if(i, 2.5)), error = TRUE)
  p272_same(df, function(d) mutate(d, y = na_if(l, 2)), error = TRUE)
  p272_same(df, function(d) mutate(d, y = na_if(i, 3e9)), error = TRUE)
  p272_same(df, function(d) mutate(d, y = na_if(i, -2.5)), error = TRUE)
  p272_same(df, function(d) d |> group_by(g) |> mutate(y = na_if(i, 2.5)), error = TRUE)
  p272_same(df, function(d) filter(d, !is.na(na_if(i, 2.5))), error = TRUE)
})

test_that("na_if() with a column `y` gives dplyr's value or error", {
  skip_if_no_gpu()
  df <- p272_df()
  # a double column into an integer `x`: lossy at rows 1 and 3
  p272_same(df, function(d) mutate(d, y = na_if(i, x)), error = TRUE)
  # ... and lossless when every value is whole
  p272_same(df, function(d) mutate(d, y = na_if(i, w)), error = FALSE)
  # an integer column into a logical `x`: 2 and 3 are lossy
  p272_same(df, function(d) mutate(d, y = na_if(l, i)), error = TRUE)
  p272_same(df[0, ], function(d) mutate(d, y = na_if(i, x)), error = FALSE)
})

test_that("na_if() with a `y` vctrs casts without loss stays on the GPU", {
  skip_if_no_gpu()
  df <- p272_df()
  p272_same(df, function(d) mutate(d, y = na_if(i, 2)), error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = na_if(i, -2)), error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = na_if(x, 2L)), error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = na_if(l, 0)), error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = na_if(i, l)), error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = na_if(x, i)), error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = na_if(i, NA_real_)), error = FALSE, native = TRUE)
  p272_same(df, function(d) d |> group_by(g) |> mutate(y = na_if(i, 2)), error = FALSE, native = TRUE)
})

test_that("replace_when() with a lossy replacement is dplyr's error", {
  skip_if_no_gpu()
  df <- p272_df()
  p272_same(df, function(d) mutate(d, y = replace_when(i, i > 1L ~ 2.5)), error = TRUE)
  p272_same(df, function(d) mutate(d, y = replace_when(l, i > 1L ~ 5)), error = TRUE)
  p272_same(df, function(d) mutate(d, y = replace_when(i, i > 1L ~ 2L, i > 2L ~ 0.5)), error = TRUE)
  p272_same(df, function(d) mutate(d, y = replace_when(i, i > 1L ~ -2.5)), error = TRUE)
  p272_same(df, function(d) d |> group_by(g) |> mutate(y = replace_when(i, i > 1L ~ 2.5)), error = TRUE)
  # a double column: lossy at row 3 (x = 2.5)
  p272_same(df, function(d) mutate(d, y = replace_when(i, i > 1L ~ x)), error = TRUE)
  # ... lossless when every value is whole
  p272_same(df, function(d) mutate(d, y = replace_when(i, i > 1L ~ w)), error = FALSE)
})

test_that("replace_values() with a lossy replacement is dplyr's error", {
  skip_if_no_gpu()
  df <- p272_df()
  p272_same(df, function(d) mutate(d, y = replace_values(i, 1L ~ 2.5)), error = TRUE)
  p272_same(df, function(d) mutate(d, y = replace_values(l, TRUE ~ 5)), error = TRUE)
  p272_same(df, function(d) mutate(d, y = replace_values(i, 1L ~ 2L, 3L ~ 0.5)), error = TRUE)
  p272_same(df, function(d) mutate(d, y = replace_values(i, 1L ~ x)), error = TRUE)
  p272_same(df, function(d) mutate(d, y = replace_values(i, 1L ~ w)), error = FALSE)
  p272_same(df, function(d) mutate(d, y = replace_values(i, 1L ~ 2.5), .by = g), error = TRUE)
})

test_that("replace_when()/replace_values() with values vctrs casts without loss stay on the GPU", {
  skip_if_no_gpu()
  df <- p272_df()
  p272_same(df, function(d) mutate(d, y = replace_when(i, i > 1L ~ 2)), error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = replace_when(i, i > 1L ~ l)), error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = replace_when(x, i > 1L ~ i)), error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = replace_when(l, i > 1L ~ 0)), error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = replace_when(i, i > 1L ~ -2)), error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = replace_values(i, 1L ~ -2)), error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = replace_values(i, 1L ~ 2)), error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = replace_values(l, TRUE ~ 0)), error = FALSE, native = TRUE)
  p272_same(df, function(d) mutate(d, y = replace_values(x, 2 ~ 1L)), error = FALSE, native = TRUE)
  p272_same(df, function(d) d |> group_by(g) |> mutate(y = replace_when(i, i > 1L ~ 2)),
            error = FALSE, native = TRUE)
})

test_that("an integer64 `x` keeps dplyr's values", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- p272_df()
  df$i64 <- bit64::as.integer64(c(1, 2, 3))
  # vctrs casts any number into an integer64 (bit64 truncates 0.5 and 2.5):
  # dplyr gives a value, not an error
  p272_same(df, function(d) mutate(d, y = lag(i64, default = 0.5)), error = FALSE)
  p272_same(df, function(d) mutate(d, y = na_if(i64, 2.5)), error = FALSE)
  p272_same(df, function(d) mutate(d, y = lag(i64, default = 2)), error = FALSE)
  # an integer default for an integer64 `x` already runs on the GPU
  p272_same(df, function(d) mutate(d, y = lag(i64, default = 2L)), error = FALSE, native = TRUE)
})

test_that("under cuplyr.fallback = 'error' a lossy cast reports like the other dplyr-error routes", {
  skip_if_no_gpu()
  df <- p272_df()
  withr::local_options(cuplyr.fallback = "error")
  # the route #140 set up for values vctrs can't combine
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
  p272_same(df, function(d) mutate(d, y = replace_values(l, TRUE ~ -NaN), z = is.na(y)), error = FALSE)
  p272_same(df, function(d) mutate(d, y = replace_when(i, i > 0L ~ -NaN), z = is.na(y)), error = FALSE)
  p272_same(df, function(d) mutate(d, y = na_if(l, -NaN)), error = FALSE)
  p272_same(df, function(d) mutate(d, y = lag(i, default = -NaN), z = is.na(y)), error = FALSE)
  p272_same(df, function(d) mutate(d, y = replace_values(l, TRUE ~ NaN), z = is.na(y)), error = FALSE)
})

test_that("a lossy cast is dplyr's error in transmute(), summarise() and on a rowwise table", {
  skip_if_no_gpu()
  df <- p272_df()
  p272_same(df, function(d) transmute(d, y = lag(i, default = 0.5)), error = TRUE)
  p272_same(df, function(d) transmute(d, y = na_if(i, 2.5)), error = TRUE)
  p272_same(df, function(d) d |> group_by(g) |> summarise(y = na_if(first(i), 2.5)), error = TRUE)
  p272_same(df, function(d) summarise(d, y = sum(replace_when(i, i > 1L ~ 2.5))), error = TRUE)
  p272_same(df, function(d) d |> rowwise() |> mutate(y = na_if(i, 2.5)), error = TRUE)
  p272_same(df, function(d) d |> rowwise() |> mutate(y = replace_values(l, TRUE ~ 5)), error = TRUE)
})

test_that("a factor default of lag()/lead() gives dplyr's value or error", {
  skip_if_no_gpu()
  df <- p272_df()
  df$f <- factor(c("a", "b", "a"))
  p272_same(df, function(d) mutate(d, y = lag(f, default = "a")), error = FALSE)
  p272_same(df, function(d) mutate(d, y = lag(f, default = "z")), error = TRUE)
  p272_same(df, function(d) mutate(d, y = lead(f, default = factor("a"))), error = FALSE)
  p272_same(df, function(d) mutate(d, y = lag(f, default = factor("z"))), error = TRUE)
  p272_same(df, function(d) mutate(d, y = lag(i, default = factor("z"))), error = TRUE)
  p272_same(df, function(d) mutate(d, y = lag(s, default = factor("z"))), error = FALSE)
  p272_same(df, function(d) mutate(d, y = lag(f, default = 1L)), error = TRUE)
})
