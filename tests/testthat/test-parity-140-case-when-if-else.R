# Acceptance tests for #140 (and #215): case_when() with a one-value (size-1)
# condition, and if_else()/case_when()/coalesce() with values whose types can't
# be combined, give dplyr's value, warning and error, eager and lazy.
#
# Contract (dplyr 1.2.1, R/case-when.R case_when() / case_when_size_common();
# R/if-else.R if_else() -> vctrs::vec_if_else()):
# - A bare `NA` condition is a logical NA: it never matches.
# - When EVERY condition has size 1 and some value has a different size,
#   dplyr warns (`lifecycle_warning_deprecated`, "Calling `case_when()` with
#   size 1 LHS inputs and size >1 RHS inputs was deprecated in dplyr 1.2.0.")
#   and recycles. When every condition and every value has size 1 the result
#   has size 1 (no warning); one condition of the column's size is enough for
#   no warning either.
# - A condition that is not logical is dplyr's error.
# - Values whose types vctrs can't combine (character with a number, ...) are
#   vctrs' `vctrs_error_incompatible_type`, with dplyr's message and call.
# - (#215) A filter() condition that is all-missing but logical (`NA`,
#   `if_else(l, NA, NA)`, `case_when(l ~ NA)`) keeps no row.
# Valid inputs stay on the GPU (checked with `cuplyr.fallback = "error"`).

for (p140_fn in c("case_when", "if_else", "coalesce")) {
  assign(p140_fn, getExportedValue("dplyr", p140_fn))
}
rm(p140_fn)

p140_df <- function() {
  data.frame(
    g = c(1, 1, 2),
    x = c(3, 0, 2),
    y = 4:6,
    a = c("a", "b", "c"),
    l = c(TRUE, FALSE, NA),
    stringsAsFactors = FALSE
  )
}

# Runs `pipeline(x)` (collecting a tbl_gpu result) and returns its value (or
# the error it raised) and every warning it signalled, in order.
p140_run <- function(x, pipeline) {
  warns <- list()
  value <- tryCatch(
    withCallingHandlers(
      {
        out <- pipeline(x)
        if (inherits(out, "tbl_gpu")) out <- collect(out)
        out
      },
      warning = function(w) {
        warns[[length(warns) + 1L]] <<- w
        invokeRestart("muffleWarning")
      }
    ),
    error = function(e) e
  )
  list(value = value, warnings = warns)
}

p140_call <- function(e) {
  call <- e$call
  if (is.null(call)) NA_character_ else rlang::format_error_call(call)
}

p140_warning_text <- function(ws) {
  vapply(ws, function(w) paste(c(class(w), conditionMessage(w)), collapse = " | "), "")
}

# dplyr and cuplyr (eager and lazy) give the same value or the same error, and
# the same warnings. `native = TRUE` also asserts that the GPU side takes no
# CPU fallback. `warns = TRUE`/`FALSE` asserts that dplyr itself does / does
# not warn (so a test can't pass by checking nothing).
p140_same <- function(df, pipeline, native = FALSE, warns = NA, error = NA) {
  withr::local_options(
    lifecycle_verbosity = "warning",
    cuplyr.fallback = if (native) "error" else "silent"
  )
  cpu <- p140_run(tibble::as_tibble(df), pipeline)
  cpu_err <- inherits(cpu$value, "error")
  if (!is.na(error)) {
    expect_identical(cpu_err, error, info = "dplyr itself errors (or not)")
  }
  if (!is.na(warns)) {
    expect_identical(length(cpu$warnings) > 0L, warns, info = "dplyr itself warns (or not)")
  }
  for (lazy in c(FALSE, TRUE)) {
    mode <- if (lazy) "lazy" else "eager"
    gpu <- p140_run(tbl_gpu(df, lazy = lazy), pipeline)
    if (cpu_err) {
      e <- gpu$value
      expect_true(inherits(e, "error"), info = sprintf("GPU side errors (%s)", mode))
      if (!inherits(e, "error")) next
      c0 <- cpu$value
      expect_identical(class(e), class(c0), info = sprintf("error class (%s): %s", mode, conditionMessage(e)))
      expect_identical(p140_call(e), p140_call(c0), info = sprintf("error call (%s)", mode))
      expect_identical(conditionMessage(e), conditionMessage(c0), info = sprintf("error message (%s)", mode))
      expect_identical(class(e$parent), class(c0$parent), info = sprintf("parent class (%s)", mode))
      if (!is.null(c0$parent) && !is.null(e$parent)) {
        expect_identical(p140_call(e$parent), p140_call(c0$parent), info = sprintf("parent call (%s)", mode))
        expect_identical(conditionMessage(e$parent), conditionMessage(c0$parent),
                         info = sprintf("parent message (%s)", mode))
      }
    } else {
      expect_false(inherits(gpu$value, "error"),
                   info = sprintf("GPU side (%s) errors: %s", mode,
                                  if (inherits(gpu$value, "error")) conditionMessage(gpu$value) else ""))
      if (inherits(gpu$value, "error")) next
      expect_equal(dplyr::group_vars(gpu$value), dplyr::group_vars(cpu$value),
                   info = sprintf("group vars (%s)", mode))
      expect_equal(dplyr::ungroup(tibble::as_tibble(gpu$value)),
                   dplyr::ungroup(tibble::as_tibble(cpu$value)),
                   info = sprintf("value (%s)", mode))
      # expect_equal() (edition 3) takes an integer for a double: types too
      expect_identical(lapply(gpu$value, class), lapply(cpu$value, class),
                       info = sprintf("column classes (%s)", mode))
    }
    expect_identical(p140_warning_text(gpu$warnings), p140_warning_text(cpu$warnings),
                     info = sprintf("warnings (%s)", mode))
  }
  invisible(cpu)
}

test_that("case_when() with an NA condition gives dplyr's value and its size-1 warning", {
  skip_if_no_gpu()
  df <- p140_df()
  p140_same(df, function(d) mutate(d, p = case_when(NA ~ x)), warns = TRUE, error = FALSE)
  p140_same(df, function(d) mutate(d, p = dplyr::case_when(NA ~ x)), warns = TRUE, error = FALSE)
  p140_same(df, function(d) mutate(d, p = case_when(NA ~ a)), warns = TRUE, error = FALSE)
  p140_same(df, function(d) mutate(d, p = case_when(NA ~ x, NA ~ y)), warns = TRUE, error = FALSE)
  p140_same(df, function(d) transmute(d, p = case_when(NA ~ x, .default = 0)), warns = TRUE, error = FALSE)
  p140_same(df, function(d) filter(d, case_when(NA ~ x > 1, .default = TRUE)), warns = TRUE, error = FALSE)
  p140_same(df, function(d) d |> group_by(g) |> mutate(p = case_when(NA ~ x)), warns = TRUE, error = FALSE)
  p140_same(df, function(d) mutate(d, p = case_when(NA ~ x), .by = g), warns = TRUE, error = FALSE)
  # zero rows: the values have size 0, still not 1
  p140_same(df[0, , drop = FALSE], function(d) mutate(d, p = case_when(NA ~ x)), error = FALSE)
})

test_that("case_when() with other one-value conditions gives dplyr's value and warning", {
  skip_if_no_gpu()
  df <- p140_df()
  flag <- TRUE
  p140_same(df, function(d) mutate(d, p = case_when(TRUE ~ x)), warns = TRUE, error = FALSE)
  p140_same(df, function(d) mutate(d, p = case_when(FALSE ~ x)), warns = TRUE, error = FALSE)
  p140_same(df, function(d) mutate(d, p = case_when(flag ~ x, .default = 0)), warns = TRUE, error = FALSE)
  p140_same(df, function(d) mutate(d, p = case_when(!flag ~ y, NA ~ 0L)), warns = TRUE, error = FALSE)
  p140_same(df, function(d) mutate(d, p = case_when(mean(x) > 1 ~ x, .default = 0)),
            warns = TRUE, error = FALSE)
  p140_same(df, function(d) d |> group_by(g) |> mutate(p = case_when(n() > 1 ~ x, .default = -1)),
            warns = TRUE, error = FALSE)
  # one-value conditions and values, but a column-sized `.default`: dplyr's error
  p140_same(df, function(d) mutate(d, p = case_when(FALSE ~ 1, .default = x)), error = TRUE)
})

test_that("case_when() whose sizes agree stays on the GPU, with no warning", {
  skip_if_no_gpu()
  df <- p140_df()
  # every condition and value has one value: the result has one value
  p140_same(df, function(d) mutate(d, p = case_when(NA ~ 1)), native = TRUE, warns = FALSE)
  p140_same(df, function(d) mutate(d, p = case_when(NA ~ 1, .default = 2)), native = TRUE, warns = FALSE)
  p140_same(df, function(d) mutate(d, p = case_when(TRUE ~ "a")), native = TRUE, warns = FALSE)
  p140_same(df, function(d) mutate(d, p = case_when(mean(x) > 1 ~ 1L, .default = 0L)),
            native = TRUE, warns = FALSE)
  # one condition of the column's size: an NA condition just never matches
  p140_same(df, function(d) mutate(d, p = case_when(NA ~ 0, x > 1 ~ x)), native = TRUE, warns = FALSE)
  p140_same(df, function(d) mutate(d, p = case_when(x > 1 ~ x, NA ~ 0, TRUE ~ -1)),
            native = TRUE, warns = FALSE)
  p140_same(df, function(d) filter(d, case_when(l ~ x > 1, NA ~ FALSE, .default = TRUE)),
            native = TRUE, warns = FALSE)
  p140_same(df, function(d) d |> group_by(g) |> mutate(p = case_when(NA ~ 0, x > 1 ~ x)),
            native = TRUE, warns = FALSE)
  # on a rowwise table each group is one row: no warning, native
  p140_same(df, function(d) d |> rowwise() |> mutate(p = case_when(NA ~ x)), native = TRUE, warns = FALSE)
  p140_same(df, function(d) d |> rowwise() |> mutate(p = case_when(TRUE ~ x, .default = y)),
            native = TRUE, warns = FALSE)
})

test_that("a case_when() condition that isn't logical is dplyr's error", {
  skip_if_no_gpu()
  df <- p140_df()
  p140_same(df, function(d) mutate(d, p = case_when(x ~ 1)), error = TRUE)
  p140_same(df, function(d) mutate(d, p = case_when(y ~ 1)), error = TRUE)
  p140_same(df, function(d) mutate(d, p = case_when(a ~ 1)), error = TRUE)
  p140_same(df, function(d) mutate(d, p = case_when(1 ~ x)), error = TRUE)
  p140_same(df, function(d) mutate(d, p = case_when(x > 1 ~ 1, 0 ~ 2)), error = TRUE)
  p140_same(df, function(d) filter(d, case_when(x ~ TRUE)), error = TRUE)
})

test_that("if_else() values that can't be combined are vctrs' error", {
  skip_if_no_gpu()
  df <- p140_df()
  p140_same(df, function(d) mutate(d, p = if_else(x > 1, a, x)), error = TRUE)
  p140_same(df, function(d) mutate(d, p = dplyr::if_else(x > 1, a, x)), error = TRUE)
  p140_same(df, function(d) mutate(d, p = if_else(x > 1, "a", 1)), error = TRUE)
  p140_same(df, function(d) mutate(d, p = if_else(x > 1, y, a)), error = TRUE)
  p140_same(df, function(d) mutate(d, p = if_else(x > 1, l, a)), error = TRUE)
  p140_same(df, function(d) mutate(d, p = if_else(x > 1, x, 0, missing = "m")), error = TRUE)
  p140_same(df, function(d) transmute(d, p = if_else(x > 1, a, x)), error = TRUE)
  p140_same(df, function(d) d |> group_by(g) |> mutate(p = if_else(x > 1, a, x)), error = TRUE)
  p140_same(df, function(d) filter(d, if_else(x > 1, a, x) == "a"), error = TRUE)
  p140_same(df, function(d) d |> group_by(g) |> summarise(p = if_else(mean(x) > 1, "a", 0)), error = TRUE)
})

test_that("case_when() and coalesce() values that can't be combined are vctrs' error", {
  skip_if_no_gpu()
  df <- p140_df()
  p140_same(df, function(d) mutate(d, p = case_when(x > 1 ~ a, .default = x)), error = TRUE)
  p140_same(df, function(d) mutate(d, p = dplyr::case_when(x > 1 ~ "a", x <= 1 ~ 0)), error = TRUE)
  p140_same(df, function(d) mutate(d, p = case_when(x > 1 ~ y, .default = "z")), error = TRUE)
  p140_same(df, function(d) mutate(d, p = case_when(x > 1 ~ l, x > 0 ~ a)), error = TRUE)
  p140_same(df, function(d) d |> group_by(g) |> mutate(p = case_when(x > 1 ~ a, .default = x)), error = TRUE)
  p140_same(df, function(d) mutate(d, p = coalesce(a, x)), error = TRUE)
})

test_that("values that combine stay on the GPU", {
  skip_if_no_gpu()
  df <- p140_df()
  p140_same(df, function(d) mutate(d, p = if_else(x > 1, y, 0)), native = TRUE, error = FALSE)
  p140_same(df, function(d) mutate(d, p = if_else(x > 1, a, NA)), native = TRUE, error = FALSE)
  p140_same(df, function(d) mutate(d, p = if_else(l, 1L, NA, missing = 2L)), native = TRUE, error = FALSE)
  p140_same(df, function(d) mutate(d, p = case_when(x > 1 ~ a, .default = "z")), native = TRUE, error = FALSE)
  p140_same(df, function(d) mutate(d, p = case_when(x > 1 ~ y, x > 0 ~ 1.5)), native = TRUE, error = FALSE)
  p140_same(df, function(d) mutate(d, p = case_when(x > 1 ~ l, .default = NA)), native = TRUE, error = FALSE)
  p140_same(df, function(d) mutate(d, p = coalesce(y, x)), native = TRUE, error = FALSE)
})

test_that("a filter() condition that is all missing but logical keeps no row (#215)", {
  skip_if_no_gpu()
  df <- p140_df()
  p140_same(df, function(d) filter(d, if_else(l, NA, NA)), native = TRUE, error = FALSE)
  p140_same(df, function(d) filter(d, case_when(l ~ NA)), native = TRUE, error = FALSE)
  p140_same(df, function(d) filter(d, x > 1, if_else(l, NA, NA)), native = TRUE, error = FALSE)
  p140_same(df, function(d) d |> group_by(g) |> filter(if_else(l, NA, NA)), native = TRUE, error = FALSE)
  p140_same(df, function(d) filter(d, NA), error = FALSE)
  # the same expressions are logical columns in mutate()
  p140_same(df, function(d) mutate(d, p = if_else(l, NA, NA), q = case_when(l ~ NA)),
            native = TRUE, error = FALSE)
})
