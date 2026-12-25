# case_when() with a one-value (size-1) condition, and if_else()/case_when()/
# coalesce() with values whose types can't be combined, give dplyr's value,
# warning and error (#140, #215).
#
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

use_dplyr("case_when", "if_else", "coalesce", "case_match", "mutate", "summarise", "group_by", "n")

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

# expect_same_outcome() with every lifecycle warning shown: dplyr fails; gives a
# value; gives one and warns; gives one without a warning, on the GPU.
p140_same <- function(..., error = FALSE) expect_same_outcome(..., error = error, lifecycle = "warning")
p140_error <- function(df, pipeline) p140_same(df, pipeline, error = TRUE)
p140_value <- function(df, pipeline) p140_same(df, pipeline)
p140_warned <- function(df, pipeline) p140_same(df, pipeline, warns = TRUE)
p140_native <- function(df, pipeline) p140_same(df, pipeline, warns = FALSE, native = TRUE)

test_that("case_when() with an NA condition gives dplyr's value and its size-1 warning", {
  skip_if_no_gpu()
  df <- p140_df()
  p140_warned(df, function(d) mutate(d, p = case_when(NA ~ x)))
  p140_warned(df, function(d) mutate(d, p = dplyr::case_when(NA ~ x)))
  p140_warned(df, function(d) mutate(d, p = case_when(NA ~ a)))
  p140_warned(df, function(d) mutate(d, p = case_when(NA ~ x, NA ~ y)))
  p140_warned(df, function(d) transmute(d, p = case_when(NA ~ x, .default = 0)))
  p140_warned(df, function(d) filter(d, case_when(NA ~ x > 1, .default = TRUE)))
  p140_warned(df, function(d) d |> group_by(g) |> mutate(p = case_when(NA ~ x)))
  p140_warned(df, function(d) mutate(d, p = case_when(NA ~ x), .by = g))
  # zero rows: the values have size 0, still not 1
  p140_value(df[0, , drop = FALSE], function(d) mutate(d, p = case_when(NA ~ x)))
})

test_that("case_when() with other one-value conditions gives dplyr's value and warning", {
  skip_if_no_gpu()
  df <- p140_df()
  flag <- TRUE
  p140_warned(df, function(d) mutate(d, p = case_when(TRUE ~ x)))
  p140_warned(df, function(d) mutate(d, p = case_when(FALSE ~ x)))
  p140_warned(df, function(d) mutate(d, p = case_when(flag ~ x, .default = 0)))
  p140_warned(df, function(d) mutate(d, p = case_when(!flag ~ y, NA ~ 0L)))
  p140_warned(df, function(d) mutate(d, p = case_when(mean(x) > 1 ~ x, .default = 0)))
  p140_warned(df, function(d) d |> group_by(g) |> mutate(p = case_when(n() > 1 ~ x, .default = -1)))
  # one-value conditions and values, but a column-sized `.default`: dplyr's error
  p140_error(df, function(d) mutate(d, p = case_when(FALSE ~ 1, .default = x)))
})

test_that("case_when() whose sizes agree stays on the GPU, with no warning", {
  skip_if_no_gpu()
  df <- p140_df()
  # every condition and value has one value: the result has one value
  p140_native(df, function(d) mutate(d, p = case_when(NA ~ 1)))
  p140_native(df, function(d) mutate(d, p = case_when(NA ~ 1, .default = 2)))
  p140_native(df, function(d) mutate(d, p = case_when(TRUE ~ "a")))
  p140_native(df, function(d) mutate(d, p = case_when(mean(x) > 1 ~ 1L, .default = 0L)))
  # one condition of the column's size: an NA condition just never matches
  p140_native(df, function(d) mutate(d, p = case_when(NA ~ 0, x > 1 ~ x)))
  p140_native(df, function(d) mutate(d, p = case_when(x > 1 ~ x, NA ~ 0, TRUE ~ -1)))
  p140_native(df, function(d) filter(d, case_when(l ~ x > 1, NA ~ FALSE, .default = TRUE)))
  p140_native(df, function(d) d |> group_by(g) |> mutate(p = case_when(NA ~ 0, x > 1 ~ x)))
  # on a rowwise table each group is one row: no warning, native
  p140_native(df, function(d) d |> rowwise() |> mutate(p = case_when(NA ~ x)))
  p140_native(df, function(d) d |> rowwise() |> mutate(p = case_when(TRUE ~ x, .default = y)))
})

test_that("a case_when() condition that isn't logical is dplyr's error", {
  skip_if_no_gpu()
  df <- p140_df()
  p140_error(df, function(d) mutate(d, p = case_when(x ~ 1)))
  p140_error(df, function(d) mutate(d, p = case_when(y ~ 1)))
  p140_error(df, function(d) mutate(d, p = case_when(a ~ 1)))
  p140_error(df, function(d) mutate(d, p = case_when(1 ~ x)))
  p140_error(df, function(d) mutate(d, p = case_when(x > 1 ~ 1, 0 ~ 2)))
  p140_error(df, function(d) filter(d, case_when(x ~ TRUE)))
})

test_that("if_else() values that can't be combined are vctrs' error", {
  skip_if_no_gpu()
  df <- p140_df()
  p140_error(df, function(d) mutate(d, p = if_else(x > 1, a, x)))
  p140_error(df, function(d) mutate(d, p = dplyr::if_else(x > 1, a, x)))
  p140_error(df, function(d) mutate(d, p = if_else(x > 1, "a", 1)))
  p140_error(df, function(d) mutate(d, p = if_else(x > 1, y, a)))
  p140_error(df, function(d) mutate(d, p = if_else(x > 1, l, a)))
  p140_error(df, function(d) mutate(d, p = if_else(x > 1, x, 0, missing = "m")))
  p140_error(df, function(d) transmute(d, p = if_else(x > 1, a, x)))
  p140_error(df, function(d) d |> group_by(g) |> mutate(p = if_else(x > 1, a, x)))
  p140_error(df, function(d) filter(d, if_else(x > 1, a, x) == "a"))
  p140_error(df, function(d) d |> group_by(g) |> summarise(p = if_else(mean(x) > 1, "a", 0)))
})

test_that("case_when() and coalesce() values that can't be combined are vctrs' error", {
  skip_if_no_gpu()
  df <- p140_df()
  p140_error(df, function(d) mutate(d, p = case_when(x > 1 ~ a, .default = x)))
  p140_error(df, function(d) mutate(d, p = dplyr::case_when(x > 1 ~ "a", x <= 1 ~ 0)))
  p140_error(df, function(d) mutate(d, p = case_when(x > 1 ~ y, .default = "z")))
  p140_error(df, function(d) mutate(d, p = case_when(x > 1 ~ l, x > 0 ~ a)))
  p140_error(df, function(d) d |> group_by(g) |> mutate(p = case_when(x > 1 ~ a, .default = x)))
  p140_error(df, function(d) mutate(d, p = coalesce(a, x)))
})

test_that("values that combine stay on the GPU", {
  skip_if_no_gpu()
  df <- p140_df()
  p140_native(df, function(d) mutate(d, p = if_else(x > 1, y, 0)))
  p140_native(df, function(d) mutate(d, p = if_else(x > 1, a, NA)))
  p140_native(df, function(d) mutate(d, p = if_else(l, 1L, NA, missing = 2L)))
  p140_native(df, function(d) mutate(d, p = case_when(x > 1 ~ a, .default = "z")))
  p140_native(df, function(d) mutate(d, p = case_when(x > 1 ~ y, x > 0 ~ 1.5)))
  p140_native(df, function(d) mutate(d, p = case_when(x > 1 ~ l, .default = NA)))
  p140_native(df, function(d) mutate(d, p = coalesce(y, x)))
})

test_that("a filter() condition that is all missing but logical keeps no row (#215)", {
  skip_if_no_gpu()
  df <- p140_df()
  p140_native(df, function(d) filter(d, if_else(l, NA, NA)))
  p140_native(df, function(d) filter(d, case_when(l ~ NA)))
  p140_native(df, function(d) filter(d, x > 1, if_else(l, NA, NA)))
  p140_native(df, function(d) d |> group_by(g) |> filter(if_else(l, NA, NA)))
  p140_value(df, function(d) filter(d, NA))
  # the same expressions are logical columns in mutate()
  p140_native(df, function(d) mutate(d, p = if_else(l, NA, NA), q = case_when(l ~ NA)))
})

# --- with a missing string and an all-NA column -----------------------------------

p140_df_na <- function() {
  df <- p140_df()
  df$a[3] <- NA
  df$z <- NA
  df
}

test_that("a character value next to an all-NA logical column combines (CPU route)", {
  skip_if_no_gpu()
  df <- p140_df_na()
  # vctrs combines a string with an unspecified (all-NA logical) vector, so
  # the result is a character column, not cuplyr's former type error
  same_value(df, function(d) mutate(d, p = if_else(x > 1, a, z)))
  same_value(df, function(d) mutate(d, p = case_when(x > 1 ~ a, .default = z)))
  same_value(df, function(d) mutate(d, p = coalesce(a, z)))
  same_value(df, function(d) d |> group_by(g) |> mutate(p = coalesce(a, z)))
})

test_that("a one-value condition with a column-sized .default is dplyr's error", {
  skip_if_no_gpu()
  df <- p140_df_na()
  same_error(df, function(d) {
    d |> group_by(g) |> mutate(p = case_when(n() == 1 ~ "single", .default = a))
  })
  same_error(df, function(d) mutate(d, p = case_when(FALSE ~ "single", .default = a)))
})

test_that("a summarise() post step with one-value conditions and values stays native", {
  skip_if_no_gpu()
  df <- p140_df_na()
  # one group's mean(x) is above 1 and the other's isn't, so both the matched
  # value and the `.default` are used
  df$x <- c(3, 0, 0.5)
  # the aggregates have one value per group, so every size is 1: no CPU route
  same_native(df, function(d) d |> group_by(g) |>
                summarise(p = case_when(mean(x) > 1 ~ mean(y), .default = 0)))
  same_native(df, function(d) summarise(d, p = case_when(mean(x) > 1 ~ mean(y), .default = 0)))
  same_native(df, function(d) summarise(d, p = case_when(mean(x) > 2 ~ mean(y), .default = 0)))
})

test_that("an all-NA if_else()/case_when() is logical: arithmetic and sum() give integers", {
  skip_if_no_gpu()
  df <- p140_df_na()
  same_native(df, function(d) mutate(d, p = if_else(l, NA, NA) + 1L))
  same_native(df, function(d) mutate(d, p = case_when(l ~ NA) + 1L))
  same_native(df, function(d) d |> mutate(p = if_else(l, NA, NA) + 1L) |> summarise(s = sum(p)))
  # the types themselves, not only agreement with dplyr
  for (lazy in c(FALSE, TRUE)) {
    out <- collect(mutate(tbl_gpu(df, lazy = lazy), p = if_else(l, NA, NA) + 1L, q = if_else(l, NA, NA)))
    expect_type(out$p, "integer")
    expect_type(out$q, "logical")
    s <- collect(summarise(mutate(tbl_gpu(df, lazy = lazy), p = if_else(l, NA, NA) + 1L), s = sum(p)))
    expect_type(s$s, "integer")
  }
})

test_that("case_match() with values that can't be combined is vctrs' error", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")  # case_match() is deprecated
  df <- p140_df_na()
  same_error(df, function(d) mutate(d, p = case_match(g, 1 ~ "a", 2 ~ 3)))
  same_error(df, function(d) mutate(d, p = case_match(g, 1 ~ a, .default = x)))
  # values that combine stay native
  same_native(df, function(d) mutate(d, p = case_match(g, 1 ~ "a", 2 ~ "b")))
})
