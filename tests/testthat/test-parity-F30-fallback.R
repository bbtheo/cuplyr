# recode() shapes that may use the CPU route: dplyr's result, warnings and errors, eager
# and lazy.

bind_dplyr("recode", "recode_factor")

f30f_df <- function() {
  data.frame(
    x = c("a", "b", "c", NA, "a"),
    n = c(1L, 2L, 3L, NA, 1L),
    d = c(1, 2, 3.5, NA, 1),
    y = c("p", "q", "r", "s", "t"),
    f = factor(c("a", "b", "c", NA, "a"), levels = c("c", "b", "a")),
    stringsAsFactors = FALSE
  )
}

# Does `pipeline` give (`expected`), or not give, a warning containing `text`, on dplyr
# and on eager and lazy tbl_gpus?
f30f_expect_warns <- function(df, pipeline, expected, text = "Unreplaced values treated as NA") {
  inputs <- list(
    cpu = tibble::as_tibble(df), eager = tbl_gpu(df, lazy = FALSE), lazy = tbl_gpu(df, lazy = TRUE)
  )
  for (mode in names(inputs)) {
    warnings <- value_and_warnings(collect(pipeline(inputs[[mode]])))$warnings
    expect_identical(any(grepl(text, warnings, fixed = TRUE)), expected, info = mode)
  }
}

# dplyr's error (the condition recode() raised, i.e. the mutate error's
# parent) must be reproduced on eager and lazy tbl_gpu.
f30f_expect_same_error <- function(df, pipeline) {
  inner <- function(e) if (!is.null(e$parent)) e$parent else e
  e_cpu <- tryCatch({ pipeline(tibble::as_tibble(df)); NULL }, error = identity)
  expect_s3_class(e_cpu, "error")
  for (lazy in c(FALSE, TRUE)) {
    e_gpu <- tryCatch({ collect(pipeline(tbl_gpu(df, lazy = lazy))); NULL },
                      error = identity)
    expect_s3_class(e_gpu, "error")
    if (inherits(e_gpu, "error")) {
      expect_identical(conditionMessage(inner(e_gpu)), conditionMessage(inner(e_cpu)))
      expect_identical(class(inner(e_gpu)), class(inner(e_cpu)))
    }
  }
}

test_that("numeric to character without .default: NA plus dplyr's warning", {
  skip_if_no_gpu()
  df <- f30f_df()
  p_warn <- function(t) dplyr::mutate(t, z = recode(n, `1` = "one"))
  suppressWarnings(expect_dplyr_both(df, p_warn))
  f30f_expect_warns(df, p_warn, TRUE)

  # Every non-NA value matched: same result type, no warning.
  p_all <- function(t) dplyr::mutate(t, z = recode(n, `1` = "one", `2` = "two", `3` = "three"))
  expect_dplyr_both(df, p_all)
  f30f_expect_warns(df, p_all, FALSE)

  # Positional keys, character to integer, integer to double: same rule.
  p_more <- function(t) {
    dplyr::mutate(t,
      z1 = recode(n, "first", "second"),
      z2 = recode(x, a = 1L),
      z3 = recode(n, `1` = 10, `2` = 20)
    )
  }
  suppressWarnings(expect_dplyr_both(df, p_more))
  f30f_expect_warns(df, p_more, TRUE)
})

test_that("factor input and recode_factor() match dplyr", {
  skip_if_no_gpu()
  expect_dplyr_both(f30f_df(), function(t) {
    dplyr::mutate(t,
      r1 = recode(f, a = "A"),
      r2 = recode(f, a = "A", b = "A"),
      r3 = recode(f, a = 1L, .default = 0L),
      r4 = recode(f, a = "A", .default = "other"),
      r5 = recode_factor(x, b = "B", a = "A"),
      r6 = recode_factor(n, `2` = "two", `1` = "one", .default = "other", .ordered = TRUE)
    )
  })
})

test_that("duplicate keys: character first wins, numeric last wins", {
  skip_if_no_gpu()
  expect_dplyr_both(f30f_df(), function(t) {
    dplyr::mutate(t,
      c_dup = recode(x, a = "first", a = "second"),
      n_dup = recode(n, `1` = 10L, `1` = 11L),
      n_dup2 = recode(d, `1` = 5, `1.0` = 6)
    )
  })
})

test_that("non-numeric names for numeric x match nothing (with R's warning)", {
  skip_if_no_gpu()
  df <- f30f_df()
  p <- function(t) dplyr::mutate(t, z = recode(n, abc = 10L, `2` = 20L))
  suppressWarnings(expect_dplyr_both(df, p))
  f30f_expect_warns(df, p, TRUE, "NAs introduced by coercion")
  # A non-whole key for an integer x matches nothing either.
  expect_dplyr_both(df, function(t) dplyr::mutate(t, z = recode(n, `1.5` = 10L, `2` = 20L)))
})

test_that("replacements taken from columns or full-length vectors", {
  skip_if_no_gpu()
  expect_dplyr_both(f30f_df(), function(t) {
    dplyr::mutate(t,
      z1 = recode(x, a = y),
      z2 = recode(x, a = "A", .default = y),
      z3 = recode(x, b = "B", .missing = y)
    )
  })
})

test_that("a user's own recode() is called, not dplyr's", {
  skip_if_no_gpu()
  recode <- function(.x, ...) paste0(.x, "!")
  expect_dplyr_both(f30f_df(), function(t) dplyr::mutate(t, z = recode(x, a = "A")))
})

test_that("recode() in an across() lambda", {
  skip_if_no_gpu()
  df <- data.frame(p = c("a", "b", NA), q = c("b", "a", "c"), stringsAsFactors = FALSE)
  expect_dplyr_both(df, function(t) {
    dplyr::mutate(t, dplyr::across(c(p, q), ~ recode(.x, a = "A", b = "B")))
  })
  expect_dplyr_both(df, function(t) {
    dplyr::mutate(t, dplyr::across(c(p, q), ~ recode(.x, a = 1L, .default = 0L), .names = "{.col}_i"))
  })
})

test_that("non-column .x expressions match dplyr", {
  skip_if_no_gpu()
  expect_dplyr_both(f30f_df(), function(t) {
    dplyr::mutate(t,
      z1 = recode(toupper(x), A = "upper-a"),
      z2 = recode(n + 1L, `2` = 0L)
    )
  })
})

test_that("dplyr's recode() errors are reproduced", {
  skip_if_no_gpu()
  df <- f30f_df()
  f30f_expect_same_error(df, function(t) dplyr::mutate(t, z = recode(x, a = "A", b = 1)))
  f30f_expect_same_error(df, function(t) dplyr::mutate(t, z = recode(x, a = "A", b = NA)))
  f30f_expect_same_error(df, function(t) dplyr::mutate(t, z = recode(x, a = 1L, b = 2.5)))
  f30f_expect_same_error(df, function(t) dplyr::mutate(t, z = recode(x, "A")))
  f30f_expect_same_error(df, function(t) dplyr::mutate(t, z = recode(n, `1` = "x", "y")))
  f30f_expect_same_error(df, function(t) dplyr::mutate(t, z = recode(x)))
  f30f_expect_same_error(df, function(t) dplyr::mutate(t, z = recode(d, `1` = 0, .missing = -1L)))
  f30f_expect_same_error(df, function(t) dplyr::mutate(t, z = recode(x, a = "A", .default = 1L)))
  f30f_expect_same_error(df, function(t) dplyr::mutate(t, z = recode(f, a = "A", .missing = "M")))
  f30f_expect_same_error(df, function(t) dplyr::mutate(t, z = recode(x == "a", `TRUE` = "t")))
})
