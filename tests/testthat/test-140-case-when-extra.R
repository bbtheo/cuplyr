# Extra regression tests for #140/#215 (the acceptance file is
# test-parity-140-case-when-if-else.R): cases the review found that no test
# pinned. Each compares dplyr on a tibble against cuplyr, eager and lazy.

# the test runner doesn't attach dplyr
for (x140_fn in c("case_when", "if_else", "coalesce", "case_match", "mutate", "summarise",
                  "group_by", "ungroup", "n")) {
  assign(x140_fn, getExportedValue("dplyr", x140_fn))
}
rm(x140_fn)

x140_df <- function() {
  data.frame(
    g = c(1, 1, 2),
    x = c(3, 0, 2),
    y = 4:6,
    a = c("a", "b", NA),
    l = c(TRUE, FALSE, NA),
    z = NA,
    stringsAsFactors = FALSE
  )
}

x140_run <- function(x, pipeline) {
  tryCatch({
    out <- pipeline(x)
    if (inherits(out, "tbl_gpu")) out <- collect(out)
    out
  }, error = function(e) e)
}

# Same value (types included) or the same error class, message and call, on
# dplyr and on cuplyr (eager and lazy). `native = TRUE` forbids a CPU fallback;
# `error` asserts whether dplyr itself errors, so a test can't compare two
# errors by accident.
x140_same <- function(df, pipeline, error, native = FALSE) {
  withr::local_options(cuplyr.fallback = if (native) "error" else "silent")
  cpu <- x140_run(tibble::as_tibble(df), pipeline)
  expect_identical(inherits(cpu, "error"), error)
  for (lazy in c(FALSE, TRUE)) {
    mode <- if (lazy) "lazy" else "eager"
    gpu <- x140_run(tbl_gpu(df, lazy = lazy), pipeline)
    if (error) {
      expect_true(inherits(gpu, "error"), info = mode)
      if (!inherits(gpu, "error")) next
      expect_identical(class(gpu), class(cpu), info = mode)
      expect_identical(conditionMessage(gpu), conditionMessage(cpu), info = mode)
      expect_identical(rlang::format_error_call(gpu$call), rlang::format_error_call(cpu$call),
                       info = mode)
    } else {
      expect_false(inherits(gpu, "error"),
                   info = paste(mode, if (inherits(gpu, "error")) conditionMessage(gpu)))
      if (inherits(gpu, "error")) next
      expect_equal(dplyr::ungroup(tibble::as_tibble(gpu)),
                   dplyr::ungroup(tibble::as_tibble(cpu)), info = mode)
      # expect_equal() (edition 3) takes an integer for a double: types too
      expect_identical(lapply(gpu, class), lapply(cpu, class), info = mode)
    }
  }
  invisible(cpu)
}

test_that("a character value next to an all-NA logical column combines (CPU route)", {
  skip_if_no_gpu()
  df <- x140_df()
  # vctrs combines a string with an unspecified (all-NA logical) vector, so
  # the result is a character column, not cuplyr's former type error
  x140_same(df, function(d) mutate(d, p = if_else(x > 1, a, z)), error = FALSE)
  x140_same(df, function(d) mutate(d, p = case_when(x > 1 ~ a, .default = z)), error = FALSE)
  x140_same(df, function(d) mutate(d, p = coalesce(a, z)), error = FALSE)
  x140_same(df, function(d) d |> group_by(g) |> mutate(p = coalesce(a, z)), error = FALSE)
})

test_that("a one-value condition with a column-sized .default is dplyr's error", {
  skip_if_no_gpu()
  df <- x140_df()
  x140_same(df, function(d) d |> group_by(g) |> mutate(p = case_when(n() == 1 ~ "single", .default = a)),
            error = TRUE)
  x140_same(df, function(d) mutate(d, p = case_when(FALSE ~ "single", .default = a)), error = TRUE)
})

test_that("a summarise() post step with one-value conditions and values stays native", {
  skip_if_no_gpu()
  df <- x140_df()
  # one group's mean(x) is above 1 and the other's isn't, so both the matched
  # value and the `.default` are used
  df$x <- c(3, 0, 0.5)
  # the aggregates have one value per group, so every size is 1: no CPU route
  x140_same(df, function(d) d |> group_by(g) |>
              summarise(p = case_when(mean(x) > 1 ~ mean(y), .default = 0)),
            error = FALSE, native = TRUE)
  x140_same(df, function(d) summarise(d, p = case_when(mean(x) > 1 ~ mean(y), .default = 0)),
            error = FALSE, native = TRUE)
  x140_same(df, function(d) summarise(d, p = case_when(mean(x) > 2 ~ mean(y), .default = 0)),
            error = FALSE, native = TRUE)
})

test_that("an all-NA if_else()/case_when() is logical: arithmetic and sum() give integers", {
  skip_if_no_gpu()
  df <- x140_df()
  x140_same(df, function(d) mutate(d, p = if_else(l, NA, NA) + 1L), error = FALSE, native = TRUE)
  x140_same(df, function(d) mutate(d, p = case_when(l ~ NA) + 1L), error = FALSE, native = TRUE)
  x140_same(df, function(d) d |> mutate(p = if_else(l, NA, NA) + 1L) |>
              summarise(s = sum(p)), error = FALSE, native = TRUE)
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
  df <- x140_df()
  x140_same(df, function(d) mutate(d, p = case_match(g, 1 ~ "a", 2 ~ 3)), error = TRUE)
  x140_same(df, function(d) mutate(d, p = case_match(g, 1 ~ a, .default = x)), error = TRUE)
  # values that combine stay native
  x140_same(df, function(d) mutate(d, p = case_match(g, 1 ~ "a", 2 ~ "b")),
            error = FALSE, native = TRUE)
})
