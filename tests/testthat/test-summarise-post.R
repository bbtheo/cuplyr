# summarise() with arithmetic around reducers (#22): cases beyond the acceptance
# file test-parity-22-post-agg.R. They use f124_check() (helper-parity-F124.R):
# values, types, warnings, group vars and no CPU fallback, eager and lazy.

sp_df <- tibble::tibble(g = c(1L, 1L, 2L), x = c(1, 2, 3), y = c(5, 6, 7))
sp_xy <- tibble::tibble(g = c(1L, 1L, 2L, 2L), x = c(1, 2, 3, 5), y = c(2, 4, 6, 8))
sp_int <- tibble::tibble(g = c(1L, 1L, 2L), x = c(1L, 2L, 3L))

# The one CPU-fallback notice of `f` on `df`.
sp_fallback <- function(f, df = sp_df, lazy = FALSE) {
  got <- run_notices(f, df, lazy)$cpu
  expect_length(got, 1L)
  got[[1L]]
}

# The one plan-break notice of a grouped summarise() on a pending filter.
sp_plan_break <- function(f) {
  got <- run_notices(function(d) d |> filter(x > 0L) |> group_by(g) |> f(), sp_int, lazy = TRUE)$pb
  expect_length(got, 1L)
  got[[1L]]
}

sp_expect_error <- function(f, regexp, df = sp_df) {
  withr::local_options(cuplyr.fallback = "silent")
  for (lazy in c(FALSE, TRUE)) {
    expect_error(collect(f(tbl_gpu(df, lazy = lazy))), regexp)
  }
}

test_that("a column named like the split's temp aggregate is not overwritten", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L), .post_agg1 = c(1, 2, 3), x = c(1, 2, 3))
  f124_check(df, function(d) summarise(group_by(d, g), m = mean(.post_agg1) + 1, s = sum(x) / n()))
})

test_that("each min()/max() of a dot warns once, as dplyr evaluates each call", {
  skip_if_no_gpu()
  fdf <- tibble::tibble(f = factor(c("a", "a", "b"), levels = c("a", "b", "c", "d")),
                        x = c(1, 2, 3))
  f124_check(fdf, function(d) {
    summarise(group_by(d, f, .drop = FALSE), r = max(x) - min(x), t = max(x) * 2)
  })
})

test_that("the same reducer in two dots, and a post dot over a plain one", {
  skip_if_no_gpu()
  f124_check(sp_xy, function(d) {
    summarise(group_by(d, g), a = mean(x) + 1, b = mean(x) * 2, m = mean(y), r = m / mean(x))
  })
})

test_that("a composite summarise followed by select() keeps what the plan needs", {
  skip_if_no_gpu()
  f124_check(sp_xy, function(d) {
    d |> group_by(g) |> summarise(a = mean(x) + 1, b = sum(y) / n()) |> select(b, g)
  })
  f124_check(sp_xy, function(d) {
    d |> summarise(a = mean(x) + 1, b = sum(y) / n(), .by = g) |> filter(b > 4)
  })
})

test_that("a split call that dplyr runs is not given a post step on the CPU result", {
  skip_if_no_gpu()
  # a column beside an aggregate: dplyr's error, on every route
  sp_expect_error(function(d) summarise(group_by(d, g), m = mean(x) + x), "must be size 1")
})

test_that("the plan-break notice of a split call shows the user's dot, not a temp aggregate", {
  skip_if_no_gpu()
  got <- sp_plan_break(function(t) summarise(t, s = sum(x) + 1L))
  expect_match(got$reason, "(result type depends on the data): s", fixed = TRUE)
  expect_no_match(got$reason, ".post_agg", fixed = TRUE)
  expect_identical(sp_plan_break(function(t) summarise(t, m = mean(x), s = sum(x) + 1L))$expr, "sum(x) + 1L")
  expect_identical(sp_plan_break(function(t) summarise(t, m = mean(x), s = sum(x * 2L) + 1L))$expr,
                   "sum(x * 2L) + 1L")
  # a window sum inside a reducer
  got <- sp_plan_break(function(t) summarise(t, s = mean(x / sum(x)) + 1))
  expect_identical(got$reason, "a window call inside an aggregation needs its input computed")
  expect_identical(got$expr, "mean(x / sum(x)) + 1")
})

test_that("a declined post step claims the dot it stopped at, not an earlier native one", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    got <- sp_fallback(function(d) summarise(d, a = mean(x) + 1, b = dplyr::lag(mean(y))), lazy = lazy)
    expect_identical(got$expr, "dplyr::lag(mean(y))")
    expect_match(got$reason, "function of the group's rows around a reducer", fixed = TRUE)
  }
})

test_that("a quosure embedded in a dot keeps its own environment for what is around its reducer", {
  skip_if_no_gpu()
  k <- 2
  f <- function(d, stat) {
    k <- 100
    summarise(group_by(d, g), m = {{ stat }} * k, s = sum(x) / n())
  }
  f124_check(sp_df, function(d) f(d, mean(x) + k))
  # the same reducer twice, once in each environment, is two leaves
  f2 <- function(d, stat) {
    w <- 5
    summarise(d, m = {{ stat }} + mean(x * w))
  }
  w <- 3
  f124_check(sp_df, function(d) f2(d, mean(x * w)))
})

test_that("many repeated reducers in one dot share one leaf each", {
  skip_if_no_gpu()
  f124_check(sp_df, function(d) {
    summarise(group_by(d, g), r = (sum(x) + sum(y)) / (sum(x) - sum(y)) + sum(x) * sum(y))
  })
})

test_that("a power around a reducer runs on the GPU with R's values (#123)", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L, 3L), y = c(NA, 1, 2, -1))
  k <- 0
  # (R: NA^0, 1^NA and NA^FALSE are 1; (-1)^Inf is NaN)
  f124_check(df, function(d) summarise(group_by(d, g), p = mean(y)^0, q = mean(y)^k, r = mean(y)^FALSE,
                                       s = 1^mean(y), t = 2^n(), u = mean(y)^Inf,
                                       v = mean(y)^NA_real_, .groups = "drop"))
  f124_check(df, function(d) summarise(group_by(d, g), s = sum(y), p = (s + 1)^0, .groups = "drop"))
  f124_check(df, function(d) summarise(group_by(d, g), a = mean(y)^-2, b = n()^3L, c = sd(y)^TRUE))
})

test_that("a power of a reducer that may be -Inf or -0 runs on the GPU with R's values (#123)", {
  skip_if_no_gpu()
  # group 2: max(y, na.rm = TRUE) is -Inf; group 3: -mean(y) is -0
  df <- tibble::tibble(g = c(1L, 1L, 2L, 3L, 3L), y = c(4, 9, NA, -1, 1))
  f124_check(df, function(d) {
    summarise(group_by(d, g), p = max(y, na.rm = TRUE)^0.5, q = (-mean(y))^-1, r = mean(y)^TRUE,
              s = (-sd(y))^3, m = max(y, na.rm = TRUE), t = m^-3, .groups = "drop")
  })
  f124_check(df, function(d) {
    summarise(group_by(d, g), a = max(y, na.rm = TRUE)^-2, b = (-mean(y))^4, c = n()^-0.5,
              d = n_distinct(y)^1.5, e = var(y)^3, v = sd(y), w = v^(1 / 3), .groups = "drop")
  })
})

test_that("`&` and `|` of a string reducer give R's error, with a true reason", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L), s = c("a", "b", "c"))
  f <- function(d) summarise(group_by(d, g), r = dplyr::first(s) & TRUE)
  for (lazy in c(FALSE, TRUE)) {
    notes <- list()
    err <- tryCatch(
      withCallingHandlers(collect(f(tbl_gpu(df, lazy = lazy))), cuplyr_cpu_fallback = function(c) {
        notes[[length(notes) + 1L]] <<- c
      }),
      error = function(e) e
    )
    expect_s3_class(err, "error")
    expect_match(conditionMessage(err), "operations are possible only for numeric, logical or complex types")
    expect_length(notes, 1L)
    expect_identical(notes[[1L]]$expr, "dplyr::first(s) & TRUE")
    expect_match(notes[[1L]]$reason, "only on logical or integer values", fixed = TRUE)
  }
})

test_that("leaves whose argument is not a name share by the call, in a bucket of their own", {
  dots <- rlang::quos(m = sum(x > 1) / n() + sum(x > 1), k = mean(x > 2) - sum(x > 1) + mean(x > 2))
  schema <- list(names = c("g", "x"), types = c("INT32", "FLOAT64"))
  split <- summarise_post_split(dots, dots, schema, "g")
  expect_identical(vapply(split$agg_dots, rlang::quo_text, character(1), USE.NAMES = FALSE),
                   c("sum(x > 1)", "n()", "mean(x > 2)"))
})

test_that("`&`, `|` and `!` of a double around a reducer read NaN as dplyr does", {
  skip_if_no_gpu()
  # group 2: mean(y, na.rm = TRUE) is NaN, which R's `|`, `&` and `!` read as NA
  df <- tibble::tibble(g = c(1L, 1L, 2L, 3L), y = c(NA, 1, NA, 0), b = c(TRUE, NA, FALSE, TRUE))
  declined <- list(
    list(f = function(d) summarise(group_by(d, g), r = mean(y, na.rm = TRUE) | FALSE),
         expr = "mean(y, na.rm = TRUE) | FALSE"),
    list(f = function(d) summarise(group_by(d, g), r = any(b) & mean(y, na.rm = TRUE)),
         expr = "any(b) & mean(y, na.rm = TRUE)"),
    list(f = function(d) summarise(group_by(d, g), r = !mean(y, na.rm = TRUE)), expr = "!mean(y, na.rm = TRUE)")
  )
  for (cs in declined) {
    f124_check(df, cs$f, native = FALSE)
    for (lazy in c(FALSE, TRUE)) {
      got <- sp_fallback(cs$f, df, lazy)
      expect_identical(got$expr, cs$expr)
      expect_match(got$reason, "of a double", fixed = TRUE)
    }
  }
  # logical and integer operands keep R's NA rules on the GPU
  f124_check(df, function(d) {
    summarise(group_by(d, g), a = any(b) & all(b), o = sum(b) > 0 | NA, n = !n(), m = mean(y) > 0 & FALSE)
  })
})

test_that("if_else() and case_when() with a double condition around a reducer give dplyr's error", {
  skip_if_no_gpu()
  sp_expect_error(function(d) summarise(group_by(d, g), m = dplyr::if_else(mean(x), 1, 0)),
                  "`condition` must be a logical vector")
  sp_expect_error(function(d) summarise(group_by(d, g), m = dplyr::case_when(mean(x) ~ 1, .default = 0)),
                  "must be a logical vector")
  # a bare NA condition is dplyr's NA (the GPU engine would take it for a double)
  f124_check(sp_df, function(d) summarise(group_by(d, g), m = dplyr::if_else(NA, 1, mean(x))), native = FALSE)
})

test_that("a variable named like a temp aggregate is read from the environment", {
  skip_if_no_gpu()
  .post_agg2 <- 100
  f124_check(sp_df, function(d) summarise(group_by(d, g), m = mean(x) + .post_agg2, s = sum(y) + 1))
})

test_that("a literal NULL argument around a reducer is kept", {
  skip_if_no_gpu()
  sp_expect_error(function(d) summarise(group_by(d, g), m = round(mean(x), NULL)),
                  "invalid second argument of length 0")
})

test_that("a large constant inside a reducer splits and shares its leaf", {
  # (a key deparsed from the whole call would break R's 10000-byte name limit)
  v <- stats::runif(2e5)
  q <- rlang::quo(sum(x %in% !!v) + mean(x %in% !!v) + sum(x %in% !!v))
  dots <- rlang::quos(m = !!q)
  schema <- list(names = c("g", "x"), types = c("INT32", "FLOAT64"))
  split <- summarise_post_split(dots, dots, schema, "g")
  expect_length(split$agg_dots, 2L)
})

test_that("a post step that fails on the real result reruns on the CPU with a true reason", {
  skip_if_no_gpu()
  f <- function(d) summarise(group_by(d, g), m = mean(x) + 1)
  # (no shape fails only there today: the parse on the real result is made to fail)
  local_mocked_bindings(make_mutate_expr = function(...) stop("no GPU form"))
  for (lazy in c(FALSE, TRUE)) {
    got <- sp_fallback(f, lazy = lazy)
    expect_no_match(got$reason, "integer sum()", fixed = TRUE)
    expect_match(got$reason, "arithmetic around the reducers", fixed = TRUE)
  }
  expect_equal(collect(f(tbl_gpu(sp_df))), f(sp_df))
})

test_that("a timestamp sum around a reducer is not blamed on mutate()", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L), t = as.POSIXct("2024-01-02 10:00:00", tz = "UTC") + c(0, 60, 120))
  got <- sp_fallback(function(d) summarise(group_by(d, g), m = max(t) + 3600), df)
  expect_identical(got$expr, "max(t) + 3600")
  expect_no_match(got$reason, "mutate()", fixed = TRUE)
})
