# F75: an expression's column-free calls run as often as dplyr runs them:
# once for an ungrouped verb, once per group for a grouped one (dplyr's
# eval_all_summarise()/eval_all_mutate()/eval_all_filter() loop over groups),
# and the result matches dplyr's values exactly.

f75_df <- tibble::tibble(g = c(1L, 1L, 2L, 2L, 3L), x = c(1, 2, 3, NA, 5), y = c(10L, 20L, 30L, 40L, 50L))
f75_df0 <- f75_df[0, ]
f75_xy <- tibble::tibble(g = c(1L, 1L, 1L, 2L, 2L, 2L), x = c(1, 2, 3, 4, 5, 6),
                         y = c(6, 5, 4, 3, 2, 1), s = c("ab", "ba", "ab", "bb", "aa", "ab"))
f75_levels <- tibble::tibble(f = factor(c("a", "a", "c"), levels = c("a", "b", "c")), y = c(1, 2, 3))

# --- summarise(): ungrouped --------------------------------------------------

test_that("F75: ungrouped summarise() evaluates a column-free call once", {
  skip_if_no_gpu()
  expect_same_call_count(f75_df, function(d, bump) summarise(d, s = sum(x + bump(), na.rm = TRUE)))
  expect_same_call_count(f75_df, function(d, bump) summarise(d, s = sum(x + bump())))
  expect_same_call_count(f75_df, function(d, bump) summarise(d, m = mean(y * bump())))
  expect_same_call_count(f75_df, function(d, bump) summarise(d, m = max(y - bump()), n = n()))
  expect_same_call_count(f75_df0, function(d, bump) summarise(d, s = sum(y + bump()), n = n()))
})

test_that("F75: a column-free call in two dots runs once per dot, in order", {
  skip_if_no_gpu()
  expect_same_call_count(f75_df, function(d, bump) summarise(d, s = sum(y + bump()), t = max(y - bump())))
  expect_same_call_count(f75_df, function(d, bump) summarise(d, s = sum(y + bump() + bump())))
})

test_that("F75: summarise() with a sibling dot that needs dplyr still calls once", {
  skip_if_no_gpu()
  expect_same_call_count(f75_df, function(d, bump) summarise(d, s = sum(y + bump()), r = cor(y, y)))
  expect_same_call_count(f75_df, function(d, bump) summarise(d, r = cor(y, y), s = sum(y + bump())))
})

test_that("F75: column-free calls in na.rm=, probs= and nth()'s n run once", {
  skip_if_no_gpu()
  expect_same_call_count(f75_df, function(d, bump) summarise(d, s = sum(x, na.rm = bump() > 0)))
  expect_same_call_count(f75_df, function(d, bump) {
    summarise(d, q = quantile(y, probs = bump() / 4, names = FALSE))
  })
  expect_same_call_count(f75_df, function(d, bump) summarise(d, v = dplyr::nth(y, bump() + 1L)))
})

test_that("F75: window arguments and across() bodies run as dplyr runs them", {
  skip_if_no_gpu()
  expect_same_call_count(f75_df, function(d, bump) summarise(d, s = sum(cumsum(y + bump()))))
  expect_same_call_count(f75_df, function(d, bump) summarise(d, s = dplyr::last(cumsum(y * bump()))))
  expect_same_call_count(f75_df, function(d, bump) {
    summarise(d, across(c(x, y), ~ sum(.x + bump(), na.rm = TRUE)))
  })
  expect_same_call_count(f75_df, function(d, bump) {
    summarise(d, across(c(x, y), list(a = ~ max(.x - bump(), na.rm = TRUE), b = ~ min(.x))))
  })
})

test_that("F75: a bare column-free dot and a column-free reducer run as in dplyr", {
  skip_if_no_gpu()
  expect_same_call_count(f75_df, function(d, bump) summarise(d, s = bump(), m = mean(y)))
  expect_same_call_count(f75_df, function(d, bump) summarise(d, s = sum(bump()), m = mean(y)))
  expect_same_call_count(f75_df, function(d, bump) summarise(d, s = sum(y) + bump()))
})

# --- summarise(): grouped, .by, empty groups ---------------------------------

test_that("F75: grouped summarise() evaluates a column-free call once per group", {
  skip_if_no_gpu()
  expect_same_call_count(f75_df, function(d, bump) summarise(group_by(d, g), s = sum(y + bump())))
  expect_same_call_count(f75_df, function(d, bump) {
    summarise(group_by(d, g), s = sum(x + bump(), na.rm = TRUE), m = mean(y * bump()))
  })
  expect_same_call_count(f75_df, function(d, bump) summarise(group_by(d, g), s = min(y + bump())))
  expect_same_call_count(f75_df, function(d, bump) summarise(group_by(d, g), v = dplyr::nth(y, bump())))
  expect_same_call_count(f75_df, function(d, bump) summarise(group_by(d, g), s = dplyr::last(cumsum(y + bump()))))
  expect_same_call_count(f75_df, function(d, bump) {
    summarise(group_by(d, g), across(c(x, y), ~ sum(.x * bump(), na.rm = TRUE)))
  })
})

test_that("F75: summarise(.by =) evaluates a column-free call once per group", {
  skip_if_no_gpu()
  expect_same_call_count(f75_df, function(d, bump) summarise(d, s = sum(y + bump()), .by = g))
  expect_same_call_count(f75_df, function(d, bump) summarise(d, s = sum(y + bump()), n = n(), .by = g))
})

test_that("F75: grouped summarise() on zero rows and with empty groups", {
  skip_if_no_gpu()
  expect_same_call_count(f75_df0, function(d, bump) summarise(group_by(d, g), s = sum(y + bump())))
  expect_same_call_count(f75_levels, function(d, bump) {
    summarise(group_by(d, f, .drop = FALSE), s = sum(y + bump()))
  })
})

test_that("F75: runif() in an aggregate draws like dplyr, once per group when grouped", {
  skip_if_no_gpu()
  expect_same_rng_use(f75_df, function(d) summarise(d, s = sum(y + runif(1))))
  expect_same_rng_use(f75_df, function(d) summarise(d, s = sum(y * runif(1)), t = mean(y + rnorm(1))))
  expect_same_rng_use(f75_df, function(d) summarise(group_by(d, g), s = sum(y + runif(1))))
  expect_same_rng_use(f75_df, function(d) summarise(d, s = mean(y * runif(1)), .by = g))
})

test_that("F75: a user function that masks a base function counts as a call", {
  skip_if_no_gpu()
  # `c` below is the caller's
  counting_c <- function(tick) {
    list(function(...) {
      tick()
      base::c(...)
    })
  }
  expect_same_call_count(f75_df, function(d, c) summarise(group_by(d, g), s = sum(y %in% c(10L, 30L))), counting_c)
  expect_same_call_count(f75_df, function(d, c) mutate(group_by(d, g), s = y %in% c(10L, 30L)), counting_c)
})

# --- mutate()/transmute()/filter() -------------------------------------------

test_that("F75: grouped mutate() and transmute() evaluate a column-free call once per group", {
  skip_if_no_gpu()
  expect_same_call_count(f75_df, function(d, bump) mutate(group_by(d, g), s = y + bump()))
  expect_same_call_count(f75_df, function(d, bump) mutate(group_by(d, g), s = bump()))
  expect_same_call_count(f75_df, function(d, bump) mutate(group_by(d, g), s = cumsum(y + bump())))
  expect_same_call_count(f75_df, function(d, bump) mutate(group_by(d, g), s = dplyr::lag(y, default = bump())))
  expect_same_call_count(f75_df, function(d, bump) mutate(group_by(d, g), across(c(x, y), ~ .x + bump())))
  expect_same_call_count(f75_df, function(d, bump) mutate(d, s = y + bump(), .by = g))
  expect_same_call_count(f75_df, function(d, bump) transmute(group_by(d, g), s = y + bump()))
})

test_that("F75: grouped filter() evaluates a column-free call once per group", {
  skip_if_no_gpu()
  expect_same_call_count(f75_df, function(d, bump) filter(group_by(d, g), y > 10 * bump()))
  expect_same_call_count(f75_df, function(d, bump) filter(group_by(d, g), if_any(c(x, y), ~ .x > bump())))
  expect_same_call_count(f75_df, function(d, bump) filter(d, y > 10 * bump(), .by = g))
})

test_that("F75: grouped verbs on zero rows", {
  skip_if_no_gpu()
  expect_same_call_count(f75_df0, function(d, bump) mutate(group_by(d, g), s = y + bump()))
  expect_same_call_count(f75_df0, function(d, bump) filter(group_by(d, g), y > bump()))
})

test_that("F75: runif() in grouped mutate()/filter() draws once per group", {
  skip_if_no_gpu()
  expect_same_rng_use(f75_df, function(d) mutate(group_by(d, g), r = y + runif(1)))
  expect_same_rng_use(f75_df, function(d) mutate(group_by(d, g), r = runif(1)))
  expect_same_rng_use(f75_df, function(d) filter(group_by(d, g), y > 30 * runif(1)))
})

test_that("F75: ungrouped mutate()/filter() evaluate once", {
  skip_if_no_gpu()
  expect_same_call_count(f75_df, function(d, bump) mutate(d, s = y + bump(), t = bump()))
  expect_same_call_count(f75_df, function(d, bump) filter(d, y > 10 * bump()))
  expect_same_call_count(f75_df, function(d, bump) mutate(d, s = y + bump(), across(x, ~ .x * 2)))
})

# --- count()/tally()/add_count() wt= -----------------------------------------

test_that("F75: count()/tally()/add_count() run a column-free wt call once per group", {
  skip_if_no_gpu()
  expect_same_call_count(f75_df, function(d, bump) count(d, g, wt = y + bump()))
  expect_same_call_count(f75_df, function(d, bump) count(d, wt = y + bump()))
  expect_same_call_count(f75_df, function(d, bump) tally(group_by(d, g), wt = y + bump()))
  expect_same_call_count(f75_df, function(d, bump) add_count(d, g, wt = y + bump()))
})

test_that("F75: count(wt =) keeps the caller's environment", {
  skip_if_no_gpu()
  kk <- 3L
  w <- c(1, 2, 3, 4, 5)
  pipes <- list(
    function(d) count(d, g, wt = y * kk),
    function(d) tally(group_by(d, g), wt = y * kk),
    function(d) add_count(d, g, wt = y * kk),
    function(d) count(d, g, wt = w),
    function(d) tally(group_by(d, g), wt = w),
    function(d) add_count(d, g, wt = w)
  )
  for (p in pipes) {
    expect_dplyr_both(f75_df, p)
  }
})

test_that("F75: a column named by wt = wins over the caller's variable", {
  skip_if_no_gpu()
  y <- c(100, 200, 300, 400, 500)
  expect_dplyr_native(f75_df, function(d) count(d, g, wt = y))
  # a column made by count()'s own `...`
  expect_dplyr_native(f75_df, function(d) count(d, z = y * 2, wt = z))
})

# --- pure folds stay native, and are evaluated once ---------------------------

test_that("F75: pure column-free calls stay on the GPU", {
  skip_if_no_gpu()
  lim <- list(v = 2)
  k <- 2
  pipes <- list(
    function(d) summarise(group_by(d, g), s = sum(y %in% c(10L, 30L))),
    function(d) summarise(d, s = sum(y > as.integer("15")), m = mean(x * k, na.rm = TRUE)),
    function(d) summarise(group_by(d, g), s = sum(y * seq_len(1)), t = max(x - lim$v, na.rm = TRUE)),
    function(d) summarise(d, s = sum(y + .env$k), .by = g),
    function(d) mutate(group_by(d, g), s = y %in% c(10L, 50L), t = y * abs(-2L), u = 5L),
    function(d) filter(group_by(d, g), y > max(c(15L, 5L))),
    function(d) count(d, g, wt = y * k),
    function(d) add_count(d, g, wt = y * k)
  )
  for (p in pipes) {
    expect_dplyr_native(f75_df, p)
  }
})

test_that("F75: across()/if_any() lambdas over native functions stay on the GPU", {
  skip_if_no_gpu()
  pipes <- list(
    function(d) mutate(group_by(d, g), across(c(x, y), ~ roll_mean(.x, 2))),
    function(d) mutate(group_by(d, g), across(c(x, y), function(v) cumsum(v) * 2)),
    function(d) mutate(group_by(d, g), across(c(x, y), \(v) roll_sum(v, 2))),
    function(d) mutate(group_by(d, g), across(c(x, y), list(a = ~ .x * 2, b = ~ cumsum(.x)))),
    function(d) mutate(d, across(c(x, y), ~ .x - mean(.x)), .by = g),
    # a two-sided formula inside the lambda
    function(d) mutate(group_by(d, g), across(c(x, y), ~ dplyr::case_when(.x > 2 ~ roll_sum(.x, 1), .default = -.x))),
    function(d) transmute(group_by(d, g), across(c(x), ~ abs(.x - 3) * 2)),
    function(d) filter(group_by(d, g), if_any(c(s), ~ startsWith(.x, "a"))),
    function(d) filter(group_by(d, g), if_any(c(s), ~ endsWith(.x, "b"))),
    function(d) filter(group_by(d, g), if_all(c(x, y), ~ .x > 1)),
    function(d) summarise(d, across(c(x), ~ max(roll_mean(.x, 2), na.rm = TRUE))),
    function(d) summarise(group_by(d, g), across(c(x, y), ~ max(roll_mean(.x, 2), na.rm = TRUE))),
    function(d) summarise(group_by(d, g), across(c(x, y), list(m = ~ mean(.x), s = ~ sum(.x * 2))))
  )
  for (p in pipes) {
    expect_dplyr_native(f75_xy, p)
  }
})

test_that("F75: type-test where() lambdas and name builders in .cols stay on the GPU", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L, 2L), x = c(1.5, 2.5, 3.5, 4.5), n = 1:4, s = c("a", "b", "a", "b"))
  df_factor <- tibble::tibble(g = df$g, x = df$x, f = factor(df$s))
  df_date <- tibble::tibble(g = df$g, d = as.Date("2024-01-01") + 0:3, x = df$x)
  lk <- data.frame(x = 1, n = 1L)
  expect_dplyr_native(df, function(d) summarise(d, across(where(~ is.double(.x)), sum)))
  expect_dplyr_native(df, function(d) summarise(group_by(d, g), across(where(~ is.integer(.x)), sum)))
  expect_dplyr_native(df, function(d) filter(group_by(d, g), if_any(where(~ is.double(.x)), ~ .x > 2)))
  expect_dplyr_native(df, function(d) summarise(group_by(d, g), across(any_of(colnames(lk)), sum)))
  expect_dplyr_native(df, function(d) {
    summarise(group_by(d, g), across(all_of(grep("^x", names(lk), value = TRUE)), sum))
  })
  expect_dplyr_native(df_date, function(d) {
    mutate(group_by(d, g), across(where(\(v) inherits(v, "Date")), ~ .x + 1))
  })
  expect_dplyr_native(df_factor, function(d) mutate(group_by(d, g), across(where(~ !is.factor(.x)), ~ .x * 2)))
})

test_that("F75: tidyselect helpers in .cols stay on the GPU", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L, 2L), x1 = c(1, 2, 3, 4), x2 = c(4, 3, 2, 1), s = c("a", "b", "a", "b"))
  vars <- c("x1", "x2")
  expect_dplyr_native(df, function(d) summarise(group_by(d, g), across(where(is.numeric), ~ sum(.x))))
  expect_dplyr_native(df, function(d) mutate(group_by(d, g), across(starts_with("x"), ~ .x * 2)))
  expect_dplyr_native(df, function(d) summarise(d, across(all_of(vars), ~ max(.x))))
  expect_dplyr_native(df, function(d) filter(group_by(d, g), if_all(num_range("x", 1:2), ~ .x > 1)))
})

test_that("F75: a pure call's warning is raised once by an ungrouped summarise()", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(f75_df, lazy = lazy)
    w <- testthat::capture_warnings(
      res <- collect(summarise(gt, s = sum(y + as.integer("a"))))
    )
    expect_length(w, 1L)
    expect_match(w[[1]], "NAs introduced by coercion")
    expect_identical(res$s, NA_integer_)
  }
})

test_that("F75: a pure call in na.rm=, probs=, nth()'s n, .by and .drop = FALSE verbs warns once", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L), y = c(10, 20, 30))
  expect_one_warning <- function(df, verb) {
    for (lazy in c(FALSE, TRUE)) {
      expect_length(testthat::capture_warnings(collect(verb(tbl_gpu(df, lazy = lazy)))), 1L)
    }
  }
  expect_one_warning(df, function(d) summarise(d, s = sum(y, na.rm = is.na(as.integer("a")))))
  expect_one_warning(df, function(d) {
    summarise(d, q = quantile(y, probs = mean(as.numeric(c("0.5", "x")), na.rm = TRUE), names = FALSE))
  })
  expect_one_warning(df, function(d) summarise(d, v = dplyr::nth(y, length(as.integer(c("1", "a"))))))
  expect_one_warning(df, function(d) summarise(group_by(d, g), s = sum(y, na.rm = is.na(as.integer("a")))))
  expect_one_warning(df, function(d) {
    summarise(group_by(d, g), v = dplyr::nth(y, length(as.integer(c("1", "a")))))
  })
  expect_one_warning(df, function(d) summarise(d, s = sum(y + as.integer("a")), .by = g))
  expect_one_warning(f75_levels, function(d) {
    summarise(group_by(d, f, .drop = FALSE), s = sum(y + as.integer("a")))
  })
  expect_one_warning(f75_levels, function(d) {
    summarise(group_by(d, f, .drop = FALSE), s = sum(y, na.rm = is.na(as.integer("a"))))
  })
})

# --- lambdas and function literals -------------------------------------------

# bump(v) counts, and gives a different value on each call
f75_bump_times <- function(tick) list(bump = function(v) tick() * v)

# A free `.x` (a function argument of the caller) inside a two-sided formula
# such as case_when()'s `cond ~ value` is not a lambda formal: `bump(.x)` is a
# column-free call that dplyr runs once per group.
test_that("F75: a free .x in a case_when() formula is not a lambda formal", {
  skip_if_no_gpu()
  verbs <- list(
    function(d, bump, .x = 10) mutate(group_by(d, g), s = dplyr::case_when(y > 0L ~ bump(.x))),
    function(d, bump, .x = 10) summarise(group_by(d, g), s = sum(dplyr::case_when(y > 0L ~ y * bump(.x)))),
    function(d, bump, .x = 10) summarise(d, s = sum(dplyr::case_when(y > 0L ~ y * bump(.x))), r = cor(y, y)),
    function(d, bump, .x = 10) filter(group_by(d, g), dplyr::case_when(y > 0L ~ y > bump(.x)))
  )
  for (v in verbs) {
    expect_same_call_count(f75_df, v, f75_bump_times)
  }
  expect_same_rng_use(f75_df, function(d, .x = 5) {
    mutate(group_by(d, g), s = dplyr::case_when(y > 0L ~ runif(1, max = .x)))
  })
})

test_that("F75: with_order() runs a function given by name or as a literal as dplyr does", {
  skip_if_no_gpu()
  by_name <- list(
    function(d, bump) mutate(group_by(d, g), s = y + dplyr::with_order(c(2, 1), bump, c(1, 2))[1]),
    function(d, bump) filter(group_by(d, g), y < 10 * dplyr::with_order(c(2, 1), bump, c(1, 2))[1] + 15),
    function(d, bump) summarise(d, s = sum(y + dplyr::with_order(c(2, 1), bump, c(1, 2))[1]), r = cor(y, y))
  )
  for (v in by_name) {
    expect_same_call_count(f75_df, v, f75_bump_times)
  }
  df <- tibble::tibble(g = c(1L, 1L, 2L, 2L), x = c(1, 2, 3, 4))
  literal <- list(
    function(d, bump) mutate(group_by(d, g), y = x + dplyr::with_order(c(2, 1), function(v) bump(v), c(1, 2))[1]),
    function(d, bump) filter(group_by(d, g), x > dplyr::with_order(c(2, 1), \(v) bump(v), c(1, 2))[1]),
    function(d, bump) {
      summarise(d, s = sum(x) + dplyr::with_order(c(2, 1), function(v) bump(v), c(1, 2))[1], r = cor(x, x))
    }
  )
  for (v in literal) {
    expect_same_call_count(df, v, f75_bump_times)
  }
})

# The across() expansion evaluates `.cols` (tidyselect) before the parse, and a
# CPU exit after it hands dplyr the original call, which evaluates it again.
test_that("F75: a call in .cols runs once when the across() falls back", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L, 2L), x = c(1, 2, 3, 4), y = c(4, 3, 2, 1))
  myf <- function(v) v * 10
  cols_fn <- function(tick) {
    list(function() {
      tick()
      c("x", "y")
    })
  }
  verbs <- list(
    function(d, cols_fn) mutate(group_by(d, g), across(all_of(cols_fn()), ~ myf(.x))),
    function(d, cols_fn) summarise(group_by(d, g), across(all_of(cols_fn()), ~ sum(myf(.x)))),
    function(d, cols_fn) summarise(d, across(all_of(cols_fn()), ~ sum(myf(.x)))),
    function(d, cols_fn) filter(group_by(d, g), if_any(all_of(cols_fn()), ~ myf(.x) > 30))
  )
  for (v in verbs) {
    expect_same_call_count(df, v, cols_fn)
  }
})

test_that("F75: the fallback notice names the offending call", {
  skip_if_no_gpu()
  bump <- function() 1
  withr::local_options(cuplyr.fallback = "error")
  gd <- group_by(tbl_gpu(tibble::tibble(g = c(1L, 1L, 2L), x = c(1, 2, 3))), g)
  expect_error(summarise(gd, s = sum(x + bump())), "bump\\(\\)", class = "cuplyr_error_fallback")
  expect_error(mutate(gd, y = x + bump()), "bump\\(\\)", class = "cuplyr_error_fallback")
  expect_error(filter(gd, x > bump()), "bump\\(\\)", class = "cuplyr_error_fallback")
  expect_error(transmute(gd, y = x + bump()), "bump\\(\\)", class = "cuplyr_error_fallback")
})

# --- the syntactic classifier ------------------------------------------------

# An environment where dplyr's functions are found, as with dplyr attached (the
# test environment itself has it not), plus `...`.
f75_env <- function(...) rlang::env(asNamespace("dplyr"), ...)

f75_impure <- function(expr, env = f75_env()) {
  schema <- list(names = c("g", "x", "y"), types = c("INT32", "FLOAT64", "INT32"))
  !is.null(impure_const_call_text(list(rlang::new_quosure(expr, env)), schema))
}

f75_expect_pure <- function(exprs, env = f75_env()) {
  for (e in exprs) {
    expect_false(f75_impure(e, env), info = rlang::expr_deparse(e))
  }
}

f75_expect_impure <- function(exprs, env = f75_env()) {
  for (e in exprs) {
    expect_true(f75_impure(e, env), info = rlang::expr_deparse(e))
  }
}

test_that("F75: the classifier allows pure shapes and flags the rest", {
  f75_expect_pure(rlang::exprs(
    sum(x),
    x %in% c(1, 3),
    sum(y * seq_len(1)),
    max(x - lim$v, na.rm = TRUE),
    y + .env$k,
    x > as.Date("2020-01-01"),
    base::abs(x) + dplyr::n(),
    across(c(x, y), ~ .x + 1),
    across(where(is.numeric), mean),
    if_any(c(x, y), ~ .x > 1)
  ))
  env <- f75_env(bump = function() 1, lim = list(v = 2), k = 2)
  f75_expect_impure(rlang::exprs(
    x + bump(),
    sum(x + runif(1)),
    x + Sys.time(),
    { z <- 1; x + z },
    sapply(1:3, identity),
    x + lim$fn(),
    across(c(x, y), ~ .x + bump()),
    across(c(x, y), list(a = function(v) v + bump())),
    f(n()),
    mypkg::c(1, 2)
  ), env)
  # a masked base name
  f75_expect_impure(rlang::exprs(y %in% c(1, 2)), f75_env(c = function(...) base::c(...)))
  # an embedded quosure keeps its own environment
  q <- rlang::new_quosure(quote(bump()), env)
  f75_expect_impure(list(rlang::expr(x + !!q)))
})

# A call over pick()/c_across() goes to dplyr whole through the deferred
# fallback, before cuplyr evaluates its selection; it is not reported as impure.
test_that("F75: a call over pick() or c_across() is not reported as impure", {
  env <- f75_env(bumpv = function(v) v, bump = function() 1)
  f75_expect_pure(rlang::exprs(
    sum(pick(all_of(bump()))),
    rowSums(pick(g, x)),
    bumpv(c_across(c(x, y)))
  ), env)
  # a column-free impure call next to one still is
  f75_expect_impure(rlang::exprs(rowSums(pick(g, x)) + bumpv(1)), env)
})

test_that("F75: the formals of a lambda stand for columns, a side effect in its body is still caught", {
  env <- f75_env(roll_mean = roll_mean, bump = function() 1)
  f75_expect_pure(rlang::exprs(
    across(c(x, y), ~ roll_mean(.x, 2)),
    across(c(x, y), ~ startsWith(as.character(.x), "a")),
    across(c(x, y), function(v) max(v) - mean(v)),
    across(c(x, y), \(v) roll_mean(v, 2)),
    if_any(c(x), list(a = ~ .x > 1, b = ~ .x < 0)),
    # a lambda over a real column
    sapply(x, function(i) i + 1)
  ), env)
  f75_expect_impure(rlang::exprs(
    across(c(x, y), ~ .x + bump()),
    across(c(x, y), function(v) v + bump()),
    # a lambda does not make the call around it read a column
    x + sapply(1:3, function(i) i + 1),
    sapply(1:3, function(i) { n_calls <<- n_calls + i }),
    sapply(1:3, ~ .x + 1)
  ), env)
})

# A lambda's formals stand for a column only where cuplyr's across() expansion
# replaces them: the `.fns` of a dot-level across()/if_any()/if_all() that the
# expansion inlines. Anywhere else (a two-sided formula, a function literal
# passed to with_order(), a nested across()) they are ordinary variables, and
# a call over them is column-free.
test_that("F75: formals are bound only in an inlined .fns position", {
  env <- f75_env(bump = function(v) v, .x = 10, roll_mean = roll_mean)
  f75_expect_impure(rlang::exprs(
    # case_when()'s `cond ~ value`: `.x` is the caller's variable
    case_when(x > 0 ~ bump(.x)),
    sum(case_when(x > 0 ~ x * bump(.x))),
    case_when(x > 0 ~ runif(1, max = nrow(.))),
    # a function literal that is not a .fns
    x + with_order(c(2, 1), function(v) bump(v), c(1, 2)),
    x + with_order(c(2, 1), \(v) bump(v), c(1, 2)),
    # a nested across() is not expanded (dplyr runs the call)
    sum(across(x, ~ bump(.x))),
    # a lambda the expansion does not inline: `.y`/`..1`, two formals, extra args
    across(x, ~ bump(.y)),
    across(x, ~ bump(..1)),
    across(x, function(v, w) bump(v)),
    across(x, function(v) bump(v), 2)
  ), env)
  # every inlined shape: named .fns, a list, `dplyr::`, `{{ fn }}`
  f75_expect_pure(rlang::exprs(
    across(.fns = ~ bump(.x), .cols = c(x, y)),
    across(x, list(a = ~ bump(.x), b = \(v) bump(v))),
    dplyr::if_all(c(x, y), ~ bump(.) > 1),
    # a two-sided formula inside an across() lambda inherits the lambda's formals
    across(c(x, y), ~ case_when(.x > 1 ~ bump(.x), .default = .x))
  ), env)
  q <- rlang::new_quosure(quote(~ bump(.x)), env)
  f75_expect_pure(list(rlang::expr(across(x, !!q))), env)
  f75_expect_impure(list(rlang::expr(across(x, list(!!q, ~ .x + bump(1))))), env)
})

test_that("F75: the allowlist holds the pre-registry natives and common deterministic base functions", {
  f75_expect_pure(rlang::exprs(
    startsWith("abc", "a"), endsWith("abc", "c"), roll_mean(1:5, 2),
    head(c(1, 2, 3), 2), tail(c(1, 2, 3), 1), format(2.5),
    match("b", c("a", "b")), unlist(list(1, 2)), as.vector(1:3),
    getOption("digits"), switch("a", a = 1, 2), suppressWarnings(as.integer("a"))
  ), f75_env(roll_mean = roll_mean))
})

# A column-free call in `.cols` is checked like any other; the tidyselect
# helpers are pure.
test_that("F75: .cols is walked, tidyselect helpers are pure", {
  env <- f75_env(cols_fn = function() "x", vars = c("x", "y"))
  f75_expect_impure(rlang::exprs(
    across(all_of(cols_fn()), mean),
    if_any(any_of(cols_fn()), ~ .x > 1)
  ), env)
  f75_expect_pure(rlang::exprs(
    across(all_of(vars), mean), across(any_of(c("x", "z")), mean),
    across(where(is.numeric), mean), across(where(~ is.numeric(.x)), mean),
    across(starts_with("x") | ends_with("y"), mean), across(contains("x"), mean),
    across(matches("^x"), mean), across(everything(), mean),
    across(last_col(), mean), across(num_range("x", 1:2), mean),
    across(!c(g), mean), across(-g, mean), across(x:y, mean),
    across(c("x", "y"), mean), across(paste0("x", ""), mean),
    if_all(tidyselect::all_of(vars), ~ .x > 0)
  ), env)
  # without dplyr or tidyselect attached, tidyselect still finds its helpers
  f75_expect_pure(rlang::exprs(across(starts_with("x"), mean)), rlang::env(baseenv()))
})

# Everything the native `.cols` resolver (selection_is_type_only()) accepts is
# pure, or the `.cols` walk would send a native selection to the CPU.
test_that("F75: the allowlist covers the native .cols resolver", {
  expect_true(all(c(base_type_test_names, "inherits", name_builder_fns) %in% ir_pure_names()))
  env <- f75_env(lk = data.frame(x = 1))
  f75_expect_pure(rlang::exprs(
    across(where(~ is.double(.x)), sum),
    across(where(\(v) inherits(v, "Date")), ~ .x + 1),
    across(where(~ !is.factor(.x) && !is.ordered(.x)), ~ .x * 2),
    if_any(where(~ is.integer(.x)), ~ .x > 2),
    across(any_of(colnames(lk)), sum),
    across(all_of(grep("^x", names(lk), value = TRUE)), sum),
    across(all_of(head(sort(union(names(lk), "y")), 2)), sum)
  ), env)
  # a user function named like a type test is not the base one
  f75_expect_impure(
    rlang::exprs(across(where(~ is.double(.x)), sum)),
    rlang::env(env, is.double = function(x) TRUE)
  )
})

# with_order() calls its `fun`: a closure passed by name is a user call the
# walk cannot see, so with_order() itself is not pure (it stays a pre-registry
# head for the parser). order_by() takes a call, which is walked.
test_that("F75: with_order() is not pure, order_by() over a pure call is", {
  env <- f75_env(bumpv = function(v) v)
  expect_false("with_order" %in% ir_pure_names())
  expect_true("with_order" %in% ir_pre_registry_fns)
  f75_expect_impure(rlang::exprs(
    x + with_order(c(2, 1), bumpv, c(1, 2))[1],
    x + dplyr::with_order(c(2, 1), cumsum, c(1, 2))[1],
    x + order_by(c(2, 1), bumpv(c(1, 2)))[1]
  ), env)
  f75_expect_pure(rlang::exprs(
    with_order(x, cumsum, y),
    x + order_by(c(2, 1), cumsum(c(1, 2)))[1]
  ), env)
})

test_that("F75: the canonical lookup does not load a namespace or cache its absence", {
  # A real installed namespace that is not loaded right now, so a lookup that
  # loaded it would make this fail. It is picked at run time among base R's
  # little-used packages, so the answer doesn't depend on which tests ran
  # before in this process.
  candidates <- c("stats4", "tcltk", "splines", "parallel", "compiler", "grid")
  candidates <- candidates[vapply(candidates, function(p) nzchar(system.file(package = p)), logical(1))]
  unloaded <- candidates[!vapply(candidates, isNamespaceLoaded, logical(1))]
  skip_if(length(unloaded) == 0L, "every candidate namespace is already loaded in this session")
  real <- unloaded[[1L]]
  local_mocked_bindings(ir_canonical_namespaces = c("dplyr", real))
  withr::defer(rm(list = intersect("f75_lookup_probe", ls(ir_canonical_memo)), envir = ir_canonical_memo))
  fns <- ir_canonical_fns("f75_lookup_probe")
  expect_false(isNamespaceLoaded(real))
  expect_true(real %in% ir_canonical_memo[["f75_lookup_probe"]]$unloaded)
  expect_length(fns, 0L)
})

test_that("F75: the canonical memo is redone once a namespace it skipped is loaded", {
  # a memo taken while `stats` was "not loaded" holds no stats function; stats
  # is loaded now, so the lookup is redone and finds stats::sd
  withr::defer(rm(list = "sd", envir = ir_canonical_memo))
  assign("sd", list(fns = list(), unloaded = "stats"), envir = ir_canonical_memo)
  fns <- ir_canonical_fns("sd")
  expect_true(any(vapply(fns, identical, logical(1), stats::sd)))
  expect_false("stats" %in% ir_canonical_memo[["sd"]]$unloaded)
  # and a memo whose skipped namespaces are all still unloaded is kept
  assign("sd", list(fns = list("kept"), unloaded = "f75.no.such.namespace"), envir = ir_canonical_memo)
  expect_identical(ir_canonical_fns("sd"), list("kept"))
})
