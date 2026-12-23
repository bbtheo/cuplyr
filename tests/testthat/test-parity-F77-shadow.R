# A user function that shadows the name of a native op is the function dplyr calls: R's
# lookup from the quosure's environment finds the user's `abs()` before `base::abs()`.
# cuplyr must not map such a call to its built-in op. `pkg::fn` is resolved as written.
# Base functions, a qualified call next to a shadow, a non-function variable with an op's
# name, an identical alias, and a shadow outside the quosure's scope all stay native.

f77_df <- function() {
  tibble::tibble(
    g = c(1L, 1L, 2L, 2L, 3L),
    x = c(-1.5, 2, NA, 4, -0.25),
    i = c(3L, -2L, 5L, 1L, NA),
    s = c("ab", "c", NA, "dddd", "Ee"),
    d = as.Date("2020-01-01") + c(0L, 400L, 800L, 1200L, 1600L)
  )
}

# --- a shadow in the test's own environment ---

test_that("F77: math shadows in mutate() are the user's functions", {
  skip_if_no_gpu()
  df <- f77_df()
  abs <- function(x) -x * 10
  sqrt <- function(x) x + 1000
  round <- function(x, digits = 0) x * 3
  expect_dplyr_both(df, function(d) mutate(d, y = abs(x)))
  expect_dplyr_both(df, function(d) mutate(d, y = abs(i)))
  expect_dplyr_both(df, function(d) mutate(d, y = sqrt(x) + 1))
  expect_dplyr_both(df, function(d) mutate(d, y = round(x)))
  expect_dplyr_both(df, function(d) transmute(d, y = abs(x) * 2, g))
})

test_that("F77: string shadows in mutate() are the user's functions", {
  skip_if_no_gpu()
  df <- f77_df()
  nchar <- function(x, ...) 99L
  toupper <- function(x) paste0("U", x)
  expect_dplyr_both(df, function(d) mutate(d, y = nchar(s)))
  expect_dplyr_both(df, function(d) mutate(d, y = toupper(s)))
  expect_dplyr_both(df, function(d) mutate(d, y = paste0(toupper(s), "-")))
})

test_that("F77: window shadows in mutate() are the user's functions", {
  skip_if_no_gpu()
  df <- f77_df()
  lag <- function(x, ...) x * 7
  cumsum <- function(x) rev(x)
  mean <- function(x, ...) -1
  expect_dplyr_both(df, function(d) mutate(d, y = lag(x)))
  expect_dplyr_both(df, function(d) mutate(d, y = cumsum(i)))
  expect_dplyr_both(df, function(d) mutate(d, y = x - mean(x)))
  expect_dplyr_both(df, function(d) mutate(group_by(d, g), y = mean(x)))
  expect_dplyr_both(df, function(d) mutate(d, y = mean(x), .by = g))
  expect_dplyr_both(df, function(d) mutate(group_by(d, g), y = lag(x)))
})

test_that("F77: if_else()/case_when() shadows, and a shadow inside them", {
  skip_if_no_gpu()
  df <- f77_df()
  if_else <- function(condition, true, false, ...) 55
  case_when <- function(...) 7
  abs <- function(x) -x * 10
  expect_dplyr_both(df, function(d) mutate(d, y = if_else(x > 0, 1, 2)))
  expect_dplyr_both(df, function(d) mutate(d, y = case_when(x > 0 ~ 1, .default = 2)))
  expect_dplyr_both(df, function(d) mutate(d, y = dplyr::case_when(abs(x) > 5 ~ "big", .default = "small")))
  expect_dplyr_both(df, function(d) mutate(d, y = dplyr::if_else(abs(i) > 0, "pos", "neg")))
})

test_that("F77: shadows in filter() and filter_out() predicates", {
  skip_if_no_gpu()
  df <- f77_df()
  abs <- function(x) -x * 10
  is.na <- function(x) rep(TRUE, length(x))
  mean <- function(x, ...) 0
  expect_dplyr_both(df, function(d) filter(d, abs(x) > 3))
  expect_dplyr_both(df, function(d) filter(d, !is.na(x)))
  expect_dplyr_both(df, function(d) filter(d, abs(i) > 0, x < 10))
  expect_dplyr_both(df, function(d) filter(group_by(d, g), x > mean(x)))
  expect_dplyr_both(df, function(d) filter(d, x > mean(x), .by = g))
  expect_dplyr_both(df, function(d) filter_out(d, abs(i) > 10))
})

test_that("F77: aggregate shadows in summarise()", {
  skip_if_no_gpu()
  df <- f77_df()
  mean <- function(x, ...) -1
  sum <- function(x, ...) 42
  n_distinct <- function(...) 123L
  n <- function() 99L
  expect_dplyr_both(df, function(d) summarise(d, m = mean(x)))
  expect_dplyr_both(df, function(d) summarise(d, m = sum(i)))
  expect_dplyr_both(df, function(d) summarise(d, m = n_distinct(g)))
  expect_dplyr_both(df, function(d) summarise(d, k = n()))
  expect_dplyr_both(df, function(d) summarise(group_by(d, g), m = sum(i), k = n()))
  expect_dplyr_both(df, function(d) summarise(d, m = mean(x), .by = g), arrange_by = "g")
  expect_dplyr_both(df, function(d) summarise(group_by(d, g), m = base::max(x, na.rm = TRUE), s = sum(x)))
})

test_that("F77: a shadow inside an aggregate's argument", {
  skip_if_no_gpu()
  df <- f77_df()
  abs <- function(x) -x * 10
  expect_dplyr_both(df, function(d) summarise(d, m = base::sum(abs(i), na.rm = TRUE)))
  expect_dplyr_both(df, function(d) summarise(group_by(d, g), m = base::mean(abs(x))))
  expect_dplyr_both(df, function(d) summarise(d, m = base::max(abs(x), na.rm = TRUE), n = dplyr::n()))
})

test_that("F77: shadows in arrange(), slice_min()/slice_max() and top_n()", {
  skip_if_no_gpu()
  df <- f77_df()
  abs <- function(x) -x * 10
  expect_dplyr_both(df, function(d) arrange(d, abs(i)))
  expect_dplyr_both(df, function(d) arrange(d, desc(abs(x))))
  expect_dplyr_both(df, function(d) slice_min(d, abs(i), n = 2))
  expect_dplyr_both(df, function(d) slice_max(d, abs(x), n = 2))
  expect_dplyr_both(df, function(d) dplyr::top_n(d, 2, abs(i)))
})

test_that("F77: shadows in group_by(), count(), tally(), add_count() and distinct()", {
  skip_if_no_gpu()
  df <- f77_df()
  abs <- function(x) -x * 10
  expect_dplyr_both(df, function(d) summarise(group_by(d, a = abs(i)), k = dplyr::n()), arrange_by = "a")
  expect_dplyr_both(df, function(d) count(d, a = abs(i)), arrange_by = "a")
  expect_dplyr_both(df, function(d) count(d, g, wt = abs(i)))
  expect_dplyr_both(df, function(d) tally(d, wt = abs(i)))
  expect_dplyr_both(df, function(d) add_count(d, g, wt = abs(i)))
  expect_dplyr_both(df, function(d) distinct(d, a = abs(i)), arrange_by = "a")
})

test_that("F77: shadows in across()/if_any()/if_all() lambdas and .fns", {
  skip_if_no_gpu()
  df <- f77_df()
  abs <- function(x) -x * 10
  mean <- function(x, ...) -1
  expect_dplyr_both(df, function(d) mutate(d, across(c(x, i), ~ abs(.x))))
  expect_dplyr_both(df, function(d) mutate(d, across(c(x, i), function(v) abs(v) + 1)))
  expect_dplyr_both(df, function(d) summarise(d, across(c(x, i), ~ mean(.x))))
  expect_dplyr_both(df, function(d) summarise(group_by(d, g), across(c(x, i), ~ mean(.x, na.rm = TRUE))))
  expect_dplyr_both(df, function(d) filter(d, if_any(c(x, i), ~ abs(.x) > 10)))
  expect_dplyr_both(df, function(d) filter(d, if_all(c(x, i), ~ abs(.x) < 0)))
  expect_dplyr_both(df, function(d) mutate(d, across(c(x, i), abs)))
  expect_dplyr_both(df, function(d) summarise(d, across(c(x, i), list(m = mean))))
})

test_that("F77: rowwise verbs use the user's shadow", {
  skip_if_no_gpu()
  df <- f77_df()
  max <- function(...) -1
  abs <- function(x) -x * 10
  expect_dplyr_both(df, function(d) mutate(rowwise(d), m = max(x, i)))
  expect_dplyr_both(df, function(d) mutate(rowwise(d), m = abs(x)))
})

test_that("F77: reframe() uses the user's shadow", {
  skip_if_no_gpu()
  df <- f77_df()
  abs <- function(x) -x * 10
  expect_dplyr_both(df, function(d) reframe(d, a = abs(i)))
})

test_that("F77: an operator shadow is the user's operator", {
  skip_if_no_gpu()
  df <- f77_df()
  expect_dplyr_both(df, function(d) {
    `+` <- function(e1, e2) base::`-`(e1, e2)
    mutate(d, y = x + i)
  })
  expect_dplyr_both(df, function(d) {
    `>` <- function(e1, e2) base::`<`(e1, e2)
    filter(d, x > 0)
  })
})

test_that("F77: a shadow in a column-free call next to a column", {
  skip_if_no_gpu()
  df <- f77_df()
  abs <- function(x) -x * 10
  mean <- function(x, ...) 100
  expect_dplyr_both(df, function(d) mutate(d, y = x + abs(-2)))
  expect_dplyr_both(df, function(d) filter(d, x < mean(c(1, 3))))
  expect_dplyr_both(df, function(d) mutate(group_by(d, g), y = x + abs(-2)))
  expect_dplyr_both(df, function(d) summarise(d, m = base::sum(x + abs(1), na.rm = TRUE)))
})

# --- a shadow in an enclosing function ---

test_that("F77: a shadow defined by the function that calls the verb", {
  skip_if_no_gpu()
  df <- f77_df()
  expect_dplyr_both(df, function(d) {
    abs <- function(x) -x * 10
    mean <- function(x, ...) -1
    d <- mutate(d, y = abs(x))
    summarise(group_by(d, g), m = mean(y))
  })
})

test_that("F77: a shadow in a closure's enclosing environment", {
  skip_if_no_gpu()
  df <- f77_df()
  make_pipe <- function() {
    nchar <- function(x, ...) as.double(base::nchar(x)) + 0.5
    function(d) filter(mutate(d, n = nchar(s)), nchar(s) > 2)
  }
  expect_dplyr_both(df, make_pipe())
  make_pipe2 <- function() {
    sum <- function(x, ...) 42
    inner <- function() function(d) summarise(group_by(d, g), s = sum(i))
    inner()
  }
  expect_dplyr_both(df, make_pipe2())
})

# --- a global shadow ---

test_that("F77: a global shadow is the user's function", {
  skip_if_no_gpu()
  df <- f77_df()
  ge <- globalenv()
  assign("abs", function(x) -x * 10, envir = ge)
  assign("mean", function(x, ...) -1, envir = ge)
  assign("nchar", function(x, ...) 99L, envir = ge)
  withr::defer(rm(list = c("abs", "mean", "nchar"), envir = ge))
  # the pipelines' environment is the global one, as for code typed at the console
  p1 <- function(d) dplyr::mutate(d, y = abs(x))
  p2 <- function(d) dplyr::summarise(dplyr::group_by(d, g), m = mean(x))
  p3 <- function(d) dplyr::filter(d, nchar(s) > 50)
  environment(p1) <- ge
  environment(p2) <- ge
  environment(p3) <- ge
  expect_dplyr_both(df, p1)
  expect_dplyr_both(df, p2)
  expect_dplyr_both(df, p3)
})

# --- qualified calls ---

test_that("F77: base::/dplyr::-qualified calls next to a shadow stay native", {
  skip_if_no_gpu()
  df <- f77_df()
  abs <- function(x) -x * 10
  nchar <- function(x, ...) 99L
  lag <- function(x, ...) x * 7
  if_else <- function(condition, true, false, ...) 55
  mean <- function(x, ...) -1
  n_distinct <- function(...) 123L
  expect_dplyr_native(df, function(d) mutate(d, y = base::abs(x), z = base::nchar(s)))
  expect_dplyr_native(df, function(d) mutate(d, y = dplyr::lag(x)))
  expect_dplyr_native(df, function(d) mutate(d, y = dplyr::if_else(x > 0, 1, 2)))
  expect_dplyr_native(df, function(d) filter(d, base::abs(x) > 1))
  expect_dplyr_native(df, function(d) summarise(group_by(d, g), m = base::mean(x), k = dplyr::n_distinct(i)))
})

test_that("F77: pkg::fn naming another package's function is that function", {
  skip_if_no_gpu()
  df <- f77_df()
  # stats::lag() is not dplyr::lag(): on a plain vector it returns it unchanged
  # (as.numeric(): drop the `tsp` attribute stats::lag() sets, which a GPU column cannot hold)
  expect_dplyr_both(df, function(d) mutate(d, y = as.numeric(stats::lag(x))))
  expect_dplyr_both(df, function(d) mutate(group_by(d, g), y = stats::lag(i)))
})

test_that("F77: data.table::second() is not lubridate::second()", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  skip_if_not_installed("lubridate")
  df <- tibble::tibble(t = as.POSIXct("2020-01-01 10:20:30.5", tz = "UTC") + c(0, 3600, 1))
  expect_dplyr_both(df, function(d) mutate(d, a = data.table::second(t), b = lubridate::second(t)))
})

# --- controls: dplyr recognises these by name ---

test_that("F77: names dplyr itself resolves ignore a shadow", {
  skip_if_no_gpu()
  df <- f77_df()
  desc <- function(x) x * 0
  sum <- function(x, ...) 42
  n <- function() 99L
  # arrange() strips a top-level desc() by name
  expect_dplyr_both(df, function(d) arrange(d, desc(i)))
  # count()/tally()/add_count() build base::sum() / dplyr::n() themselves
  expect_dplyr_both(df, function(d) count(d, g))
  expect_dplyr_both(df, function(d) count(d, g, wt = i))
  expect_dplyr_both(df, function(d) tally(group_by(d, g), wt = x))
  expect_dplyr_both(df, function(d) add_count(d, g, wt = i))
  expect_dplyr_both(df, function(d) add_count(d, g))
})

# --- controls: no shadow in scope ---

test_that("F77: base functions without a shadow stay native", {
  skip_if_no_gpu()
  df <- f77_df()
  expect_dplyr_native(df, function(d) mutate(d, y = abs(x), z = sqrt(abs(x)), w = nchar(s)))
  # (dplyr is not attached: a bare lag() is stats::lag())
  expect_dplyr_native(df, function(d) mutate(d, y = dplyr::lag(x), z = cumsum(i)))
  expect_dplyr_native(df, function(d) {
    mutate(d, y = dplyr::if_else(x > 0, 1, 2), z = dplyr::case_when(i > 2 ~ "a", .default = "b"))
  })
  expect_dplyr_native(df, function(d) filter(d, abs(x) > 1, !is.na(i)))
  expect_dplyr_native(df, function(d) {
    summarise(d, m = mean(x, na.rm = TRUE), s = sum(i, na.rm = TRUE), k = n(), u = n_distinct(g))
  })
  expect_dplyr_native(df, function(d) summarise(group_by(d, g), m = mean(x), k = n()))
  expect_dplyr_native(df, function(d) mutate(group_by(d, g), y = x - mean(x)))
  expect_dplyr_native(df, function(d) arrange(d, desc(x), i))
  expect_dplyr_native(df, function(d) mutate(d, across(c(x, i), ~ abs(.x))))
  expect_dplyr_native(df, function(d) count(d, g, wt = i))
})

test_that("F77: a non-function variable with an op's name is not a shadow", {
  skip_if_no_gpu()
  df <- f77_df()
  abs <- 5
  mean <- "not a function"
  nchar <- list(1)
  expect_dplyr_native(df, function(d) mutate(d, y = abs(x) + abs, z = nchar(s)))
  expect_dplyr_native(df, function(d) summarise(group_by(d, g), m = mean(x)))
  # a column with an op's name does not hide the function either
  df2 <- dplyr::mutate(df, abs = 7)
  expect_dplyr_native(df2, function(d) mutate(d, y = abs(x) + abs))
})

test_that("F77: an identical alias of the base function stays native", {
  skip_if_no_gpu()
  df <- f77_df()
  abs <- base::abs
  mean <- base::mean
  lag <- dplyr::lag
  expect_dplyr_native(df, function(d) mutate(d, y = abs(x), z = lag(i)))
  expect_dplyr_native(df, function(d) summarise(group_by(d, g), m = mean(x)))
})

test_that("F77: a shadow outside the quosure's scope is not seen", {
  skip_if_no_gpu()
  df <- f77_df()
  other <- function() {
    abs <- function(x) -x * 10
    abs
  }
  shadow <- other()
  expect_false(identical(shadow, base::abs))
  expect_dplyr_native(df, function(d) mutate(d, y = abs(x)))
})

test_that("F77: the check is per call: a shadow does not leak into later calls", {
  skip_if_no_gpu()
  df <- f77_df()
  with_shadow <- function(d) {
    abs <- function(x) -x * 10
    mutate(d, y = abs(x))
  }
  plain <- function(d) mutate(d, y = abs(x))
  # native, then shadowed, then native again
  expect_dplyr_native(df, plain)
  expect_dplyr_both(df, with_shadow)
  expect_dplyr_native(df, plain)
  expect_dplyr_both(df, with_shadow)
})

# --- edge cases ---

test_that("F77: a shadow on zero-row input", {
  skip_if_no_gpu()
  df <- f77_df()[0, ]
  abs <- function(x) -x * 10
  mean <- function(x, ...) -1
  nchar <- function(x, ...) as.double(base::nchar(x))
  expect_dplyr_both(df, function(d) mutate(d, y = abs(x), z = nchar(s)))
  expect_dplyr_both(df, function(d) summarise(d, m = mean(x)))
  expect_dplyr_both(df, function(d) filter(d, abs(x) > 1))
})

test_that("F77: a shadow's result type is the user's", {
  skip_if_no_gpu()
  df <- f77_df()
  abs <- function(x) as.character(x)
  nchar <- function(x, ...) base::nchar(x) > 1
  round <- function(x, ...) as.integer(base::round(x))
  expect_dplyr_both(df, function(d) mutate(d, y = abs(i), z = nchar(s), w = round(x)))
})

test_that("F77: a shadow's error and warning are raised", {
  skip_if_no_gpu()
  df <- f77_df()
  pipe_err <- function(d) {
    abs <- function(x) stop("boom from user abs")
    collect(mutate(d, y = abs(x)))
  }
  expect_error(pipe_err(df), "boom from user abs")
  expect_error(pipe_err(tbl_gpu(df)), "boom from user abs")
  expect_error(pipe_err(as_lazy(tbl_gpu(df))), "boom from user abs")

  pipe_warn <- function(d) {
    mean <- function(x, ...) {
      warning("user mean warns")
      -1
    }
    collect(summarise(d, m = mean(x)))
  }
  expect_warning(pipe_warn(df), "user mean warns")
  expect_warning(pipe_warn(tbl_gpu(df)), "user mean warns")
  expect_warning(pipe_warn(as_lazy(tbl_gpu(df))), "user mean warns")
})

test_that("F77: a shadow runs as often as dplyr runs it", {
  skip_if_no_gpu()
  df <- f77_df()
  counts <- integer()
  run <- function(d, verb) {
    k <- 0L
    abs <- function(x) {
      k <<- k + 1L
      -x * 10
    }
    out <- collect(verb(d, abs))
    counts <<- c(counts, k)
    out
  }
  verbs <- list(
    function(d, abs) mutate(d, y = abs(x)),
    function(d, abs) mutate(group_by(d, g), y = abs(x)),
    function(d, abs) filter(d, abs(x) > 1),
    function(d, abs) summarise(group_by(d, g), m = base::sum(abs(x)))
  )
  for (verb in verbs) {
    for (lazy in c(FALSE, TRUE)) {
      counts <- integer()
      pipeline <- function(d) run(d, verb)
      if (lazy) expect_same_as_dplyr_lazy(df, pipeline) else expect_same_as_dplyr(df, pipeline)
      expect_length(counts, 2L)
      expect_identical(counts[[2]], counts[[1]],
                       info = sprintf("abs() calls: dplyr %d, GPU %d (lazy = %s)", counts[[1]], counts[[2]], lazy))
    }
  }
})

# --- .fns values, with_order(), promises, failed pkg::fn ---

test_that("F77: a .fns closure or formula value calls its own environment's shadow", {
  skip_if_no_gpu()
  df <- f77_df()
  make_f <- function() {
    abs <- function(x) -x * 10
    function(v) abs(v)
  }
  f <- make_f()
  make_lam <- function() {
    abs <- function(x) -x * 10
    ~ abs(.x)
  }
  lam <- make_lam()
  make_m <- function() {
    mean <- function(x, ...) -1
    function(v) mean(v, na.rm = TRUE)
  }
  m <- make_m()
  make_p <- function() {
    abs <- function(x) -x * 10
    function(v) abs(v) > 10
  }
  p <- make_p()
  make_q <- function() {
    abs <- function(x) -x * 10
    function(v) abs(v) < 0
  }
  q <- make_q()
  expect_dplyr_both(df, function(d) mutate(d, across(c(x, i), f)))
  expect_dplyr_both(df, function(d) mutate(d, across(c(x, i), lam)))
  expect_dplyr_both(df, function(d) mutate(d, across(c(x, i), !!f)))
  expect_dplyr_both(df, function(d) mutate(d, across(c(x, i), list(a = f, b = lam))))
  expect_dplyr_both(df, function(d) summarise(group_by(d, g), across(c(x, i), m)))
  expect_dplyr_both(df, function(d) filter(d, if_any(c(x, i), p)))
  expect_dplyr_both(df, function(d) filter(group_by(d, g), if_all(c(x, i), q)))
})

test_that("F77: a .fns closure value with no shadow stays native", {
  skip_if_no_gpu()
  df <- f77_df()
  f <- function(v) abs(v) + 1
  lam <- ~ sqrt(abs(.x))
  expect_dplyr_native(df, function(d) mutate(d, across(c(x, i), f)))
  expect_dplyr_native(df, function(d) mutate(d, across(c(x, i), lam)))
})

test_that("F77: with_order()'s fun is the user's function", {
  skip_if_no_gpu()
  df <- tibble::tibble(o = c(3L, 1L, 2L, 5L, 4L), x = c(1, 2, 3, 4, 5))
  cumsum <- function(x) x * 100
  expect_dplyr_both(df, function(d) mutate(d, y = dplyr::with_order(o, cumsum, x)))
  expect_dplyr_both(df, function(d) mutate(d, y = dplyr::order_by(o, cumsum(x))))
})

test_that("F77: with_order() over a base function stays native", {
  skip_if_no_gpu()
  df <- tibble::tibble(o = c(3L, 1L, 2L, 5L, 4L), x = c(1, 2, 3, 4, 5))
  expect_dplyr_native(df, function(d) mutate(d, y = dplyr::with_order(o, cumsum, x)))
})

test_that("F77: the check forces no promise dplyr leaves alone", {
  skip_if_no_gpu()
  df <- f77_df()
  # the column `x` masks the argument: dplyr never evaluates its default
  f <- function(d, x = stop("promise x forced")) mutate(d, y = x + 1)
  expect_dplyr_both(df, function(d) f(d))
  forced <- 0L
  h <- function(d, i = {
    forced <<- forced + 1L
    1L
  }) filter(d, i > 0)
  out <- collect(h(tbl_gpu(df)))
  expect_identical(forced, 0L)
  expect_equal(tibble::as_tibble(out), h(df))
  # an argument named like a column, given an undefined symbol
  s <- function(d, var) summarise(d, m = mean(var))
  df2 <- tibble::tibble(var = c(1, 2, 3))
  expect_dplyr_native(df2, function(d) s(d, not_defined_anywhere))
})

test_that("F77: pkg::fn that pkg does not export is dplyr's error", {
  skip_if_no_gpu()
  df <- f77_df()
  pipe <- function(d) collect(mutate(d, y = dplyr::abs(x)))
  expect_error(pipe(df), "not an exported object")
  expect_error(pipe(tbl_gpu(df)), "not an exported object")
  expect_error(pipe(as_lazy(tbl_gpu(df))), "not an exported object")
})

test_that("F77: shadows in rowwise filter/summarise/transmute, slice() and after lazy ops", {
  skip_if_no_gpu()
  df <- f77_df()
  abs <- function(x) -x * 10
  mean <- function(x, ...) -1
  expect_dplyr_both(df, function(d) filter(rowwise(d), abs(x) > 10))
  expect_dplyr_both(df, function(d) summarise(rowwise(d), m = mean(c(x, i))))
  expect_dplyr_both(df, function(d) transmute(rowwise(d), m = abs(i)))
  expect_dplyr_both(df, function(d) slice(d, which(abs(x) > 10)))
  expect_dplyr_both(df, function(d) filter(mutate(d, z = x * 2), abs(z) > 5))
  expect_dplyr_both(df, function(d) summarise(group_by(mutate(d, z = i + 1L), g), m = mean(z)))
})

# --- function values and scoped verbs ---

test_that("F77: a global shadow passed as a function value is the user's function", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L, 2L), x = c(1, NA, 10, 2))
  ge <- globalenv()
  assign("median", function(x, ...) stats::median(x, na.rm = TRUE), envir = ge)
  assign("sd", function(x, ...) -1, envir = ge)
  assign("f77_fns", list(med = get("median", envir = ge), s = get("sd", envir = ge)), envir = ge)
  withr::defer(rm(list = c("median", "sd", "f77_fns"), envir = ge))
  pipes <- list(
    function(d) dplyr::summarise(d, dplyr::across(x, f77_fns)),
    function(d) dplyr::summarise(d, dplyr::across(x, !!median)),
    function(d) dplyr::summarise(dplyr::group_by(d, g), dplyr::across(x, f77_fns)),
    function(d) dplyr::summarise_at(d, "x", median),
    function(d) dplyr::summarise_at(dplyr::group_by(d, g), "x", sd),
    function(d) dplyr::mutate_at(d, "x", median),
    function(d) dplyr::summarise(d, dplyr::across(x, list(m = median)))
  )
  for (p in pipes) {
    environment(p) <- ge
    expect_dplyr_both(df, p)
  }
})

test_that("F77: a .fns list value of canonical functions stays native", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L, 2L), x = c(1, NA, 10, 2))
  fns <- list(m = base::mean, s = stats::sd)
  expect_dplyr_native(df, function(d) summarise(group_by(d, g), across(x, fns)))
  expect_dplyr_native(df, function(d) summarise(d, across(x, !!base::mean)))
})

test_that("F77: scoped verbs' lambdas use the user's shadow", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L), x = c(-1.5, 2, 4), y = c(3, -2, 5))
  abs <- function(x) -x * 10
  mean <- function(x, ...) -1
  expect_dplyr_both(df, function(d) dplyr::mutate_at(d, "x", ~ abs(.)))
  expect_dplyr_both(df, function(d) dplyr::mutate_all(d, ~ abs(.x)))
  expect_dplyr_both(df, function(d) dplyr::filter_at(d, "x", ~ abs(.x) > 10))
  expect_dplyr_both(df, function(d) dplyr::filter_all(d, dplyr::any_vars(abs(.) > 10)))
  expect_dplyr_both(df, function(d) dplyr::summarise_all(dplyr::select(d, x, y), ~ mean(.)))
  expect_dplyr_both(df, function(d) dplyr::summarise_at(dplyr::group_by(d, g), c("x", "y"), ~ mean(.x)))
  expect_dplyr_both(df, function(d) dplyr::mutate_if(d, is.double, ~ abs(.)))
  expect_dplyr_both(df, function(d) dplyr::summarise_at(d, "x", function(v) mean(v)))
})

test_that("F77: scoped verbs' lambdas without a shadow stay native", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L), x = c(-1.5, 2, 4), y = c(3, -2, 5))
  expect_dplyr_native(df, function(d) dplyr::mutate_at(d, "x", ~ abs(.)))
  expect_dplyr_native(df, function(d) dplyr::summarise_at(dplyr::group_by(d, g), c("x", "y"), ~ mean(.x)))
})

# --- the screen itself (shadow_screen_text()) ---

f77x_text <- function(expr_text, env = parent.frame()) {
  shadow_screen_text(list(rlang::new_quosure(rlang::parse_expr(expr_text), env)))
}

test_that("F77: the screen names the dot and the shadowed head", {
  skip_if_no_gpu()
  abs <- function(x) -x
  expect_match(f77x_text("y + abs(x)"), "`abs`")
  expect_match(f77x_text("y + abs(x)"), "y \\+ abs\\(x\\)", fixed = FALSE)
  expect_null(f77x_text("y + base::abs(x)"))
  expect_null(f77x_text("y + sqrt(x)"))
  expect_null(f77x_text("x"))
})

test_that("F77: a call head found through a formula, lambda or embedded quosure is seen", {
  skip_if_no_gpu()
  abs <- function(x) -x
  expect_match(f77x_text("case_when(x > 0 ~ abs(x), .default = 0)"), "abs")
  expect_match(f77x_text("across(c(x, y), function(v) abs(v))"), "abs")
  expect_match(f77x_text("across(c(x, y), abs)"), "abs")
  expect_match(f77x_text("across(c(x, y), list(a = abs, b = sqrt))"), "abs")
  # an embedded quosure has its own env: the shadow lives only in the other one
  inner_env <- local({
    sqrt <- function(x) x
    environment()
  })
  q <- rlang::new_quosure(quote(sqrt(x)), inner_env)
  outer <- rlang::new_quosure(rlang::expr(1 + !!q), globalenv())
  expect_match(shadow_screen_text(list(outer)), "sqrt")
  expect_null(shadow_screen_text(list(rlang::new_quosure(quote(1 + sqrt(x)), globalenv()))))
})

test_that("F77: names that are not checked, and non-function bindings, are not shadows", {
  skip_if_no_gpu()
  myfun <- function(x) x
  abs <- 3
  expect_null(f77x_text("myfun(x) + abs"))
  expect_null(f77x_text("abs(x)"))
  # a pronoun call is not a head
  mean <- function(x) 1
  expect_null(f77x_text(".data$mean + .env$mean"))
  expect_match(f77x_text(".data[[paste0('a', 'b')]] + mean(x)"), "mean")
})

test_that("F77: the data.table and stats homonyms are not the native op", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  expect_match(f77x_text("data.table::first(x)"), "data.table::first")
  expect_match(f77x_text("stats::lag(x)"), "stats::lag")
  expect_null(f77x_text("dplyr::first(x)"))
  expect_null(f77x_text("dplyr::lag(x)"))
})

test_that("F77: the shadow falls back with a message naming it", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  abs <- function(x) -x
  df <- tbl_gpu(tibble::tibble(x = c(1, -2)))
  expect_error(mutate(df, y = abs(x)), "abs")
  expect_error(filter(df, abs(x) > 1), "abs")
  expect_error(arrange(df, abs(x)), "abs")
  expect_error(summarise(df, m = sum(abs(x))), "abs")
  # a symbol head of the same name that is the native function is fine
  rm(abs)
  expect_no_error(mutate(df, y = abs(x)))
})

test_that("F77: the screen forces no promise bound to a column or variable name", {
  skip_if_no_gpu()
  f <- function(x = stop("forced x"), y = stop("forced y")) f77x_text("x + y + abs(1)")
  expect_null(f())
  g <- function(x = stop("forced x")) f77x_text("with_order(o, cumsum, x)")
  expect_null(g())
  # a head's own name is looked up, as R's call lookup does
  abs <- function(x) -x
  expect_match(f77x_text("abs(x) + y"), "abs")
})

test_that("F77: qualified across()/if_any() and an embedded quosure .fns keep their env", {
  skip_if_no_gpu()
  abs <- function(x) -x
  expect_match(f77x_text("dplyr::across(c(x, y), abs)"), "abs")
  expect_match(f77x_text("dplyr::if_any(c(x, y), abs)"), "abs")
  expect_match(f77x_text("dplyr::if_all(c(x, y), list(a = abs))"), "abs")
  inner_env <- local({
    sqrt <- function(x) x
    environment()
  })
  q <- rlang::new_quosure(quote(sqrt), inner_env)
  dot <- rlang::new_quosure(rlang::expr(across(c(x, y), list(a = !!q, b = base::abs))), globalenv())
  # sqrt is shadowed in the quosure's env only
  expect_match(shadow_screen_text(list(dot)), "sqrt")
  dot2 <- rlang::new_quosure(rlang::expr(across(c(x, y), list(a = sqrt, b = base::abs))), globalenv())
  expect_null(shadow_screen_text(list(dot2)))
})

test_that("F77: with_order()'s fun is checked, qualified or not", {
  skip_if_no_gpu()
  cumsum <- function(x) x
  expect_match(f77x_text("with_order(o, cumsum, x)"), "cumsum")
  expect_match(f77x_text("dplyr::with_order(o, cumsum, x)"), "cumsum")
  expect_null(f77x_text("dplyr::with_order(o, base::cumsum, x)"))
  expect_null(f77x_text("dplyr::with_order(o, dplyr::lag, x)"))
  expect_match(f77x_text("dplyr::with_order(o, stats::lag, x)"), "stats::lag")
})

test_that("F77: a pkg::fn that is not exported is a shadow; pkg:::fn is the namespace's", {
  skip_if_no_gpu()
  expect_match(f77x_text("dplyr::abs(x)"), "dplyr::abs")
  expect_match(f77x_text("nonexistentpkg::abs(x)"), "nonexistentpkg::abs")
  expect_match(f77x_text("dplyr:::abs(x)"), "dplyr:::abs")
  expect_null(f77x_text("base:::abs(x)"))
  expect_null(f77x_text("dplyr:::n()"))
  expect_null(f77x_text("dplyr::n()"))
  expect_null(f77x_text("base::sum(x, na.rm = TRUE)"))
})

test_that("F77: a formula value with a shadow in its own env goes to dplyr, eager and lazy", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L), x = c(-1.5, 2, 4), o = c(2L, 1L, 3L))
  make <- function() {
    cumsum <- function(x) x * 100
    ord <- c(2L, 1L, 3L)
    ~ dplyr::with_order(ord, cumsum, .x)
  }
  fml <- make()
  expect_dplyr_both(df, function(d) mutate(d, across(x, fml)))
})

test_that("F77: count() and tally() take no deparse for their n()", {
  skip_if_no_gpu()
  expect_true(summarise_is_bare_n(rlang::new_quosure(quote(dplyr::n()), globalenv())))
  expect_true(summarise_is_bare_n(rlang::new_quosure(quote(n()), globalenv())))
  expect_false(summarise_is_bare_n(rlang::new_quosure(quote(dplyr::sum()), globalenv())))
  expect_false(summarise_is_bare_n(rlang::new_quosure(quote(dplyr::n(x)), globalenv())))
})

# --- function values seen through a namespace, scoped verbs ---

test_that("F77: a registry name's function value is canonical only by F77's table", {
  skip_if_no_gpu()
  # A namespace's lookup chain ends in the global env: a global `median` must
  # not pass for stats::median because dplyr's namespace does not define one.
  ge <- globalenv()
  assign("median", function(x, ...) -1, envir = ge)
  withr::defer(rm("median", envir = ge))
  user_median <- get("median", envir = ge)
  expect_null(across_known_fn_name(user_median, ge))
  expect_null(across_known_fn_name(user_median, ge, quote(median)))
  expect_identical(across_known_fn_name(stats::median, ge, quote(stats::median)), "median")
  # a canonical value with no name: found only where its name resolves to it
  expect_null(across_known_fn_name(stats::median, ge))
  expect_identical(across_known_fn_name(stats::sd, ge), "sd")
  expect_identical(across_known_fn_name(base::mean, ge), "mean")
  # the homonym is not the native op, qualified or not
  expect_null(across_known_fn_name(stats::lag, ge, quote(stats::lag)))
  expect_identical(across_known_fn_name(dplyr::lag, ge, quote(dplyr::lag)), "lag")
})

test_that("F77: the scoped verbs' rewrite gives up on a shadowed lambda body", {
  skip_if_no_gpu()
  abs <- function(x) -x * 10
  schema <- list(names = c("x", "y"), types = c("FLOAT64", "FLOAT64"))
  fml_fn <- structure(function(...) NULL, class = c("inline_colwise_function", "function"),
                      formula = ~ abs(.))
  dot <- rlang::new_quosure(rlang::call2(fml_fn, quote(x)), environment())
  out <- colwise_rewrite_dots(list(x = dot), schema)
  expect_true(is.function(rlang::quo_get_expr(out$x)[[1L]]))
  lam <- rlang::as_function(~ abs(.x) > 10)
  dot2 <- rlang::new_quosure(rlang::call2(lam, quote(x)), environment())
  out2 <- colwise_rewrite_dots(list(dot2), schema)
  expect_true(is.function(rlang::quo_get_expr(out2[[1L]])[[1L]]))
  # without the shadow both are rewritten to plain calls
  rm(abs)
  out3 <- colwise_rewrite_dots(list(x = dot), schema)
  expect_true(is.symbol(rlang::quo_get_expr(out3$x)[[1L]]))
})

test_that("F77: scoped verbs with a shadow match dplyr in every verb, eager and lazy", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L), x = c(-1.5, 2, 4), y = c(3, -2, 5))
  abs <- function(x) -x * 10
  mean <- function(x, ...) -1
  pipes <- list(
    function(d) dplyr::transmute_at(d, "x", ~ abs(.)),
    function(d) dplyr::mutate_at(dplyr::group_by(d, g), "x", ~ abs(.)),
    function(d) dplyr::filter_at(dplyr::group_by(d, g), "x", ~ abs(.x) > 10),
    function(d) dplyr::filter_if(d, is.double, dplyr::all_vars(abs(.) < 100)),
    function(d) dplyr::arrange_at(d, "x", ~ abs(.)),
    function(d) dplyr::arrange_at(dplyr::group_by(d, g), "x", ~ abs(.), .by_group = TRUE),
    function(d) dplyr::group_by_at(d, "x", ~ abs(.)),
    function(d) dplyr::summarise_at(d, "x", list(a = ~ mean(.), b = ~ sum(.))),
    function(d) dplyr::mutate_at(d, dplyr::vars(x, y), function(v) abs(v))
  )
  for (p in pipes) {
    expect_dplyr_both(df, p)
  }
})

test_that("F77: a global function value named like a registry op is the user's (summarise_at/mutate_at/across)", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L, 2L), x = c(1, NA, 10, 2))
  ge <- globalenv()
  assign("var", function(x, ...) 42, envir = ge)
  assign("f77x_fns", list(v = get("var", envir = ge), m = base::mean), envir = ge)
  withr::defer(rm(list = c("var", "f77x_fns"), envir = ge))
  pipes <- list(
    function(d) dplyr::mutate(dplyr::group_by(d, g), dplyr::across(x, f77x_fns)),
    function(d) dplyr::mutate_at(dplyr::group_by(d, g), "x", var),
    function(d) dplyr::summarise(d, dplyr::across(x, !!var))
  )
  for (p in pipes) {
    environment(p) <- ge
    expect_dplyr_both(df, p)
  }
})

test_that("F77: the screen looks up no name inside a call-valued head", {
  skip_if_no_gpu()
  obj <- list(fn = function(v) v)
  # dplyr evaluates `obj$fn` (not a variable `fn`) and calls the literal
  # (never looking `v` up from the env): neither promise is forced
  screen <- function(fn = stop("forced fn"), v = stop("forced v")) {
    c(
      shadow_screen_text(list(rlang::new_quosure(quote(obj$fn(x) + 1), environment()))),
      shadow_screen_text(list(rlang::new_quosure(quote((function(v) v * 2)(x)), environment())))
    )
  }
  expect_null(screen())
  # a real head with a checked name is still looked up
  abs <- function(x) -x
  expect_match(f77x_text("obj$fn(abs(x))"), "abs")
})
