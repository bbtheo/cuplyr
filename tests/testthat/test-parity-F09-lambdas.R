# across() lambda semantics (A6f, A6g), and one across() dot reads the data as it
# was before that dot.
#
# A6f: `.fns` given as a VALUE (a symbol bound to a formula/function/list,
#      or a call such as local(~ . + 1)) is evaluated in the caller's env and
#      dispatched on its runtime type. dplyr never inlines such values: they
#      are called with their own environment, so their free variables do NOT
#      see data columns. Literal list() of lambdas names outputs
#      "{.col}_{.fn}" with positional labels.
# A6g: non-inlinable literal lambdas (return(), ..1, several formals) behave
#      like dplyr: real function frame, data-mask environment, arguments
#      shadow columns.
# Hazard: mutate()/transmute() stage the expansions of one across() on the GPU;
#      summarise() may keep the CPU fallback.

use_dplyr("mutate", "summarise", "transmute", "filter", "group_by", "across", "if_any", "if_all")

f09_df <- function() {
  tibble::tibble(
    g = c(1, 1, 2, 2, 3),
    x = c(1, NA, 3, 4, 5),
    y = c(10, 20, 30, 40, 50),
    z = c(2, 4, 8, 16, 32)
  )
}

# --- A6f: formula values --------------------------------------------------------

test_that("A6f native: a symbol bound to a formula is inlined (mutate, summarise)", {
  skip_if_no_gpu()
  f <- ~ .x * 2 + 1
  expect_dplyr_native(f09_df(), function(d) mutate(d, across(c(x, z), f)))
  expect_dplyr_native(f09_df(), function(d) mutate(group_by(d, g), across(c(x, z), f)))
  m <- ~ max(.x, na.rm = TRUE)
  expect_dplyr_native(f09_df(), function(d) summarise(group_by(d, g), across(c(x, y), m)))
  expect_dplyr_native(f09_df(), function(d) summarise(d, across(c(x, y), m)))
})

test_that("A6f native: a formula value works in transmute() and on 0 rows", {
  skip_if_no_gpu()
  f <- ~ .x - 1
  expect_dplyr_native(f09_df(), function(d) transmute(d, across(c(x, y), f)))
  expect_dplyr_native(f09_df()[0, ], function(d) mutate(d, across(c(x, y), f)))
})

test_that("A6f native: .fns given as a call that returns a formula", {
  skip_if_no_gpu()
  expect_dplyr_native(f09_df(), function(d) mutate(d, across(c(x, z), local(~ . + 1))))
  expect_dplyr_native(f09_df(), function(d) mutate(d, across(c(x, z), list(f = local(~ . + 1)))))
  expect_dplyr_native(f09_df(), function(d) {
    mutate(d, across(x, local({
      `_local_var` <- 3
      ~ . + `_local_var`
    })))
  })
})

test_that("A6f: a formula value resolves free variables in its own env, not the data", {
  skip_if_no_gpu()
  # `y` is both a column and a variable in the formula's env: dplyr uses
  # the formula env's value (100), not the column.
  f <- local({
    y <- 100
    ~ .x / y
  })
  expect_dplyr_both(f09_df(), function(d) mutate(d, across(c(x, z), f)))
  fm <- local({
    y <- 100
    ~ max(.x, na.rm = TRUE) / y
  })
  expect_dplyr_both(f09_df(), function(d) summarise(group_by(d, g), across(c(x, z), list(f = fm))))

  # Local formula env (#5881) with a string column
  fp <- local({
    prefix <- "foo"
    ~ paste(prefix, .x)
  })
  s <- tibble::tibble(x = c("a", "b", NA))
  expect_dplyr_both(s, function(d) mutate(d, across(x, fp)))
  expect_dplyr_both(s, function(d) mutate(d, across(x, list(f = fp))))
})

test_that("A6f: a formula value can't see data columns (error like dplyr)", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 2), w_f09_col = c(3, 4))
  f <- ~ .x + w_f09_col
  expect_error(mutate(df, across(x, f)), "w_f09_col")
  expect_error(collect(mutate(tbl_gpu(df), across(x, f))), "w_f09_col")
  expect_error(
    collect(summarise(tbl_gpu(df), across(x, list(a = f)))),
    "w_f09_col"
  )
})

test_that("A6f: cur_column() inside a formula value", {
  skip_if_no_gpu()
  fc <- ~ .x + nchar(dplyr::cur_column())
  expect_dplyr_both(f09_df(), function(d) mutate(d, across(c(x, z), fc)))
})

# --- A6f: function values and lists ---------------------------------------------

test_that("A6f native: a symbol bound to a closure or \\(x) lambda", {
  skip_if_no_gpu()
  fv <- function(v) v * 10
  bs <- \(v) v - 1
  k <- 3
  fk <- function(v) v + k
  expect_dplyr_native(f09_df(), function(d) mutate(d, across(c(x, z), fv)))
  expect_dplyr_native(f09_df(), function(d) mutate(d, across(c(x, z), bs)))
  expect_dplyr_native(f09_df(), function(d) mutate(group_by(d, g), across(c(x, z), fk)))
})

test_that("A6f: a closure value with a free variable named like a column uses its env", {
  skip_if_no_gpu()
  fy <- local({
    y <- 1000
    function(v) v + y
  })
  expect_dplyr_both(f09_df(), function(d) mutate(d, across(c(x, z), fy)))
})

test_that("A6f native: a symbol bound to a list of formulas and functions", {
  skip_if_no_gpu()
  fns <- list(a = ~ max(.x, na.rm = TRUE), b = mean)
  expect_dplyr_native(f09_df(), function(d) summarise(group_by(d, g), across(c(x, y), fns)))
  expect_dplyr_native(f09_df(), function(d) summarise(d, across(c(x, y), fns)))
  expect_dplyr_native(f09_df(), function(d) {
    summarise(group_by(d, g), across(c(x, y), fns, .names = "{.fn}_{.col}"))
  })
  unnamed <- list(~ .x + 1, ~ .x * 2)
  expect_dplyr_native(f09_df(), function(d) mutate(d, across(c(x, z), unnamed)))
})

test_that("A6f: a list value in mutate() (fallback allowed)", {
  skip_if_no_gpu()
  fl <- list(a = ~ .x + 1, b = mean)
  expect_dplyr_both(f09_df(), function(d) mutate(d, across(x, fl)))
  expect_dplyr_both(f09_df(), function(d) {
    mutate(group_by(d, g), across(c(x, z), fl, .names = "{.col}.{.fn}"))
  })
})

test_that("A6f native: literal list() of lambdas is named {.col}_{.fn}", {
  skip_if_no_gpu()
  expect_dplyr_native(f09_df(), function(d) mutate(d, across(x, list(~ .x + 1))))
  expect_dplyr_native(f09_df(), function(d) mutate(d, across(c(x, z), list(a = ~ .x, ~ .x * 2))))
  expect_dplyr_native(f09_df(), function(d) {
    summarise(d, across(c(x, y), list(function(v) max(v, na.rm = TRUE))))
  })
  # Literal lambdas are maskable: they can use columns.
  expect_dplyr_both(f09_df(), function(d) mutate(d, across(c(x, z), list(function(v) v + mean(y)))))
})

test_that("A6f: list(mean) on a column named mean (#6545)", {
  skip_if_no_gpu()
  df <- tibble::tibble(mean = c(1, 2, 3, 4, 5))
  expect_dplyr_both(df, function(d) summarise(d, across(dplyr::everything(), list(mean))))
  expect_dplyr_both(df, function(d) summarise(d, across(dplyr::everything(), mean)))
})

test_that("A6f native: integer columns keep dplyr's types through a list value", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L, 2L, 3L), n = c(1L, 2L, 3L, 4L, 5L))
  fns <- list(mx = ~ max(.x), avg = mean)
  expect_dplyr_native(df, function(d) summarise(group_by(d, g), across(n, fns)))
})

test_that("A6f native: if_any()/if_all() with a formula value or a list of lambdas", {
  skip_if_no_gpu()
  pf <- ~ .x > 5
  expect_dplyr_native(f09_df(), function(d) filter(d, if_any(c(x, z), pf)))
  expect_dplyr_native(f09_df(), function(d) filter(d, if_all(c(x, z), pf)))
  expect_dplyr_native(f09_df(), function(d) mutate(d, k = if_any(c(x, z), pf)))
  two <- list(~ .x > 20, ~ .x < 2)
  expect_dplyr_native(f09_df(), function(d) filter(d, if_any(c(x, z), two)))
  expect_dplyr_native(f09_df(), function(d) filter(d, if_all(c(x, z), list(~ .x > 0, ~ .x < 20))))
})

test_that("A6f: invalid .fns values error like dplyr", {
  skip_if_no_gpu()
  gdf <- tbl_gpu(f09_df())
  msg <- "must be a function, a formula, or a list of functions/formulas"
  expect_error(collect(mutate(gdf, across(x, 42))), msg)
  expect_error(collect(summarise(gdf, across(x, "mean"))), msg)
  expect_error(collect(mutate(gdf, across(x, quote(~ .x)))))
  expect_error(
    collect(summarise(gdf, across(x, list(f = mean, f = mean)))),
    "Names must be unique"
  )
  boom <- function() stop("oh no f09")
  expect_error(collect(summarise(gdf, across(x, boom()))), "oh no f09")
})

# --- A6g: non-inlinable literal lambdas -----------------------------------------

test_that("A6g: return() inside a literal lambda or formula (mutate, transmute)", {
  skip_if_no_gpu()
  expect_dplyr_both(f09_df(), function(d) mutate(d, across(c(x, z), function(v) return(v + 1))))
  expect_dplyr_both(f09_df(), function(d) mutate(d, across(c(x, z), ~ return(.x * 2))))
  expect_dplyr_both(f09_df(), function(d) {
    mutate(group_by(d, g), across(c(x, z), \(v) {
      if (TRUE) return(v - 1)
      v
    }))
  })
  expect_dplyr_both(f09_df(), function(d) transmute(d, across(c(x, y), function(v) return(v / 2))))
})

test_that("A6g: return() inside a lambda in summarise()", {
  skip_if_no_gpu()
  expect_dplyr_both(f09_df(), function(d) {
    summarise(group_by(d, g), across(c(x, y), function(v) return(max(v, na.rm = TRUE))))
  })
})

test_that("A6g: non-inlinable lambdas see .data, their lexical env, and shadow columns", {
  skip_if_no_gpu()
  expect_dplyr_both(f09_df(), function(d) {
    mutate(d, across(z, function(col) {
      return(.data[["y"]])
    }))
  })
  expect_dplyr_both(f09_df(), function(d) mutate(d, across(c(x, z), function(y) return(y))))
  off <- 7
  expect_dplyr_both(f09_df(), function(d) mutate(d, across(c(x, z), ~ return(.x + off))))
})

test_that("A6g: ..1 formulas and multi-argument lambdas with extra args", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  expect_dplyr_both(f09_df(), function(d) mutate(d, across(c(x, z), ~ ..1 + mean(y))))
  expect_dplyr_both(f09_df(), function(d) mutate(d, across(c(x, z), function(a, b) a + b, 5)))
  expect_dplyr_both(f09_df(), function(d) {
    mutate(group_by(d, g), across(x, function(a, b) a + b, b = y))
  })
  expect_dplyr_both(f09_df(), function(d) {
    summarise(group_by(d, g), across(c(x, y), function(a, b) max(a) + b, b = 1))
  })
})

# --- Sequential-expansion hazard: all expansions of one across() read the pre-across() data ---

test_that("hazard native: mutate() lambdas that read an overwritten column", {
  skip_if_no_gpu()
  expect_dplyr_native(f09_df(), function(d) mutate(d, across(c(x, y, z), ~ .x / y)))
  expect_dplyr_native(f09_df(), function(d) mutate(d, across(c(x, y, z), ~ .x / .data$y)))
  expect_dplyr_native(f09_df(), function(d) mutate(d, a = 2, across(c(x, y, z), ~ .x / y)))
  expect_dplyr_native(f09_df(), function(d) mutate(group_by(d, g), across(c(x, y, z), ~ .x / y)))
  # Each expansion reads the other's source: a cycle
  expect_dplyr_native(f09_df(), function(d) mutate(d, across(c(x, y), ~ .x + x + y)))
  # Renaming onto a later source column
  expect_dplyr_native(f09_df(), function(d) mutate(d, across(c(y = x, z = y), ~ .x)))
})

test_that("hazard native: .keep and .before with a staged across()", {
  skip_if_no_gpu()
  expect_dplyr_native(f09_df(), function(d) mutate(d, across(c(x, y, z), ~ .x / y), .keep = "used"))
  expect_dplyr_native(f09_df(), function(d) {
    mutate(d, w = 1, across(c(x, z), ~ .x / y), .keep = "unused")
  })
  expect_dplyr_native(f09_df(), function(d) {
    mutate(d, across(c(y, x), list(n = ~ .x / y, y = ~ .x)), .before = x)
  })
  expect_dplyr_native(f09_df(), function(d) {
    mutate(d, across(c(x, y, z), list(r = ~ .x / y, y = ~ .x + 1)), .keep = "none")
  })
})

test_that("hazard native: transmute() and chained lazy mutates", {
  skip_if_no_gpu()
  expect_dplyr_native(f09_df(), function(d) transmute(d, across(c(x, y, z), ~ .x / y)))
  expect_dplyr_native(f09_df(), function(d) {
    d |>
      mutate(y = y + 1) |>
      mutate(across(c(x, y, z), ~ .x / y)) |>
      mutate(q = x + y)
  })
  expect_dplyr_native(f09_df()[0, ], function(d) mutate(d, across(c(x, y, z), ~ .x / y)))
})

test_that("hazard: string access to an overwritten column still reads the old value", {
  skip_if_no_gpu()
  expect_dplyr_both(f09_df(), function(d) mutate(d, across(c(x, y, z), ~ .x / .data[["y"]])))
  expect_dplyr_both(f09_df(), function(d) mutate(d, across(c(y, x), ~ .x + get("y"))))
})

test_that("hazard: summarise() and factor columns (fallback allowed)", {
  skip_if_no_gpu()
  expect_dplyr_both(f09_df(), function(d) {
    summarise(group_by(d, g), across(c(x, y, z), ~ max(.x) / max(y)))
  })
  fdf <- tibble::tibble(
    f = factor(c("b", "a", "b"), levels = c("b", "a")),
    y = c(1, 2, 3)
  )
  expect_dplyr_both(fdf, function(d) mutate(d, across(c(y = f, z = y), ~ .x)))
})

# --- free variables, namespaced values and call frames ---------------------------

test_that("guards see columns created by earlier dots of the same call", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 2))
  w <- 5
  f <- ~ .x + w
  expect_dplyr_both(df, function(d) mutate(d, w = 1, across(x, f)))
  fm <- ~ max(.x) + w
  expect_dplyr_both(df, function(d) summarise(d, w = 1, across(x, list(m = fm))))
  withr::local_options(lifecycle_verbosity = "quiet")
  k <- 10
  expect_dplyr_both(df, function(d) mutate(d, k = 2, across(x, `*`, k)))
})

test_that("pkg::fn values are called, not stripped to a bare name", {
  skip_if_no_gpu()
  s <- tibble::tibble(x = c("hello world", "foo bar"))
  expect_dplyr_both(s, function(d) mutate(d, across(x, tools::toTitleCase)))
})

test_that("function values whose body needs a call frame are called", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 2, 3))
  fns <- list(r = rev)
  expect_dplyr_both(df, function(d) mutate(d, across(x, fns)))
  dbl <- function(v) UseMethod("dbl")
  dbl.default <- function(v) v * 2
  registerS3method("dbl", "default", dbl.default, envir = environment())
  expect_dplyr_both(df, function(d) mutate(d, across(x, dbl)))
  inner <- function(v) sapply(v, function(v) v * 2)
  expect_dplyr_both(df, function(d) mutate(d, across(x, inner)))
  mis <- function(v) if (missing(v)) NA else v + 1
  expect_dplyr_both(df, function(d) mutate(d, across(x, mis)))
})

test_that("an embraced .fns ({{ fn }}) behaves like the value", {
  skip_if_no_gpu()
  wrap <- function(d, fn) mutate(d, across(x, {{ fn }}))
  wrap_s <- function(d, fn) summarise(d, across(x, {{ fn }}))
  df <- tibble::tibble(x = c(1, 4, 9))
  expect_dplyr_both(df, function(d) wrap(d, sqrt))
  expect_dplyr_both(df, function(d) wrap_s(d, mean))
  expect_dplyr_both(df, function(d) wrap(d, ~ .x + 1))
  expect_dplyr_both(df, function(d) wrap(d, list(a = ~ .x * 2, b = sqrt)))
})

test_that("staging with .before, and lazy fusion with a staged rename", {
  skip_if_no_gpu()
  expect_dplyr_native(f09_df(), function(d) mutate(d, across(c(y = x, n = y), ~ .x), .before = x))
  expect_dplyr_native(f09_df(), function(d) {
    d |>
      mutate(a = 1) |>
      mutate(across(c(y = x, z = y), ~ .x + a))
  })
})

test_that("guards see columns spliced in by an earlier unnamed data-frame dot", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 2))
  w <- 5
  f <- ~ .x + w
  g <- function(v) v + w
  expect_dplyr_both(df, function(d) mutate(d, tibble::tibble(w = x * 0 + 1), across(x, f)))
  expect_dplyr_both(df, function(d) mutate(d, tibble::tibble(w = x * 0 + 1), across(x, g)))
  withr::local_options(lifecycle_verbosity = "quiet")
  k <- 10
  expect_dplyr_both(df, function(d) mutate(d, tibble::tibble(k = x * 0 + 2), across(x, `*`, k)))
})

test_that("native: staging combined with window functions", {
  skip_if_no_gpu()
  expect_dplyr_native(f09_df(), function(d) {
    mutate(group_by(d, g), across(c(x, y, z), ~ dplyr::lag(.x) / y))
  })
  expect_dplyr_native(f09_df(), function(d) {
    mutate(d, across(c(y, z), ~ cumsum(.x) + y), .keep = "unused")
  })
  expect_dplyr_native(f09_df(), function(d) {
    d |>
      mutate(across(c(y = x, x = y), ~ dplyr::lag(.x))) |>
      mutate(q = x + y)
  })
})

# --- fallbacks, extra arguments and .unpack ----------------------------------------

test_that("grouped cur_group_id() in a lazy mutate() runs (join result is materialized)", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 2, 3), z = c(2, 1, 2))
  expect_dplyr_both(df, function(d) mutate(group_by(d, z), a = x, n = dplyr::cur_group_id()))
})

test_that("if_any()/if_all() with a non-inlinable lambda falls back to dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 5, 9), y = c(2, 6, 1), k = c(1L, 2L, 1L))
  expect_dplyr_both(df, function(d) filter(d, if_any(c(x, y), function(v) return(v > 5))))
  expect_dplyr_both(df, function(d) filter(group_by(d, k), if_all(c(x, y), ~ ..1 > 0)))
})

test_that("extra across() arguments: constants stay native, column references fall back", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  df <- tibble::tibble(x = c(1, NA, 3), y = c(4, 5, NA))
  expect_dplyr_native(df, function(d) summarise(d, across(c(x, y), mean, na.rm = TRUE)))
  expect_dplyr_both(df, function(d) mutate(d, across(x, function(a, b) a + b, b = y)))
})

test_that("staged across() keeps .keep = used and group columns right", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1, 1, 2), x = c(1, 2, 3), y = c(4, 5, 6))
  expect_dplyr_native(df, function(d) mutate(group_by(d, g), across(c(x, y), ~ .x / y), .keep = "used"))
})

test_that("guards see earlier dots: transmute, unnamed dots, and if_any()", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  df <- tibble::tibble(x = c(1, 2), y = c(3, 4))
  w <- 5
  f <- ~ .x + w
  expect_dplyr_both(df, function(d) transmute(d, w = y, across(x, f)))
  expect_dplyr_both(df, function(d) mutate(d, w = 1, across(c(x, y), list(a = f, b = ~ .x * 2))))
  k <- 3
  expect_dplyr_both(df, function(d) summarise(d, k = 1, across(x, mean, trim = k)))
  # Without the clash the same call stays native
  expect_dplyr_native(df, function(d) mutate(d, v = 1, across(x, f)))
})

test_that("extra arguments that are constant expressions stay native", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  df <- tibble::tibble(x = c(14.26, 25.5, 36.9))
  expect_dplyr_native(df, function(d) mutate(d, across(x, round, -1)))
  expect_dplyr_native(df, function(d) mutate(d, across(x, round, digits = 2 - 1)))
})

test_that("namespaced values: only the IR's own function is native", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 4, 9))
  expect_dplyr_native(df, function(d) mutate(d, across(x, base::sqrt)))
  expect_dplyr_native(df, function(d) mutate(d, across(x, dplyr::lag)))
  # stats::lag() doesn't shift a plain vector; it adds a `tsp` attribute, which
  # the collected column keeps (#21).
  expected_lag <- mutate(df, across(x, stats::lag))$x
  for (lazy in c(FALSE, TRUE)) {
    gdf <- tbl_gpu(df, lazy = lazy)
    expect_equal(collect(mutate(gdf, across(x, stats::lag)))$x, expected_lag)
    out <- collect(mutate(gdf, across(x, list(l = stats::lag))))
    expect_equal(names(out), c("x", "x_l"))
    expect_equal(as.numeric(out$x_l), df$x)
  }
  expect_dplyr_both(df, function(d) summarise(d, across(x, stats::median)))
})

test_that("functions that need their own frame are called, not inlined", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 4, 9))
  dots <- function(...) ..1 * 2
  brace <- function(v) {
    v + 1
  }
  expect_dplyr_both(df, function(d) mutate(d, across(x, dots)))
  expect_dplyr_both(df, function(d) mutate(d, across(x, brace)))
  fml <- ~ sapply(.x, function(v) v * 2)
  expect_dplyr_both(df, function(d) mutate(d, across(x, fml)))
  expect_dplyr_both(df, function(d) mutate(d, across(x, list(r = rev))))
})

test_that("an embraced .fns works in summarise, if_any, a closure and a list", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1, 1, 2, 2, 3), x = c(1, 4, 9, 2, 5))
  a <- 7
  wrap <- function(d, fn) mutate(d, across(x, {{ fn }}))
  wrap_g <- function(d, fn) summarise(group_by(d, g), across(x, {{ fn }}))
  wrap_f <- function(d, fn) filter(d, if_any(x, {{ fn }}))
  fq <- ~ .x + a
  expect_dplyr_both(df, function(d) wrap(d, function(v) v + a))
  expect_dplyr_both(df, function(d) wrap(d, fq))
  expect_dplyr_both(df, function(d) wrap(d, list(a = fq, b = mean)))
  expect_dplyr_both(df, function(d) wrap_g(d, list(m = mean, s = ~ sum(.x))))
  expect_dplyr_both(df, function(d) wrap_f(d, ~ .x > 2))
  expect_dplyr_native(df, function(d) wrap(d, sqrt))
  expect_dplyr_native(df, function(d) wrap_g(d, mean))
})

test_that("only .data[[...]] counts as string access to columns", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 4, 9), y = c(2, 3, 5))
  idx <- c(2, 3)
  expect_dplyr_native(df, function(d) {
    summarise(d, across(c(x, y), list(a = ~ max(.x), b = ~ max(.x / idx[[1]]))))
  })
  expect_dplyr_both(df, function(d) mutate(d, across(c(x, y), ~ .x + .data[["y"]])))
})

test_that("an earlier unnamed data-frame dot: transmute, list of values, if_any()", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  df <- tibble::tibble(x = c(1, 2), y = c(3, 4))
  w <- 5
  f <- ~ .x + w
  suppressWarnings({
    expect_dplyr_both(df, function(d) transmute(d, tibble::tibble(w = x * 0 + 1), across(x, f)))
    expect_dplyr_both(df, function(d) {
      mutate(d, tibble::tibble(w = y), across(c(x, y), list(a = f, b = ~ .x * 2)))
    })
    p <- function(v) v > w
    expect_dplyr_both(df, function(d) mutate(d, tibble::tibble(w = x), keep = if_any(c(x, y), p)))
  })
})

test_that("a bare in-scope column dot keeps the guards precise", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 2), y = c(3, 4))
  w <- 5
  f <- ~ .x + w
  expect_dplyr_native(df, function(d) transmute(d, y, across(x, f)))
})

test_that("expression fallback re-runs the original dots without leaking helpers", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1, 1, 2), x = c(1, 2, 3), y = c(4, 5, 6))
  w <- 5
  f <- ~ .x + w
  expect_dplyr_both(df, function(d) {
    mutate(group_by(d, g), across(x, f), id = dplyr::cur_group_id(), s = identity(x))
  })
  # staged across() plus an unparseable later dot
  expect_dplyr_both(df, function(d) mutate(d, across(c(x = y, y = x), ~ .x * 2), s = identity(x)))
  expect_dplyr_both(df, function(d) transmute(d, across(c(x, y), f), s = identity(x)))
})

test_that("`.unpack` other than a literal FALSE goes to dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 2))
  expect_error(
    dplyr::collect(mutate(tbl_gpu(df), across(x, ~ .x + 1, .unpack = 1))),
    "`.unpack` must be"
  )
  expect_dplyr_both(df, function(d) mutate(d, across(x, ~ .x + 1, .unpack = "{outer}_{inner}")))
  expect_dplyr_native(df, function(d) mutate(d, across(x, ~ .x + 1, .unpack = FALSE)))
})
