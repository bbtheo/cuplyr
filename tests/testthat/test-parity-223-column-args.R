# An argument the GPU path needs as a constant (a grepl()/sub() pattern, trimws()'s
# which, substr()'s start, nchar()'s type, lag()'s n, ...) is evaluated in dplyr's
# data mask: a column wins over an environment variable of the same name. A column
# reference in such an argument goes to dplyr (`pattern[1]` is the first row's
# value, per group when grouped); `.env$` reads the environment, and a name with
# no column stays on the GPU. The name after `$`/`@` is a field, not a column.

# dplyr's result, eager and lazy; a CPU fallback is allowed.
p223_parity <- function(df, pipeline, ...) {
  withr::local_options(cuplyr.fallback = "silent")
  expect_dplyr_both(df, pipeline, ...)
}

# dplyr's mutate() error, on the tibble and in both exec modes.
p223_error <- function(df, pipeline) {
  expect_error(pipeline(df), class = "dplyr:::mutate_error")
  for (lazy in c(FALSE, TRUE)) {
    expect_error(collect(pipeline(tbl_gpu(df, lazy = lazy))), class = "dplyr:::mutate_error")
  }
}

# Every control column holds the value that differs from the environment
# variable of the same name defined in each test, so using the wrong one
# changes the result. `pattern` and `n` differ between the two groups of `g`.
p223_df <- function() {
  tibble::tibble(
    x = c(" ab ", "cd", NA, "a.b", "été"),
    pattern = c("a", "a", "c", "c", "c"),
    replacement = c("Q", "Q", "Q", "Q", "Q"),
    fixed = c(TRUE, TRUE, TRUE, TRUE, TRUE),
    which = c("left", "left", "left", "left", "left"),
    start = c(1L, 2L, 3L, 1L, 2L),
    stop = c(2L, 3L, 4L, 2L, 3L),
    type = c("bytes", "bytes", "bytes", "bytes", "bytes"),
    prefix = c(" a", " a", " a", " a", " a"),
    suffix = c("b", "b", "b", "b", "b"),
    n = c(2L, 2L, 1L, 1L, 1L),
    default = c("D", "D", "D", "D", "D"),
    v = c(1.5, 2.5, 3.5, 4.5, 5.5),
    g = c(1L, 1L, 2L, 2L, 2L)
  )
}

# The environment variables, each different from the column of its name.
p223_env <- function(env = parent.frame()) {
  list2env(list(pattern = "d", replacement = "ENV", fixed = FALSE, which = "both",
                start = 2L, stop = 2L, type = "chars", prefix = "c", suffix = "d",
                n = 1L, default = "E"), envir = env)
}

test_that("plain R semantics the tests rely on", {
  d <- p223_df()
  pattern <- "d"
  expect_identical(
    dplyr::mutate(d, m = grepl(pattern[1], x))$m,
    grepl("a", d$x)
  )
  expect_identical(
    dplyr::mutate(dplyr::group_by(d, g), m = grepl(pattern[1], x))$m,
    c(grepl("a", d$x[1:2]), grepl("c", d$x[3:5]))
  )
  expect_identical(nchar("été", type = "bytes"), 5L)
  expect_identical(dplyr::mutate(d, m = grepl(.env$pattern, x))$m, grepl("d", d$x))
})

# --- grepl() -----------------------------------------------------------------

test_that("grepl(pattern[1], x) reads the column, not the environment (mutate and filter)", {
  skip_if_no_gpu()
  p223_env()
  p223_parity(p223_df(), function(tbl) dplyr::mutate(tbl, m = grepl(pattern[1], x)))
  p223_parity(p223_df(), function(tbl) dplyr::filter(tbl, grepl(pattern[1], x)))
  p223_parity(p223_df(), function(tbl) dplyr::mutate(tbl, m = grepl(x = x, pattern = pattern[1])))
})

test_that("grepl(pattern[1], x) takes the first value per group when grouped", {
  skip_if_no_gpu()
  p223_env()
  p223_parity(p223_df(), function(tbl) dplyr::mutate(dplyr::group_by(tbl, g), m = grepl(pattern[1], x)))
  p223_parity(p223_df(), function(tbl) dplyr::filter(dplyr::group_by(tbl, g), grepl(pattern[1], x)))
})

test_that("grepl()'s fixed reads a column of that name", {
  skip_if_no_gpu()
  p223_env()
  d <- p223_df()
  # fixed = TRUE matches the literal "."; the environment's FALSE matches anything
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = grepl(".", x, fixed = fixed[1])))
  p223_parity(d, function(tbl) dplyr::filter(tbl, grepl(".", x, fixed = fixed[1])))
})

test_that("grepl() with .env$ and .data$ pronouns", {
  skip_if_no_gpu()
  p223_env()
  # .env$ reads the environment even with a column of that name, on the GPU
  expect_dplyr_native(p223_df(), function(tbl) dplyr::mutate(tbl, m = grepl(.env$pattern, x)))
  expect_dplyr_native(p223_df(), function(tbl) dplyr::mutate(tbl, m = grepl(".", x, fixed = .env$fixed)))
  # .data$ reads the column
  p223_parity(p223_df(), function(tbl) dplyr::mutate(tbl, m = grepl(.data$pattern[1], x)))
  p223_parity(p223_df(), function(tbl) dplyr::mutate(tbl, m = grepl(.data[["pattern"]][1], x)))
})

test_that("an environment variable with no column of its name stays on the GPU", {
  skip_if_no_gpu()
  pat <- "a"
  fx <- TRUE
  wh <- "left"
  st <- 2L
  sp <- 3L
  ty <- "chars"
  pre <- " a"
  rep_s <- "Z"
  k <- 1L
  dflt <- "E"
  d <- p223_df()
  expect_dplyr_native(d, function(tbl) {
    dplyr::mutate(
      tbl,
      m1 = grepl(pat, x),
      m2 = grepl(".", x, fixed = fx),
      m3 = sub(pat, rep_s, x),
      m4 = gsub(pat, rep_s, x, fixed = fx),
      m5 = trimws(x, which = wh),
      m6 = substr(x, st, sp),
      m7 = nchar(x, type = ty),
      m8 = startsWith(x, pre),
      m9 = endsWith(x, pat),
      m10 = dplyr::lag(x, n = k, default = dflt),
      m11 = dplyr::lead(x, k)
    )
  })
  expect_dplyr_native(d, function(tbl) dplyr::filter(tbl, grepl(pat, x)))
})

test_that("literal arguments stay on the GPU", {
  skip_if_no_gpu()
  p223_env()
  expect_dplyr_native(p223_df(), function(tbl) {
    dplyr::mutate(
      tbl,
      m1 = grepl("a", x),
      m2 = grepl(".", x, fixed = TRUE),
      m3 = gsub("a", "Z", x),
      m4 = trimws(x, which = "left"),
      m5 = substr(x, 1L, 2L),
      m6 = nchar(x, type = "chars"),
      m7 = startsWith(x, " a"),
      m8 = dplyr::lag(x, 2L)
    )
  })
})

# --- sub() / gsub() ----------------------------------------------------------

test_that("sub()/gsub() pattern, replacement and fixed read columns of those names", {
  skip_if_no_gpu()
  p223_env()
  d <- p223_df()
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = sub(pattern[1], "Z", x)))
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = gsub("a", replacement[1], x)))
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = gsub(".", "Z", x, fixed = fixed[1])))
  p223_parity(d, function(tbl) {
    dplyr::mutate(dplyr::group_by(tbl, g), m = gsub(pattern[1], replacement[1], x))
  })
  # .env$ keeps the environment's value, on the GPU
  expect_dplyr_native(d, function(tbl) dplyr::mutate(tbl, m = gsub("a", .env$replacement, x)))
})

# --- trimws() ----------------------------------------------------------------

test_that("trimws()'s which reads a column of that name, named or positional", {
  skip_if_no_gpu()
  p223_env()
  d <- p223_df()
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = trimws(x, which = which[1])))
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = trimws(x, which[1])))
  expect_dplyr_native(d, function(tbl) dplyr::mutate(tbl, m = trimws(x, which = .env$which)))
})

test_that("trimws(which = <whole column>) is dplyr's error, eager and lazy", {
  skip_if_no_gpu()
  p223_env()
  d <- p223_df()
  # match.arg() rejects a which of length 5
  p223_error(d, function(tbl) dplyr::mutate(tbl, m = trimws(x, which = which)))
})

# --- substr() / nchar() / startsWith() / endsWith() --------------------------

test_that("substr()'s start and stop read columns of those names (per row)", {
  skip_if_no_gpu()
  p223_env()
  d <- p223_df()
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = substr(x, start, stop)))
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = substr(x, start[1], 3L)))
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = substr(x, 1L, stop)))
  expect_dplyr_native(d, function(tbl) dplyr::mutate(tbl, m = substr(x, .env$start, .env$stop)))
})

test_that("nchar()'s type reads a column of that name", {
  skip_if_no_gpu()
  p223_env()
  d <- p223_df()
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = nchar(x, type = type[1])))
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = nchar(x, type[1])))
  expect_dplyr_native(d, function(tbl) dplyr::mutate(tbl, m = nchar(x, type = .env$type)))
})

test_that("startsWith()/endsWith() targets read columns of those names (per row)", {
  skip_if_no_gpu()
  p223_env()
  d <- p223_df()
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = startsWith(x, prefix)))
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = endsWith(x, suffix[1])))
  p223_parity(d, function(tbl) dplyr::filter(tbl, startsWith(x, prefix[1])))
  expect_dplyr_native(d, function(tbl) dplyr::mutate(tbl, m = startsWith(x, .env$prefix)))
})

# --- window functions with a constant argument -------------------------------

test_that("lag()/lead()'s n and default read columns of those names", {
  skip_if_no_gpu()
  p223_env()
  d <- p223_df()
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = dplyr::lag(x, n = n[1])))
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = dplyr::lead(x, n[1])))
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = dplyr::lag(x, default = default[1])))
  p223_parity(d, function(tbl) dplyr::mutate(dplyr::group_by(tbl, g), m = dplyr::lag(x, n = n[1])))
  expect_dplyr_native(
    d, function(tbl) dplyr::mutate(tbl, m = dplyr::lag(x, n = .env$n, default = .env$default))
  )
})

test_that("nth()/ntile()'s n reads a column of that name", {
  skip_if_no_gpu()
  p223_env()
  d <- p223_df()
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = dplyr::nth(x, n[1])))
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = dplyr::ntile(v, n[1])))
  p223_parity(d, function(tbl) dplyr::summarise(tbl, m = dplyr::nth(v, n[1])))
  p223_parity(d, function(tbl) dplyr::summarise(dplyr::group_by(tbl, g), m = dplyr::nth(v, n[1])))
  expect_dplyr_native(d, function(tbl) dplyr::mutate(tbl, m = dplyr::nth(x, .env$n)))
})

test_that("a rolling window's width reads a column of that name", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  p223_env()
  d <- p223_df()
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = data.table::frollmean(v, n[1])))
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = data.table::frollsum(v, .data$n[1])))
  expect_dplyr_native(d, function(tbl) dplyr::mutate(tbl, m = data.table::frollmean(v, .env$n)))
})

# --- edge cases --------------------------------------------------------------

test_that("a column argument on a 0-row table matches dplyr", {
  skip_if_no_gpu()
  p223_env()
  d <- p223_df()[0, ]
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = grepl(pattern[1], x)))
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = substr(x, start, stop)))
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = sub(pattern[1], replacement[1], x)))
  # which[1] is NA on 0 rows: match.arg()'s error, as in dplyr
  p223_error(d, function(tbl) dplyr::mutate(tbl, m = trimws(x, which = which[1])))
})

test_that("an NA in the column argument matches dplyr", {
  skip_if_no_gpu()
  p223_env()
  d <- p223_df()
  d$pattern[1] <- NA
  d$start[2] <- NA
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = grepl(pattern[1], x)))
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = sub(pattern[1], "Z", x)))
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = substr(x, start, stop)))
})

test_that("a column of the same name created earlier in the same mutate() is read", {
  skip_if_no_gpu()
  p223_env()
  d <- dplyr::select(p223_df(), x, g)
  p223_parity(d, function(tbl) dplyr::mutate(tbl, pattern = "c", m = grepl(pattern[1], x)))
  p223_parity(d, function(tbl) dplyr::mutate(tbl, which = "right", m = trimws(x, which = which[1])))
})

test_that("trimws(which = <vector variable>) is match.arg()'s error, as in dplyr", {
  skip_if_no_gpu()
  d <- tibble::tibble(x = c(" a ", " b "), which = c("left", "left"))
  which <- c("left", "right")
  wh <- c("left", "right")
  p223_error(d, function(tbl) dplyr::mutate(tbl, m = trimws(x, which = .env$which)))
  p223_error(d, function(tbl) dplyr::mutate(tbl, m = trimws(x, which = wh)))
  # the full choices vector is match.arg()'s default, "both"
  wh_all <- c("both", "left", "right")
  expect_dplyr_native(d, function(tbl) dplyr::mutate(tbl, m = trimws(x, which = wh_all)))
  # a single string may be a partial match
  one <- "r"
  expect_dplyr_native(d, function(tbl) dplyr::mutate(tbl, m = trimws(x, which = one)))
  expect_dplyr_native(d, function(tbl) dplyr::mutate(tbl, m = trimws(x, which = .env$one)))
})

test_that("slice() dots read a column before an environment variable of that name", {
  skip_if_no_gpu()
  d <- tibble::tibble(x = c("a", "b", "c", "d"), n = c(2L, 1L, 2L, 1L), g = c(1L, 1L, 2L, 2L))
  n <- 1L
  p223_parity(d, function(tbl) dplyr::slice(tbl, n))
  p223_parity(d, function(tbl) dplyr::slice(dplyr::group_by(tbl, g), n))
  p223_parity(d, function(tbl) dplyr::slice(tbl, n[1]))
  p223_parity(d, function(tbl) dplyr::slice(tbl, .env$n))
  p223_parity(d, function(tbl) dplyr::slice(dplyr::group_by(tbl, g), .env$n))
})

test_that("a list field named like a column ($) is no column read and stays on the GPU", {
  skip_if_no_gpu()
  p223_env()
  cfg <- list(n = 1L, pattern = "d", which = "both", type = "chars")
  expect_dplyr_native(p223_df(), function(tbl) {
    dplyr::mutate(
      tbl,
      m1 = dplyr::lag(x, n = cfg$n),
      m2 = grepl(cfg$pattern, x),
      m3 = trimws(x, which = cfg$which),
      m4 = nchar(x, type = cfg[["type"]]),
      m5 = dplyr::ntile(v, cfg$n)
    )
  })
  expect_dplyr_native(p223_df(), function(tbl) dplyr::filter(tbl, grepl(cfg$pattern, x)))
})

test_that("injected and embraced arguments follow the same rule", {
  skip_if_no_gpu()
  p223_env()
  d <- p223_df()
  # `!!pattern` injects the environment's value as a literal: GPU
  expect_dplyr_native(d, function(tbl) dplyr::mutate(tbl, m = grepl(!!pattern, x)))
  # an injected expression that reads the column: dplyr's mask
  q <- rlang::quo(pattern[1])
  p223_parity(d, function(tbl) dplyr::mutate(tbl, m = grepl(!!q, x)))
  f <- function(tbl, p) dplyr::mutate(tbl, m = grepl({{ p }}, x))
  p223_parity(d, function(tbl) f(tbl, pattern[1]))
  expect_dplyr_native(d, function(tbl) f(tbl, .env$pattern))
})

test_that("summarise() arguments and filter() .env$ follow the same rule", {
  skip_if_no_gpu()
  p223_env()
  d <- p223_df()
  p223_parity(d, function(tbl) {
    dplyr::summarise(dplyr::group_by(tbl, g), s = sum(grepl(pattern[1], x), na.rm = TRUE))
  })
  expect_dplyr_native(d, function(tbl) dplyr::filter(tbl, grepl(.env$pattern, x)))
})

test_that("slice() reads a column made by a pending step, and .env$ stays on the GPU", {
  skip_if_no_gpu()
  d <- tibble::tibble(x = c("a", "b", "c", "d"), n = c(2L, 1L, 2L, 1L), g = c(1L, 1L, 2L, 2L))
  n <- 1L
  d0 <- dplyr::select(d, x, g)
  p223_parity(d0, function(tbl) dplyr::slice(dplyr::mutate(tbl, n = 2L), n))
  p223_parity(d0, function(tbl) dplyr::slice(dplyr::rename(tbl, n = g), n))
  expect_dplyr_native(d, function(tbl) dplyr::slice(dplyr::select(tbl, -n), n))
  expect_dplyr_native(d, function(tbl) dplyr::slice(tbl, .env$n))
  expect_dplyr_native(d, function(tbl) dplyr::slice(dplyr::group_by(tbl, g), .env$n))
})

test_that("an S4 slot named like a column (@) is no column read", {
  skip_if_no_gpu()
  methods::setClass("P223Cfg", methods::representation(n = "integer"))
  withr::defer(methods::removeClass("P223Cfg"))
  obj <- methods::new("P223Cfg", n = 1L)
  d <- tibble::tibble(x = c("a", "b", "c", "d"), n = c(2L, 1L, 2L, 1L))
  expect_dplyr_native(d, function(tbl) dplyr::mutate(tbl, m = dplyr::lag(x, obj@n)))
})

test_that("slice() with a $ field named like a column, or a grouped column variable", {
  skip_if_no_gpu()
  d <- tibble::tibble(x = c("a", "b", "c", "d"), n = c(2L, 1L, 2L, 1L), g = c(1L, 1L, 2L, 2L))
  cfg <- list(n = 1L)
  expect_dplyr_native(d, function(tbl) dplyr::slice(tbl, cfg$n))
  expect_dplyr_native(d, function(tbl) dplyr::slice(dplyr::group_by(tbl, g), cfg$n))
})

test_that("a $ field named like a column folds to a constant in mutate()", {
  skip_if_no_gpu()
  d <- tibble::tibble(x = c(1, 2, 3), n = c(10, 20, 30))
  cfg <- list(n = 5)
  expect_dplyr_native(d, function(tbl) dplyr::mutate(tbl, y = cfg$n, z = x + cfg$n))
})

test_that("expr_has_column_ref() skips the name after $ and @", {
  schema <- list(names = c("x", "n", "pattern"), types = rep("FLOAT64", 3))
  reads <- function(e) expr_has_column_ref(e, schema)
  expect_false(reads(quote(cfg$n)))
  expect_false(reads(quote(cfg$pattern)))
  expect_false(reads(quote(cfg@n)))
  expect_false(reads(quote(grepl(cfg$pattern, "a"))))
  expect_false(reads(quote(cfg$a$n)))
  expect_false(reads(quote(.env$n)))
  expect_true(reads(quote(.data$n)))
  expect_true(reads(quote(n$field)))
  expect_true(reads(quote(x$n)))
  expect_true(reads(quote(cfg$n + x)))
  expect_true(reads(quote(cfg[[n]])))
  expect_false(reads(quote(cfg[["n"]])))
  expect_true(reads(quote(f(cfg$n, n))))
  expect_true(reads(quote(cfg[[x]]$n)))
  quo <- function(e) rlang::new_quosure(e)
  expect_false(quo_reads_column_fast(quo(quote(cfg$n)), schema))
  expect_false(quo_reads_column_fast(quo(quote(f(cfg$n))), schema))
  expect_true(quo_reads_column_fast(quo(quote(f(n))), schema))
})
