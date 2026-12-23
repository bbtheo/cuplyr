# F82: a filter()/filter_out() predicate that reads no column is evaluated
# exactly as often as dplyr evaluates it: once per ungrouped call (zero rows
# too), in dot order, and the rows kept are the ones that single evaluation
# selects. The F37/F75 tests cover grouped, `.by` and mutate/summarise.

f82o_df <- tibble::tibble(x = c(1, 5, 10, NA, 3), s = c("a", "zz", "b", NA, "zz"), g = c(1L, 1L, 2L, 2L, 2L))
f82o_xy <- tibble::tibble(x = c(1, 5, 10, NA, 3), y = c(4, 0, 2, 8, NA),
                          s1 = c("a", "b", "c", NA, "a"), s2 = c("c", "a", NA, "b", "b"))

# functions the GPU can't run: the whole call goes to dplyr
keep <- function(v) !is.na(v) & v > 2
twice <- function(v) v * 2

fail <- function() stop("f82 boom")

# (several seeds, so a second draw can't agree by luck)
f82o_expect_rng <- function(verb) expect_same_rng_use(f82o_df, verb, seeds = 1:6)

test_that("F82: an ungrouped column-free predicate is called once", {
  skip_if_no_gpu()
  expect_same_call_count(f82o_df, function(d, bump) filter(d, bump() > 0))
  expect_same_call_count(f82o_df, function(d, bump) filter(d, bump() == 1))
  # a second call returns 2: the rows of the first call are kept
  expect_same_call_count(f82o_df, function(d, bump) filter(d, bump() == 2))
  expect_same_call_count(f82o_df, function(d, bump) filter(d, bump() > 0 & TRUE))
  expect_same_call_count(f82o_df, function(d, bump) filter(d, isTRUE(bump() == 1)))
})

test_that("F82: filter_out() calls a column-free predicate once", {
  skip_if_no_gpu()
  expect_same_call_count(f82o_df, function(d, bump) filter_out(d, bump() == 1))
  expect_same_call_count(f82o_df, function(d, bump) filter_out(d, bump() == 2))
  expect_same_call_count(f82o_df, function(d, bump) filter_out(d, x > 2, bump() == 1))
})

test_that("F82: a column-free predicate next to column predicates is called once", {
  skip_if_no_gpu()
  expect_same_call_count(f82o_df, function(d, bump) filter(d, x > 2, bump() == 1))
  expect_same_call_count(f82o_df, function(d, bump) filter(d, bump() == 1, x > 2))
  expect_same_call_count(f82o_df, function(d, bump) filter(d, bump() == 1, bump() == 2, !is.na(x)))
})

test_that("F82: column-free and column-reading dots call in dot order", {
  skip_if_no_gpu()
  # dplyr: dot 1 gets the first call, dot 2 the second
  expect_same_call_count(f82o_df, function(d, bump) filter(d, bump() > 0, x > bump()))
  expect_same_call_count(f82o_df, function(d, bump) filter(d, x > bump(), bump() == 2))
  expect_same_call_count(f82o_df, function(d, bump) filter(d, bump() == 1, x > bump() * 2))
})

test_that("F82: a column-free logical vector predicate is called once", {
  skip_if_no_gpu()
  expect_same_call_count(f82o_df, function(d, bump) filter(d, rep(bump() == 1, 5)))
  expect_same_call_count(f82o_df, function(d, bump) filter(d, rep(bump() == 2, 5)))
  expect_same_call_count(f82o_df, function(d, bump) filter(d, c(TRUE, FALSE, TRUE, TRUE, FALSE) & bump() == 1))
  expect_same_call_count(f82o_df, function(d, bump) filter_out(d, rep(bump() == 1, 5)))
  expect_same_call_count(f82o_df, function(d, bump) filter_out(d, c(TRUE, FALSE, TRUE, TRUE, FALSE) & bump() == 1))
})

test_that("F82: a column-free predicate is called once when dplyr runs the call", {
  skip_if_no_gpu()
  expect_same_call_count(f82o_df, function(d, bump) filter(d, bump() == 1, keep(x)))
  expect_same_call_count(f82o_df, function(d, bump) filter(d, keep(x), bump() == 1))
  expect_same_call_count(f82o_df, function(d, bump) filter(d, bump() == 2, keep(x)))
  expect_same_call_count(f82o_df, function(d, bump) filter_out(d, bump() == 1, keep(x)))
  expect_same_call_count(f82o_df, function(d, bump) filter(d, rep(bump() == 1, 5), keep(x)))
})

test_that("F82: a column-free predicate is called once on zero rows", {
  skip_if_no_gpu()
  df0 <- f82o_df[0, ]
  expect_same_call_count(df0, function(d, bump) filter(d, bump() > 0))
  expect_same_call_count(df0, function(d, bump) filter_out(d, bump() > 0))
  expect_same_call_count(df0, function(d, bump) filter(d, x > 1, bump() > 0))
})

test_that("F82: an impure if_any()/if_all() lambda is called as dplyr calls it", {
  skip_if_no_gpu()
  expect_same_call_count(f82o_df, function(d, bump) filter(d, if_any(c(x, g), ~ bump() > 1)))
  expect_same_call_count(f82o_df, function(d, bump) filter(d, if_all(c(x, g), ~ bump() == 1)))
  # a body that reads a column too
  expect_same_call_count(f82o_df, function(d, bump) filter(d, if_any(c(x, g), ~ .x > bump())))
  expect_same_call_count(f82o_df, function(d, bump) filter(d, if_all(c(x, g), ~ .x >= bump())))
})

test_that("F82: grouped and .by column-free predicates still call once per group", {
  skip_if_no_gpu()
  expect_same_call_count(f82o_df, function(d, bump) filter(group_by(d, g), bump() == 1))
  expect_same_call_count(f82o_df, function(d, bump) filter(d, bump() == 2, .by = g))
  expect_same_call_count(f82o_df, function(d, bump) filter_out(group_by(d, g), bump() == 1))
})

test_that("F82: a seeded runif() predicate keeps dplyr's rows", {
  skip_if_no_gpu()
  f82o_expect_rng(function(d) filter(d, runif(1) > 0.5))
  f82o_expect_rng(function(d) filter_out(d, runif(1) > 0.5))
  f82o_expect_rng(function(d) filter(d, runif(5) > 0.5))
  f82o_expect_rng(function(d) filter_out(d, runif(5) > 0.5))
  f82o_expect_rng(function(d) filter(d, x > 0, runif(1) > 0.5))
  f82o_expect_rng(function(d) filter(d, runif(1) > 0.5, x > runif(1) * 5))
})

test_that("F82: a column-free predicate that binds its own names is called once", {
  skip_if_no_gpu()
  expect_same_call_count(f82o_df, function(d, bump) filter(d, { v <- bump(); v > 0 }))
  expect_same_call_count(f82o_df, function(d, bump) filter(d, { v <- bump(); v == 2 }))
  expect_same_call_count(f82o_df, function(d, bump) filter(d, if (bump() > 0) TRUE else not_defined_f82))
  expect_same_call_count(f82o_df, function(d, bump) filter(d, local({ z <- bump(); z == 1 })))
  expect_same_call_count(f82o_df, function(d, bump) filter_out(d, { v <- bump(); v == 1 }))
  f82o_expect_rng(function(d) filter(d, { p <- runif(1); p > 0.5 }))
})

# --- a column-free predicate that errors ---------------------------------------

test_that("F82: a misspelled name in a column-free predicate errors before anything runs", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  # (no table is copied to the host first)
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(f82o_df, lazy = lazy)
    calls <- list(
      function() filter(gt, made_up_f82 > 5),
      function() filter(gt, made_up_f82 == 1, x > 1),
      function() filter_out(gt, made_up_f82)
    )
    for (run in calls) {
      err <- expect_error(collect(run()), "made_up_f82.*not found|not found.*made_up_f82")
      expect_false(inherits(err, "cuplyr_error_fallback"), info = conditionMessage(err))
    }
  }
})

test_that("F82: a name bound in the caller or in a function literal, or never read, is not a typo", {
  skip_if_no_gpu()
  lim <- 2
  flag <- TRUE
  expect_dplyr_both(f82o_df, function(d) filter(d, flag, (function(v) v > lim)(3), x > lim))
  expect_dplyr_both(f82o_df, function(d) filter(d, TRUE || not_defined_f82))
  expect_dplyr_both(f82o_df, function(d) filter(d, FALSE && not_defined_f82))
  expect_dplyr_both(f82o_df, function(d) filter_out(d, FALSE && not_defined_f82))
})

test_that("F82: a column-free predicate that errors gives dplyr's error, naming that dot", {
  skip_if_no_gpu()
  expect_dplyr_error(f82o_df, function(d) filter(d, fail(), x > 1), full = TRUE)
  expect_dplyr_error(f82o_df, function(d) filter(d, FALSE || not_defined_f82))
  # the fallback notice names the dot that failed
  withr::local_options(cuplyr.fallback = "error")
  for (lazy in c(FALSE, TRUE)) {
    note <- expect_error(collect(filter(tbl_gpu(f82o_df, lazy = lazy), fail(), x > 1)),
                         class = "cuplyr_error_fallback")
    expect_match(conditionMessage(note), "for: fail()", fixed = TRUE)
    expect_match(conditionMessage(note), "reads no column", fixed = TRUE)
  }
  # an earlier dot's notice wins over a later one that fails
  note <- expect_error(filter(tbl_gpu(f82o_df), keep(x), fail()), class = "cuplyr_error_fallback")
  expect_match(conditionMessage(note), "for: keep(x)", fixed = TRUE)
})

# --- if_any()/if_all() lambdas -------------------------------------------------
# A lambda that only reads a variable (`$`, `[[`, `[`, `.env`, names(),
# length()) or the clock is safe to run twice and stays native; one whose read
# can run code (an active binding, a classed object with a `$` method, a call in
# the subscript) goes to dplyr whole.

test_that("F82: an impure if_any() lambda is called as dplyr calls it when the call goes to dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 5, 10, NA, 3), s = c("3", "1", "0", NA, "5"),
                       g = c(5L, 4L, 3L, 2L, 1L))
  # (dplyr's mutate() calls if_any() as a function, which has to be found)
  verbs <- list(
    function(d, bump) filter(d, if_any(c(x, s), ~ .x > bump())),
    function(d, bump) filter(d, if_any(c(x, s), ~ .x > bump()), twice(g) > 0),
    function(d, bump) filter(d, if_all(c(x, g), ~ .x > bump()), twice(g) > 0),
    function(d, bump) mutate(d, a = dplyr::if_any(c(x, g), ~ .x > bump()), w = twice(x)),
    function(d, bump) mutate(d, a = dplyr::if_all(c(x, g), ~ .x > bump()))
  )
  for (v in verbs) {
    expect_same_call_count(df, v)
  }
  # a call in the subscript of a variable
  cfg <- list(4, 6)
  expect_same_call_count(f82o_xy, function(d, bump) filter(d, if_any(c(x, y), ~ .x > cfg[[bump()]])))
})

test_that("F82: an if_any()/if_all() lambda that only reads a variable stays native", {
  skip_if_no_gpu()
  thr <- 4
  cfg <- list(thr = 4, lv = c("a", "b"))
  vals <- c(2, 4, 6)
  lookup <- list(a = 1, b = 2)
  m <- matrix(c(1, 5, 9, 2), 2)
  pipes <- list(
    function(d) filter(d, if_any(c(x, y), ~ .x > cfg$thr)),
    function(d) filter(d, if_any(c(x, y), ~ .x > .env$thr)),
    function(d) filter(d, if_any(c(x, y), ~ .x > .env[["thr"]])),
    function(d) filter(d, if_all(c(x, y), ~ .x > vals[2])),
    function(d) filter(d, if_any(c(s1, s2), ~ .x %in% cfg[["lv"]])),
    function(d) mutate(d, a = dplyr::if_any(c(x, y), ~ .x > cfg$thr)),
    function(d) mutate(d, a = dplyr::if_all(c(x, y), ~ .x > .env$thr)),
    # names(), length(), matrix and computed subscripts of plain objects
    function(d) filter(d, if_any(s1, ~ .x %in% names(lookup))),
    function(d) filter(d, if_any(c(x, y), ~ .x > length(vals))),
    function(d) mutate(d, a = dplyr::if_all(c(x, y), ~ .x < vals[length(vals)])),
    function(d) filter(d, if_any(c(x, y), ~ .x > m[2, 1])),
    function(d) filter(d, if_any(c(x, y), ~ .x > vals[length(vals) - 1])),
    function(d) filter(d, if_any(c(x, y), ~ .x > lookup[["b"]] + lookup$a))
  )
  for (p in pipes) {
    expect_dplyr_native(f82o_xy, p)
  }
})

test_that("F82: a read that can run code goes to dplyr whole, with its own reason", {
  skip_if_no_gpu()
  makeActiveBinding("active_cfg", function() list(thr = 4), environment())
  makeActiveBinding("active_thr", function() 4, environment())
  classed <- structure(list(thr = 4), class = "f82_cfg")
  env_cfg <- rlang::env(thr = 4)
  withr::with_options(list(cuplyr.fallback = "error"), {
    for (f in list(
      function(d) filter(d, if_any(c(x, y), ~ .x > active_cfg$thr)),
      function(d) filter(d, if_any(c(x, y), ~ .x > .env$active_thr)),
      function(d) filter(d, if_any(c(x, y), ~ .x > classed$thr)),
      function(d) filter(d, if_any(c(x, y), ~ .x > env_cfg$thr)),
      function(d) filter(d, if_any(c(x, y), ~ .x > missing_obj$thr))
    )) {
      expect_error(collect(f(tbl_gpu(f82o_xy))), class = "cuplyr_error_fallback")
    }
  })
  got <- run_notices(function(d) filter(d, if_any(c(x, y), ~ .x > classed$thr)), f82o_xy, lazy = TRUE)$cpu
  expect_length(got, 1L)
  expect_match(got[[1L]]$reason, "side effects", fixed = TRUE)
  expect_no_match(got[[1L]]$reason, "no GPU expansion")
})

test_that("F82: .env[[\"\"]] and .env[[k]] are not plain reads; a literal subscript is", {
  schema <- list(names = c("x", "y"))
  e <- environment()
  pure <- function(x) TRUE
  expect_false(across_is_plain_read(quote(.env[[""]]), schema, e, pure))
  expect_false(across_is_plain_read(quote(.env[[k]]), schema, e, pure))
  expect_true(across_is_plain_read(quote(.env[["thr"]]), schema, e, pure))
})

test_that("F82: an active binding read through .env[[k]] in an if_any() lambda runs as often as in dplyr", {
  skip_if_no_gpu()
  expect_same_call_count(f82o_xy, function(d, tick) {
    read_thr <- function() {
      tick()
      4
    }
    makeActiveBinding("thr_f82", read_thr, environment())
    k <- "thr_f82"
    filter(d, if_any(c(x, y), ~ .x > .env[[k]]))
  })
})

test_that("F82: a missing argument read in an if_any() lambda gives dplyr's error", {
  skip_if_no_gpu()
  f <- function(d, cfg) filter(d, if_any(c(x, y), ~ .x > cfg$thr))
  g <- function(d, cfg) mutate(d, a = dplyr::if_all(c(x, y), ~ .x > cfg[["thr"]]))
  h <- function(d, vals) filter(d, if_all(c(x, y), ~ .x > vals[2]))
  expect_dplyr_error(f82o_xy, function(d) f(d), full = TRUE)
  expect_dplyr_error(f82o_xy, function(d) g(d), full = TRUE)
  expect_dplyr_error(f82o_xy, function(d) h(d, vals = c(nope_f82_var, 4)), full = TRUE)
  # with the argument given, the lambda stays native
  expect_dplyr_native(f82o_xy, function(d) f(d, list(thr = 4)))
  expect_dplyr_native(f82o_xy, function(d) g(d, list(thr = 4)))
})

test_that("F82: an if_any() lambda with a clock read stays native; a user today() goes to dplyr", {
  skip_if_no_gpu()
  ref_day <- Sys.Date()
  df <- tibble::tibble(d1 = ref_day - c(0, 40, 100, 10), d2 = ref_day - c(50, 5, 60, NA), v = 1:4)
  ref_time <- Sys.time()
  dft <- tibble::tibble(t1 = ref_time + c(-10, 7200, -1e5, -10), t2 = ref_time + c(-9000, -5, 6e4, NA), v = 1:4)
  expect_dplyr_native(df, function(d) filter(d, if_any(c(d1, d2), ~ .x >= Sys.Date() - 30)))
  expect_dplyr_native(df, function(d) filter(d, if_any(c(d1, d2), ~ .x >= base::Sys.Date() - 30)))
  expect_dplyr_native(df, function(d) filter(d, if_all(c(d1, d2), ~ !is.na(.x) & .x < Sys.Date())))
  expect_dplyr_native(df, function(d) mutate(d, recent = dplyr::if_any(c(d1, d2), ~ .x >= Sys.Date() - 30)))
  expect_dplyr_native(dft, function(d) filter(d, if_all(c(t1, t2), ~ !is.na(.x) & .x <= Sys.time())))
  if (requireNamespace("lubridate", quietly = TRUE)) {
    expect_dplyr_native(df, function(d) filter(d, if_any(c(d1, d2), ~ .x >= lubridate::today() - 30)))
  }
  # a function of the user's named today() is not the clock: dplyr calls it once
  # per column, and so must the GPU route
  user_today <- function(tick) list(function() ref_day - 30 * tick())
  expect_same_call_count(df, function(d, today) filter(d, if_any(c(d1, d2), ~ .x >= today())), user_today)
})
