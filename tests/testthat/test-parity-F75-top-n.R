# F75: top_n()/top_frac() evaluate `wt` as often as dplyr does.
# dplyr's top_n() is filter(x, top_n_rank(n, wt)): `wt` is evaluated once for
# an ungrouped table and once per group for a grouped one. cuplyr rewrites the
# dot to a native min_rank() predicate (rewrite_top_n_rank_dot(), R/filter.R);
# a `wt` it can't fold without running a side effect must reach dplyr
# unevaluated.

f75t_df <- tibble::tibble(g = c(1L, 1L, 2L, 2L), x = c(1, 2, 3, 4), y = c(4, 1, 2, 3))

# expect_same_call_count() with `f(v)`, the sum of a vector or the row sums of a data
# frame, and `bump()`, which gives the number of calls of the two so far.
f75t_expect_calls <- function(df, verb) {
  expect_same_call_count(df, verb, function(tick) {
    f <- function(v) {
      tick()
      if (is.data.frame(v)) rowSums(v) else sum(v)
    }
    list(f = f, bump = tick)
  })
}

# `wt` forwarded through `{{ }}`
f75t_wrap <- function(d, w) dplyr::top_n(d, 2, wt = {{ w }})
f75t_wrap_grouped <- function(d, w) dplyr::top_n(group_by(d, g), 1, wt = {{ w }})

# --- a user function over pick()/c_across() ----------------------------------

test_that("F75: grouped top_n()/top_frac() with wt = f(pick()) or f(c_across()) calls f once per group", {
  skip_if_no_gpu()
  verbs <- list(
    function(d, f, bump) dplyr::top_n(group_by(d, g), 1, wt = f(pick(everything()))),
    function(d, f, bump) dplyr::top_n(group_by(d, g), 1, wt = f(pick("x", "y"))),
    function(d, f, bump) dplyr::top_n(group_by(d, g), 1, wt = f(pick(x, y))),
    function(d, f, bump) dplyr::top_n(group_by(d, g), 1, wt = f(dplyr::pick(everything()))),
    function(d, f, bump) dplyr::top_n(group_by(d, g), 1, wt = f(dplyr::c_across(everything()))),
    function(d, f, bump) dplyr::top_frac(group_by(d, g), 0.5, wt = f(pick(where(is.numeric)))),
    function(d, f, bump) dplyr::top_frac(group_by(d, g), 0.5, wt = f(dplyr::pick(x, y)))
  )
  for (v in verbs) {
    f75t_expect_calls(f75t_df, v)
  }
})

test_that("F75: ungrouped top_n() with wt = f(pick(...)) calls f once", {
  skip_if_no_gpu()
  f75t_expect_calls(f75t_df, function(d, f, bump) dplyr::top_n(d, 2, wt = f(pick(everything()))))
  f75t_expect_calls(f75t_df, function(d, f, bump) dplyr::top_frac(d, 0.5, wt = f(pick("x", "y"))))
})

# --- a column-free call in wt ------------------------------------------------

test_that("F75: ungrouped top_n()/top_frac() run a column-free call in wt once and keep dplyr's rows", {
  skip_if_no_gpu()
  f75t_expect_calls(f75t_df, function(d, f, bump) dplyr::top_n(d, 2, wt = x * (bump() - 2)))
  f75t_expect_calls(f75t_df, function(d, f, bump) dplyr::top_n(d, -2, wt = x * (bump() - 2)))
  f75t_expect_calls(f75t_df, function(d, f, bump) dplyr::top_n(d, 1, wt = x - 10 * bump()))
  f75t_expect_calls(f75t_df, function(d, f, bump) dplyr::top_frac(d, 0.5, wt = x * (bump() - 2)))
  f75t_expect_calls(f75t_df, function(d, f, bump) dplyr::top_frac(d, -0.25, wt = y * (bump() - 2)))
})

test_that("F75: ungrouped top_n() with an impure wt on NA and zero-row inputs", {
  skip_if_no_gpu()
  na_df <- tibble::tibble(g = c(1L, 1L, 2L, 2L, 3L), x = c(1, NA, 3, 4, NA))
  f75t_expect_calls(na_df, function(d, f, bump) dplyr::top_n(d, 2, wt = x * (bump() - 2)))
  f75t_expect_calls(f75t_df[0, ], function(d, f, bump) dplyr::top_n(d, 2, wt = x * (bump() - 2)))
})

test_that("F75: a user function of a column in wt runs as often as in dplyr", {
  skip_if_no_gpu()
  f75t_expect_calls(f75t_df, function(d, f, bump) dplyr::top_n(d, 2, wt = f(x) + x))
  f75t_expect_calls(f75t_df, function(d, f, bump) dplyr::top_n(group_by(d, g), 1, wt = f(x) + x))
})

test_that("F75: grouped top_n()/top_frac() with a column-free call and plain filter() match", {
  skip_if_no_gpu()
  f75t_expect_calls(f75t_df, function(d, f, bump) dplyr::top_n(group_by(d, g), 1, wt = x * (bump() - 2)))
  f75t_expect_calls(f75t_df, function(d, f, bump) dplyr::top_frac(group_by(d, g), 0.5, wt = x * (bump() - 2)))
  f75t_expect_calls(f75t_df, function(d, f, bump) filter(d, x * (bump() - 2) < -1))
})

# A wt that names no column by symbol (column-free, `.data[["x"]]`, through
# `{{ }}`): filter()'s own route would evaluate it before dplyr does.
test_that("F75: ungrouped top_n() with a column-free wt runs it once", {
  skip_if_no_gpu()
  # bump() is the first call evaluated, so the wt sign tells which call was used
  f75t_expect_calls(f75t_df, function(d, f, bump) dplyr::top_n(d, 2, wt = c(1, 2, 3, 4) * (bump() - 1.5)))
  f75t_expect_calls(f75t_df, function(d, f, bump) dplyr::top_frac(d, 0.5, wt = c(1, 2, 3, 4) * (bump() - 1.5)))
  f75t_expect_calls(f75t_df, function(d, f, bump) dplyr::top_n(d, -1, wt = c(4, 1, 3, 2) * (bump() - 1.5)))
  f75t_expect_calls(f75t_df, function(d, f, bump) dplyr::top_n(d, 2, wt = bump()))
})

test_that("F75: runif() in an ungrouped top_n() wt draws like dplyr", {
  skip_if_no_gpu()
  expect_same_rng_use(f75t_df, function(d) dplyr::top_n(d, 2, wt = x * (stats::runif(1) - 0.5)))
  expect_same_rng_use(f75t_df, function(d) dplyr::top_n(d, 2, wt = stats::runif(4)))
})

test_that("F75: ungrouped top_n() with a column read through .data runs wt once", {
  skip_if_no_gpu()
  f75t_expect_calls(f75t_df, function(d, f, bump) dplyr::top_n(d, 2, wt = (bump() - 1.5) * .data[["x"]]))
  f75t_expect_calls(f75t_df, function(d, f, bump) dplyr::top_frac(d, 0.5, wt = (bump() - 2) * .data$x))
})

test_that("F75: top_n() with an impure wt forwarded through {{ }} runs it as in dplyr", {
  skip_if_no_gpu()
  wrap_times_vector <- function(d, w) dplyr::top_n(d, 2, wt = {{ w }} * c(1, 2, 3, 4))
  wrap_times_x <- function(d, w) dplyr::top_n(d, 2, wt = x * {{ w }})
  wrap_grouped_plus <- function(d, w) dplyr::top_n(group_by(d, g), 1, wt = 0 + {{ w }})
  f75t_expect_calls(f75t_df, function(d, f, bump) wrap_times_vector(d, bump() - 1.5))
  f75t_expect_calls(f75t_df, function(d, f, bump) f75t_wrap(d, x * (bump() - 2)))
  f75t_expect_calls(f75t_df, function(d, f, bump) wrap_times_x(d, (bump() - 2)))
  f75t_expect_calls(f75t_df, function(d, f, bump) f75t_wrap_grouped(d, f(pick(everything()))))
  f75t_expect_calls(f75t_df, function(d, f, bump) wrap_grouped_plus(d, f(pick(x, y))))
})

test_that("F75: a hand-written top_n_rank() dot and other filter() shapes run wt as in dplyr", {
  skip_if_no_gpu()
  verbs <- list(
    function(d, f, bump) filter(d, dplyr:::top_n_rank(2, c(1, 2, 3, 4) * (bump() - 1.5))),
    function(d, f, bump) dplyr::filter_out(d, dplyr:::top_n_rank(2, c(1, 2, 3, 4) * (bump() - 1.5))),
    function(d, f, bump) filter(d, dplyr:::top_n_rank(1, x * (bump() - 2)), .by = g),
    function(d, f, bump) filter(d, x > 1, dplyr:::top_n_rank(2, c(1, 2, 3, 4) * (bump() - 1.5))),
    function(d, f, bump) dplyr::top_n(mutate(d, z = x * 2), 2, wt = z * (bump() - 2)),
    function(d, f, bump) dplyr::top_n(dplyr::rowwise(d), 2, wt = x * (bump() - 2))
  )
  for (v in verbs) {
    f75t_expect_calls(f75t_df, v)
  }
})

# --- a call in a .env[[ ]] subscript -----------------------------------------

# name_fn() gives "w1" on its first call, "w2" after, so a second evaluation
# also changes the rows.
test_that("F75: a call in a .env[[ ]] subscript of a top_n() wt runs once", {
  skip_if_no_gpu()
  w1 <- c(1, 2, 3, 4)
  w2 <- c(4, 3, 2, 1)
  m1 <- cbind(w1)
  m2 <- cbind(w2)
  namer <- function(names) {
    function(tick) list(function() if (tick() == 1L) names[[1]] else names[[2]])
  }
  verbs <- list(
    function(d, name_fn) dplyr::top_n(d, 2, wt = .env[[name_fn()]]),
    function(d, name_fn) dplyr::top_frac(d, 0.5, wt = -.env[[name_fn()]]),
    function(d, name_fn) f75t_wrap(d, .env[[name_fn()]]),
    # (once per group)
    function(d, name_fn) dplyr::top_n(group_by(d, g), 1, wt = .env[[name_fn()]][dplyr::row_number()])
  )
  for (v in verbs) {
    expect_same_call_count(f75t_df, v, namer(c("w1", "w2")))
  }
  # next to an empty argument
  matrix_namer <- namer(c("m1", "m2"))
  expect_same_call_count(f75t_df, function(d, name_fn) dplyr::top_n(d, 2, wt = .env[[name_fn()]][, 1]), matrix_namer)
  expect_same_call_count(f75t_df, function(d, name_fn) f75t_wrap(d, .env[[name_fn()]][, 1]), matrix_namer)
  # in a subscript of the subscript
  names_k <- c("w1", "w2", "w2")
  expect_same_call_count(f75t_df, function(d, bump) dplyr::top_frac(d, 0.5, wt = .env[[names_k[bump()]]]))
})

test_that("F75: a top_n() wt read through .env[[<variable>]] matches dplyr", {
  skip_if_no_gpu()
  w1 <- c(1, 2, 3, 4)
  nm <- "w1"
  expect_dplyr_both(f75t_df, function(d) dplyr::top_n(d, 2, wt = .env[[nm]]))
})

test_that("F75: the fallback notice names the .env subscript and keeps the deferred wording", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  w1 <- c(1, 2, 3, 4)
  name_fn <- function() "w1"
  expect_error(
    collect(dplyr::top_n(tbl_gpu(f75t_df), 2, wt = .env[[name_fn()]])),
    "`.env[[name_fn()]]`, whose subscript dplyr evaluates inside the data mask",
    fixed = TRUE
  )
  expect_error(
    collect(dplyr::top_n(tbl_gpu(f75t_df), 2, wt = pick(x)[[1]])),
    "which dplyr evaluates inside the data mask",
    fixed = TRUE
  )
})

test_that("F75: an empty .env[[ ]] subscript in wt raises dplyr's own error", {
  skip_if_no_gpu()
  expect_error(dplyr::top_n(f75t_df, 2, wt = .env[[]]), "argument \"i\" is missing")
  for (lazy in c(FALSE, TRUE)) {
    suppressWarnings(expect_error(
      collect(dplyr::top_n(tbl_gpu(f75t_df, lazy = lazy), 2, wt = .env[[]])),
      "argument \"i\" is missing"
    ))
  }
})

# --- pure wt shapes ----------------------------------------------------------

test_that("F75: a pure wt keeps top_n()/top_frac() on the GPU", {
  skip_if_no_gpu()
  k <- 2
  col <- "x"
  pipes <- list(
    function(d) dplyr::top_n(d, 2, x),
    function(d) dplyr::top_n(d, 2, wt = x * abs(-2)),
    function(d) dplyr::top_n(d, -1, wt = y - max(c(1, 2))),
    function(d) dplyr::top_n(d, 2, wt = x * k),
    function(d) dplyr::top_n(d, 2, wt = x * nrow(f75t_df)),
    function(d) dplyr::top_frac(d, 0.5, wt = y + as.numeric("1")),
    function(d) dplyr::top_n(group_by(d, g), 1, wt = x * abs(-2)),
    function(d) dplyr::top_n(group_by(d, g), 1, wt = y * k + abs(-1)),
    function(d) dplyr::top_frac(group_by(d, g), 0.5, wt = y - k),
    # a pronoun with a string or name subscript
    function(d) dplyr::top_n(d, 2, wt = .data[[col]]),
    function(d) dplyr::top_n(d, 2, wt = .data[["x"]] * 2),
    function(d) dplyr::top_n(d, 2, wt = x * .env[["k"]]),
    function(d) dplyr::top_n(d, 2, wt = x * .env$k)
  )
  for (p in pipes) {
    expect_dplyr_native(f75t_df, p)
  }
})

# --- an empty argument (`m[, 1]`, `switch(k, a = , x)`) in wt ----------------

# The walkers over `wt` must skip R's missing-argument marker, not force it.
test_that("F75: the top_n() wt walkers skip an empty argument", {
  e <- quote(scale(x)[, 1])
  expect_null(top_n_env_call_subscript(e))
  expect_null(top_n_env_call_subscript(quote(switch(kind, a = , b = y, x))))
  expect_null(top_n_env_call_subscript(rlang::quo(m[, 1])))
  expect_identical(
    top_n_env_call_subscript(quote(.env[[f()]][, 1])),
    quote(.env[[f()]])
  )
  expect_null(top_n_env_call_subscript(quote(.env[[]])))
  expect_null(top_n_env_call_subscript(quote(x * .env[[]][, 1])))
  expect_false(top_n_has_quosure(e))
  schema <- list(names = c("g", "x", "y"), types = c("INT32", "FLOAT64", "FLOAT64"))
  expect_null(top_n_wt_decline(list(expr = quote(m[, 1]), env = globalenv()), schema))
})

test_that("F75: a top_n() wt with an empty argument works, plain and behind {{ }}", {
  skip_if_no_gpu()
  m <- cbind(c(4, 3, 2, 1))
  pc <- list(scores = cbind(PC1 = c(10, 40, 20, 30)))
  kind <- "a"
  wrap_first_column <- function(d, w) dplyr::top_frac(d, 0.5, wt = {{ w }}[, 1])
  pipes <- list(
    function(d) dplyr::top_n(d, 2, wt = scale(x)[, 1]),
    function(d) dplyr::top_n(group_by(d, g), 1, wt = scale(y)[, 1]),
    function(d) dplyr::top_frac(d, 0.5, wt = m[, 1]),
    function(d) dplyr::top_n(d, 2, wt = pc$scores[, "PC1"]),
    function(d) dplyr::top_n(d, 2, wt = switch(kind, a = , b = y, x)),
    function(d) f75t_wrap(d, scale(x)[, 1]),
    function(d) f75t_wrap_grouped(d, scale(y)[, 1]),
    function(d) f75t_wrap(d, m[, 1]),
    function(d) f75t_wrap(d, switch(kind, a = , b = y, x)),
    function(d) f75t_wrap(d, .env$m[, 1]),
    function(d) f75t_wrap(d, .env[["m"]][, 1]),
    function(d) wrap_first_column(d, m),
    function(d) wrap_first_column(d, scale(x))
  )
  for (p in pipes) {
    expect_dplyr_both(f75t_df, p)
  }
})
