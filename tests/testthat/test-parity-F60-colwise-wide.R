# The colwise verbs (`_at`/`_all`/`_if`) on wide tables.
#
# dplyr builds one dot per (column, function), `<fn>(col)` with a function object
# as the head; colwise_rewrite_dots() (R/colwise.R) turns each into a plain call.
# The rewrite must cost about what across() pays to resolve `.fns` once, and still
# give dplyr's results for every dot: sequential dots, function lists, extra args,
# per-column checks (desc() on strings), group columns.

use_dplyr("vars", "all_vars", "any_vars", "desc", "starts_with", "group_by",
          "mutate_at", "mutate_all", "mutate_if", "transmute_at", "transmute_all",
          "summarise_at", "summarise_all", "summarise_if",
          "filter_all", "filter_if", "arrange_at", "arrange_all",
          "mutate", "summarise", "across", "everything")

# w FLOAT64 columns v1..vw with some NAs, plus an INT32 group column g
f60_wide <- function(n = 40L, w = 60L, na = TRUE, seed = 60L) {
  set.seed(seed)
  m <- matrix(round(runif(n * w, -10, 10), 3), n, w)
  if (na) m[sample(length(m), max(1L, length(m) %/% 20L))] <- NA
  df <- as.data.frame(m)
  names(df) <- paste0("v", seq_len(w))
  cbind(data.frame(g = rep_len(1:4, n)), df)
}

test_that("wide summarise_all/_at/_if keep dplyr's results, names and order natively", {
  skip_if_no_gpu()
  df <- f60_wide()
  num <- df[-1L]
  expect_dplyr_native(num, function(d) summarise_all(d, mean))
  expect_dplyr_native(num, function(d) summarise_all(d, mean, na.rm = TRUE))
  expect_dplyr_native(num, function(d) summarise_all(d, list(m = mean, s = sd), na.rm = TRUE))
  expect_dplyr_native(num, function(d) summarise_all(d, list(mean, "max"), na.rm = TRUE))
  expect_dplyr_native(num, function(d) {
    summarise_at(d, vars(starts_with("v1")), list(lo = min, hi = max), na.rm = TRUE)
  })
  expect_dplyr_native(num, function(d) summarise_if(d, is.numeric, ~ sum(.x, na.rm = TRUE)))
  expect_dplyr_native(df, function(d) summarise_all(group_by(d, g), mean, na.rm = TRUE),
                      arrange_by = "g")
  expect_dplyr_native(df, function(d) {
    summarise_at(group_by(d, g), vars(v1:v40), list(n = ~ sum(!is.na(.x)), m = max), na.rm = FALSE)
  }, arrange_by = "g")
})

test_that("wide mutate/transmute colwise verbs keep dplyr's results natively", {
  skip_if_no_gpu()
  df <- f60_wide()
  num <- df[-1L]
  expect_dplyr_native(num, function(d) mutate_all(d, ~ .x + 1))
  expect_dplyr_native(df, function(d) mutate_if(d, is.double, ~ .x * 2))
  expect_dplyr_native(num, function(d) mutate_at(d, vars(v2:v50), list(d = ~ .x * 2, h = ~ .x / 2)))
  expect_dplyr_native(num, function(d) transmute_at(d, vars(v10:v59), abs))
  expect_dplyr_native(num, function(d) transmute_all(d, list(a = ~ .x - 1, b = round)))
  # grouped: the group column is left out by _all/_if
  expect_dplyr_native(df, function(d) mutate_all(group_by(d, g), ~ .x * 10))
})

test_that("wide colwise dots stay sequential and see the data mask", {
  skip_if_no_gpu()
  num <- f60_wide(na = FALSE)[-1L]
  # each dot sees the columns earlier dots replaced: v2 = v2 + new v1, ...
  expect_dplyr_native(num, function(d) mutate_all(d, ~ .x + v1))
  expect_dplyr_native(num, function(d) mutate_at(d, vars(v1:v30), ~ .x - v31 * 2))
  # the same function object for every column, extra args per call
  expect_dplyr_native(abs(num) + 1, function(d) mutate_at(d, vars(v5:v55), log, base = 2))
})

test_that("two different functions in one list are not confused with each other", {
  skip_if_no_gpu()
  num <- f60_wide(na = FALSE)[-1L]
  k1 <- 2
  k2 <- 3
  f1 <- function(x) x * k1
  f2 <- function(x) x * k2
  expect_dplyr_both(num, function(d) mutate_all(d, list(a = f1, b = f2)))
  expect_dplyr_both(num, function(d) summarise_all(d, list(a = min, b = max, c = min)))
  expect_dplyr_native(num, function(d) mutate_all(d, list(p = ~ .x + 1, q = ~ .x + 2, r = ~ .x + 1)))
})

test_that("wide filter and arrange colwise verbs keep dplyr's results", {
  skip_if_no_gpu()
  df <- f60_wide(n = 60L)
  num <- df[-1L]
  expect_dplyr_native(num, function(d) filter_all(d, any_vars(. > 9.5)))
  expect_dplyr_native(num, function(d) filter_if(d, is.numeric, all_vars(!is.na(.) | . > 100)))
  expect_dplyr_native(num, function(d) arrange_at(d, vars(v1, v2, v3), desc))
  # desc() is checked per column: the STRING column still sorts in the
  # session collation like dplyr
  mixed <- cbind(data.frame(s = sample(c("b", "A", "a", "B"), 60L, TRUE)), num[1:3])
  expect_dplyr_both(mixed, function(d) arrange_all(d, desc))
})

test_that("0-row wide inputs give dplyr's results", {
  skip_if_no_gpu()
  num <- f60_wide(na = FALSE)[0L, -1L]
  expect_dplyr_native(num, function(d) mutate_all(d, ~ .x + 1))
  expect_dplyr_native(num, function(d) summarise_all(d, list(m = max, s = sum)))
})

# --- speed: warm colwise vs its across() equivalent ----------------------------

# Batches last about 0.5 s because one process reads mutate_if / across as either
# about 1.33 or about 1.45, the same for every repeat, when they are shorter
# (0.25 s: 1.38-1.41, the two modes apart; one or two calls: 1.37-1.53). At 0.5 s
# it reads 1.35-1.40. What sets the mode is not known. A near miss is measured
# again, up to 3 attempts 1 s apart; a miss of 10% or more fails at once.
test_that("warm colwise verbs on 200 columns cost about what across() costs", {
  skip_timing_under_check()
  skip_if_no_gpu()
  num <- f60_wide(n = 1000L, w = 200L, na = FALSE)[-1L]
  g <- tbl_gpu(num, lazy = FALSE)
  withr::local_options(cuplyr.fallback = "error")

  pairs <- list(
    "summarise_all(mean)" = list(
      limit = 1.25,
      colwise = function() summarise_all(g, mean),
      across = function() summarise(g, across(everything(), mean))
    ),
    "summarise_all(list(m, s))" = list(
      limit = 1.25,
      colwise = function() summarise_all(g, list(m = mean, s = sd)),
      across = function() summarise(g, across(everything(), list(m = mean, s = sd)))
    ),
    "mutate_all(~ .x + 1)" = list(
      limit = 1.25,
      colwise = function() mutate_all(g, ~ .x + 1),
      across = function() mutate(g, across(everything(), ~ .x + 1))
    ),
    # mutate_if also pays dplyr's own per-column predicate loop (tbl_if_vars()
    # pulls every column of the tbl_ptype() proxy), which across(where()) does not
    "mutate_if(is.numeric, ~ .x * 2)" = list(
      limit = 1.45,
      colwise = function() mutate_if(g, is.numeric, ~ .x * 2),
      across = function() mutate(g, across(dplyr::where(is.numeric), ~ .x * 2))
    )
  )

  for (nm in names(pairs)) {
    p <- pairs[[nm]]
    runs <- timing_retry(
      function() {
        t <- timing_medians(p[c("colwise", "across")], samples = 7L, target = 0.5,
                            label = paste("F60", nm))
        t[["colwise"]] / t[["across"]]
      },
      ok = function(r) r < p$limit,
      retry_if = function(r) r < p$limit * 1.1,
      pause = 1
    )
    expect_lt(runs[[length(runs)]], p$limit,
              label = sprintf("%s / across ratio: %s (attempts)", nm,
                              paste(sprintf("%.3f", unlist(runs)), collapse = " / ")))
  }
})
