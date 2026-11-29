# (#74) A lambda whose formals have no default (a missing arg in the formals
# pairlist) and whose body names min()/max() went through every verb that
# screens its dots for min()/max(na.rm =), and stopped them with
# `argument "el" is missing, with no default`.

lambda_df <- function() tibble::tibble(x = c(1, 5, 3), g = c(1L, 1L, 2L))

test_that("mutate() and transmute() with a lambda naming min()/max() match dplyr", {
  skip_if_no_gpu()
  df <- lambda_df()
  expect_same_as_dplyr(df, \(d) mutate(d, z = sapply(x, function(v) min(v, 2))))
  expect_same_as_dplyr_lazy(df, \(d) mutate(d, z = sapply(x, function(v) min(v, 2))))
  expect_same_as_dplyr(df, \(d) transmute(d, z = sapply(x, function(v) max(v, 2))))
  expect_same_as_dplyr_lazy(df, \(d) transmute(d, z = sapply(x, function(v) max(v, 2))))
  # a formal with a default, and a body that calls max(na.rm = TRUE)
  expect_same_as_dplyr(df, \(d) mutate(d, z = sapply(x, function(v, w = 2) max(v, w))))
  expect_same_as_dplyr(df, \(d) mutate(d, z = sapply(x, function(v) max(v, 2, na.rm = TRUE))))
  expect_same_as_dplyr_lazy(df, \(d) mutate(d, z = sapply(x, function(v) max(v, 2, na.rm = TRUE))))
})

test_that("filter() with a lambda naming min()/max() matches dplyr", {
  skip_if_no_gpu()
  df <- lambda_df()
  expect_same_as_dplyr(df, \(d) filter(d, sapply(x, function(v) max(v, 2)) > 2))
  expect_same_as_dplyr_lazy(df, \(d) filter(d, sapply(x, function(v) max(v, 2)) > 2))
  expect_same_as_dplyr(df, \(d) filter(d, sapply(x, function(v, w = 2) min(v, w)) > 1))
})

test_that("count(), group_by(), distinct(), slice_min() and add_count() with a lambda match dplyr", {
  skip_if_no_gpu()
  df <- lambda_df()
  expect_same_as_dplyr(df, \(d) count(d, k = sapply(x, function(v) min(v, 2))), arrange_by = "k")
  expect_same_as_dplyr(df, \(d) group_by(d, k = sapply(x, function(v) min(v, 2))))
  expect_same_as_dplyr(df, \(d) distinct(d, across(x, \(v) v / max(v))))
  expect_same_as_dplyr(df, \(d) slice_min(d, sapply(x, function(v) max(v, 2)), n = 1))
  expect_same_as_dplyr(df, \(d) add_count(d, wt = sapply(x, function(v) max(v, 2))))
  expect_same_as_dplyr(df, \(d) add_count(d, wt = sapply(x, function(v) max(v, 2, na.rm = TRUE))))
})

test_that("add_count()'s notice says how often dplyr evaluates the keys and `wt`", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = NULL, cuplyr.plan_break = NULL)
  df <- tibble::tibble(g = c(1, 1, 2), x = c(1, 2, 3))
  f <- function() 1
  reason <- function(expr) {
    got <- list()
    withCallingHandlers(
      expr,
      cuplyr_cpu_fallback = function(c) got[[length(got) + 1L]] <<- c,
      warning = function(w) invokeRestart("muffleWarning")
    )
    expect_length(got, 1L)
    got[[1L]]$reason
  }
  # `wt` beside keys is evaluated once per key group; a key, once, on ungroup(x)
  expect_match(reason(add_count(tbl_gpu(df), g, wt = x * max(f(), na.rm = TRUE))),
               "once per group", fixed = TRUE)
  expect_match(reason(add_count(dplyr::group_by(tbl_gpu(df), g), k = x > f(),
                                wt = max(x, na.rm = TRUE))),
               "exactly once", fixed = TRUE)
  expect_match(reason(add_count(tbl_gpu(df), wt = x * max(f(), na.rm = TRUE))),
               "exactly once", fixed = TRUE)
  expect_match(reason(add_count(dplyr::group_by(tbl_gpu(df), g), wt = x * max(f(), na.rm = TRUE))),
               "once per group", fixed = TRUE)
})
