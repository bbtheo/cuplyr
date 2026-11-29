# (#74) The min()/max(na.rm =) screens must stay linear in the size of a call.

test_that("expr_has_minmax_na_rm() is linear in a call's argument count", {
  big <- function(n, tail) {
    as.call(c(list(as.name("c")), as.list(seq_len(n)), list(tail)))
  }
  hit <- list(n5k = big(5000L, quote(max(x, na.rm = TRUE))),
              n20k = big(20000L, quote(max(x, na.rm = TRUE))))
  miss <- list(n5k = big(5000L, quote(max(x))), n20k = big(20000L, quote(max(x))))
  expect_true(expr_has_minmax_na_rm(hit$n20k))
  expect_false(expr_has_minmax_na_rm(miss$n20k))
  skip_timing_under_check()
  # (a walk that indexes the call per argument, or prunes at every node, grows
  # ~16x for 4x the size; linear is ~4x. 20000 arguments took 10.6 s that way.)
  tm <- timing_medians(list(
    hit5k = function() expr_has_minmax_na_rm(hit$n5k),
    hit20k = function() expr_has_minmax_na_rm(hit$n20k),
    miss5k = function() expr_has_minmax_na_rm(miss$n5k),
    miss20k = function() expr_has_minmax_na_rm(miss$n20k)
  ), samples = 5L, warmup = 1L, sync = FALSE, label = "expr_has_minmax_na_rm growth")
  expect_lt(tm[["hit20k"]] / tm[["hit5k"]], 8)
  expect_lt(tm[["miss20k"]] / tm[["miss5k"]], 8)
})

test_that("an unsupplied `{{ arg }}` and an empty argument are still judged", {
  expect_false(expr_has_minmax_na_rm(quote(x[1, ])))
  expect_true(expr_has_minmax_na_rm(quote(x[max(y, na.rm = TRUE), ])))
  expect_true(expr_has_minmax_na_rm(rlang::quo(f(max(y, na.rm = TRUE)))))
  expect_false(expr_has_minmax_na_rm(list(quote(a + 1), quote(max(b)))))
})

test_that("a lambda's formals (a pairlist with missing args) are walked unforced", {
  expect_false(expr_has_minmax_na_rm(quote(sapply(x, function(v) min(v, 2)))))
  expect_false(expr_has_minmax_na_rm(quote(sapply(x, function(v, w) max(v, w)))))
  expect_false(expr_has_minmax_na_rm(quote(sapply(x, \(v) v / max(v)))))
  expect_true(expr_has_minmax_na_rm(quote(sapply(x, function(v) max(v, na.rm = TRUE)))))
  # a default that itself calls max(na.rm =)
  expect_true(expr_has_minmax_na_rm(quote(sapply(x, function(v, w = max(1, na.rm = TRUE)) v))))
  expect_false(expr_has_minmax_na_rm(quote(sapply(x, function(v, w = max(1, 2)) v))))
})
