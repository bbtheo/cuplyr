# (#74) The min()/max(na.rm =) screens must cost nothing on a call that does not
# mention min()/max(), and stay linear on one that does.

test_that("expr_has_minmax_na_rm() is linear in a call's argument count", {
  big <- function(n, tail) {
    as.call(c(list(as.name("c")), as.list(seq_len(n)), list(tail)))
  }
  hit <- big(20000L, quote(max(x, na.rm = TRUE)))
  miss <- big(20000L, quote(max(x)))
  t_hit <- system.time(r_hit <- expr_has_minmax_na_rm(hit))[["elapsed"]]
  t_miss <- system.time(r_miss <- expr_has_minmax_na_rm(miss))[["elapsed"]]
  expect_true(r_hit)
  expect_false(r_miss)
  # (quadratic indexing took tens of seconds at this size)
  expect_lt(t_hit, 2)
  expect_lt(t_miss, 2)
})

test_that("an unsupplied `{{ arg }}` and an empty argument are still judged", {
  expect_false(expr_has_minmax_na_rm(quote(x[1, ])))
  expect_true(expr_has_minmax_na_rm(quote(x[max(y, na.rm = TRUE), ])))
  expect_true(expr_has_minmax_na_rm(rlang::quo(f(max(y, na.rm = TRUE)))))
  expect_false(expr_has_minmax_na_rm(list(quote(a + 1), quote(max(b)))))
})

test_that("mutate() with a long call that mentions max(na.rm =) stays fast", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1, 5, 3, NA))
  keys <- stats::setNames(as.list(seq_len(3000L)), as.character(seq_len(3000L)))
  run <- function(d) {
    dplyr::mutate(d, z = dplyr::recode(as.integer(x), !!!keys, .default = -1L) + max(x, na.rm = TRUE))
  }
  t_gpu <- system.time(r_gpu <- run(tbl_gpu(df)) |> dplyr::collect())[["elapsed"]]
  t_cpu <- system.time(r_cpu <- run(df))[["elapsed"]]
  expect_equal(tibble::as_tibble(r_gpu), tibble::as_tibble(r_cpu))
  # (generous: a quadratic screen was ~100x slower here)
  expect_lt(t_gpu, 20 * t_cpu + 3)
})
