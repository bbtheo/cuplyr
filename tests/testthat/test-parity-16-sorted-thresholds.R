# #16 round 2: the per-route thresholds, the key-type allowlist of the switching
# routes, and the all-NA n_distinct() case at default thresholds. Complements
# the acceptance files (test-parity-16-sorted-*.R).

p16t_hits <- function(site, code) {
  before <- gpu_sorted_hits()[[site]]
  force(code)
  gpu_sorted_hits()[[site]] - before
}

test_that("gpu_sorted_min_rows() rejects unknown routes and NA, and changes nothing", {
  skip_if_no_gpu()
  old <- gpu_sorted_min_rows(NA_integer_)
  withr::defer(gpu_sorted_min_rows(old))
  expect_error(gpu_sorted_min_rows(c(arrange = 5L, join = 5L)), "unknown route")
  expect_error(gpu_sorted_min_rows(c(arrange = NA_integer_)), "NA")
  expect_error(gpu_sorted_min_rows(c(1L, 2L)), "single number")
  expect_equal(gpu_sorted_min_rows(NA_integer_), old)
  # negative values mean 0
  gpu_sorted_min_rows(c(window = -4L))
  expect_equal(gpu_sorted_min_rows(NA_integer_)[["window"]], 0L)
})

test_that("arrange() has its own threshold for string keys", {
  skip_if_no_gpu()
  old <- gpu_sorted_min_rows(NA_integer_)
  withr::defer(gpu_sorted_min_rows(old))
  df <- data.frame(i = rep(1:5, each = 4), s = sprintf("s%02d", rep(1:5, each = 4)))
  g <- tbl_gpu(df, lazy = FALSE)
  gpu_sorted_min_rows(c(arrange = .Machine$integer.max, arrange_string = 0L))
  expect_equal(p16t_hits("arrange", collect(arrange(g, i))), 0)
  expect_equal(p16t_hits("arrange", collect(arrange(g, s))), 1)
  # a string anywhere among the keys picks the string threshold
  expect_equal(p16t_hits("arrange", collect(arrange(g, i, s))), 1)
  gpu_sorted_min_rows(c(arrange = 0L, arrange_string = .Machine$integer.max))
  expect_equal(p16t_hits("arrange", collect(arrange(g, i))), 1)
  expect_equal(p16t_hits("arrange", collect(arrange(g, s))), 0)
  expect_same_as_dplyr(df, function(d) arrange(d, i, s))
})

test_that("keys off the allowlist keep today's route, with the right result", {
  skip_if_no_gpu()
  old <- gpu_sorted_min_rows(0L)
  withr::defer(gpu_sorted_min_rows(old))
  # sorted double keys: summarise, distinct and n_distinct keep the hash route
  d <- data.frame(x = c(1, 1, 2, 3, 3, NA), v = 1:6)
  expect_equal(p16t_hits("summarise", expect_same_as_dplyr(d, function(t) summarise(group_by(t, x), s = sum(v)))), 0)
  expect_equal(p16t_hits("distinct", expect_same_as_dplyr(d, function(t) distinct(t, x, .keep_all = TRUE))), 0)
  expect_equal(p16t_hits("n_distinct", expect_same_as_dplyr(d, function(t) summarise(t, n = n_distinct(x)))), 0)
  # sorted string keys: distinct keeps the hash route (measured slower), the rest take theirs
  s <- data.frame(k = c("a", "a", "b", "c", "c", NA), v = 1:6)
  expect_equal(p16t_hits("distinct", expect_same_as_dplyr(s, function(t) distinct(t, k, .keep_all = TRUE))), 0)
  expect_equal(p16t_hits("distinct", expect_same_as_dplyr(s, function(t) distinct(t, k, v))), 0)
  expect_gte(p16t_hits("summarise", expect_same_as_dplyr(s, function(t) summarise(group_by(t, k), s = sum(v)))), 1)
  expect_gte(p16t_hits("n_distinct", expect_same_as_dplyr(s, function(t) summarise(t, n = n_distinct(k)))), 1)
  # int and string keys together: distinct needs every key on the list
  m <- data.frame(i = c(1L, 1L, 2L), k = c("a", "a", "b"))
  expect_equal(p16t_hits("distinct", expect_same_as_dplyr(m, function(t) distinct(t, i, k))), 0)
})

test_that("n_distinct() of an all-NA column at the default thresholds is 1", {
  skip_if_no_gpu()
  n <- 2e5L
  df <- tibble::tibble(i = rep(NA_integer_, n), s = rep(NA_character_, n),
                       d = rep(as.Date(NA), n), l = rep(NA, n), x = seq_len(n))
  pipe <- function(t) {
    summarise(t, ni = n_distinct(i), ns = n_distinct(s), nd = n_distinct(d), nl = n_distinct(l),
              ni0 = n_distinct(i, na.rm = TRUE), ns0 = n_distinct(s, na.rm = TRUE))
  }
  expect_gte(p16t_hits("n_distinct", expect_same_as_dplyr(df, pipe)), 1)
  expect_gte(p16t_hits("n_distinct", expect_same_as_dplyr_lazy(df, pipe)), 1)
  got <- collect(pipe(tbl_gpu(df, lazy = FALSE)))
  expect_equal(unlist(got[1, ], use.names = FALSE), c(1, 1, 1, 1, 0, 0))
})
