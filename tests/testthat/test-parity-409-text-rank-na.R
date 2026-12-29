# #409: NA rows of a ranked text key. In arrange() and as a window's first group key the
# rank has no null mask: an NA row takes a rank past the others on the side the sort
# puts last (the number of distinct strings ascending, -1 descending), so the INT32 sort
# runs without nulls. An ungrouped window's order key keeps its nulls (the rank scans
# and percent_rank's count read them). Either way the rows must come out in dplyr's
# order: NA last in both directions, NA rows tied, ties broken by the later keys or kept
# in input order. From the route's row threshold on, a key with fewer than a fifth of
# its rows not NA is not ranked: the string sort passes over NA rows cheaply.

# Every leading text key with a value ranked, whatever its distinct share.
t409na_force <- function(env = parent.frame()) {
  old <- gpu_sorted_min_rows(c(text_rank = 0L, arrange_string = 10000L, window = 100000L,
                               arrange = 4000000L))
  withr::defer(gpu_sorted_min_rows(old), envir = env)
  withr::local_options(cuplyr.fallback = "error", .local_envir = env)
  invisible(old)
}

# The window planner decides how many sorts a call makes: at least one ranked key.
t409na_ranked <- function(hits) expect_true(all(hits >= 1), info = paste(hits, collapse = " "))

# Half the rows NA, the rest a few repeated strings; `k` and `y` break or keep ties.
t409na_frame <- function(n = 3000L, seed = 4090) {
  withr::local_seed(seed)
  g <- sample(c("b", "a", "\u00e9", "", "z", "ab"), n, TRUE)
  g[sample.int(n, n / 2)] <- NA
  tibble::tibble(i = seq_len(n), g = g, k = sample.int(5L, n, TRUE), y = round(stats::runif(n), 2))
}

test_that("arrange() puts NA text last in both directions when the key is ranked", {
  skip_if_no_gpu()
  t409na_force()
  d <- t409na_frame()
  expect_equal(p16_both(d, function(x) arrange(x, g), "text_rank"), c(eager = 1, lazy = 1))
  expect_equal(p16_both(d, function(x) arrange(x, desc(g)), "text_rank"), c(eager = 1, lazy = 1))
  # NA rows tie: the later keys order them
  expect_equal(p16_both(d, function(x) arrange(x, g, desc(k), y), "text_rank"), c(eager = 1, lazy = 1))
  expect_equal(p16_both(d, function(x) arrange(x, desc(g), k, desc(i)), "text_rank"),
               c(eager = 1, lazy = 1))
  expect_same_as_dplyr_lazy(d, function(x) arrange(group_by(x, g), desc(y), .by_group = TRUE))
  # one value and NA: the NA rank sits next to rank 0 on either side
  one <- tibble::tibble(i = 1:3000, g = rep(c(NA, "x", NA), 1000))
  expect_equal(p16_both(one, function(x) arrange(x, g), "text_rank"), c(eager = 1, lazy = 1))
  expect_equal(p16_both(one, function(x) arrange(x, desc(g)), "text_rank"), c(eager = 1, lazy = 1))
})

test_that("windows grouped by text with NA keep the NA group whole", {
  skip_if_no_gpu()
  t409na_force()
  d <- t409na_frame(seed = 4091)
  t409na_ranked(p16_both(d, function(x) ungroup(mutate(group_by(x, g), r = dplyr::row_number(),
                                                       m = dplyr::n(), s = cumsum(y),
                                                       l = dplyr::lag(i), f = dplyr::first(k))),
                         "text_rank"))
  t409na_ranked(p16_both(d, function(x) ungroup(mutate(group_by(x, g, k), r = dplyr::row_number(),
                                                       q = dplyr::min_rank(y))),
                         "text_rank"))
  expect_same_as_dplyr_lazy(d, function(x) filter(group_by(x, g), dplyr::row_number() <= 2L))
})

test_that("an ungrouped window ordered by text with NA ranks as dplyr does", {
  skip_if_no_gpu()
  t409na_force()
  d <- t409na_frame(seed = 4092)
  t409na_ranked(p16_both(d, function(x) mutate(x, r = dplyr::min_rank(g), q = dplyr::dense_rank(g),
                                               p = dplyr::percent_rank(g), w = dplyr::row_number(g)),
                         "text_rank"))
  t409na_ranked(p16_both(d, function(x) mutate(x, l = dplyr::lag(y, order_by = g)), "text_rank"))
})

test_that("a text key with under a fifth of its rows not NA keeps the string sort", {
  skip_if_no_gpu()
  t409na_force()
  gpu_sorted_min_rows(c(text_rank = 10000L))
  withr::local_seed(4093)
  n <- 20000L
  sparse <- function(values) {
    g <- rep(NA_character_, n)
    g[sample.int(n, values)] <- sprintf("v%03d", sample.int(values / 10L, values, TRUE))
    tibble::tibble(i = seq_len(n), g = g)
  }
  # 85 % NA, the rest repeating: refused
  d <- sparse(3000L)
  expect_equal(p16_both(d, function(x) arrange(x, g), "text_rank"), c(eager = 0, lazy = 0))
  expect_equal(p16_both(d, function(x) ungroup(mutate(group_by(x, g), r = dplyr::row_number())),
                        "text_rank"), c(eager = 0, lazy = 0))
  # 75 % NA, the same repeats: ranked
  d <- sparse(5000L)
  expect_equal(p16_both(d, function(x) arrange(x, desc(g)), "text_rank"), c(eager = 1, lazy = 1))
  expect_equal(p16_both(d, function(x) ungroup(mutate(group_by(x, g), r = dplyr::row_number())),
                        "text_rank"), c(eager = 1, lazy = 1))
})
