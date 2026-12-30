# #409: NA rows of a ranked text key. In arrange() and as a window's first group key the
# rank has no null mask: an NA row takes a rank past the others on the side the sort
# puts last (the number of distinct strings ascending, -1 descending), so the INT32 sort
# runs without nulls. An ungrouped window's order key keeps its nulls (the rank scans
# and percent_rank's count read them). Either way the rows must come out in dplyr's
# order: NA last in both directions, NA rows tied, ties broken by the later keys or kept
# in input order.
#
# The last tests are about which keys are ranked (text_rank.hpp). The share of distinct
# values allowed steps up with the row count and down with the rows that are NA or ""
# (kRankLimits), and a key more than half NA or "" is never ranked, because the string sort
# passes over such rows cheaply. With fewer than 225,000 rows that are neither NA nor "" at
# most 2,000 values may be distinct (kSmallKey). Below 300,000 rows short codes with many NA
# are not ranked either (kShortText). At any size a key is not ranked when its distinct
# strings are on average more than 1.5 times as long as its rows that are neither NA nor ""
# (kLongerDistinct): that is what a short placeholder such as "-" in many rows looks like.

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

# --- Which keys are ranked ------------------------------------------------------------

# `n` rows, a share `na` of them NA and a share `blank` ""; of the others a share `distinct`
# is distinct values, each present, so the share is exact. The estimate is off by 2 % of it,
# seldom by 5 %.
t409na_share <- function(n, na, distinct, blank = 0, seed = 4094) {
  withr::local_seed(seed)
  k <- round(n * (1 - na - blank))
  pool <- sprintf("v%08d", sample.int(1e8, round(k * distinct)))
  g <- rep(NA_character_, n)
  g[sample.int(n, k)] <- sample(c(pool, sample(pool, k - length(pool), TRUE)))
  empty <- which(is.na(g))
  g[empty[sample.int(length(empty), round(n * blank))]] <- ""
  tibble::tibble(i = seq_len(n), g = g)
}

# The key is ranked (`hits` 1) or not (0), by arrange() and as a window's group key, in
# dplyr's order either way.
t409na_expect <- function(n, na, distinct, hits, blank = 0) {
  t409na_expect_key(t409na_share(n, na, distinct, blank), hits,
                    sprintf("%d rows, %g NA, %g blank, %g distinct", as.integer(n), na, blank, distinct))
}

t409na_expect_key <- function(d, hits, what) {
  want <- c(eager = hits, lazy = hits)
  expect_equal(p16_both(d, function(x) arrange(x, g), "text_rank"), want, info = what)
  expect_equal(p16_both(d, function(x) ungroup(mutate(group_by(x, g), r = dplyr::row_number())),
                        "text_rank"), want, info = what)
}

test_that("a text key more than half NA keeps the string sort", {
  skip_if_no_gpu()
  t409na_force()
  gpu_sorted_min_rows(c(text_rank = 10000L))
  t409na_expect(20000L, na = 0.45, distinct = 0.02, hits = 1)
  t409na_expect(20000L, na = 0.55, distinct = 0.02, hits = 0)
  # also where the string sort is slow
  t409na_expect(520000L, na = 0.55, distinct = 0.02, hits = 0)
  # at threshold 0 it is ranked
  gpu_sorted_min_rows(c(text_rank = 0L))
  t409na_expect(20000L, na = 0.55, distinct = 0.02, hits = 1)
})

test_that("below 300,000 rows a key is ranked when few of its values are distinct", {
  skip_if_no_gpu()
  t409na_force()
  gpu_sorted_min_rows(c(text_rank = 10000L))
  for (n in c(10000L, 290000L)) {
    t409na_expect(n, na = 0, distinct = 0.06, hits = 1)
    t409na_expect(n, na = 0, distinct = 0.11, hits = 0)
  }
  t409na_expect(20000L, na = 0.4, distinct = 0.06, hits = 1)
  t409na_expect(20000L, na = 0.4, distinct = 0.11, hits = 0)
})

test_that("from 300,000 rows more distinct values are allowed, unless many rows are NA", {
  skip_if_no_gpu()
  t409na_force()
  gpu_sorted_min_rows(c(text_rank = 10000L))
  t409na_expect(310000L, na = 0, distinct = 0.11, hits = 1)
  t409na_expect(310000L, na = 0.2, distinct = 0.11, hits = 1)
  t409na_expect(310000L, na = 0, distinct = 0.2, hits = 0)
  # (390,000 rows, so that over 225,000 are not NA: the next test)
  t409na_expect(390000L, na = 0.4, distinct = 0.06, hits = 1)
  t409na_expect(390000L, na = 0.4, distinct = 0.11, hits = 0)
  t409na_expect(490000L, na = 0, distinct = 0.2, hits = 0)
})

test_that("over 2,000 distinct values are ranked from 225,000 rows with text only", {
  skip_if_no_gpu()
  t409na_force()
  gpu_sorted_min_rows(c(text_rank = 10000L))
  # the distinct values, 10 % to either side of 2,000 (the share allowed is 7.5 %)
  few <- function(n, filled) 1800 / (n * filled)
  many <- function(n, filled) 2200 / (n * filled)
  for (n in c(50000L, 220000L)) {
    t409na_expect(n, na = 0, distinct = few(n, 1), hits = 1)
    t409na_expect(n, na = 0, distinct = many(n, 1), hits = 0)
  }
  t409na_expect(100000L, na = 0.4, distinct = few(100000L, 0.6), hits = 1)
  t409na_expect(100000L, na = 0.4, distinct = many(100000L, 0.6), hits = 0)
  t409na_expect(100000L, na = 0, blank = 0.4, distinct = few(100000L, 0.6), hits = 1)
  t409na_expect(100000L, na = 0, blank = 0.4, distinct = many(100000L, 0.6), hits = 0)
  # the rows, which are counted and not estimated
  t409na_expect(224999L, na = 0, distinct = 0.05, hits = 0)
  t409na_expect(225000L, na = 0, distinct = 0.05, hits = 1)
  # NA and "" are left out, together: 220,000 rows have text, then 231,000
  t409na_expect(400000L, na = 0.45, distinct = 0.05, hits = 0)
  t409na_expect(420000L, na = 0.45, distinct = 0.05, hits = 1)
  t409na_expect(400000L, na = 0, blank = 0.45, distinct = 0.05, hits = 0)
  t409na_expect(420000L, na = 0, blank = 0.45, distinct = 0.05, hits = 1)
  t409na_expect(400000L, na = 0.2, blank = 0.25, distinct = 0.05, hits = 0)
  t409na_expect(420000L, na = 0.2, blank = 0.25, distinct = 0.05, hits = 1)
  # few of them are ranked there too
  t409na_expect(400000L, na = 0.2, blank = 0.25, distinct = few(400000L, 0.55), hits = 1)
  # threshold 0 skips the limit
  gpu_sorted_min_rows(c(text_rank = 0L))
  t409na_expect(50000L, na = 0, distinct = many(50000L, 1), hits = 1)
})

test_that("from 500,000 rows up to half of the values may be distinct", {
  skip_if_no_gpu()
  t409na_force()
  gpu_sorted_min_rows(c(text_rank = 10000L))
  t409na_expect(510000L, na = 0, distinct = 0.4, hits = 1)
  t409na_expect(510000L, na = 0, distinct = 0.6, hits = 0)
  t409na_expect(510000L, na = 0.4, distinct = 0.2, hits = 1)
  t409na_expect(510000L, na = 0.4, distinct = 0.32, hits = 0)
})

test_that("empty strings count like NA: over half of the rows keeps the string sort", {
  skip_if_no_gpu()
  t409na_force()
  gpu_sorted_min_rows(c(text_rank = 10000L))
  t409na_expect(20000L, na = 0, blank = 0.45, distinct = 0.02, hits = 1)
  t409na_expect(20000L, na = 0, blank = 0.55, distinct = 0.02, hits = 0)
  # neither is over half alone
  t409na_expect(20000L, na = 0.2, blank = 0.25, distinct = 0.02, hits = 1)
  t409na_expect(20000L, na = 0.3, blank = 0.25, distinct = 0.02, hits = 0)
  # also where the string sort is slow
  t409na_expect(520000L, na = 0, blank = 0.55, distinct = 0.02, hits = 0)
  # all blank but one row: the sort has nothing to compare
  one <- tibble::tibble(i = 1:20000, g = replace(character(20000L), 7000L, "x"))
  t409na_expect_key(one, 0, "one value among empty strings")
  # at threshold 0 they are ranked
  gpu_sorted_min_rows(c(text_rank = 0L))
  t409na_expect(20000L, na = 0.3, blank = 0.25, distinct = 0.02, hits = 1)
  t409na_expect_key(one, 1, "one value among empty strings, threshold 0")
})

test_that("the distinct limit counts the rows that are neither NA nor empty", {
  skip_if_no_gpu()
  t409na_force()
  gpu_sorted_min_rows(c(text_rank = 10000L))
  # 7.5 % of the filled rows; 11 % of them is 6.6 % of all rows
  t409na_expect(20000L, na = 0, blank = 0.4, distinct = 0.06, hits = 1)
  t409na_expect(20000L, na = 0, blank = 0.4, distinct = 0.11, hits = 0)
  t409na_expect(20000L, na = 0.2, blank = 0.2, distinct = 0.06, hits = 1)
  t409na_expect(20000L, na = 0.2, blank = 0.2, distinct = 0.11, hits = 0)
  # the lower limit from a quarter NA or "" on, counted together (at 390,000 rows over
  # 225,000 are neither)
  t409na_expect(390000L, na = 0, blank = 0.2, distinct = 0.11, hits = 1)
  t409na_expect(390000L, na = 0, blank = 0.4, distinct = 0.06, hits = 1)
  t409na_expect(390000L, na = 0, blank = 0.4, distinct = 0.11, hits = 0)
  t409na_expect(390000L, na = 0.2, blank = 0.2, distinct = 0.06, hits = 1)
  t409na_expect(390000L, na = 0.2, blank = 0.2, distinct = 0.11, hits = 0)
  t409na_expect(510000L, na = 0, blank = 0.2, distinct = 0.4, hits = 1)
  t409na_expect(510000L, na = 0, blank = 0.4, distinct = 0.2, hits = 1)
  t409na_expect(510000L, na = 0, blank = 0.4, distinct = 0.32, hits = 0)
})

# `n` rows of `distinct` codes of `bytes` digits, a share `na` of them NA.
t409na_codes <- function(n, na, bytes, distinct = 200L, seed = 4095) {
  withr::local_seed(seed)
  g <- sample(sprintf(paste0("%0", bytes, "d"), seq_len(distinct)), n, TRUE)
  g[sample.int(n, round(n * na))] <- NA
  tibble::tibble(i = seq_len(n), g = g)
}

test_that("codes under 5 bytes with over a quarter NA are ranked from 300,000 rows only", {
  skip_if_no_gpu()
  t409na_force()
  gpu_sorted_min_rows(c(text_rank = 10000L))
  # the length: 4 bytes and 5 (NA rows don't count)
  t409na_expect_key(t409na_codes(20000L, 0.3, 4L), 0, "4 bytes")
  t409na_expect_key(t409na_codes(20000L, 0.3, 5L), 1, "5 bytes")
  # the NA share
  t409na_expect_key(t409na_codes(20000L, 0.2, 4L), 1, "4 bytes, a fifth NA")
  # the rows
  t409na_expect_key(t409na_codes(290000L, 0.3, 4L), 0, "4 bytes, 290,000 rows")
  t409na_expect_key(t409na_codes(310000L, 0.3, 4L), 1, "4 bytes, 310,000 rows")
  # threshold 0 skips the limit
  gpu_sorted_min_rows(c(text_rank = 0L))
  t409na_expect_key(t409na_codes(20000L, 0.3, 4L), 1, "4 bytes, threshold 0")
})

test_that("the limits read text with 64-bit offsets", {
  skip_if_no_gpu()
  t409na_force()
  gpu_sorted_min_rows(c(text_rank = 10000L))
  withr::local_envvar(LIBCUDF_LARGE_STRINGS_THRESHOLD = "1")
  d <- t409na_share(20000L, na = 0.2, distinct = 0.02, blank = 0.25)
  expect_identical(gpu_string_offsets_width(unclass(tbl_gpu(d, lazy = FALSE))$ptr, 1L), 64L)
  # NA and "" together: under half of the rows, and over
  t409na_expect_key(d, 1, "45 % NA or empty")
  t409na_expect(20000L, na = 0.3, blank = 0.25, distinct = 0.02, hits = 0)
  # the length of short codes
  t409na_expect_key(t409na_codes(20000L, 0.3, 4L), 0, "4 bytes")
  t409na_expect_key(t409na_codes(20000L, 0.3, 5L), 1, "5 bytes")
})

# `n` rows, a share `na` of them NA and a share `blank` "". Of the others nine tenths hold a
# placeholder of `bytes` bytes, and the rest text of 25 bytes, a third of it distinct.
t409na_placeholder <- function(n, bytes, na = 0, blank = 0, seed = 4096) {
  withr::local_seed(seed)
  rows <- sample.int(n)
  k <- round(0.1 * n * (1 - na - blank))
  pool <- sprintf("customer-account-%08d", sample.int(1e8, round(k / 3)))
  g <- rep(strrep("-", bytes), n)
  g[rows[seq_len(k)]] <- sample(c(pool, sample(pool, k - length(pool), TRUE)))
  empty <- rows[k + seq_len(round(n * (na + blank)))]
  g[empty] <- rep(c(NA, ""), c(round(n * na), length(empty) - round(n * na)))
  tibble::tibble(i = seq_len(n), g = g)
}

# The distinct strings average 25 bytes. A placeholder of 16 bytes makes the average row 16.9
# (1.48 times), one of 15 bytes 16 (1.56 times).
t409na_expect_both_sides <- function(n, na = 0, blank = 0) {
  what <- sprintf("%d rows, %g NA, %g blank", n, na, blank)
  t409na_expect_key(t409na_placeholder(n, 16L, na, blank), 1, paste("1.48 times,", what))
  t409na_expect_key(t409na_placeholder(n, 15L, na, blank), 0, paste("1.56 times,", what))
}

test_that("distinct strings over 1.5 times as long as the average row keep the string sort", {
  skip_if_no_gpu()
  t409na_force()
  gpu_sorted_min_rows(c(text_rank = 10000L))
  # at any size (a thirtieth of the rows is distinct: at 50,000 rows still under 2,000)
  for (n in c(10000L, 50000L, 260000L, 520000L)) t409na_expect_both_sides(n)
  # the length of the strings themselves does not matter: 8 bytes beside "-"
  short <- t409na_placeholder(20000L, 1L)
  short$g <- sub("customer-account-", "", short$g, fixed = TRUE)
  t409na_expect_key(short, 0, "8 bytes")
  # threshold 0 skips the check
  gpu_sorted_min_rows(c(text_rank = 0L))
  t409na_expect_key(t409na_placeholder(20000L, 1L), 1, "threshold 0")
})

test_that("rows that are NA or empty are left out of the average row", {
  skip_if_no_gpu()
  t409na_force()
  gpu_sorted_min_rows(c(text_rank = 10000L))
  # (counted as rows without text, they would put both keys at about 2.7 times)
  t409na_expect_both_sides(20000L, na = 0.45)
  t409na_expect_both_sides(20000L, blank = 0.45)
  t409na_expect_both_sides(20000L, na = 0.2, blank = 0.25)
})

test_that("names of 5 to 30 characters are ranked when a few of them are most of the rows", {
  skip_if_no_gpu()
  t409na_force()
  gpu_sorted_min_rows(c(text_rank = 10000L))
  # 200 names, each as frequent as 1 / its rank
  names_by_rank <- function(bytes) {
    withr::local_seed(4100)
    pool <- substr(sprintf("%03d%s", sample.int(200L), strrep("n", 30L)), 1L, bytes)
    freq <- 1 / seq_along(pool)
    d <- tibble::tibble(i = 1:20000, g = sample(pool, 20000L, TRUE, prob = freq))
    list(d = d, times = mean(nchar(unique(d$g))) / mean(nchar(d$g)))
  }
  # the top five short, the others 10 to 30 characters: 1.3 times
  mixed <- names_by_rank(c(5L, 5L, 10L, 10L, 20L, rep(c(10L, 20L, 30L), 65L)))
  expect_gt(mixed$times, 1.2)
  expect_lt(mixed$times, 1.5)
  t409na_expect_key(mixed$d, 1, "lengths mixed")
  # the frequent ones the short ones throughout: they gain too, and are given up
  short_first <- names_by_rank(rep(c(5L, 10L, 20L, 30L), each = 50L))
  expect_gt(short_first$times, 1.5)
  t409na_expect_key(short_first$d, 0, "short names first")
})

test_that("the average lengths are right with 64-bit offsets", {
  skip_if_no_gpu()
  t409na_force()
  gpu_sorted_min_rows(c(text_rank = 10000L))
  withr::local_envvar(LIBCUDF_LARGE_STRINGS_THRESHOLD = "1")
  for (blank in c(0, 0.4)) for (bytes in c(16L, 15L)) {
    d <- t409na_placeholder(20000L, bytes, blank = blank)
    expect_identical(gpu_string_offsets_width(unclass(tbl_gpu(d, lazy = FALSE))$ptr, 1L), 64L)
    t409na_expect_key(d, if (bytes == 16L) 1 else 0, sprintf("%d bytes, %g blank", bytes, blank))
  }
})
