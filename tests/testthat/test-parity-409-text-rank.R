# #409: arrange() and the window functions sort a text key by the rank of its string
# among the column's distinct strings, an INT32 column, instead of comparing the
# strings themselves at every step of the sort.
#
# The contract is the row order: strings by their UTF-8 bytes (dplyr's C locale), NA
# last in both directions, ties in their original order, several keys mixed. The
# route is the "text_rank" entry of the sorted-route hooks:
#   gpu_sorted_min_rows()["text_rank"]  rows from which a text key is ranked (10,000);
#                                       at 0 every text key with a value is ranked,
#                                       whatever the estimate of its distinct values
#                                       (the suite's sorted0 shard sets every route to 0)
#   gpu_sorted_hits()["text_rank"]      text sort keys ranked, one per key column
# Only the key that leads the sort is ranked: arrange()'s first key, a window's first
# group key, or an ungrouped window's first order key. A text key after another key
# keeps the string sort, which then compares it only within the earlier keys' ties
# (a maintainers' decision: ranking it there was slower than main in many cases).
# From the row threshold on, a leading key keeps the string sort when more than half of
# its rows are NA or "", or when too many of its other values are distinct (the share
# allowed grows with the rows). The length of the text sets no limit (a maintainers'
# decision: long text that repeats gains the most). A key keeps the string sort when its
# distinct strings are clearly longer than its average row, which is what a placeholder such
# as "-" in many rows does to it, and so do short codes with many NA on tables of fewer than
# 300,000 rows, and keys with more than 2,000 distinct strings in fewer than 225,000 rows
# that are neither NA nor "" (all three maintainers' decisions).

# The default thresholds of the routes these tests assert on, whatever the process
# set (the sorted0 shard sets them all to 0), until the caller returns.
t409_defaults <- function(env = parent.frame()) {
  old <- gpu_sorted_min_rows(c(text_rank = 10000L, arrange_string = 10000L, window = 100000L,
                               arrange = 4000000L))
  withr::defer(gpu_sorted_min_rows(old), envir = env)
  # every pipeline here runs on the GPU: a CPU fallback would take no route at all
  withr::local_options(cuplyr.fallback = "error", .local_envir = env)
  invisible(old)
}

# The window planner decides how many sorts a call makes: at least one ranked key.
t409_ranked <- function(hits) expect_true(all(hits >= 1), info = paste(hits, collapse = " "))

t409_hits <- function(code) p16_hits("text_rank", code)

# Text that sorts differently by bytes than by any locale, with NA and "".
t409_words <- c(NA, "", " ", "A", "B", "Z", "a", "aa", "ab", "a ", "a\u00e9", "\u00e9", "e",
                "f", "\u00c9", "z", "\u4e16\u754c", "\U1F600", "\uffff", "~", "0", "10", "9",
                "abcdefghi", "abcdefgh")

t409_frame <- function(n = 12000L, seed = 409) {
  withr::local_seed(seed)
  y <- round(stats::rnorm(n), 1)
  y[sample.int(n, n %/% 50)] <- NaN
  y[sample.int(n, n %/% 50)] <- NA
  tibble::tibble(
    i = seq_len(n),
    g = sample(t409_words, n, TRUE),
    h = sample(c(NA, "m", "\u00e9", "b"), n, TRUE),
    k = sample.int(9L, n, TRUE),
    y = y
  )
}

# `n` rows of which about `share` are distinct strings with a long common start.
t409_share <- function(n, share, seed = 1) {
  withr::local_seed(seed)
  pool <- sprintf("customer-account-%08d", sample.int(1e8, max(1L, round(n * share))))
  g <- c(pool, sample(pool, n - length(pool), TRUE))
  tibble::tibble(i = seq_len(n), g = sample(g), y = stats::runif(n))
}

# --- The hooks ----------------------------------------------------------------------

test_that("the sorted-route hooks have a text_rank entry, 10,000 rows by default", {
  skip_if_no_gpu()
  t409_defaults()
  expect_true("text_rank" %in% names(gpu_sorted_hits()))
  th <- gpu_sorted_min_rows(NA_integer_)
  expect_identical(th[["text_rank"]], 10000L)
  old <- gpu_sorted_min_rows(c(text_rank = 7L))
  expect_identical(gpu_sorted_min_rows(NA_integer_)[["text_rank"]], 7L)
  gpu_sorted_min_rows(old)
  expect_identical(gpu_sorted_min_rows(NA_integer_), th)
})

# --- arrange() ----------------------------------------------------------------------

test_that("arrange() by repeated text takes the rank route and keeps dplyr's order", {
  skip_if_no_gpu()
  t409_defaults()
  d <- t409_frame()
  expect_equal(p16_both(d, function(x) arrange(x, g), "text_rank"), c(eager = 1, lazy = 1))
  expect_equal(p16_both(d, function(x) arrange(x, desc(g)), "text_rank"), c(eager = 1, lazy = 1))
  # two text keys, the leading one ranked, with a double key holding NaN and NA after them
  expect_equal(p16_both(d, function(x) arrange(x, g, desc(h), y), "text_rank"),
               c(eager = 1, lazy = 1))
  # text after another key stays text
  expect_equal(p16_both(d, function(x) arrange(x, k, desc(g)), "text_rank"), c(eager = 0, lazy = 0))
  expect_equal(p16_both(d, function(x) arrange(x, desc(y), h), "text_rank"), c(eager = 0, lazy = 0))
  # ties keep the input order: the key alone, the row number dropped
  expect_same_as_dplyr(d, function(x) select(arrange(x, h), h, k))
  expect_same_as_dplyr_lazy(d, function(x) select(arrange(x, desc(h)), h, k))
})

test_that("arrange() of grouped text with .by_group, and after a filter", {
  skip_if_no_gpu()
  t409_defaults()
  d <- t409_frame(15000L, seed = 2)
  expect_same_as_dplyr(d, function(x) arrange(group_by(x, h), desc(g), .by_group = TRUE))
  expect_same_as_dplyr_lazy(d, function(x) arrange(group_by(x, h), g, i, .by_group = TRUE))
  expect_same_as_dplyr_lazy(d, function(x) arrange(filter(x, k > 2L), desc(g), i))
  expect_same_as_dplyr_lazy(d, function(x) arrange(mutate(x, g2 = paste0(h, g)), g2))
})

test_that("latin1 text is ranked by its UTF-8 bytes", {
  skip_if_no_gpu()
  t409_defaults()
  withr::local_seed(3)
  words <- c(iconv(c("caf\u00e9", "\u00c9t\u00e9", "na\u00efve", "\u00fcber"), "UTF-8", "latin1"),
             "cafe", "Ete", "zebra", NA)
  d <- tibble::tibble(i = 1:12000, g = sample(words, 12000L, TRUE))
  expect_equal(p16_both(d, function(x) arrange(x, g), "text_rank"), c(eager = 1, lazy = 1))
  expect_same_as_dplyr(d, function(x) arrange(x, desc(g), i))
})

test_that("the row threshold: 9,999 rows sort the text, 10,000 rank it", {
  skip_if_no_gpu()
  t409_defaults()
  below <- t409_frame(9999L, seed = 4)
  at <- t409_frame(10000L, seed = 4)
  expect_equal(p16_both(below, function(x) arrange(x, g, h), "text_rank"), c(eager = 0, lazy = 0))
  expect_equal(p16_both(at, function(x) arrange(x, g, h), "text_rank"), c(eager = 1, lazy = 1))
  expect_equal(p16_both(at, function(x) arrange(x, desc(g), h), "text_rank"), c(eager = 1, lazy = 1))
})

test_that("tables of 1,000 rows are never ranked", {
  skip_if_no_gpu()
  t409_defaults()
  d <- t409_frame(1000L, seed = 5)
  expect_equal(p16_both(d, function(x) arrange(x, g), "text_rank"), c(eager = 0, lazy = 0))
  expect_equal(p16_both(d, function(x) mutate(group_by(x, g), r = dplyr::row_number()), "text_rank"),
               c(eager = 0, lazy = 0))
})

test_that("the distinct limit: mostly repeated text is ranked, mostly distinct text is not", {
  skip_if_no_gpu()
  t409_defaults()
  # Values that repeat a lot are ranked at any size; mostly distinct ones are not (the
  # share the route takes depends on the table's size, see the small-table test)
  low <- t409_share(20000L, 0.05)
  high <- t409_share(20000L, 0.95)
  all_distinct <- tibble::tibble(i = 1:20000, g = sprintf("u%06d", rev(seq_len(20000L))))
  expect_equal(p16_both(low, function(x) arrange(x, g), "text_rank"), c(eager = 1, lazy = 1))
  expect_equal(p16_both(high, function(x) arrange(x, g), "text_rank"), c(eager = 0, lazy = 0))
  expect_equal(p16_both(all_distinct, function(x) arrange(x, g), "text_rank"), c(eager = 0, lazy = 0))
  expect_equal(p16_both(low, function(x) arrange(x, desc(g), y), "text_rank"), c(eager = 1, lazy = 1))
  expect_equal(p16_both(high, function(x) arrange(x, desc(g), y), "text_rank"), c(eager = 0, lazy = 0))
  # Near the limit the estimate may go either way; the order may not
  for (share in c(0.07, 0.075, 0.08)) {
    near <- t409_share(20000L, share, seed = 7)
    expect_same_as_dplyr(near, function(x) arrange(x, g))
    expect_same_as_dplyr(near, function(x) arrange(x, desc(g), i))
  }
})

test_that("a text key after another key is not ranked", {
  skip_if_no_gpu()
  t409_defaults()
  # The sort never compares the text when the keys before it have (almost) no ties:
  # ranking it would cost time for nothing.
  d <- t409_frame(20000L, seed = 12)
  d$id <- sample.int(20000L)
  d$t <- d$y + d$i / 1e6
  expect_equal(p16_both(d, function(x) arrange(x, i, g), "text_rank"), c(eager = 0, lazy = 0))
  expect_equal(p16_both(d, function(x) arrange(x, desc(id), desc(g), h), "text_rank"), c(eager = 0, lazy = 0))
  expect_equal(p16_both(d, function(x) arrange(x, t, g), "text_rank"), c(eager = 0, lazy = 0))
  expect_equal(p16_both(d, function(x) ungroup(mutate(group_by(x, id, g), r = dplyr::row_number())),
                        "text_rank"), c(eager = 0, lazy = 0))
  expect_equal(p16_both(d, function(x) ungroup(mutate(group_by(x, i), r = dplyr::min_rank(g))),
                        "text_rank"), c(eager = 0, lazy = 0))
  # also after keys with many ties
  expect_equal(p16_both(d, function(x) arrange(x, k, g), "text_rank"), c(eager = 0, lazy = 0))
  expect_equal(p16_both(d, function(x) ungroup(mutate(group_by(x, k, g), r = dplyr::row_number())),
                        "text_rank"), c(eager = 0, lazy = 0))
  expect_equal(p16_both(d, function(x) arrange(group_by(x, k), g, .by_group = TRUE), "text_rank"),
               c(eager = 0, lazy = 0))
  # a text group key leads the sort of .by_group
  expect_equal(p16_both(d, function(x) arrange(group_by(x, g), k, .by_group = TRUE), "text_rank"),
               c(eager = 1, lazy = 1))
})

test_that("mostly distinct text after another key is not ranked", {
  skip_if_no_gpu()
  t409_defaults()
  # Behind a key with a few hundred values the string sort only compares text within its
  # groups; ranking a mostly distinct column costs more than that.
  withr::local_seed(13)
  n <- 20000L
  pool <- sprintf("customer-account-%08d", sample.int(1e8, 0.6 * n))
  d <- tibble::tibble(i = seq_len(n), k = sample.int(100L, n, TRUE),
                      g = sample(c(pool, sample(pool, n - length(pool), TRUE))))
  expect_equal(p16_both(d, function(x) arrange(x, k, g), "text_rank"), c(eager = 0, lazy = 0))
  expect_equal(p16_both(d, function(x) arrange(x, desc(k), desc(g)), "text_rank"), c(eager = 0, lazy = 0))
  expect_equal(p16_both(d, function(x) ungroup(mutate(group_by(x, k, g), r = dplyr::row_number())),
                        "text_rank"), c(eager = 0, lazy = 0))
  expect_equal(p16_both(d, function(x) ungroup(mutate(group_by(x, k), r = dplyr::min_rank(g))),
                        "text_rank"), c(eager = 0, lazy = 0))
  # the same text leading the sort: dplyr's order (whether it is ranked depends on size)
  expect_same_as_dplyr(d, function(x) arrange(x, g, k))
  expect_same_as_dplyr_lazy(d, function(x) arrange(x, desc(g), k))
})

test_that("the distinct limit counts the rows that are not NA", {
  skip_if_no_gpu()
  t409_defaults()
  # Half NA and every other value distinct: the strings don't repeat, so ranking can't pay
  withr::local_seed(14)
  n <- 20000L
  half <- rep(NA_character_, n)
  idx <- sample.int(n, n / 2)
  unique_rest <- half
  unique_rest[idx] <- sprintf("%08d", sample.int(1e8, n / 2))
  d <- tibble::tibble(i = seq_len(n), g = unique_rest)
  expect_equal(p16_both(d, function(x) arrange(x, g), "text_rank"), c(eager = 0, lazy = 0))
  expect_equal(p16_both(d, function(x) arrange(x, desc(g)), "text_rank"), c(eager = 0, lazy = 0))
  expect_equal(p16_both(d, function(x) ungroup(mutate(group_by(x, g), r = dplyr::row_number())),
                        "text_rank"), c(eager = 0, lazy = 0))
  # Half NA and the rest repeating (about 500 values): ranked
  repeating <- half
  repeating[idx] <- sprintf("customer-%05d", sample.int(n / 40, n / 2, TRUE))
  d$g <- repeating
  expect_equal(p16_both(d, function(x) arrange(x, g), "text_rank"), c(eager = 1, lazy = 1))
  expect_equal(p16_both(d, function(x) arrange(x, desc(g), i), "text_rank"), c(eager = 1, lazy = 1))
  expect_equal(p16_both(d, function(x) ungroup(mutate(group_by(x, g), r = dplyr::row_number())),
                        "text_rank"), c(eager = 1, lazy = 1))
})

test_that("on small tables only text whose values repeat a lot is ranked", {
  skip_if_no_gpu()
  t409_defaults()
  # From 10,000 rows the string sort takes about a millisecond: ranking pays only when the
  # values repeat a lot, while at 1e6 rows text 75 % distinct still sorts faster ranked.
  withr::local_seed(15)
  n <- 30000L
  distinct_text <- function(k, width) {
    fmt <- if (width == 8L) "%08d" else "customer-account-%08d"
    pool <- sprintf(fmt, sample.int(1e8, round(0.75 * k)))
    sample(c(pool, sample(pool, k - length(pool), TRUE)))
  }
  no_na <- tibble::tibble(i = seq_len(n), g = distinct_text(n, 8L))
  half_na <- tibble::tibble(i = seq_len(n), g = NA_character_)
  half_na$g[sample.int(n, n / 2)] <- distinct_text(n / 2, 25L)
  repeated <- tibble::tibble(i = seq_len(n), g = sprintf("customer-%03d", sample.int(500L, n, TRUE)))
  for (d in list(no_na, half_na)) {
    expect_equal(p16_both(d, function(x) arrange(x, g), "text_rank"), c(eager = 0, lazy = 0))
    expect_equal(p16_both(d, function(x) arrange(x, desc(g), i), "text_rank"), c(eager = 0, lazy = 0))
    expect_equal(p16_both(d, function(x) ungroup(mutate(group_by(x, g), r = dplyr::row_number())),
                          "text_rank"), c(eager = 0, lazy = 0))
  }
  expect_equal(p16_both(repeated, function(x) arrange(x, g), "text_rank"), c(eager = 1, lazy = 1))
  expect_equal(p16_both(repeated, function(x) ungroup(mutate(group_by(x, g), r = dplyr::row_number())),
                        "text_rank"), c(eager = 1, lazy = 1))
})

test_that("all-NA, constant, one-value and empty-string text keys", {
  skip_if_no_gpu()
  t409_defaults()
  # a constant key is already in order: without the sorted check it reaches the route
  gpu_sorted_min_rows(c(arrange_string = .Machine$integer.max))
  n <- 12000L
  all_na <- tibble::tibble(i = seq_len(n), g = NA_character_)
  constant <- tibble::tibble(i = seq_len(n), g = "x")
  one_value <- tibble::tibble(i = seq_len(n), g = replace(rep(NA_character_, n), 5000L, "x"))
  blanks <- tibble::tibble(i = seq_len(n), g = rep(c("", NA, " ", ""), n / 4))
  # an all-NA key has nothing to rank
  expect_equal(p16_both(all_na, function(x) arrange(x, g), "text_rank"), c(eager = 0, lazy = 0))
  expect_equal(p16_both(constant, function(x) arrange(x, desc(g)), "text_rank"), c(eager = 1, lazy = 1))
  # one value among NA: too few values to repay a rank, except at threshold 0
  expect_equal(p16_both(one_value, function(x) arrange(x, g), "text_rank"), c(eager = 0, lazy = 0))
  old <- gpu_sorted_min_rows(c(text_rank = 0L))
  expect_equal(p16_both(one_value, function(x) arrange(x, g), "text_rank"), c(eager = 1, lazy = 1))
  expect_equal(p16_both(one_value, function(x) arrange(x, desc(g)), "text_rank"), c(eager = 1, lazy = 1))
  expect_equal(p16_both(blanks, function(x) arrange(x, g), "text_rank"), c(eager = 1, lazy = 1))
  expect_equal(p16_both(blanks, function(x) arrange(x, desc(g)), "text_rank"), c(eager = 1, lazy = 1))
  gpu_sorted_min_rows(old)
  # half "" and a quarter NA: the string sort passes over both
  expect_equal(p16_both(blanks, function(x) arrange(x, g), "text_rank"), c(eager = 0, lazy = 0))
  expect_same_as_dplyr(tibble::tibble(i = integer(), g = character()), function(x) arrange(x, g))
})

test_that("text that is mostly empty strings is not ranked", {
  skip_if_no_gpu()
  t409_defaults()
  # Few of the values are distinct only because "" repeats; the string sort passes over
  # "" as cheaply as over NA, and a rank still costs the same on every row.
  blank <- function(share, distinct, na = 0) {
    withr::local_seed(4095)
    n <- 20000L
    filled <- sample.int(n, round(n * (1 - share - na)))
    g <- rep("", n)
    g[filled] <- sprintf("customer-account-%08d",
                         sample.int(round(length(filled) * distinct), length(filled), TRUE))
    if (distinct == 1) g[filled] <- sprintf("customer-account-%08d", sample.int(1e8, length(filled)))
    g[sample(setdiff(seq_len(n), filled), round(n * na))] <- NA
    tibble::tibble(i = seq_len(n), g = g)
  }
  number <- function(x) ungroup(mutate(group_by(x, g), r = dplyr::row_number()))
  for (d in list(blank(0.95, 1), blank(0.6, 0.02), blank(0.4, 0.02, na = 0.3))) {
    expect_equal(p16_both(d, function(x) arrange(x, g), "text_rank"), c(eager = 0, lazy = 0))
    expect_equal(p16_both(d, function(x) arrange(x, desc(g), i), "text_rank"), c(eager = 0, lazy = 0))
    expect_equal(p16_both(d, number, "text_rank"), c(eager = 0, lazy = 0))
  }
  # a few empty strings among values that repeat a lot change nothing
  few <- blank(0.2, 0.02)
  expect_equal(p16_both(few, function(x) arrange(x, g), "text_rank"), c(eager = 1, lazy = 1))
  expect_equal(p16_both(few, function(x) arrange(x, desc(g), i), "text_rank"), c(eager = 1, lazy = 1))
  t409_ranked(p16_both(few, number, "text_rank"))
  # at threshold 0 the limit is off: "" is a value like any other, NA after it
  gpu_sorted_min_rows(c(text_rank = 0L))
  mixed <- blank(0.4, 0.02, na = 0.3)
  expect_equal(p16_both(mixed, function(x) arrange(x, g), "text_rank"), c(eager = 1, lazy = 1))
  expect_equal(p16_both(mixed, function(x) arrange(x, desc(g)), "text_rank"), c(eager = 1, lazy = 1))
})

test_that("text with a placeholder in many rows is not ranked, text of similar lengths is", {
  skip_if_no_gpu()
  t409_defaults()
  n <- 20000L
  # A share `long` of the rows holds longer text, of which a share `distinct` is distinct (a
  # number after `start`), a share `na` is NA, and the other rows hold `words` in turn.
  placeholder <- function(words, long, distinct, start = "customer-account-", na = 0) {
    withr::local_seed(4097)
    rows <- sample.int(n)
    k <- round(n * long)
    pool <- sprintf("%s%08d", start, sample.int(1e8, round(k * distinct)))
    g <- rep(words, length.out = n)
    g[rows[seq_len(k)]] <- sample(c(pool, sample(pool, k - length(pool), TRUE)))
    if (na > 0) g[rows[k + seq_len(round(n * na))]] <- NA
    tibble::tibble(i = seq_len(n), g = g)
  }
  number <- function(x) ungroup(mutate(group_by(x, g), r = dplyr::row_number()))
  expect_hits <- function(d, hits, what) {
    want <- c(eager = hits, lazy = hits)
    expect_equal(p16_both(d, function(x) arrange(x, g), "text_rank"), want, info = what)
    expect_equal(p16_both(d, function(x) arrange(x, desc(g), i), "text_rank"), want, info = what)
    expect_equal(p16_both(d, number, "text_rank"), want, info = what)
  }
  url <- "https://www.example.com/shop/en/products/outdoor/camping/tents/detail?ref=newsletter&item="
  google <- "https://www.google.com/"
  expect_hits(placeholder("-", 0.05, 1), 0, "dash")
  expect_hits(placeholder("none", 0.05, 1), 0, "none")
  expect_hits(placeholder("-", 0.05, 1, url), 0, "dash, url")
  expect_hits(placeholder("(direct) / (none)", 0.022, 1, url), 0, "longer placeholder")
  expect_hits(placeholder(google, 0.05, 1, url), 0, "url placeholder")
  expect_hits(placeholder(c("-", google), 0.03, 1, url), 0, "two placeholders")
  expect_hits(placeholder("(direct) / (none)", 0.022, 1, url, na = 0.45), 0, "longer placeholder and NA")
  # so is one whose longer values repeat: it would gain, and is left for later
  expect_hits(placeholder("-", 0.4, 0.02), 0, "dash, repeats")

  # short codes, alone and with a few longer values
  withr::local_seed(4098)
  codes <- tibble::tibble(i = seq_len(n), g = sample(c("-", "none", sprintf("%04d", 1:400)), n, TRUE))
  expect_hits(codes, 1, "codes")
  codes$g[sample.int(n, 200L)] <- sprintf("customer-account-%08d", rep(1:5, 40L))
  expect_hits(codes, 1, "codes and longer values")
  # names of 3 to 30 characters
  pool <- substr(strrep(sprintf("%06d ", sample.int(1e6, 500L)), 5L), 1L, sample(3:30, 500L, TRUE))
  expect_hits(tibble::tibble(i = seq_len(n), g = sample(pool, n, TRUE)), 1, "names")
  # NA and "" are not short text: the average is that of the other rows
  expect_hits(placeholder(c("", NA), 0.55, 0.02), 1, "empty and NA")
})

test_that("thousands of distinct strings are ranked on large tables only", {
  skip_if_no_gpu()
  t409_defaults()
  # `distinct` strings of one length; half of the rows hold one of the first 20
  text <- function(n, distinct, na = 0) {
    withr::local_seed(4100)
    pool <- sprintf("https://www.example.com/shop/en/products/detail?item=%08d", sample.int(1e8, distinct))
    g <- sample(c(pool, sample(pool[1:20], n %/% 2L, TRUE), sample(pool, n - n %/% 2L - distinct, TRUE)))
    g[sample.int(n, round(n * na))] <- NA
    tibble::tibble(i = seq_len(n), g = g)
  }
  expect_hits <- function(d, hits, what) {
    want <- c(eager = hits, lazy = hits)
    expect_equal(p16_both(d, function(x) arrange(x, g), "text_rank"), want, info = what)
    expect_equal(p16_both(d, function(x) ungroup(mutate(group_by(x, g), r = dplyr::row_number())),
                          "text_rank"), want, info = what)
  }
  expect_hits(text(100000L, 1700L), 1, "1,700 strings, 100,000 rows")
  expect_hits(text(100000L, 5000L), 0, "5,000 strings, 100,000 rows")
  expect_hits(text(240000L, 5000L), 1, "5,000 strings, 240,000 rows")
  # NA rows do not make the table large
  expect_hits(text(300000L, 5000L, na = 0.45), 0, "5,000 strings, 300,000 rows, 45 % NA")
  gpu_sorted_min_rows(c(text_rank = 0L))
  expect_hits(text(100000L, 5000L), 1, "threshold 0")
})

test_that("short codes with many NA are ranked on large tables only", {
  skip_if_no_gpu()
  t409_defaults()
  codes <- function(n, na) {
    withr::local_seed(4099)
    g <- sample(sprintf("%04d", 1:500), n, TRUE)
    g[sample.int(n, round(n * na))] <- NA
    tibble::tibble(i = seq_len(n), g = g)
  }
  number <- function(x) ungroup(mutate(group_by(x, g), r = dplyr::row_number()))
  expect_hits <- function(d, hits, what) {
    want <- c(eager = hits, lazy = hits)
    expect_equal(p16_both(d, function(x) arrange(x, g), "text_rank"), want, info = what)
    expect_equal(p16_both(d, function(x) arrange(x, desc(g), i), "text_rank"), want, info = what)
    expect_equal(p16_both(d, number, "text_rank"), want, info = what)
  }
  expect_hits(codes(20000L, 0), 1, "no NA")
  expect_hits(codes(20000L, 0.45), 0, "45 % NA")
  expect_hits(codes(320000L, 0.45), 1, "45 % NA, 320,000 rows")
  # longer text with as many NA is ranked at any size
  d <- codes(20000L, 0.45)
  d$g <- ifelse(is.na(d$g), NA, paste0("customer-account-", d$g))
  expect_hits(d, 1, "longer text")
  # threshold 0 skips the limits
  gpu_sorted_min_rows(c(text_rank = 0L))
  expect_equal(p16_both(codes(20000L, 0.45), function(x) arrange(x, g), "text_rank"), c(eager = 1, lazy = 1))
})

test_that("long text is ranked like any other: when its values repeat", {
  skip_if_no_gpu()
  t409_defaults()
  text <- function(bytes, distinct, n = 10000L) {
    withr::local_seed(4096)
    pool <- paste0(sprintf("%08d", sample.int(1e8, distinct)), strrep("x", bytes - 16L),
                   sprintf("%08d", sample.int(1e8, distinct)))
    tibble::tibble(i = seq_len(n), g = sample(c(pool, sample(pool, n - distinct, TRUE))))
  }
  number <- function(x) ungroup(mutate(group_by(x, g), r = dplyr::row_number()))
  for (bytes in c(200L, 4000L)) {
    d <- text(bytes, 50L)
    expect_equal(p16_both(d, function(x) arrange(x, g), "text_rank"), c(eager = 1, lazy = 1), info = paste(bytes, "bytes"))
    expect_equal(p16_both(d, function(x) arrange(x, desc(g), i), "text_rank"), c(eager = 1, lazy = 1), info = paste(bytes, "bytes"))
    t409_ranked(p16_both(d, number, "text_rank"))
    d <- text(bytes, 10000L)
    expect_equal(p16_both(d, function(x) arrange(x, g), "text_rank"), c(eager = 0, lazy = 0), info = paste(bytes, "bytes"))
  }
})

test_that("text already in order skips the sort before any rank is made", {
  skip_if_no_gpu()
  t409_defaults()
  gpu_sorted_min_rows(c(window = 10000L))
  d <- dplyr::arrange(t409_frame(), g, i)
  expect_equal(p16_both(d, function(x) arrange(x, g), "text_rank"), c(eager = 0, lazy = 0))
  expect_equal(p16_hits("arrange", collect(arrange(tbl_gpu(d, lazy = FALSE), g))), 1)
  expect_equal(p16_both(d, function(x) mutate(group_by(x, g), r = dplyr::row_number(), l = dplyr::lag(k)),
                        "text_rank"), c(eager = 0, lazy = 0))
  expect_equal(p16_hits("window", collect(mutate(group_by(tbl_gpu(d, lazy = FALSE), g),
                                                 r = dplyr::row_number()))), 1)
})

# --- Window functions ---------------------------------------------------------------

test_that("window functions grouped by repeated text are dplyr's", {
  skip_if_no_gpu()
  t409_defaults()
  d <- t409_frame(12000L, seed = 6)
  t409_ranked(p16_both(d, function(x) ungroup(mutate(group_by(x, g), r = dplyr::row_number(), l = dplyr::lag(k),
                                                     s = cumsum(k))), "text_rank"))
  # the leading group key only
  expect_equal(p16_both(d, function(x) ungroup(mutate(group_by(x, g, h), l = dplyr::lead(i), n = dplyr::n())),
                        "text_rank"), c(eager = 1, lazy = 1))
  expect_same_as_dplyr_lazy(d, function(x) ungroup(mutate(group_by(x, h), m = mean(y, na.rm = TRUE),
                                                          f = dplyr::first(i), z = dplyr::last(k))))
})

test_that("a text group key read as a value keeps its strings", {
  skip_if_no_gpu()
  t409_defaults()
  d <- t409_frame(12000L, seed = 7)
  # the key's own values: the sort and the groups may use ranks, the values may not
  t409_ranked(p16_both(d, function(x) ungroup(mutate(group_by(x, g), l = dplyr::lag(g), f = dplyr::first(g),
                                                     t = dplyr::nth(h, 2L))), "text_rank"))
  expect_same_as_dplyr(d, function(x) ungroup(mutate(group_by(x, h), l = dplyr::lead(h), p = dplyr::lag(g, order_by = i))))
})

test_that("window functions ordered by text are dplyr's", {
  skip_if_no_gpu()
  t409_defaults()
  d <- t409_frame(12000L, seed = 8)
  # ranks of text: the rank scan reads the order column itself
  t409_ranked(p16_both(d, function(x) mutate(x, r = dplyr::min_rank(g), q = dplyr::dense_rank(g),
                                             p = dplyr::percent_rank(h), c = dplyr::cume_dist(g)), "text_rank"))
  # after a group key, an order key of text stays text
  expect_equal(p16_both(d, function(x) ungroup(mutate(group_by(x, k), r = dplyr::min_rank(g), q = dplyr::row_number(h))),
                        "text_rank"), c(eager = 0, lazy = 0))
  expect_same_as_dplyr_lazy(d, function(x) ungroup(mutate(group_by(x, k), r = dplyr::dense_rank(g))))
  # an order_by() of text
  expect_same_as_dplyr(d, function(x) mutate(x, l = dplyr::lag(i, order_by = g), c = cumsum(k)))
  expect_same_as_dplyr_lazy(d, function(x) ungroup(mutate(group_by(x, h), l = dplyr::lead(y, order_by = g))))
})

test_that("rows already sorted by text groups take the window's sorted route", {
  skip_if_no_gpu()
  t409_defaults()
  gpu_sorted_min_rows(c(window = 0L))
  d <- dplyr::arrange(t409_frame(12000L, seed = 9), g)
  expect_same_as_dplyr(d, function(x) ungroup(mutate(group_by(x, g), r = dplyr::row_number(), l = dplyr::lag(i))))
})

# --- Out of memory ------------------------------------------------------------------

test_that("arrange() out of GPU memory in the rank route sorts the text, and keeps nothing", {
  skip_if_no_gpu()
  t409_defaults()
  # no sorted check before the route: its first allocation is the route's own
  gpu_sorted_min_rows(c(arrange_string = .Machine$integer.max))
  withr::defer(gpu_oom_inject(0L))
  d <- t409_frame(12000L, seed = 10)
  g <- tbl_gpu(d, lazy = FALSE)
  orig <- gpu_arrange
  armed <- TRUE
  local_mocked_bindings(gpu_arrange = function(...) {
    if (armed) {
      armed <<- FALSE
      gpu_oom_inject(1L)
    }
    orig(...)
  })
  gc()
  before <- gpu_alloc_used_bytes()
  hits <- t409_hits(res <- collect(arrange(g, g, i)))
  expect_false(armed)
  expect_identical(gpu_oom_inject_remaining(), 0L)
  # no retry: the route gave up, the string sort ran
  expect_equal(hits, 0)
  expect_equal(tibble::as_tibble(res), dplyr::arrange(d, g, i))
  gc()
  expect_lte(gpu_alloc_used_bytes(), before)
})

test_that("window functions out of GPU memory in the rank route sort the text", {
  skip_if_no_gpu()
  t409_defaults()
  withr::defer(gpu_oom_inject(0L))
  d <- t409_frame(12000L, seed = 11)
  g <- tbl_gpu(d, lazy = FALSE)
  orig <- gpu_window
  armed <- TRUE
  local_mocked_bindings(gpu_window = function(...) {
    if (armed) {
      armed <<- FALSE
      gpu_oom_inject(1L)
    }
    orig(...)
  })
  hits <- t409_hits(res <- collect(ungroup(mutate(group_by(g, g), r = dplyr::row_number()))))
  expect_false(armed)
  expect_identical(gpu_oom_inject_remaining(), 0L)
  expect_equal(hits, 0)
  expect_equal(tibble::as_tibble(res),
               dplyr::ungroup(dplyr::mutate(dplyr::group_by(d, g), r = dplyr::row_number())))
})
