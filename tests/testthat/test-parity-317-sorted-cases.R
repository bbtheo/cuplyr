# Acceptance tests for #317 (part 1 of 2): shapes on the sorted fast paths (#16)
# that the three test-parity-16-sorted-* files did not reach.
#
# Each case sets every sorted-route threshold to 0 (gpu_sorted_min_rows()), asserts
# the route ran (gpu_sorted_hits()) on data where a wrong "already sorted" verdict
# would change the output, and compares the result with dplyr, eager and lazy.
#
#   1. a window ordered by desc() on rows already in that order
#   2. arrange() by an integer64 key
#   3. non-ASCII string keys: dplyr's order is the C locale's, byte order of the
#      UTF-8 encoding (arrange(.locale = NULL), vctrs::vec_order_radix())
#   4. a factor key with unused levels under the default .drop = TRUE
#   5. a summarise on the sorted route whose result stays grouped (the default
#      "drop_last" and "keep"), then a verb that uses that grouping
#
# Every pipeline is also checked on rows NOT in key order (no route, same answer)
# so a route that answers for unsorted rows is caught too.

# The test process does not attach dplyr: bind the window helpers the
# pipelines use (`lag` would otherwise be stats::lag()).
for (.p317f in c("lag", "lead", "first", "last", "min_rank", "dense_rank", "percent_rank",
                 "cume_dist", "ntile", "row_number")) {
  assign(.p317f, getExportedValue("dplyr", .p317f))
}
rm(.p317f)

p317_sorted_on <- function(env = parent.frame()) {
  old <- gpu_sorted_min_rows(0L)
  withr::defer(gpu_sorted_min_rows(old), envir = env)
  invisible(old)
}

# How many times fast path `site` ran while `code` ran.
p317_hits <- function(site, code) {
  before <- gpu_sorted_hits()[[site]]
  force(code)
  gpu_sorted_hits()[[site]] - before
}

# Run `pipeline` eagerly and lazily against dplyr; the hits at `site` per mode.
p317_both <- function(df, pipeline, site, ...) {
  c(
    eager = p317_hits(site, expect_same_as_dplyr(df, pipeline, ...)),
    lazy = p317_hits(site, expect_same_as_dplyr_lazy(df, pipeline, ...))
  )
}

p317_took <- function(h, label) {
  expect_true(all(h >= 1), info = paste(label, ":", paste(names(h), h, collapse = " ")))
}

p317_skipped <- function(h, label) {
  expect_true(all(h == 0), info = paste(label, ":", paste(names(h), h, collapse = " ")))
}

# ---------------------------------------------------------------------------
# 1. A descending window order on rows already in that order
# ---------------------------------------------------------------------------

p317_desc_df <- function() {
  set.seed(317)
  # ties within a group and NA (last in either direction, dplyr's order)
  w <- c(9L, 7L, 7L, 3L, NA, 8L, 8L, 2L, 1L, 1L, 5L, 4L, 4L, NA, NA, 6L, 2L, 2L, 0L, NA)
  df <- data.frame(k = rep(c(1L, 2L, 3L, 4L), each = 5L), w = w, v = round(runif(20L) * 10, 1))
  dplyr::arrange(df, k, dplyr::desc(w))
}

test_that("#317: a window ordered by desc() on rows already in that order takes the route", {
  skip_if_no_gpu()
  p317_sorted_on()
  df <- p317_desc_df()
  pipe <- function(d) {
    mutate(group_by(d, k),
      r = min_rank(desc(w)),
      dr = dense_rank(desc(w)),
      rn = row_number(desc(w)),
      pr = percent_rank(desc(w)),
      cd = cume_dist(desc(w))
    )
  }
  p317_took(p317_both(df, pipe, "window"), "grouped desc ranks")
  # ungrouped: the whole table in descending order of w (NA last)
  df1 <- dplyr::arrange(df, dplyr::desc(w))
  pipe1 <- function(d) mutate(d, r = min_rank(desc(w)), rn = row_number(desc(w)))
  p317_took(p317_both(df1, pipe1, "window"), "ungrouped desc ranks")
  # ntile() takes a route of its own (no hit asserted); its answer is dplyr's
  p317_both(df1, function(d) mutate(d, nt = ntile(desc(w), 3L)), "window")
  # a descending order with a second, ascending key
  df2 <- dplyr::arrange(df, k, dplyr::desc(w), v)
  pipe2 <- function(d) mutate(group_by(d, k), rn = row_number(), r = min_rank(desc(w)))
  p317_both(df2, pipe2, "window")
  # grouped filter() with a descending rank
  pipe3 <- function(d) filter(group_by(d, k), min_rank(desc(w)) <= 2L)
  p317_took(p317_both(df, pipe3, "window"), "grouped filter on desc rank")
})

test_that("#317: a desc() window on rows in ascending order sorts them, with dplyr's answer", {
  skip_if_no_gpu()
  p317_sorted_on()
  # ascending order of w within k is not descending order: no route
  df <- dplyr::arrange(p317_desc_df(), k, w)
  pipe <- function(d) mutate(group_by(d, k), r = min_rank(desc(w)), rn = row_number(desc(w)))
  p317_skipped(p317_both(df, pipe, "window"), "ascending rows, desc order")
  # NA first is out of descending order too (dplyr puts NA last in either direction)
  df_na <- data.frame(k = 1L, w = c(NA, 9L, 5L, 5L, 1L), v = 1:5)
  pipe_na <- function(d) mutate(group_by(d, k), r = min_rank(desc(w)), rn = row_number(desc(w)))
  p317_skipped(p317_both(df_na, pipe_na, "window"), "NA first")
  df_na_last <- df_na[c(2:5, 1L), ]
  p317_took(p317_both(df_na_last, pipe_na, "window"), "NA last")
})

test_that("#317: a desc() window over doubles with NaN, NA and -0 in descending order", {
  skip_if_no_gpu()
  p317_sorted_on()
  # arrange(desc()) order: Inf, 2, 0 / -0 tied (input order), -1, then NA/NaN tied
  df <- data.frame(k = 1L, x = c(Inf, 2, 0, -0, -1, NaN, NA, NaN), i = 1:8)
  pipe <- function(d) mutate(group_by(d, k), r = min_rank(desc(x)), rn = row_number(desc(x)))
  p317_both(df, pipe, "window")
})

# ---------------------------------------------------------------------------
# 2. arrange() by an integer64 key
# ---------------------------------------------------------------------------

test_that("#317: arrange() by a sorted integer64 key takes the route, both directions", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  p317_sorted_on()
  df <- data.frame(i = 1:7)
  # values that a double cannot tell apart (2^53 + 1 vs 2^53), ties, NA last
  df$x <- bit64::as.integer64(c("-9007199254740993", "-9007199254740992", "-1", "-1",
                                "9007199254740992", "9007199254740993", NA))
  p317_took(p317_both(df, function(d) arrange(d, x), "arrange"), "ascending")
  p317_took(p317_both(df, function(d) arrange(d, x, i), "arrange"), "ascending, two keys")
  desc_df <- df[c(6:1, 7L), ]
  p317_took(p317_both(desc_df, function(d) arrange(d, desc(x)), "arrange"), "descending")
  # out of order by one pair a double would call equal (2^53 + 1 before 2^53)
  bad <- df[c(1:4, 6L, 5L, 7L), ]
  p317_skipped(p317_both(bad, function(d) arrange(d, x), "arrange"), "2^53 + 1 before 2^53")
  # descending rows are not ascending, and NA first is out of order
  p317_skipped(p317_both(desc_df, function(d) arrange(d, x), "arrange"), "descending rows, asc key")
  p317_skipped(p317_both(df[c(7L, 1:6), ], function(d) arrange(d, x), "arrange"), "NA first")
})

test_that("#317: an integer64 key through arrange() then more verbs", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  p317_sorted_on()
  df <- data.frame(g = rep(1:3, each = 4L), v = 1:12)
  df$x <- bit64::as.integer64(c("1", "1", "5", "9007199254740993", "-3", "0", "0", NA,
                                "2", "4", "4", "8"))
  df <- dplyr::arrange(df, x)
  pipe <- function(d) {
    d |>
      arrange(x) |>
      mutate(w = v * 2L) |>
      filter(v > 1L) |>
      arrange(desc(x), v)
  }
  p317_took(p317_both(df, pipe, "arrange"), "arrange then verbs")
  pipe_g <- function(d) arrange(group_by(d, g), x, .by_group = TRUE)
  p317_both(dplyr::arrange(df, g, x), pipe_g, "arrange")
})

# ---------------------------------------------------------------------------
# 3. Non-ASCII string keys
# ---------------------------------------------------------------------------

# Keys in dplyr's C-locale order (byte order of UTF-8): ASCII upper case, ASCII
# lower case, then two-, three- and four-byte characters; a locale-aware order
# would interleave the accented letters with the plain ones.
p317_utf8_keys <- function() {
  k <- c("A", "Z", "a", "e", "z", "\u00c9", "\u00e9", "\u00e9a", "\u00f6",
         "\u0101", "\u4e2d", "\u6587", "\U0001F600")
  stopifnot(identical(k, sort(k, method = "radix")))
  k
}

test_that("#317: arrange() by a non-ASCII string key in byte order takes the route", {
  skip_if_no_gpu()
  p317_sorted_on()
  k <- p317_utf8_keys()
  df <- data.frame(s = c(rep(k, each = 2L), NA, NA), v = seq_len(2L * length(k) + 2L),
                   stringsAsFactors = FALSE)
  p317_took(p317_both(df, function(d) arrange(d, s), "arrange"), "ascending")
  rev_df <- data.frame(s = c(rev(rep(k, each = 2L)), NA), v = seq_len(2L * length(k) + 1L),
                       stringsAsFactors = FALSE)
  p317_took(p317_both(rev_df, function(d) arrange(d, desc(s)), "arrange"), "descending")
  # a locale order ("e" < "\u00e9" < "z") is not byte order: no route, dplyr's answer
  loc <- data.frame(s = c("a", "e", "\u00e9", "z", "\u00f6"), v = 1:5, stringsAsFactors = FALSE)
  p317_skipped(p317_both(loc, function(d) arrange(d, s), "arrange"), "locale order")
})

test_that("#317: summarise() and n_distinct() by non-ASCII string keys in byte order", {
  skip_if_no_gpu()
  p317_sorted_on()
  k <- p317_utf8_keys()
  df <- data.frame(s = c(rep(k, times = c(3L, rep(1:2, length.out = length(k) - 1L))), NA),
                   stringsAsFactors = FALSE)
  df$v <- seq_len(nrow(df)) / 2
  pipe <- function(d) summarise(group_by(d, s), n = n(), sv = sum(v), fv = first(v))
  p317_took(p317_both(df, pipe, "summarise"), "summarise")
  pipe_by <- function(d) summarise(d, n = n(), sv = sum(v), .by = s)
  p317_both(df, pipe_by, "summarise")
  pipe_n <- function(d) summarise(d, a = n_distinct(s), b = n_distinct(s, na.rm = TRUE))
  p317_took(p317_both(df, pipe_n, "n_distinct"), "n_distinct")
  pipe_w <- function(d) mutate(group_by(d, s), cs = cumsum(v), rn = row_number())
  p317_took(p317_both(df, pipe_w, "window"), "window")
  # the same keys in a locale order are not sorted: same answers through the hash route
  loc <- data.frame(s = c("a", "e", "\u00e9", "\u00e9", "z", "\u00f6"), v = 1:6,
                    stringsAsFactors = FALSE)
  p317_skipped(p317_both(loc, pipe, "summarise"), "locale order")
  p317_skipped(p317_both(loc, pipe_n, "n_distinct"), "locale order n_distinct")
})

test_that("#317: a latin1-encoded key and its UTF-8 twin are one group", {
  skip_if_no_gpu()
  p317_sorted_on()
  e_latin1 <- iconv("\u00e9", "UTF-8", "latin1")
  expect_identical(Encoding(e_latin1), "latin1")
  df <- data.frame(s = c("a", "\u00e9", e_latin1, "\u00f6"), v = 1:4, stringsAsFactors = FALSE)
  pipe <- function(d) summarise(group_by(d, s), n = n(), sv = sum(v))
  p317_both(df, pipe, "summarise")
  pipe_n <- function(d) summarise(d, a = n_distinct(s))
  p317_both(df, pipe_n, "n_distinct")
  p317_both(df, function(d) arrange(d, s), "arrange")
})

# ---------------------------------------------------------------------------
# 4. A factor key with unused levels under the default .drop = TRUE
# ---------------------------------------------------------------------------

p317_factor_df <- function() {
  # levels not in alphabetical order; "b" and "d" unused; NA last
  f <- factor(c("z", "z", "m", "a", "a", "a", NA, NA),
              levels = c("z", "b", "m", "d", "a"))
  data.frame(f = f, v = c(4, 1, 3, 2, 8, 5, 7, 6), i = 1:8)
}

test_that("#317: summarise() by a factor with unused levels (.drop = TRUE) takes the route", {
  skip_if_no_gpu()
  p317_sorted_on()
  df <- p317_factor_df()
  pipe <- function(d) summarise(group_by(d, f), n = n(), sv = sum(v), lo = min(v))
  p317_took(p317_both(df, pipe, "summarise"), "summarise")
  pipe_c <- function(d) count(d, f)
  p317_took(p317_both(df, pipe_c, "summarise"), "count")
  # the grouping keeps .drop = TRUE: a later summarise has no empty groups either
  pipe_g <- function(d) summarise(group_by(d, f), m = max(v)) |> summarise(t = sum(m))
  p317_both(df, pipe_g, "summarise")
  pipe_explicit <- function(d) summarise(group_by(d, f, .drop = TRUE), n = n())
  p317_took(p317_both(df, pipe_explicit, "summarise"), "explicit .drop = TRUE")
})

test_that("#317: windows, arrange(), distinct() and n_distinct() by a factor with unused levels", {
  skip_if_no_gpu()
  p317_sorted_on()
  df <- p317_factor_df()
  pipe_w <- function(d) mutate(group_by(d, f), cs = cumsum(v), r = min_rank(v), nn = n())
  p317_took(p317_both(df, pipe_w, "window"), "window")
  p317_took(p317_both(df, function(d) arrange(d, f), "arrange"), "arrange")
  p317_took(p317_both(df, function(d) distinct(d, f, .keep_all = TRUE), "distinct"), "distinct")
  pipe_n <- function(d) summarise(d, a = n_distinct(f), b = n_distinct(f, na.rm = TRUE))
  p317_took(p317_both(df, pipe_n, "n_distinct"), "n_distinct")
  # group_by() then group_keys-like verbs see only the used levels
  pipe_k <- function(d) summarise(group_by(d, f), n = n()) |> mutate(lv = as.integer(f))
  p317_both(df, pipe_k, "summarise")
})

test_that("#317: a factor with unused levels in alphabetical order is out of level order", {
  skip_if_no_gpu()
  p317_sorted_on()
  df <- p317_factor_df()
  df <- df[order(as.character(df$f)), ]  # a, a, a, m, z, z, NA, NA: not level order
  pipe <- function(d) summarise(group_by(d, f), n = n(), sv = sum(v))
  p317_skipped(p317_both(df, pipe, "summarise"), "alphabetical rows")
  p317_skipped(p317_both(df, function(d) arrange(d, f), "arrange"), "alphabetical rows arrange")
})

# ---------------------------------------------------------------------------
# 5. A summarise on the sorted route whose result stays grouped
# ---------------------------------------------------------------------------

p317_two_keys <- function() {
  set.seed(3170)
  df <- data.frame(k = rep(c(1L, 2L, 3L, NA), each = 6L), h = rep(c(1L, 1L, 2L, 3L, 3L, NA), 4L),
                   v = round(runif(24L) * 100))
  dplyr::arrange(df, k, h)
}

test_that("#317: summarise() with the default .groups keeps the outer grouping", {
  skip_if_no_gpu()
  p317_sorted_on()
  df <- p317_two_keys()
  # drop_last: grouped by k; the mutate's sum() is per k
  pipe <- function(d) {
    summarise(group_by(d, k, h), s = sum(v), n = n()) |>
      mutate(share = s / sum(s), r = min_rank(desc(s)))
  }
  p317_took(p317_both(df, pipe, "summarise"), "drop_last then mutate")
  # a second summarise uses the remaining grouping (route again, on k)
  pipe2 <- function(d) {
    summarise(group_by(d, k, h), s = sum(v)) |>
      summarise(top = max(s), groups = n())
  }
  h2 <- p317_both(df, pipe2, "summarise")
  expect_true(all(h2 >= 2), info = paste(h2, collapse = " "))
  # filter() by the grouping
  pipe3 <- function(d) summarise(group_by(d, k, h), s = sum(v)) |> filter(s == max(s))
  p317_took(p317_both(df, pipe3, "summarise"), "drop_last then filter")
  # explicit "drop_last" is the same
  pipe4 <- function(d) {
    summarise(group_by(d, k, h), s = sum(v), .groups = "drop_last") |> mutate(cs = cumsum(s))
  }
  p317_took(p317_both(df, pipe4, "summarise"), "explicit drop_last")
})

test_that("#317: summarise(.groups = \"keep\") keeps every grouping level", {
  skip_if_no_gpu()
  p317_sorted_on()
  df <- p317_two_keys()
  pipe <- function(d) {
    summarise(group_by(d, k, h), s = sum(v), n = n(), .groups = "keep") |>
      mutate(m = mean(s), rn = row_number())
  }
  p317_took(p317_both(df, pipe, "summarise"), "keep then mutate")
  pipe2 <- function(d) {
    summarise(group_by(d, k, h), s = sum(v), .groups = "keep") |>
      summarise(t = sum(s), .groups = "drop_last") |>
      mutate(share = t / sum(t))
  }
  p317_both(df, pipe2, "summarise")
  pipe3 <- function(d) {
    summarise(group_by(d, k, h), s = sum(v), .groups = "keep") |>
      slice_max(s, n = 1L)
  }
  p317_both(df, pipe3, "summarise")
})

test_that("#317: a grouped summarise result with three keys, and one key with one group", {
  skip_if_no_gpu()
  p317_sorted_on()
  df <- p317_two_keys()
  df$j <- rep(c(1L, 2L), length.out = nrow(df))
  df <- dplyr::arrange(df, k, h, j)
  pipe <- function(d) {
    summarise(group_by(d, k, h, j), s = sum(v)) |>
      summarise(s2 = sum(s)) |>
      mutate(share = s2 / sum(s2))
  }
  h <- p317_both(df, pipe, "summarise")
  expect_true(all(h >= 2), info = paste(h, collapse = " "))
  one <- data.frame(k = 1L, h = c(1L, 1L, 2L), v = c(3, 4, 5))
  pipe1 <- function(d) summarise(group_by(d, k, h), s = sum(v)) |> mutate(t = sum(s))
  p317_took(p317_both(one, pipe1, "summarise"), "one outer group")
})

test_that("#317: grouped summarise results on rows out of key order are still dplyr's", {
  skip_if_no_gpu()
  p317_sorted_on()
  set.seed(31701)
  df <- p317_two_keys()[sample.int(24L), ]
  pipe <- function(d) {
    summarise(group_by(d, k, h), s = sum(v)) |> mutate(share = s / sum(s))
  }
  p317_skipped(p317_both(df, pipe, "summarise"), "unsorted rows")
  pipe2 <- function(d) {
    summarise(group_by(d, k, h), s = sum(v), .groups = "keep") |> mutate(rn = row_number())
  }
  p317_skipped(p317_both(df, pipe2, "summarise"), "unsorted rows keep")
})

test_that("#317: grouped summarise results on 0 rows", {
  skip_if_no_gpu()
  p317_sorted_on()
  df0 <- data.frame(k = integer(), h = integer(), v = double())
  pipe <- function(d) summarise(group_by(d, k, h), s = sum(v)) |> mutate(t = sum(s))
  expect_same_as_dplyr(df0, pipe)
  expect_same_as_dplyr_lazy(df0, pipe)
  pipe2 <- function(d) summarise(group_by(d, k, h), s = sum(v), .groups = "keep") |> mutate(t = sum(s))
  expect_same_as_dplyr(df0, pipe2)
  expect_same_as_dplyr_lazy(df0, pipe2)
})
