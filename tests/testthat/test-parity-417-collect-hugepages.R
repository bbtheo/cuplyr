# #417: collect() asks Linux for 2 MB pages (madvise(MADV_HUGEPAGE)) for the memory of
# a large result vector, after R allocates it and before the first write. Only the
# whole huge pages inside the vector's data are advised, any error from the call is
# ignored, and the values are the same as without it.
#
# Test hooks: gpu_collect_hugepages(on) switches the advice (NA reads; returns the
# old setting) and gpu_collect_hugepage_count() counts the result vectors advised
# so far in this process (a call that succeeded).

# The advice switched to `on` until the caller returns.
p417_advice <- function(on, env = parent.frame()) {
  old <- gpu_collect_hugepages(on)
  withr::defer(gpu_collect_hugepages(old), envir = env)
  invisible(old)
}

# The kernel's setting in brackets, e.g. "defer" from "always [defer] madvise never";
# NA without the file.
p417_thp_setting <- function(name) {
  f <- file.path("/sys/kernel/mm/transparent_hugepage", name)
  if (Sys.info()[["sysname"]] != "Linux" || !file.exists(f)) return(NA_character_)
  sub(".*\\[([^]]*)\\].*", "\\1", readLines(f, n = 1L))
}

# Is the advice given on this system? Linux with transparent huge pages, and a
# `defrag` setting under which a fault never compacts memory directly (maintainers'
# decision: on `madvise`, `defer+madvise` and `always` an advised fault may stall to
# compact, so nothing is advised there).
p417_thp <- function() {
  enabled <- p417_thp_setting("enabled")
  defrag <- p417_thp_setting("defrag")
  !is.na(enabled) && enabled != "never" && !is.na(defrag) && defrag %in% c("defer", "never")
}

# n rows of every fixed-width type collect() makes, NA in the first, a middle and
# the last row. At 1.1e6 rows the narrowest column (4 bytes a row) holds 4.4 MB:
# at least one whole 2 MB page whatever R's alignment.
p417_frame <- function(n = 1.1e6L) {
  na_at <- c(1L, n %/% 2L, n)
  x <- seq_len(n) / 7
  i <- seq_len(n) - 500000L
  l <- seq_len(n) %% 3L == 0L
  d <- as.Date("1960-01-01") + seq_len(n) %% 40000L
  t <- as.POSIXct("2001-02-03 04:05:06", tz = "UTC") + seq_len(n) * 1.5
  f <- factor(c("lo", "mid", "hi")[seq_len(n) %% 3L + 1L], levels = c("lo", "mid", "hi"))
  x[na_at] <- NA
  i[na_at] <- NA
  l[na_at] <- NA
  d[na_at] <- NA
  t[na_at] <- NA
  f[na_at] <- NA
  tibble::tibble(x = x, i = i, l = l, d = d, t = t, f = f)
}

test_that("the switch reads and restores", {
  skip_if_no_gpu()
  old <- gpu_collect_hugepages(NA)
  expect_true(old)   # on by default
  expect_identical(gpu_collect_hugepages(FALSE), old)
  expect_false(gpu_collect_hugepages(NA))
  expect_false(gpu_collect_hugepages(old))
  expect_identical(gpu_collect_hugepages(NA), old)
})

test_that("large columns of every fixed-width type come back the same with the advice", {
  skip_if_no_gpu()
  df <- p417_frame()
  g <- tbl_gpu(df, lazy = FALSE)
  on <- local({
    p417_advice(TRUE)
    tibble::as_tibble(collect(g))
  })
  off <- local({
    p417_advice(FALSE)
    tibble::as_tibble(collect(g))
  })
  expect_identical(on, df)
  expect_identical(off, df)
})

test_that("integer64 columns come back the same with the advice", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  n <- 6e5L
  v <- bit64::as.integer64(seq_len(n)) * bit64::as.integer64(3e9)
  v[c(1L, n)] <- NA
  df <- tibble::tibble(v = v)
  g <- tbl_gpu(df, lazy = FALSE)
  p417_advice(TRUE)
  got <- collect(g)
  expect_identical(got$v, v)
})

test_that("a lazy result, a sliced view and a grouped table come back the same", {
  skip_if_no_gpu()
  p417_advice(TRUE)
  df <- p417_frame()
  expect_same_as_dplyr(df, function(d) dplyr::filter(d, is.na(x) | i %% 2L == 0L))
  expect_same_as_dplyr_lazy(df, function(d) dplyr::mutate(d, y = x * 2, j = i + 1L))
  expect_same_as_dplyr(df, function(d) dplyr::ungroup(dplyr::mutate(dplyr::group_by(d, f), z = x + 1)))
  # a zero-copy slice starts inside the columns' buffers (an odd offset)
  ptr <- unclass(tbl_gpu(df, lazy = FALSE))$ptr
  part <- gpu_collect_slice(ptr, names(df), 3L, 1000003L)
  expect_identical(part$x, df$x[4:1000003])
  expect_identical(part$i, df$i[4:1000003])
  expect_identical(part$l, df$l[4:1000003])
})

test_that("large fixed-width columns are advised, small ones and text are not", {
  skip_if_no_gpu()
  skip_if_not(p417_thp(), "no huge pages here, or THP defrag is not defer or never")
  p417_advice(TRUE)
  big <- tbl_gpu(p417_frame(), lazy = FALSE)
  before <- gpu_collect_hugepage_count()
  invisible(collect(big))
  expect_identical(gpu_collect_hugepage_count() - before, 6)   # x i l d t f

  # under one whole huge page: never advised
  small <- tbl_gpu(p417_frame(4e4L), lazy = FALSE)
  before <- gpu_collect_hugepage_count()
  invisible(collect(small))
  expect_identical(gpu_collect_hugepage_count() - before, 0)

  # text: R writes a character vector's memory itself when it allocates it
  words <- tbl_gpu(tibble::tibble(s = rep(c("a", "bb", NA), length.out = 1.1e6)), lazy = FALSE)
  before <- gpu_collect_hugepage_count()
  invisible(collect(words))
  expect_identical(gpu_collect_hugepage_count() - before, 0)
})

test_that("where an advised fault may compact memory, nothing is advised", {
  skip_if_no_gpu()
  defrag <- p417_thp_setting("defrag")
  skip_if(is.na(defrag) || defrag %in% c("defer", "never"),
          "THP defrag is defer or never here (or absent)")
  p417_advice(TRUE)
  big <- tbl_gpu(p417_frame(), lazy = FALSE)
  before <- gpu_collect_hugepage_count()
  got <- collect(big)
  expect_identical(gpu_collect_hugepage_count() - before, 0)
  expect_identical(nrow(got), 1100000L)
})

test_that("switched off, nothing is advised", {
  skip_if_no_gpu()
  p417_advice(FALSE)
  big <- tbl_gpu(p417_frame(), lazy = FALSE)
  before <- gpu_collect_hugepage_count()
  got <- collect(big)
  expect_identical(gpu_collect_hugepage_count() - before, 0)
  expect_identical(nrow(got), 1100000L)
})

test_that("pull() and print() of a large column take the same route", {
  skip_if_no_gpu()
  p417_advice(TRUE)
  df <- p417_frame()
  g <- tbl_gpu(df, lazy = FALSE)
  expect_identical(pull(g, x), df$x)
  expect_identical(pull(g, d), df$d)
  out <- capture.output(print(g, n = 3))
  expect_true(any(grepl("1,100,000", out)))
})

test_that("zero rows and empty results are unchanged", {
  skip_if_no_gpu()
  p417_advice(TRUE)
  df <- p417_frame(10L)[0, ]
  expect_identical(tibble::as_tibble(collect(tbl_gpu(df, lazy = FALSE))), df)
  big <- tbl_gpu(p417_frame(), lazy = FALSE)
  expect_identical(nrow(collect(filter(big, x > 1e9))), 0L)
})
