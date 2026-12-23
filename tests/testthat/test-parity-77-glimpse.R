# glimpse() of a tbl_gpu matches glimpse() of the tibble.
#
# Contract:
# - glimpse() of an eager tbl_gpu writes exactly what pillar's glimpse() writes
#   for the collected tibble: Rows/Columns, the Groups/Rowwise line (the group
#   count of tbl_sum(), so `.drop = FALSE` groups and keys kept by
#   `slice(.preserve = TRUE)` count), and the body (type labels, number
#   formatting over pillar's `width / 3` rows, quoting, ticks, truncation,
#   ANSI styling).
# - The width is pillar's glimpse width: the `width` argument, else
#   pillar.width / tibble.width when finite, else getOption("width"); a
#   non-finite `width` argument is pillar's error.
# - A lazy table with pending operations: the same plus one "Lazy:" line.
# - It transfers no more rows than pillar formats, and counts groups with
#   count_groups() (no distinct()).

# 40 rows of values whose common format depends on how many rows are formatted
# (row 30 is the first with three decimals).
p77g_long <- function() {
  x <- as.double(1:40) + 0.5
  x[30] <- 30.125
  tibble::tibble(x = x, s = paste0("word", 1:40), n = 40:1)
}

p77g_glimpse <- function(x, ...) utils::capture.output(dplyr::glimpse(x, ...))

# pillar caches the number of colours, and only its print()/format() of a
# tibble refreshes the cache (pillar 1.11.1, format_tbl()); glimpse() reads the
# cache as it is. Refresh it after a change of the colour options, so the
# tibble oracle below really is coloured.
p77g_refresh_colours <- function() {
  invisible(format(tibble::tibble(a = 1)))
}

p77g_expect_same <- function(gpu, tib, ..., label = "") {
  expect_identical(p77g_glimpse(gpu, ...), p77g_glimpse(tib, ...), info = label)
}

# the whole output equals pillar's

test_that("glimpse() of an eager tbl_gpu is glimpse() of the tibble", {
  skip_if_no_gpu()
  df <- preview_df()
  p77g_expect_same(tbl_gpu(df, lazy = FALSE), df, label = "default")
  for (w in c(20, 30, 40, 60, 100)) {
    p77g_expect_same(tbl_gpu(df, lazy = FALSE), df, width = w, label = paste("width", w))
  }
  d3 <- tibble::tibble(b = c(1.5, 2, 3))
  expect_true("$ b <dbl> 1.5, 2.0, 3.0" %in% p77g_glimpse(tbl_gpu(d3, lazy = FALSE)))
  # the number format depends on the rows pillar formats (width / 3)
  long <- p77g_long()
  for (w in c(60, 80, 90, 100)) {
    p77g_expect_same(tbl_gpu(long, lazy = FALSE), long, width = w, label = paste("long", w))
  }
})

test_that("each width source of glimpse() is honored like pillar's", {
  skip_if_no_gpu()
  long <- p77g_long()
  gpu <- tbl_gpu(long, lazy = FALSE)
  sources <- list(
    "pillar.width" = list(pillar.width = 40),
    "tibble.width" = list(tibble.width = 45),
    "width option" = list(width = 50),
    "infinite pillar.width falls back to width" = list(pillar.width = Inf, width = 40)
  )
  for (nm in names(sources)) {
    withr::with_options(sources[[nm]], p77g_expect_same(gpu, long, label = nm))
  }
  withr::with_options(list(pillar.width = 70), {
    p77g_expect_same(gpu, long, width = 33, label = "width argument first")
  })
})

test_that("a non-finite width argument is pillar's error", {
  skip_if_no_gpu()
  long <- p77g_long()
  want <- tryCatch(dplyr::glimpse(long, width = Inf), error = function(e) e)
  expect_s3_class(want, "error")
  got <- tryCatch(utils::capture.output(dplyr::glimpse(tbl_gpu(long, lazy = FALSE), width = Inf)),
                  error = function(e) e)
  expect_s3_class(got, "rlang_error")
  if (inherits(got, "error")) {
    expect_identical(conditionMessage(got), conditionMessage(want))
  }
})

test_that("glimpse() counts .drop = FALSE groups and keys kept by slice(.preserve = TRUE)", {
  skip_if_no_gpu()
  df <- tibble::tibble(f = factor(c("a", "a", "b"), levels = c("a", "b", "c")), x = 1:3)
  p77g_expect_same(dplyr::group_by(tbl_gpu(df, lazy = FALSE), f, .drop = FALSE),
                   dplyr::group_by(df, f, .drop = FALSE), label = ".drop = FALSE")
  out <- p77g_glimpse(dplyr::group_by(tbl_gpu(df, lazy = FALSE), f, .drop = FALSE))
  expect_true("Groups: f [3]" %in% out)

  d2 <- tibble::tibble(g = c(1L, 1L, 2L, 3L), x = 1:4)
  p77g_expect_same(dplyr::slice(dplyr::group_by(tbl_gpu(d2, lazy = FALSE), g), 2, .preserve = TRUE),
                   dplyr::slice(dplyr::group_by(d2, g), 2, .preserve = TRUE),
                   label = "slice .preserve")
  # lazy, pending: the same plus one Lazy line
  lz <- dplyr::group_by(dplyr::mutate(tbl_gpu(df, lazy = TRUE), y = x + 1L), f, .drop = FALSE)
  expect_true(has_pending_ops(lz))
  out <- p77g_glimpse(lz)
  expect_identical(sum(grepl("^Lazy: ", out)), 1L)
  expect_identical(out[!grepl("^Lazy: ", out)],
                   p77g_glimpse(dplyr::group_by(dplyr::mutate(df, y = x + 1L), f, .drop = FALSE)))
  # plain groups
  p77g_expect_same(dplyr::group_by(tbl_gpu(d2, lazy = FALSE), g), dplyr::group_by(d2, g),
                   label = "plain groups")
})

test_that("glimpse() counts groups with count_groups(), not a distinct()", {
  skip_if_no_gpu()
  d2 <- tibble::tibble(g = c(1L, 1L, 2L, 3L), x = 1:4)
  x <- dplyr::group_by(tbl_gpu(d2, lazy = FALSE), g)
  calls <- 0L
  real <- cuplyr:::count_groups
  testthat::local_mocked_bindings(
    count_groups = function(...) {
      calls <<- calls + 1L
      real(...)
    },
    .package = "cuplyr"
  )
  out <- p77g_glimpse(x)
  expect_true("Groups: g [3]" %in% out)
  expect_gte(calls, 1L)
})

test_that("rowwise, zero-row, zero-column, wide and lazy tables glimpse like their tibbles", {
  skip_if_no_gpu()
  df <- preview_df()
  p77g_expect_same(dplyr::rowwise(tbl_gpu(df, lazy = FALSE), s), dplyr::rowwise(df, s),
                   label = "rowwise")
  p77g_expect_same(tbl_gpu(df[0, ], lazy = FALSE), df[0, ], label = "zero rows")
  p77g_expect_same(tbl_gpu(df[, 0], lazy = FALSE), df[, 0], label = "zero columns")
  wide <- preview_wide_df()
  p77g_expect_same(tbl_gpu(wide, lazy = FALSE), wide, width = 40, label = "wide")
  # lazy with pending operations, grouped
  lz <- dplyr::group_by(dplyr::mutate(tbl_gpu(df, lazy = TRUE), z = d * 2), f)
  out <- p77g_glimpse(lz, width = 50)
  expect_identical(sum(grepl("^Lazy: ", out)), 1L)
  expect_identical(out[!grepl("^Lazy: ", out)],
                   p77g_glimpse(dplyr::group_by(dplyr::mutate(df, z = d * 2), f), width = 50))
})

test_that("NA, empty and duplicated column names glimpse as collect() names them", {
  skip_if_no_gpu()
  for (df in preview_odd_names()) {
    x <- tbl_gpu(df, lazy = FALSE)
    expect_identical(p77g_glimpse(x), p77g_glimpse(collect(x)), info = paste(names(df), collapse = "|"))
  }
})

test_that("the Rows and Columns counts use pillar's big mark", {
  skip_if_no_gpu()
  many <- tibble::as_tibble(stats::setNames(as.list(seq_len(1001)), paste0("v", seq_len(1001))))
  p77g_expect_same(tbl_gpu(many, lazy = FALSE), many, label = "1001 columns")
  rows <- tibble::tibble(a = as.double(seq_len(12345)) + 0.5, g = rep(1:5, length.out = 12345))
  p77g_expect_same(tbl_gpu(rows, lazy = FALSE), rows, label = "12345 rows")
  p77g_expect_same(dplyr::group_by(tbl_gpu(rows, lazy = FALSE), a),
                   dplyr::group_by(rows, a), label = "12345 groups")
  local({
    withr::local_options(OutDec = ",")
    p77g_expect_same(tbl_gpu(rows, lazy = FALSE), rows, label = "OutDec")
    p77g_expect_same(dplyr::group_by(tbl_gpu(rows, lazy = FALSE), a),
                     dplyr::group_by(rows, a), label = "OutDec groups")
  })
})

test_that("glimpse() of a .drop = FALSE table grouped by a factor transfers no row indices", {
  skip_if_no_gpu()
  n <- 20000L
  big <- tibble::tibble(
    f = factor(rep(c("a", "b"), n / 2), levels = c("a", "b", "c")),
    x = as.double(seq_len(n))
  )
  x <- dplyr::group_by(tbl_gpu(big, lazy = FALSE), f, .drop = FALSE)
  log <- local_transfer_log()
  out <- p77g_glimpse(x, width = 60)
  expect_true("Groups: f [3]" %in% out)
  # the 20 preview rows and the (3) group keys at most
  expect_lte(sum(log$rows), 23L)
})

test_that("integer64 columns glimpse like pillar's", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- tibble::tibble(k = bit64::as.integer64(c(1, 2, NA)) * bit64::as.integer64(2)^40, n = 1:3)
  p77g_expect_same(tbl_gpu(df, lazy = FALSE), df)
})

test_that("glimpse() with ANSI colours is pillar's coloured glimpse", {
  skip_if_no_gpu()
  testthat::local_reproducible_output(crayon = TRUE)
  p77g_refresh_colours()
  df <- preview_df()
  want <- p77g_glimpse(df, width = 60)
  expect_true(any(grepl("\033[", want, fixed = TRUE)))
  p77g_expect_same(tbl_gpu(df, lazy = FALSE), df, width = 60, label = "ANSI")
})

test_that("glimpse() transfers no more rows than pillar formats", {
  skip_if_no_gpu()
  big <- tibble::tibble(a = as.double(seq_len(5000)), b = rep(c("x", "y"), 2500))
  x <- tbl_gpu(big, lazy = FALSE)
  log <- local_transfer_log()
  utils::capture.output(dplyr::glimpse(x, width = 60))
  expect_gt(length(log$rows), 0L)
  expect_lte(sum(log$rows), 20L)  # as.integer(60 / 3)
})

# snapshots

test_that("glimpse() snapshots", {
  skip_if_no_gpu()
  local_snapshots_on()
  df <- preview_df()
  eager <- tbl_gpu(df, lazy = FALSE)
  f3 <- tibble::tibble(f = factor(c("a", "a", "b"), levels = c("a", "b", "c")), x = 1:3)
  expect_snapshot({
    dplyr::glimpse(eager)
    dplyr::glimpse(eager, width = 40)
    dplyr::glimpse(dplyr::group_by(tbl_gpu(f3, lazy = FALSE), f, .drop = FALSE))
    dplyr::glimpse(dplyr::rowwise(eager, s))
    dplyr::glimpse(tbl_gpu(df[0, ], lazy = FALSE))
    dplyr::glimpse(tbl_gpu(df[, 0], lazy = FALSE))
    dplyr::glimpse(dplyr::group_by(dplyr::mutate(tbl_gpu(df, lazy = TRUE), z = d * 2), f), width = 50)
  })
})

test_that("glimpse() snapshot with ANSI colours", {
  skip_if_no_gpu()
  local_snapshots_on()
  testthat::local_reproducible_output(crayon = TRUE)
  p77g_refresh_colours()
  eager <- tbl_gpu(preview_df(), lazy = FALSE)
  expect_snapshot(dplyr::glimpse(eager, width = 60))
})
