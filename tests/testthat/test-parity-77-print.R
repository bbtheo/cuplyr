# #77: print() and format() of a tbl_gpu match a tibble.
#
# Contract (scratchpad/parity/features/77.md, ## Design):
# - The header stays the tbl_gpu header (tibble's header with "A tbl_gpu" as
#   its first name, "[lazy]" for a lazy table with pending operations).
# - The body stays glimpse-style (F51), and is now exactly pillar's glimpse
#   body of the first 10 rows at the print body width: number formatting
#   (`1.5, 2.0`), quoting, ticks on non-syntactic names, truncation and
#   ANSI styling are pillar's.
# - format() returns the lines print() writes (not tibble's column layout), and
#   transfers no more rows than the preview shows.
# - The lazy footer wraps at the print width like pillar's footers (greedy, at
#   most width - 1 characters a line, "#   " continuation lines) and is styled
#   subtle; every line of the lazy-only views (not materialized, plan failed)
#   is styled subtle and fits the width.
# - Item 2 of the issue (factor columns of a grouped table) was already fixed
#   by F91; its test here is a pin.

# expect_snapshot() skips itself unless NOT_CRAN is set, and the tools/
# runners don't set it (#338): these snapshots are part of the contract.
p77_snapshots_on <- function(envir = parent.frame()) {
  withr::local_envvar(NOT_CRAN = "true", .local_envir = envir)
}

p77_df <- function() {
  tibble::tibble(
    d = c(1.5, 2, NA, 3, NaN, -4.25, 10, 0.5, 7, 8, 9, 11),
    i = c(1:11, NA),
    s = c("a", NA, "NA", "say \"hi\"", "a\tb", strrep("long", 8), letters[1:6]),
    l = c(TRUE, NA, FALSE, rep(TRUE, 9)),
    dt = as.Date("2024-01-01") + c(0:10, NA),
    ts = as.POSIXct("2024-01-01 10:00:00", tz = "America/New_York") + 3600 * c(0:10, NA),
    f = factor(c("x", NA, "y", rep("x", 9)), levels = c("y", "x", "z")),
    o = factor(rep(c("lo", "hi"), 6), levels = c("lo", "hi"), ordered = TRUE),
    `a b` = 12:1
  )
}

p77_print <- function(x, ...) utils::capture.output(print(x, ...))

# tibble's header lines for `tib`, with "A tbl_gpu" as the first name: the
# leading "#" lines of its print, stopping before the body or a footer.
p77_header <- function(tib, ...) {
  out <- tibble_print_as_tbl_gpu(tib, ...)
  plain <- cli::ansi_strip(out)
  is_header <- startsWith(plain, "#") & !grepl("^# (ℹ|i) ", plain)
  k <- match(FALSE, is_header, nomatch = length(out) + 1L) - 1L
  out[seq_len(k)]
}

# pillar's glimpse body ("$ ..." lines) of `tib`, ungrouped.
p77_glimpse_body <- function(tib, ...) {
  tib <- tibble::as_tibble(dplyr::ungroup(tib), .name_repair = "minimal")
  out <- utils::capture.output(pillar::glimpse(tib, ...))
  out[-(1:2)]
}

# The print width in pillar's order (what the header and footer wrap at).
p77_print_width <- function(width = NULL) {
  width %||% getOption("pillar.width") %||% getOption("tibble.width") %||%
    getOption("dplyr.width") %||% getOption("width")
}

# pillar's footer wrap (equal to pillar 1.11.1's wrap_footer_bullet() for this
# text, checked for widths 20 to 80): the words on lines of at most width - 1
# characters, the first "# <info> ", the others "#   ", each styled subtle.
p77_footer <- function(width = NULL) {
  width <- p77_print_width(width)
  words <- strsplit("Use collect() to get the data and explain() to see the plan", " ")[[1]]
  out <- character()
  cur <- paste0("# ", cli::symbol$info)
  for (w in words) {
    cand <- paste(cur, w)
    if (nchar(cur) > 4L && nchar(cand) > width - 1L) {
      out <- c(out, cur)
      cur <- paste0("#   ", w)
    } else {
      cur <- cand
    }
  }
  pillar::style_subtle(c(out, cur))
}

# What print() of the eager tbl_gpu of `tib` must write.
p77_expected_print <- function(tib, width = NULL) {
  c(p77_header(tib, width = width),
    p77_glimpse_body(utils::head(tib, 10L), width = width))
}

# What print() of a lazy tbl_gpu with pending operations whose result is `tib`
# must write.
p77_expected_lazy_print <- function(tib, width = NULL) {
  e <- p77_expected_print(tib, width)
  e[1] <- sub("# A tbl_gpu: ", "# A tbl_gpu [lazy]: ", e[1], fixed = TRUE)
  c(e, p77_footer(width))
}

p77_expect_print <- function(gpu, tib, width = NULL, label = "") {
  expect_identical(p77_print(gpu, width = width), p77_expected_print(tib, width), info = label)
}

# Rows each transfer from the GPU returned, recorded through the native calls.
p77_local_transfer_log <- function(env = parent.frame()) {
  log <- new.env()
  log$rows <- integer()
  rows_of <- function(res) if (length(res) == 0L) 0L else max(lengths(res), 0L)
  real_head <- cuplyr:::gpu_head
  real_collect <- cuplyr:::gpu_collect
  real_slice <- cuplyr:::gpu_collect_slice
  real_group_info <- cuplyr:::gpu_group_info
  testthat::local_mocked_bindings(
    gpu_head = function(...) {
      res <- real_head(...)
      log$rows <- c(log$rows, rows_of(res))
      res
    },
    gpu_collect = function(...) {
      res <- real_collect(...)
      log$rows <- c(log$rows, rows_of(res))
      res
    },
    gpu_collect_slice = function(...) {
      res <- real_slice(...)
      log$rows <- c(log$rows, rows_of(res))
      res
    },
    # the group data (keys pointer, offsets, row permutation)
    gpu_group_info = function(...) {
      res <- real_group_info(...)
      log$rows <- c(log$rows, rows_of(res[c("offsets", "perm")]))
      res
    },
    .package = "cuplyr",
    .env = env
  )
  log
}

# ---------------------------------------------------------------------------
# Item 1: format()
# ---------------------------------------------------------------------------

test_that("format() of a tbl_gpu returns the lines print() writes", {
  skip_if_no_gpu()
  df <- p77_df()
  views <- list(
    eager = tbl_gpu(df, lazy = FALSE),
    grouped = dplyr::group_by(tbl_gpu(df, lazy = FALSE), f),
    lazy_source = tbl_gpu(df, lazy = TRUE),
    lazy_pending = dplyr::mutate(tbl_gpu(df, lazy = TRUE), z = d * 2)
  )
  for (nm in names(views)) {
    x <- views[[nm]]
    out <- format(x)
    expect_type(out, "character")
    expect_match(out[1], "^# A tbl_gpu", info = nm)
    expect_identical(out, p77_print(x), info = nm)
    expect_identical(format(x, width = 40), p77_print(x, width = 40), info = nm)
  }
  # format() writes nothing itself
  expect_silent(format(views$eager))
})

test_that("format() and print() transfer only the preview rows", {
  skip_if_no_gpu()
  big <- tibble::tibble(a = as.double(seq_len(5000)), b = rep(c("x", "y"), 2500))
  x <- tbl_gpu(big, lazy = FALSE)
  log <- p77_local_transfer_log()
  format(x)
  expect_gt(length(log$rows), 0L)
  expect_lte(sum(log$rows), 10L)
  log$rows <- integer()
  p77_print(x)
  expect_lte(sum(log$rows), 10L)
  log$rows <- integer()
  format(dplyr::mutate(tbl_gpu(big, lazy = TRUE), c = a + 1))
  expect_lte(sum(log$rows), 10L)
})

test_that("printing a .drop = FALSE table grouped by a factor transfers no row indices", {
  skip_if_no_gpu()
  n <- 20000L
  big <- tibble::tibble(
    f = factor(rep(c("a", "b"), n / 2), levels = c("a", "b", "c")),
    x = as.double(seq_len(n))
  )
  x <- dplyr::group_by(tbl_gpu(big, lazy = FALSE), f, .drop = FALSE)
  log <- p77_local_transfer_log()
  out <- p77_print(x)
  expect_true(any(grepl("^# Groups:\\s+f \\[3\\]$", out)))
  # the 10 preview rows and the (3) group keys at most
  expect_lte(sum(log$rows), 13L)
  log$rows <- integer()
  out <- format(x)
  expect_lte(sum(log$rows), 13L)
})

# NA and empty names come back from collect() as "" (#21): the preview shows
# what collect() returns.
p77_odd_names <- function() {
  na <- data.frame(a = c(1.5, 2), b = 1:2)
  names(na) <- c(NA, "b")
  empty <- data.frame(a = c(1.5, 2), b = 1:2)
  names(empty) <- c("", "b")
  dup <- tibble::as_tibble(data.frame(a = c(1.5, 2), a = 1:2, check.names = FALSE),
                           .name_repair = "minimal")
  list(na = na, empty = empty, dup = dup)
}

test_that("NA, empty and duplicated column names print as collect() names them", {
  skip_if_no_gpu()
  for (nm in names(p77_odd_names())) {
    df <- p77_odd_names()[[nm]]
    x <- tbl_gpu(df, lazy = FALSE)
    got <- tibble::as_tibble(collect(x), .name_repair = "minimal")
    p77_expect_print(x, got, label = nm)
  }
})

test_that("format() of a lazy table runs its plan once, as print() does, and keeps nothing", {
  skip_if_no_gpu()
  lz <- dplyr::mutate(dplyr::filter(tbl_gpu(p77_df(), lazy = TRUE), i > 2L), z = d * 2)
  before <- unclass(lz)
  runs <- 0L
  real <- cuplyr:::lower_and_execute
  testthat::local_mocked_bindings(
    lower_and_execute = function(...) {
      runs <<- runs + 1L
      real(...)
    },
    .package = "cuplyr"
  )
  collect(lz)
  n1 <- runs
  runs <- 0L
  format(lz)
  expect_identical(runs, n1)
  expect_identical(unclass(lz), before)
  expect_true(has_pending_ops(lz))
})

# ---------------------------------------------------------------------------
# Item 2: factor columns of a grouped table (already fixed; pinned)
# ---------------------------------------------------------------------------

test_that("factor columns of a grouped table print as <fct> labels, eager and lazy", {
  skip_if_no_gpu()
  df <- tibble::tibble(f = factor(c("u", "v", "u"), levels = c("v", "u", "w")), i = 1:3)
  p77_expect_print(dplyr::group_by(tbl_gpu(df, lazy = FALSE), f),
                   dplyr::group_by(df, f), label = "eager")
  p77_expect_print(dplyr::group_by(tbl_gpu(df, lazy = FALSE), f, .drop = FALSE),
                   dplyr::group_by(df, f, .drop = FALSE), label = "eager .drop = FALSE")
  lz <- dplyr::group_by(dplyr::mutate(tbl_gpu(df, lazy = TRUE), j = i + 1L), f)
  expect_true(has_pending_ops(lz))
  want <- dplyr::group_by(dplyr::mutate(df, j = i + 1L), f)
  expect_identical(p77_print(lz), p77_expected_lazy_print(want))
})

# ---------------------------------------------------------------------------
# Item 4: the body is pillar's glimpse body; the footer wraps
# ---------------------------------------------------------------------------

test_that("the print body is pillar's glimpse body of the first 10 rows", {
  skip_if_no_gpu()
  df <- p77_df()
  p77_expect_print(tbl_gpu(df, lazy = FALSE), df, label = "default width")
  for (w in c(30, 40, 60, 120)) {
    p77_expect_print(tbl_gpu(df, lazy = FALSE), df, width = w, label = paste("width", w))
  }
  # doubles: pillar's common formatting
  d3 <- tibble::tibble(a = c(3, 4), b = c(1.5, 2))
  out <- p77_print(tbl_gpu(d3, lazy = FALSE))
  expect_true("$ b <dbl> 1.5, 2.0" %in% out)
  p77_expect_print(tbl_gpu(d3, lazy = FALSE), d3)
})

test_that("each width source of print() is honored like a tibble's", {
  skip_if_no_gpu()
  df <- p77_df()
  g <- dplyr::group_by(df, f, s)
  gpu <- dplyr::group_by(tbl_gpu(df, lazy = FALSE), f, s)
  local({
    withr::local_options(pillar.width = 35)
    p77_expect_print(gpu, g, label = "pillar.width")
  })
  local({
    withr::local_options(tibble.width = 45)
    p77_expect_print(gpu, g, label = "tibble.width")
  })
  local({
    withr::local_options(width = 50)
    p77_expect_print(gpu, g, label = "width option")
  })
  local({
    withr::local_options(pillar.width = Inf, width = 40)
    p77_expect_print(gpu, g, label = "infinite pillar.width")
  })
  local({
    withr::local_options(pillar.width = 70)
    p77_expect_print(gpu, g, width = 33, label = "width argument first")
  })
})

test_that("rowwise, zero-row, zero-column and wide tables print like their tibbles", {
  skip_if_no_gpu()
  df <- p77_df()
  p77_expect_print(dplyr::rowwise(tbl_gpu(df, lazy = FALSE), s), dplyr::rowwise(df, s),
                   label = "rowwise")
  p77_expect_print(tbl_gpu(df[0, ], lazy = FALSE), df[0, ], label = "zero rows")
  p77_expect_print(tbl_gpu(df[, 0], lazy = FALSE), df[, 0], label = "zero columns")
  wide <- tibble::as_tibble(stats::setNames(
    lapply(1:30, function(k) seq(k + 0.25, by = 1000.5, length.out = 12)),
    paste0("column_", 1:30)
  ))
  p77_expect_print(tbl_gpu(wide, lazy = FALSE), wide, label = "wide")
  p77_expect_print(tbl_gpu(wide, lazy = FALSE), wide, width = 30, label = "wide, width 30")
})

test_that("integer64 columns print like pillar's glimpse", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- tibble::tibble(k = bit64::as.integer64(c(1, 2, NA)) * bit64::as.integer64(2)^40, n = 1:3)
  p77_expect_print(tbl_gpu(df, lazy = FALSE), df)
})

test_that("a lazy print with pending operations ends with a footer wrapped at the width", {
  skip_if_no_gpu()
  df <- p77_df()
  lz <- dplyr::mutate(tbl_gpu(df, lazy = TRUE), z = d * 2)
  want <- dplyr::mutate(df, z = d * 2)
  expect_identical(p77_print(lz), p77_expected_lazy_print(want))
  for (w in c(25, 30, 40, 64)) {
    expect_identical(p77_print(lz, width = w), p77_expected_lazy_print(want, w),
                     info = paste("width", w))
  }
  local({
    withr::local_options(pillar.width = 35)
    expect_identical(p77_print(lz), p77_expected_lazy_print(want), info = "pillar.width")
  })
  # the wrap, spelled out (testthat's output has no unicode: the bullet is "i")
  out <- p77_print(lz, width = 30)
  n <- length(out)
  expect_identical(out[(n - 2L):n], c(
    "# i Use collect() to get the",
    "#   data and explain() to see",
    "#   the plan"
  ))
  # a grouped lazy table
  lzg <- dplyr::group_by(lz, f)
  expect_identical(p77_print(lzg, width = 40),
                   p77_expected_lazy_print(dplyr::group_by(want, f), 40))
})

# ---------------------------------------------------------------------------
# Item 5: the lazy-only views are styled and wrapped
# ---------------------------------------------------------------------------

# A lazy table with no data and nothing pending: print() shows its schema.
p77_unmaterialized <- function(df) {
  x <- tbl_gpu(df, lazy = TRUE)
  y <- unclass(x)
  y$ptr <- NULL
  class(y) <- class(x)
  y
}

p77_expect_all_subtle <- function(out, label) {
  plain <- cli::ansi_strip(out)
  for (k in seq_along(out)) {
    expect_identical(out[[k]], as.character(pillar::style_subtle(plain[[k]])),
                     info = paste(label, "line", k))
  }
}

test_that("the not-materialized and plan-failed views style every line like pillar's header", {
  skip_if_no_gpu()
  testthat::local_reproducible_output(crayon = TRUE)
  # the oracle really is coloured here
  expect_true(any(grepl("\033[", tibble_print_as_tbl_gpu(tibble::tibble(a = 1)), fixed = TRUE)))
  df <- p77_df()
  um <- dplyr::group_by(p77_unmaterialized(df), s)
  out <- p77_print(um)
  expect_match(cli::ansi_strip(out[1]), "not materialized")
  p77_expect_all_subtle(out, "not materialized")

  lz <- dplyr::group_by(dplyr::mutate(tbl_gpu(df, lazy = TRUE), z = d * 2), f)
  testthat::local_mocked_bindings(
    lower_and_execute = function(...) stop("f77: plan not run"),
    .package = "cuplyr"
  )
  out <- p77_print(lz)
  expect_true(any(grepl("f77: plan not run", cli::ansi_strip(out), fixed = TRUE)))
  p77_expect_all_subtle(out, "plan failed")
})

test_that("a lazy print with pending operations is styled like pillar", {
  skip_if_no_gpu()
  testthat::local_reproducible_output(crayon = TRUE)
  df <- p77_df()
  lz <- dplyr::group_by(dplyr::mutate(tbl_gpu(df, lazy = TRUE), z = d * 2), f)
  want <- dplyr::group_by(dplyr::mutate(df, z = d * 2), f)
  expected <- p77_expected_lazy_print(want, 40)
  expect_true(any(grepl("\033[", expected[-1], fixed = TRUE)))
  expect_identical(p77_print(lz, width = 40), expected)
  # eager, coloured
  p77_expect_print(tbl_gpu(df, lazy = FALSE), df, width = 50, label = "eager, ANSI")
})

test_that("print() picks up a change of the colour options, as tibble's print() does", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = c(1.5, NA), s = c("x", NA))
  x <- tbl_gpu(df, lazy = FALSE)
  lz <- dplyr::mutate(tbl_gpu(df, lazy = TRUE), b = a * 2)
  # pillar caches the number of colours; this print, without colours, sets it
  utils::capture.output(print(df))
  local({
    testthat::local_reproducible_output(crayon = TRUE)
    out <- p77_print(x)
    expect_true(all(grepl("\033[", out, fixed = TRUE)), info = "eager")
    out <- p77_print(lz)
    expect_true(all(grepl("\033[", out, fixed = TRUE)), info = "lazy")
  })
  # and back: no colours
  local({
    testthat::local_reproducible_output(crayon = TRUE)
    utils::capture.output(print(df))
  })
  out <- p77_print(x)
  expect_false(any(grepl("\033[", out, fixed = TRUE)))
})

test_that("every line of the lazy-only views fits the print width", {
  skip_if_no_gpu()
  wide <- tibble::as_tibble(stats::setNames(as.list(as.double(1:30)), paste0("column_", 1:30)))
  um <- p77_unmaterialized(wide)
  for (w in c(30, 40, 60)) {
    out <- p77_print(um, width = w)
    expect_true(all(nchar(cli::ansi_strip(out)) <= w), info = paste("not materialized", w))
    txt <- paste(out, collapse = " ")
    for (nm in paste0("column_", 1:30)) {
      expect_true(grepl(paste0("\\b", nm, " <dbl>"), txt), info = paste(nm, w))
    }
  }
  lz <- dplyr::mutate(tbl_gpu(wide, lazy = TRUE), extra = column_1 + 1)
  testthat::local_mocked_bindings(
    lower_and_execute = function(...) stop("f77: plan not run"),
    .package = "cuplyr"
  )
  for (w in c(40, 60)) {
    out <- p77_print(lz, width = w)
    expect_true(all(nchar(cli::ansi_strip(out)) <= w), info = paste("plan failed", w))
  }
})

# ---------------------------------------------------------------------------
# Snapshots (recorded on the fixed code, reviewed against tibble's output)
# ---------------------------------------------------------------------------

test_that("print() and format() snapshots", {
  skip_if_no_gpu()
  p77_snapshots_on()
  df <- p77_df()
  eager <- tbl_gpu(df, lazy = FALSE)
  lz <- dplyr::mutate(tbl_gpu(df, lazy = TRUE), z = d * 2)
  expect_snapshot({
    print(eager)
    print(eager, width = 40)
    print(dplyr::group_by(eager, f, .drop = FALSE))
    print(dplyr::rowwise(eager, s))
    print(tbl_gpu(df[0, ], lazy = FALSE))
    print(tbl_gpu(df[, 0], lazy = FALSE))
    print(lz, width = 30)
    print(dplyr::group_by(lz, f), width = 40)
    print(dplyr::group_by(p77_unmaterialized(df), s), width = 40)
    format(eager, width = 40)
  })
})

test_that("print() snapshots with ANSI colours", {
  skip_if_no_gpu()
  p77_snapshots_on()
  testthat::local_reproducible_output(crayon = TRUE)
  df <- p77_df()
  lz <- dplyr::mutate(tbl_gpu(df, lazy = TRUE), z = d * 2)
  expect_snapshot({
    print(tbl_gpu(df, lazy = FALSE), width = 50)
    print(dplyr::group_by(lz, f), width = 40)
    print(dplyr::group_by(p77_unmaterialized(df), s), width = 40)
  })
})
