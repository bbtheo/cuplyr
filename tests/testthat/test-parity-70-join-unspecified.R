# An all-NA logical join key (what vctrs calls "unspecified") joins a character,
# Date, POSIXct or factor key, as in dplyr. The key takes the other side's type.
# A logical key with a non-NA value (or with no rows) has no common type and
# errors like dplyr. dplyr also errors when such an x key is merged and the join
# returns no rows (it casts the empty logical slice), and that is reproduced too.

p70j_na <- tibble::tibble(k = NA, a = 1)
p70j_na2 <- tibble::tibble(k = c(NA, NA), a = 1:2)
p70j_lgl <- tibble::tibble(k = c(NA, TRUE), a = 1:2)
p70j_chr <- tibble::tibble(k = c("u", NA), b = 2:3)
p70j_u <- tibble::tibble(k = "u", b = 2L)
p70j_no_rows <- tibble::tibble(k = character(), b = integer())
p70j_dates <- tibble::tibble(k = as.Date(c("2020-01-01", NA)), b = 1:2)
p70j_ny <- tibble::tibble(k = as.POSIXct(c("2020-01-01 10:00", NA), tz = "America/New_York"), b = 1:2)
p70j_fct <- tibble::tibble(k = factor(c("u", NA), levels = c("v", "u")), b = 1:2)

p70j_same <- function(x, y, join, by = "k", ..., info = NULL) {
  expect_dplyr_both(x, function(d) join(d, upload_like(d, y), by = by, ...), info = info)
}

# `join` raises at the verb call, not at collect(), eager and lazy.
p70j_error <- function(x, y, join, regexp, by, class, ...) {
  for (lazy in c(FALSE, TRUE)) {
    expect_error(join(tbl_gpu(x, lazy = lazy), tbl_gpu(y, lazy = lazy), by = by, ...),
                 regexp, fixed = TRUE, class = class, info = paste("lazy =", lazy))
  }
}

p70j_type_error <- function(x, y, join, regexp = "due to incompatible types", by = "k", ...) {
  p70j_error(x, y, join, regexp, by, class = "dplyr_error_join_incompatible_type", ...)
}

p70j_cast_error <- function(x, y, join, regexp = "Can't convert", by = "k", ...) {
  p70j_error(x, y, join, regexp, by, class = "vctrs_error_cast", ...)
}

# --- joins that work -----------------------------------------------------------

test_that("an all-NA key joins a character key in every join type, on either side", {
  skip_if_no_gpu()
  for (name in c("left_join", "right_join", "full_join", "inner_join", "semi_join", "anti_join")) {
    join <- getExportedValue("dplyr", name)
    p70j_same(p70j_na, p70j_chr, join, info = name)
    p70j_same(p70j_chr, p70j_na, join, info = paste(name, "with the all-NA key in y"))
  }
  # several all-NA rows
  p70j_same(p70j_na2, p70j_chr, inner_join)
  p70j_same(p70j_na2, p70j_chr, anti_join)
  out <- collect(left_join(tbl_gpu(p70j_na, lazy = FALSE), tbl_gpu(p70j_chr, lazy = FALSE), by = "k"))
  expect_identical(tibble::as_tibble(out), tibble::tibble(k = NA_character_, a = 1, b = 3L))
})

test_that("keep = TRUE keeps both keys' own types; na_matches = 'never' is honoured", {
  skip_if_no_gpu()
  p70j_same(p70j_na, p70j_chr, left_join, keep = TRUE)
  p70j_same(p70j_na, p70j_chr, right_join, keep = TRUE)
  p70j_same(p70j_na, p70j_fct, left_join, keep = TRUE)
  p70j_same(p70j_na, p70j_chr, left_join, na_matches = "never")
  p70j_same(p70j_chr, p70j_na, left_join, na_matches = "never")
})

test_that("Date, POSIXct and factor keys", {
  skip_if_no_gpu()
  p70j_same(p70j_na, p70j_dates, left_join)
  p70j_same(p70j_dates, p70j_na2, full_join)
  # the POSIXct side's zone is the key's zone
  p70j_same(p70j_na, p70j_ny, left_join)
  p70j_same(p70j_ny, p70j_na, inner_join)
  # the factor side's levels, in their own order, whichever side it is
  p70j_same(p70j_na, p70j_fct, left_join)
  p70j_same(p70j_na, p70j_fct, right_join)
  p70j_same(p70j_fct, p70j_na, left_join)
  p70j_same(p70j_fct, p70j_na, full_join)
  out <- collect(right_join(tbl_gpu(p70j_na), tbl_gpu(p70j_fct), by = "k"))
  expect_identical(levels(out$k), c("v", "u"))
})

test_that("keys with different names, several keys, groups", {
  skip_if_no_gpu()
  p70j_same(tibble::tibble(j = NA, a = 1), p70j_chr, left_join, by = c(j = "k"))
  p70j_same(tibble::tibble(j = NA, a = 1), p70j_chr, left_join, by = dplyr::join_by(j == k), keep = TRUE)
  p70j_same(tibble::tibble(k = NA, j = 1L, a = 1), tibble::tibble(k = c("u", NA), j = 1L, b = 2:3),
            left_join, by = c("k", "j"))
  expect_dplyr_both(p70j_na, function(d) left_join(group_by(d, a), upload_like(d, p70j_chr), by = "k"))
  expect_dplyr_both(p70j_na, function(d) left_join(group_by(d, k), upload_like(d, p70j_chr), by = "k"))
})

test_that("an all-NA key made by earlier verbs", {
  skip_if_no_gpu()
  expect_dplyr_both(tibble::tibble(a = 1:2), function(d) {
    left_join(mutate(d, k = NA), upload_like(d, p70j_chr), by = "k")
  })
  # the filter runs first, as written: the remaining key is all NA
  expect_dplyr_both(p70j_lgl, function(d) {
    left_join(filter(d, a == 1), upload_like(d, p70j_chr), by = "k")
  })
})

test_that("vctrs::unspecified() keys join a character key", {
  skip_if_no_gpu()
  p70j_same(tibble::tibble(k = vctrs::unspecified(2), a = 1:2), p70j_chr, left_join)
  p70j_same(tibble::tibble(k = vctrs::unspecified()), p70j_chr, left_join)
  # no rows returned: a vctrs::unspecified() key still casts (dplyr has no error here)
  p70j_same(tibble::tibble(k = vctrs::unspecified(1), a = 1), p70j_u, inner_join)
})

test_that("inequality and rolling conditions keep both keys", {
  skip_if_no_gpu()
  p70j_same(p70j_na, p70j_chr, left_join, by = dplyr::join_by(k >= k))
  p70j_same(p70j_na, p70j_chr, left_join, by = dplyr::join_by(closest(k >= k)))
  p70j_same(p70j_chr, p70j_na, left_join, by = dplyr::join_by(k <= k))
  p70j_same(p70j_na, p70j_dates, left_join, by = dplyr::join_by(k >= k))
  p70j_same(p70j_na, p70j_fct, left_join, by = dplyr::join_by(k <= k))
  p70j_same(p70j_na, p70j_ny, left_join, by = dplyr::join_by(closest(k >= k)))
  # no rows, no merged key: no error
  p70j_same(p70j_na, p70j_u, inner_join, by = dplyr::join_by(k >= k))
  # an equi key next to an inequality / rolling one
  x <- tibble::tibble(k = c(NA, NA), t = c(1, 5), a = 1:2)
  y <- tibble::tibble(k = c("u", NA, NA), t = c(0, 2, 4), b = 1:3)
  p70j_same(x, y, left_join, by = dplyr::join_by(k, t >= t))
  p70j_same(x, y, left_join, by = dplyr::join_by(k, closest(t >= t)))
})

test_that("nest_join() accepts the all-NA key", {
  skip_if_no_gpu()
  expected <- nest_join(p70j_na, p70j_chr, by = "k", name = "y")
  for (lazy in c(FALSE, TRUE)) {
    out <- nest_join(tbl_gpu(p70j_na, lazy = lazy), tbl_gpu(p70j_chr, lazy = lazy), by = "k", name = "y")
    out <- tibble::as_tibble(collect(out))
    expect_identical(out$k, expected$k)
    expect_identical(out$a, expected$a)
    expect_equal(tibble::as_tibble(collect(out$y[[1]])), expected$y[[1]])
  }
})

# --- no common type --------------------------------------------------------------

test_that("a logical key with values, or with no rows, has no common type", {
  skip_if_no_gpu()
  p70j_type_error(p70j_lgl, p70j_chr, left_join, "Can't join `x$k` with `y$k` due to incompatible types")
  # the message names the types, as dplyr's does
  p70j_type_error(p70j_lgl, p70j_chr, left_join, "`y$k` is a <character>")
  p70j_type_error(p70j_chr, tibble::tibble(k = c(NA, FALSE)), left_join)
  p70j_type_error(tibble::tibble(k = logical()), p70j_chr, left_join)
  p70j_type_error(p70j_chr, tibble::tibble(k = logical(), z = integer()), left_join)
  p70j_type_error(p70j_lgl, p70j_chr, semi_join)
})

test_that("a filter after the join does not change whether the join works", {
  skip_if_no_gpu()
  # dplyr joins first: the TRUE key errors even though the filter drops its row
  p70j_type_error(p70j_lgl, p70j_chr, function(x, y, by) filter(left_join(x, y, by = by), a == 1))
  # and an all-NA key joins even when the filter keeps nothing
  p70j_same(p70j_na2, p70j_chr, function(x, y, by) filter(left_join(x, y, by = by), a > 5))
  p70j_same(p70j_na, p70j_chr, function(x, y, by) filter(inner_join(x, y, by = by), b > 10))
  p70j_same(p70j_na, p70j_chr, function(x, y, by) filter(right_join(x, y, by = by), b > 10))
})

test_that("a lazy join with steps pending on either side raises at the verb call", {
  skip_if_no_gpu()
  chr <- tbl_gpu(p70j_chr, lazy = TRUE)
  bad <- tbl_gpu(p70j_lgl, lazy = TRUE)
  type_error <- "dplyr_error_join_incompatible_type"
  expect_error(left_join(filter(bad, a > 0L), chr, by = "k"), class = type_error)
  expect_error(left_join(bad, mutate(chr, b = b + 1L), by = "k"), class = type_error)
  expect_error(left_join(mutate(tbl_gpu(tibble::tibble(a = 1:2), lazy = TRUE), k = c(NA, TRUE)), chr, by = "k"),
               class = type_error)
  out <- left_join(filter(tbl_gpu(p70j_na2, lazy = TRUE), a > 0L), mutate(chr, b = b + 1L), by = "k")
  expect_equal(collect(out)$b, c(4L, 4L))
  # an unspecified() key needs no check and stays lazy
  un <- tbl_gpu(tibble::tibble(k = vctrs::unspecified(2), a = 1:2), lazy = TRUE)
  expect_true(has_pending_ops(left_join(un, chr, by = "k")))
})

test_that("with several incompatible keys the error names the first, in `by` order", {
  skip_if_no_gpu()
  by <- c("k1", "k2")
  first <- "Can't join `x$k1` with `y$k1` due to incompatible types."
  second <- "Can't join `x$k2` with `y$k2` due to incompatible types."
  y <- tibble::tibble(k1 = c("a", "b"), k2 = c("1", "2"))
  bad1 <- tibble::tibble(k1 = c(TRUE, NA), k2 = 1:2)
  bad2 <- tibble::tibble(k1 = c(NA, NA), k2 = 1:2)
  p70j_type_error(bad1, y, left_join, first, by = by)
  p70j_type_error(bad1, y, left_join, first, by = by, keep = TRUE)
  p70j_type_error(bad1, y, semi_join, first, by = by)
  p70j_type_error(bad1, y, left_join, second, by = rev(by))
  p70j_type_error(bad2, y, left_join, second, by = by)
  p70j_type_error(bad2, y, left_join, second, by = by, keep = TRUE)
  p70j_type_error(bad2, y, anti_join, second, by = by)
  # failing logical keys on opposite sides
  lgl2 <- tibble::tibble(k1 = c("a", "b"), k2 = c(TRUE, NA))
  lgl1 <- tibble::tibble(k1 = c(TRUE, NA), k2 = c("a", "b"))
  p70j_type_error(lgl2, lgl1, semi_join, first, by = by)
  p70j_type_error(lgl2, lgl1, anti_join, first, by = by)
  p70j_type_error(lgl2, lgl1, left_join, first, by = by)
  p70j_type_error(lgl2, lgl1, left_join, first, by = by, keep = TRUE)
  p70j_type_error(lgl1, lgl2, semi_join, first, by = by)
  p70j_type_error(lgl1, lgl2, left_join, first, by = by, keep = TRUE)
})

# --- the merged key of a join with no rows ----------------------------------------

test_that("a merged all-NA x key errors like dplyr when the join returns no rows", {
  skip_if_no_gpu()
  p70j_cast_error(p70j_na, p70j_u, inner_join,
                  "Can't convert `out[merge]$k` <logical> to match type of `k` <character>.")
  p70j_cast_error(p70j_na, p70j_chr, inner_join, na_matches = "never")
  p70j_cast_error(p70j_na, p70j_no_rows, right_join)
  p70j_cast_error(tibble::tibble(j = NA, a = 1), p70j_u, inner_join, "`out[merge]$j`", by = c(j = "k"))
  p70j_cast_error(p70j_na, tibble::tibble(k = as.Date("2020-01-01"), b = 2L), inner_join, "<date>")
  p70j_cast_error(tibble::tibble(k = NA, j = 1L, a = 1), tibble::tibble(k = "u", j = 1L, b = 2L),
                  inner_join, by = dplyr::join_by(k, j >= j))

  # no error where dplyr has none: keep = TRUE, the all-NA key on the y side,
  # left/full joins (every x row stays)
  p70j_same(p70j_na, p70j_u, inner_join, keep = TRUE)
  p70j_same(p70j_u, p70j_na, inner_join)
  p70j_same(p70j_na, p70j_no_rows, left_join)
  p70j_same(p70j_na, p70j_no_rows, full_join)
})

test_that("the vctrs_error_cast has no internal call and is one line at any console width", {
  skip_if_no_gpu()
  withr::local_options(width = 40, cli.condition_width = 40)
  e <- expect_error(inner_join(tbl_gpu(p70j_na), tbl_gpu(p70j_u), by = "k"), class = "vctrs_error_cast")
  expect_null(e$call)
  expect_no_match(conditionMessage(e), "\n", fixed = TRUE)
})

test_that("type labels in the errors carry the POSIXct zone, the factor and the ordered factor", {
  skip_if_no_gpu()
  dplyr_message <- function(x, y) {
    tryCatch(inner_join(x, y, by = "k"), error = function(e) paste(conditionMessage(e), collapse = "\n"))
  }
  true <- tibble::tibble(k = TRUE, a = 1)

  ny <- p70j_ny[1, ]
  p70j_cast_error(p70j_na, ny, inner_join,
                  "Can't convert `out[merge]$k` <logical> to match type of `k` <datetime<America/New_York>>.")
  p70j_type_error(true, ny, left_join, "`y$k` is a <datetime<America/New_York>>.")
  # `local` for an empty zone
  local_zone <- tibble::tibble(k = as.POSIXct("2020-01-01", tz = ""), b = 2L)
  p70j_cast_error(p70j_na, local_zone, inner_join, dplyr_message(p70j_na, local_zone))

  fct <- tibble::tibble(k = factor("u"), b = 2L)
  p70j_cast_error(p70j_na, fct, inner_join, dplyr_message(p70j_na, fct))

  ord <- tibble::tibble(k = factor("u", levels = c("v", "u"), ordered = TRUE), b = 2L)
  expect_match(dplyr_message(p70j_na, ord), "<ordered<", fixed = TRUE)
  p70j_cast_error(p70j_na, ord, inner_join, dplyr_message(p70j_na, ord))
  type_message <- dplyr_message(true, ord)
  label <- regmatches(type_message, regexpr("<ordered<[0-9a-f]+>>", type_message))
  expect_length(label, 1L)
  p70j_type_error(true, ord, inner_join, paste0("`y$k` is a ", label))
})

test_that("a filter pushes below a join on a vctrs::unspecified() key", {
  skip_if_no_gpu()
  un <- tibble::tibble(k = vctrs::unspecified(3), a = 1:3)
  pipe <- function(x, y) {
    left_join(x, y, by = "k", relationship = "many-to-many") |>
      filter(a > 1L, is.na(k))
  }
  out <- pipe(tbl_gpu(un, lazy = TRUE), tbl_gpu(p70j_chr, lazy = TRUE))
  plan <- optimize_ast(out$lazy_ops)
  expect_identical(plan$type, "filter") # the key predicate stays above
  expect_identical(plan$input$type, "join")
  expect_identical(plan$input$left$type, "filter")
  expect_identical(tibble::as_tibble(collect(out)), pipe(un, p70j_chr))
})
