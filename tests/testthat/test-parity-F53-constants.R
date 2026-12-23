# Column-free expressions: an aggregate whose argument references no column
# (`sum(1L)`, `max(th)` with `th` an R variable) is evaluated once per group as
# in dplyr, and a literal-only sub-expression (`k == ""` with `k` an R variable)
# is folded in R before it reaches the GPU.

f53c_df <- function() {
  tibble::tibble(g = c(1, 1, 2, 3, 3), x = c(1L, 2L, 3L, NA, 5L),
                 y = c(0.5, 1.5, -2, 4, NA), s = c("a", "", "b", "", "c"))
}


test_that("constant aggregate arguments, ungrouped, match dplyr", {
  skip_if_no_gpu()
  th <- 5
  d <- f53c_df()
  expect_dplyr_both(d, function(t) summarise(t, a = sum(1L)))
  expect_dplyr_both(d, function(t) summarise(t, a = sum(1L), b = sum(1), c = mean(c(2, 4)),
                                     m = max(th), mn = min(th + 1), nd = dplyr::n_distinct(1)))
  expect_dplyr_both(d, function(t) summarise(t, a = sum(1L) + sum(x, na.rm = TRUE)))
  expect_dplyr_both(d, function(t) summarise(t, a = sum(NA), b = mean(NA), c = max(NA_real_),
                                     e = sum(NA, na.rm = TRUE)))
  expect_dplyr_both(d, function(t) summarise(t, an = any(TRUE), al = all(FALSE),
                                     md = median(3), fi = dplyr::first(7L), la = dplyr::last(c(1L, 2L))))
  expect_dplyr_both(d, function(t) summarise(t, m = max(.env$th), n = n()))
})

test_that("constant aggregate arguments, grouped, broadcast to every group", {
  skip_if_no_gpu()
  th <- 5
  d <- f53c_df()
  expect_dplyr_both(d, function(t) summarise(group_by(t, g), a = sum(1L)))
  expect_dplyr_both(d, function(t) summarise(group_by(t, g), a = sum(1L), b = sum(1),
                                     c = mean(c(2, 4)), m = max(th), mn = min(th + 1),
                                     nd = dplyr::n_distinct(1)))
  expect_dplyr_both(d, function(t) summarise(group_by(t, g), a = sum(1L) + sum(x, na.rm = TRUE),
                                     n = n()))
  expect_dplyr_both(d, function(t) summarise(group_by(t, g), v = var(c(1, 2)), s = sd(1),
                                     a = mean(NA)))
  expect_dplyr_both(d, function(t) summarise(t, a = sum(1L), .by = g))
  expect_dplyr_both(d, function(t) summarise(group_by(t, g, s), m = max(th), .groups = "drop"))
})

test_that("constant aggregate arguments on empty inputs match dplyr", {
  skip_if_no_gpu()
  th <- 5
  d0 <- f53c_df()[0, ]
  expect_dplyr_both(d0, function(t) summarise(t, a = sum(1L), c = mean(c(2, 4)), m = max(th)))
  expect_dplyr_both(d0, function(t) summarise(group_by(t, g), a = sum(1L), m = max(th)))
})

test_that("a column name shadows an R variable inside a constant-looking aggregate", {
  skip_if_no_gpu()
  x <- 100L
  d <- f53c_df()
  # `x` is the column (data mask first), not the R value
  expect_dplyr_both(d, function(t) summarise(group_by(t, g), m = max(x, na.rm = TRUE)))
  expect_dplyr_both(d, function(t) summarise(t, m = sum(.env$x), n = sum(x, na.rm = TRUE)))
})

test_that("a column-free aggregate argument is evaluated once per group, like dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L), x = c(1, 2, 3))
  run <- function(tbl, grouped) {
    i <- 0
    bump <- function() {
      i <<- i + 1
      i
    }
    if (grouped) tbl <- dplyr::group_by(tbl, g)
    out <- dplyr::summarise(tbl, m = max(bump()))
    if (is_tbl_gpu(out)) out <- collect(out)
    list(m = dplyr::ungroup(out)$m, calls = i)
  }
  for (grouped in c(FALSE, TRUE)) {
    want <- run(df, grouped)
    for (lazy in c(FALSE, TRUE)) {
      got <- run(tbl_gpu(df, lazy = lazy), grouped)
      expect_identical(got, want, info = paste("grouped =", grouped, "lazy =", lazy))
    }
  }
})

test_that("a column-free aggregate that warns warns like dplyr (once, same text)", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L), x = c(1, 2, 3))
  th <- numeric(0)
  for (grouped in c(FALSE, TRUE)) {
    prep <- function(t) if (grouped) dplyr::group_by(t, g) else t
    want_warnings <- capture_warnings(want <- dplyr::summarise(prep(df), m = max(th)))
    for (lazy in c(FALSE, TRUE)) {
      got_warnings <- capture_warnings(
        got <- collect(dplyr::summarise(prep(tbl_gpu(df, lazy = lazy)), m = max(th)))
      )
      expect_equal(dplyr::ungroup(got), dplyr::ungroup(want))
      # same number of warnings (dplyr raises one per group that warns, each
      # wrapped once); the header names the verb call, which may be spelled
      # differently through the CPU route, so only the cause is compared
      info <- paste("grouped =", grouped, "lazy =", lazy)
      expect_length(got_warnings, length(want_warnings))
      expect_true(all(grepl("no non-missing arguments to max", got_warnings)), info = info)
      expect_true(all(grepl("In argument: `m = max(th)`", got_warnings, fixed = TRUE)),
                  info = info)
    }
  }
})

test_that("summarise()/mutate() of sum(m[, 1]) with m an R matrix match dplyr", {
  skip_if_no_gpu()
  m <- matrix(c(1, 2, 3, 4), nrow = 2)
  df <- tibble::tibble(g = c(1L, 1L, 2L), x = c(3, 1, 2))
  pipes <- list(
    function(t) dplyr::summarise(t, s = sum(m[, 1])),
    function(t) dplyr::summarise(dplyr::group_by(t, g), s = sum(m[, 1])),
    function(t) dplyr::mutate(t, y = sum(m[, 1]))
  )
  for (p in pipes) {
    expect_dplyr_both(df, p)
  }
})

test_that("a literal-only string comparison inside a column expression is folded", {
  skip_if_no_gpu()
  k <- ""
  d <- f53c_df()
  expect_dplyr_both(d, function(t) mutate(t, n = k == "" & x > 0))
  expect_dplyr_both(d, function(t) mutate(t, n = k != "" | y > 0))
  expect_dplyr_both(d, function(t) filter(t, k == "" & x > 1))
  expect_dplyr_both(d, function(t) filter(t, k == "a" | s == ""))
  expect_dplyr_both(d, function(t) mutate(t, i = dplyr::if_else(k == "" & x > 1L, x, 0L)))
  expect_dplyr_both(d, function(t) mutate(t, i = dplyr::if_else(x > 1L & k == "", x, 0L)))
  expect_dplyr_both(d, function(t) mutate(t, i = dplyr::if_else(x > 1L, x, if (k == "") 0L else 9L)))
  expect_dplyr_both(d, function(t) mutate(t, w = dplyr::case_when(k != "" ~ 1L, x > 2L ~ 2L, .default = x)))
  expect_dplyr_both(d, function(t) mutate(t, z = (k < "b") & (s == k)))
  expect_dplyr_both(d, function(t) summarise(t, n = sum(k == ""), m = sum(x[k == ""], na.rm = TRUE)))
  expect_dplyr_both(d, function(t) summarise(group_by(t, g), n = sum(x > 1L & k == "", na.rm = TRUE)))
})

test_that("other literal-only sub-expressions fold with R's types", {
  skip_if_no_gpu()
  k <- "abc"
  n0 <- 2L
  d <- f53c_df()
  expect_dplyr_both(d, function(t) mutate(t, a = x + (n0 * 3L), b = y * (1 / 4), c = x > nchar(k)))
  expect_dplyr_both(d, function(t) mutate(t, a = x + (5L %/% n0), b = is.na(NA_character_) & x > 1L))
  expect_dplyr_both(d, function(t) mutate(t, p = paste0(s, toupper(k)), q = s == paste0(k, "")))
  expect_dplyr_both(d, function(t) filter(t, x > n0 + 1L, !(k %in% c("zz"))))
  expect_dplyr_both(d, function(t) mutate(t, na = (NA_character_ == k) | x > 2L))
})

test_that("folded literals keep R's types and typed NAs", {
  skip_if_no_gpu()
  k <- "abc"
  d <- f53c_df()
  expect_dplyr_both(d, function(t) mutate(t, a = 5L %/% 2L, b = 5L / 2L, c = 5L %% 2L,
                                  d = -3L, e = !TRUE, f = NA_character_ == k))
  expect_dplyr_both(d, function(t) mutate(t, a = x + (2L * 3L), b = y + (NA_real_ + 1)))
  expect_dplyr_both(d, function(t) filter(t, k == "abc", x > 1L))
  expect_dplyr_both(d, function(t) filter(t, k == "zzz" | x > 3L))
})

test_that("an integer overflow in a folded literal call is left to R's own warning", {
  skip_if_no_gpu()
  d <- f53c_df()
  big <- .Machine$integer.max
  expect_equal(
    suppressWarnings(collect(mutate(tbl_gpu(d), o = big + 1L)))$o,
    suppressWarnings(mutate(d, o = big + 1L)$o)
  )
})

test_that("a literal-only sub-expression that is NaN stays NaN", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1L, 2L, 3L))
  want <- dplyr::mutate(df, a = x + 0/0)
  for (lazy in c(FALSE, TRUE)) {
    got <- collect(dplyr::mutate(tbl_gpu(df, lazy = lazy), a = x + 0/0))
    expect_identical(is.nan(got$a), is.nan(want$a))
    expect_identical(is.na(got$a), is.na(want$a))
  }
})

test_that("an unsupplied {{ v }} inside a rank function raises dplyr's error", {
  skip_if_no_gpu()
  d <- f53c_df()
  # bare names, as a user with dplyr attached writes them
  min_rank <- dplyr::min_rank
  desc <- dplyr::desc
  row_number <- dplyr::row_number
  ranker <- function(df, v) mutate(df, r = min_rank({{ v }}))
  ranker_desc <- function(df, v) mutate(df, r = min_rank(desc({{ v }})))
  rn <- function(df, v) mutate(df, r = row_number({{ v }}))
  for (f in list(ranker, ranker_desc, rn)) {
    want <- tryCatch(f(d), error = identity)
    expect_s3_class(want, "dplyr:::mutate_error")
    for (lazy in c(FALSE, TRUE)) {
      got <- tryCatch(collect(f(tbl_gpu(d, lazy = lazy))), error = identity)
      expect_s3_class(got, "dplyr:::mutate_error")
      expect_identical(conditionMessage(got), conditionMessage(want))
      expect_s3_class(got$parent, class(want$parent)[1])
      expect_identical(conditionMessage(got$parent), conditionMessage(want$parent))
    }
  }
})
