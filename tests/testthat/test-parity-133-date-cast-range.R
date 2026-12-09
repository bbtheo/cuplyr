# Issue #133 acceptance tests: a Date cast to a date-time by vctrs' common-type
# rules (bind_rows(), the set operations, join keys, rows_*()) never wraps.
#
# Contract (dplyr 1.2.1, vctrs 0.7.3, checked with tools/r):
# - `vctrs::vec_cast(<Date>, <POSIXct>)` is `days * 86400` for a Date from
#   0000-01-01 (day -719528) to 9999-12-31 (day 2932896), and NA outside that
#   range, silently, whatever the zone. So dplyr's bind_rows(), set operations
#   and join key casts give NA there, and a join matches that NA like any other
#   NA key (`na_matches = "na"` pairs it with y's NA keys; "never" does not).
# - The GPU cast gives the same: NA outside the range, never a wrapped value,
#   and no warning (dplyr gives none). A Date beyond the int64-microsecond range
#   (+-106751991 days) is just one more Date outside vctrs' range.
# - base `as.POSIXct()` is a different cast: it keeps the value, so its own
#   range check (#122: NA with `cuplyr_warning_timestamp_out_of_range` only
#   beyond +-106751991 days) is unchanged.

# The dplyr side evaluates these by name, as in a session with dplyr attached.
coalesce <- dplyr::coalesce
if_else <- dplyr::if_else
case_when <- dplyr::case_when
join_by <- dplyr::join_by

p133_modes <- c(eager = FALSE, lazy = TRUE)

# Days around both of vctrs' bounds, around the int64-microsecond bound, and far out.
p133_days <- c(-1.1e8, -106751992, -1e6, -719529, -719528, 0, 19000, 2932896,
               2932897, 3e6, 106751991, 106751992, 1.1e8, NA)

p133_utc <- function(x) as.POSIXct(x, tz = "UTC")

p133_x <- function() {
  tibble::tibble(k = as.Date(p133_days), a = seq_along(p133_days))
}

# y keys: an exact match for day 0 and day 19000, a non-midnight instant, an NA.
p133_y <- function(tz = "UTC") {
  tibble::tibble(k = as.POSIXct(c("1970-01-01 00:00:00", "2022-01-08 00:00:00", "2022-01-08 12:00:00", NA), tz = tz),
                 b = 1:4)
}

# f(x, y) on tibbles (dplyr) and on GPU tables (both eager, then both lazy).
# `native = TRUE` runs the GPU side with cuplyr.fallback = "error", so a CPU
# route fails the test. No warning is allowed: dplyr gives none.
p133_check <- function(x, y, f, arrange_by = NULL, native = TRUE) {
  want <- oracle_normalize(f(x, y), arrange_by)
  for (lz in p133_modes) {
    run <- function() collect(f(tbl_gpu(x, lazy = lz), tbl_gpu(y, lazy = lz)))
    opts <- if (native) list(cuplyr.fallback = "error") else list()
    expect_no_warning(got <- withr::with_options(opts, run()))
    got <- oracle_normalize(got, arrange_by)
    expect_equal(got, want, info = paste("lazy =", lz))
    # never a wrapped value: every non-NA POSIXct is a real instant within years 0-9999
    for (nm in names(got)) {
      if (inherits(got[[nm]], "POSIXct")) {
        v <- unclass(got[[nm]])
        expect_true(all(is.na(v) | (v >= -719528 * 86400 & v <= 2932897 * 86400)),
                    info = paste(nm, "lazy =", lz))
      }
    }
  }
}

# --- the reprex ---------------------------------------------------------------

test_that("the issue's reprex: bind_rows() gives NA, not a wrapped date", {
  skip_if_no_gpu()
  d1 <- tibble::tibble(t = as.Date(1.1e8))
  d2 <- tibble::tibble(t = p133_utc("2020-01-01"))
  want <- dplyr::bind_rows(d1, d2)
  expect_true(is.na(want$t[1]))
  for (lz in p133_modes) {
    expect_no_warning(got <- collect(bind_rows(tbl_gpu(d1, lazy = lz), tbl_gpu(d2, lazy = lz))))
    expect_identical(got$t, want$t)
  }
})

# --- bind_rows() ----------------------------------------------------------------

test_that("bind_rows() of a Date and a POSIXct is NA outside years 0-9999, as in dplyr", {
  skip_if_no_gpu()
  x <- tibble::tibble(t = as.Date(p133_days), i = seq_along(p133_days))
  y <- tibble::tibble(t = p133_utc(c("2020-01-01", NA)), i = 0L)
  p133_check(x, y, function(x, y) bind_rows(x, y))
  p133_check(x, y, function(x, y) bind_rows(y, x))
  # a column only one input has, and .id
  p133_check(x, dplyr::mutate(y, z = 1), function(x, y) bind_rows(x, y, .id = "src"))
})

test_that("bind_rows() with Dates all inside years 0-9999 is exact", {
  skip_if_no_gpu()
  x <- tibble::tibble(t = as.Date(c(-719528, -5000, 0, 19000, 2932896, NA)))
  y <- tibble::tibble(t = p133_utc(c("2020-01-01 13:14:15", NA)))
  p133_check(x, y, function(x, y) bind_rows(x, y))
  p133_check(x, y, function(x, y) bind_rows(y, x))
})

test_that("bind_rows(): zero rows, all NA, and a grouped first input", {
  skip_if_no_gpu()
  x <- tibble::tibble(t = as.Date(p133_days), g = rep(c("a", "b"), length.out = length(p133_days)))
  y <- tibble::tibble(t = p133_utc("2020-01-01"), g = "a")
  p133_check(x[0, ], y, function(x, y) bind_rows(x, y))
  p133_check(x, y[0, ], function(x, y) bind_rows(x, y))
  p133_check(tibble::tibble(t = as.Date(c(NA, NA)), g = "a"), y, function(x, y) bind_rows(x, y))
  p133_check(x, y, function(x, y) bind_rows(dplyr::group_by(x, g), y))
})

# --- set operations -------------------------------------------------------------

test_that("set operations of a Date and a POSIXct column are NA outside years 0-9999", {
  skip_if_no_gpu()
  x <- tibble::tibble(t = as.Date(c(3e6, 1.1e8, -1e6, 0, 19000, NA)))
  y <- tibble::tibble(t = p133_utc(c("1970-01-01", "2020-01-01", NA)))
  p133_check(x, y, function(x, y) union_all(x, y))
  p133_check(x, y, function(x, y) union(x, y))
  p133_check(x, y, function(x, y) intersect(x, y))
  p133_check(x, y, function(x, y) setdiff(x, y))
  p133_check(x, y, function(x, y) symdiff(x, y))
  p133_check(x, y, function(x, y) union(y, x))
  p133_check(x, y, function(x, y) setdiff(y, x))
})

# --- joins ----------------------------------------------------------------------

test_that("equi joins on a Date key and a POSIXct key: NA outside years 0-9999, matched like NA", {
  skip_if_no_gpu()
  x <- p133_x()
  y <- p133_y()
  joins <- list(left = left_join, inner = inner_join, right = right_join,
                full = full_join, semi = semi_join, anti = anti_join)
  for (nm in names(joins)) {
    j <- joins[[nm]]
    # the cast on x's key, then on y's key
    p133_check(x, y, function(x, y) j(x, y, by = "k"))
    p133_check(x, y, function(x, y) j(y, x, by = "k"))
    p133_check(x, y, function(x, y) j(x, y, by = "k", na_matches = "never"))
    p133_check(x, y, function(x, y) j(y, x, by = "k", na_matches = "never"))
  }
})

test_that("joins with keep = TRUE, a renamed key and two keys", {
  skip_if_no_gpu()
  x <- dplyr::mutate(p133_x(), g = a %% 2L)
  y <- dplyr::mutate(p133_y(), g = b %% 2L)
  for (j in list(left_join, inner_join, right_join, full_join)) {
    p133_check(x, y, function(x, y) j(x, y, by = "k", keep = TRUE))
    p133_check(x, y, function(x, y) j(x, y, by = c("k", "g")))
  }
  y2 <- dplyr::rename(p133_y(), t = k)
  p133_check(x, y2, function(x, y) left_join(x, y, by = c(k = "t")))
  p133_check(x, y2, function(x, y) full_join(y, x, by = c(t = "k")))
})

test_that("non-equi and rolling joins on a Date key and a POSIXct key", {
  skip_if_no_gpu()
  x <- p133_x()
  y <- p133_y()
  p133_check(x, y, function(x, y) inner_join(x, y, by = dplyr::join_by(k >= k)), arrange_by = c("a", "b"))
  p133_check(x, y, function(x, y) left_join(x, y, by = dplyr::join_by(k < k)), arrange_by = c("a", "b"))
  p133_check(x, y, function(x, y) left_join(x, y, by = dplyr::join_by(k >= k), na_matches = "never"),
             arrange_by = c("a", "b"))
  # a closest() on a Date and a POSIXct key runs in dplyr (not the native rolling shape)
  p133_check(x, y, function(x, y) left_join(x, y, by = dplyr::join_by(closest(k >= k))), arrange_by = c("a", "b"),
             native = FALSE)
  p133_check(x, y, function(x, y) semi_join(x, y, by = dplyr::join_by(k <= k)))
})

test_that("joins with zero rows and an all-NA Date key", {
  skip_if_no_gpu()
  x <- p133_x()
  y <- p133_y()
  p133_check(x[0, ], y, function(x, y) left_join(x, y, by = "k"))
  p133_check(x, y[0, ], function(x, y) full_join(x, y, by = "k"))
  p133_check(tibble::tibble(k = as.Date(c(NA, NA)), a = 1:2), y, function(x, y) left_join(x, y, by = "k"))
})

# --- routes that already run vctrs' cast in dplyr -------------------------------

test_that("a Date next to a non-UTC POSIXct: bind_rows() and joins give dplyr's NA", {
  skip_if_no_gpu()
  x <- p133_x()
  y <- p133_y(tz = "America/New_York")
  p133_check(dplyr::rename(x, t = k), dplyr::rename(y, t = k),
             function(x, y) bind_rows(x, y), native = FALSE)
  p133_check(x, y, function(x, y) left_join(x, y, by = "k"), native = FALSE)
})

test_that("rows_*() casting a Date into a POSIXct column give dplyr's NA", {
  skip_if_no_gpu()
  x <- tibble::tibble(i = 1:4, t = p133_utc(c("2020-01-01", NA, "2021-01-01", "2022-01-01")))
  y <- tibble::tibble(i = 1:3, t = as.Date(c(3e6, -1e6, 19000)))
  p133_check(x, y, function(x, y) rows_update(x, y, by = "i"), native = FALSE)
  p133_check(x, y, function(x, y) rows_upsert(x, y, by = "i"), native = FALSE)
  p133_check(x, dplyr::mutate(y, i = i + 10L), function(x, y) rows_insert(x, y, by = "i"), native = FALSE)
  p133_check(x, y, function(x, y) rows_append(x, y), native = FALSE)
})

test_that("coalesce(), if_else() and case_when() mixing a Date and a POSIXct give dplyr's result", {
  skip_if_no_gpu()
  z <- tibble::tibble(d = as.Date(c(3e6, -1e6, 1.1e8, 19000, NA)),
                      p = p133_utc(c("2020-01-01", NA, "2020-01-02", NA, "2020-01-03")))
  pipes <- list(
    function(t) mutate(t, q = coalesce(d, p)),
    function(t) mutate(t, q = coalesce(p, d)),
    function(t) mutate(t, q = if_else(is.na(p), d, p)),
    function(t) mutate(t, q = case_when(is.na(p) ~ d, .default = p))
  )
  for (f in pipes) {
    expect_same_as_dplyr(z, f)
    expect_same_as_dplyr_lazy(z, f)
  }
})

# --- the base R cast is a different one -----------------------------------------

test_that("as.POSIXct() of a Date past 9999-12-31 keeps its value (base R, not vctrs)", {
  skip_if_no_gpu()
  dd <- tibble::tibble(d = as.Date(c(-1e6, 2932897, 3e6, 106751991, NA)))
  for (check in list(expect_same_as_dplyr, expect_same_as_dplyr_lazy)) {
    expect_no_warning(check(dd, function(t) mutate(t, p = as.POSIXct(d))))
  }
})
