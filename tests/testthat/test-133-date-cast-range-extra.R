# Extra coverage for #133 (the protected acceptance file has the main cases):
# native paths fed by the Date -> POSIXct cast that file doesn't reach. Every
# case runs eager and lazy, against dplyr, with cuplyr.fallback = "error".
# Mixed (equi + range) and rolling joins, right/full/anti non-equi joins,
# between(), setequal(), and a lazy filter on the cast merged key.

join_by <- dplyr::join_by

x133_x <- function() {
  tibble::tibble(
    k = as.Date(c(3e6, 1.1e8, -1e6, 0, 19000, 2932896, 2932897, -719528, -719529, NA)),
    a = 1:10
  )
}

# keys: day 0, day 19000, a non-midnight instant, years 9999 and 0, NA twice
x133_y <- function() {
  tibble::tibble(
    k = as.POSIXct(c("1970-01-01 00:00:00", "2022-01-08 00:00:00", "2022-01-08 12:00:00",
                     "9999-12-31 00:00:00", "0000-01-01 00:00:00", NA, NA), tz = "UTC"),
    b = c(0L, 1L, 3L, 5L, 6L, 2L, 7L)
  )
}

x133_check <- function(x, y, f, arrange_by = NULL) {
  want <- oracle_normalize(f(x, y), arrange_by)
  for (lz in c(FALSE, TRUE)) {
    got <- NULL
    expect_no_warning(got <- withr::with_options(
      list(cuplyr.fallback = "error"),
      collect(f(tbl_gpu(x, lazy = lz), tbl_gpu(y, lazy = lz)))
    ))
    expect_equal(oracle_normalize(got, arrange_by), want, info = paste("lazy =", lz))
  }
}

test_that("mixed equi + range joins on a Date and a POSIXct key match dplyr", {
  skip_if_no_gpu()
  x <- x133_x()
  y <- x133_y()
  ab <- c("a", "b")
  by <- dplyr::join_by(k == k, a >= b)
  for (j in list(inner_join, left_join, right_join, full_join)) {
    x133_check(x, y, function(x, y) j(x, y, by = by), ab)
    x133_check(x, y, function(x, y) j(x, y, by = by, na_matches = "never"), ab)
  }
  x133_check(x, y, function(x, y) full_join(y, x, by = dplyr::join_by(k == k, b <= a)), ab)
  x133_check(x, y, function(x, y) left_join(x, y, by = by, keep = TRUE), ab)
  x133_check(x, y, function(x, y) semi_join(x, y, by = by), "a")
  x133_check(x, y, function(x, y) anti_join(x, y, by = by), "a")
})

test_that("rolling joins on a Date and a POSIXct equi key match dplyr", {
  skip_if_no_gpu()
  x <- x133_x()
  y <- x133_y()
  ab <- c("a", "b")
  by <- dplyr::join_by(k == k, closest(a >= b))
  for (j in list(inner_join, left_join, right_join, full_join)) {
    x133_check(x, y, function(x, y) j(x, y, by = by), ab)
  }
  x133_check(x, y, function(x, y) left_join(x, y, by = by, na_matches = "never"), ab)
  x133_check(x, y, function(x, y) left_join(y, x, by = dplyr::join_by(k == k, closest(b <= a))), ab)
  x133_check(x, y, function(x, y) semi_join(x, y, by = by), "a")
  x133_check(x, y, function(x, y) anti_join(x, y, by = by), "a")
})

test_that("right, full and anti non-equi joins and between() on a Date/POSIXct pair match dplyr", {
  skip_if_no_gpu()
  x <- x133_x()
  y <- x133_y()
  ab <- c("a", "b")
  x133_check(x, y, function(x, y) right_join(x, y, by = dplyr::join_by(k >= k)), ab)
  x133_check(x, y, function(x, y) full_join(x, y, by = dplyr::join_by(k <= k)), ab)
  x133_check(x, y, function(x, y) anti_join(x, y, by = dplyr::join_by(k > k)), "a")
  x133_check(x, y, function(x, y) anti_join(x, y, by = dplyr::join_by(k >= k), na_matches = "never"), "a")
  y2 <- dplyr::mutate(y, lo = k - 86400 * 400, hi = k + 86400)
  x133_check(x, y2, function(x, y) inner_join(x, y, by = dplyr::join_by(between(k, lo, hi))), ab)
  x133_check(x, y2, function(x, y) left_join(x, y, by = dplyr::join_by(between(k, lo, hi))), ab)
  x133_check(x, y2, function(x, y) full_join(x, y, by = dplyr::join_by(between(k, lo, hi))), ab)
})

test_that("setequal() of a Date and a POSIXct column matches dplyr, both orders", {
  skip_if_no_gpu()
  xs <- tibble::tibble(t = as.Date(c(3e6, 0, 19000)))
  yt <- tibble::tibble(t = as.POSIXct(c(NA, "1970-01-01 00:00:00", "2022-01-08 00:00:00"), tz = "UTC"))
  yf <- tibble::tibble(t = as.POSIXct(c("1970-01-01 00:00:00", "2022-01-08 00:00:00"), tz = "UTC"))
  # day 3e6 is past 9999-12-31, so it is NA once cast: equal to yt (which has an NA) but not yf
  for (yy in list(yt, yf)) {
    for (lz in c(FALSE, TRUE)) {
      gx <- tbl_gpu(xs, lazy = lz)
      gy <- tbl_gpu(yy, lazy = lz)
      withr::with_options(list(cuplyr.fallback = "error"), {
        expect_identical(setequal(gx, gy), dplyr::setequal(xs, yy), info = paste("lazy =", lz))
        expect_identical(setequal(gy, gx), dplyr::setequal(yy, xs), info = paste("lazy =", lz))
      })
    }
  }
})

test_that("a filter on the cast merged join key, lazy and eager, matches dplyr", {
  skip_if_no_gpu()
  x <- x133_x()
  y <- x133_y()
  mm <- "many-to-many"
  x133_check(x, y, function(x, y)
    filter(left_join(x, y, by = "k", relationship = mm), is.na(k)))
  x133_check(x, y, function(x, y)
    filter(inner_join(x, y, by = "k", relationship = mm), is.na(k)))
  x133_check(x, y, function(x, y)
    filter(right_join(y, x, by = "k", relationship = mm), is.na(k)))
  x133_check(x, y, function(x, y)
    filter(left_join(x, y, by = "k", relationship = mm), is.na(k) | a == 4L))
  x133_check(x, y, function(x, y)
    filter(inner_join(x, y, by = "k", relationship = mm), is.na(k), a > 1L))
  x133_check(x, y, function(x, y)
    filter(bind_rows(rename(x, t = k), rename(y, t = k)), is.na(t)))
  x133_check(x, y, function(x, y)
    filter(union_all(select(rename(x, t = k), t), select(rename(y, t = k), t)), is.na(t)))
})
