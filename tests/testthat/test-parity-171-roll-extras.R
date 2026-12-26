# #171, after the first review: the integer64 gather, and frollmin()/frollmax() with
# na.rm = TRUE on each rolling path (the +-Inf for a window of only missing values comes from
# the IR, so both GPU paths must agree).

test_that("#171: roll_min()/roll_max() of an integer64 pick exact elements, names dropped", {
  skip_if_not_installed("bit64")
  # negative int64 values (their bits read as a double are NaNs) and values past 2^53
  v <- c("-9007199254740993", "-9007199254740993", "-9007199254740997", NA, "9007199254740993", "-1")
  x <- bit64::as.integer64(v)
  names(x) <- letters[1:6]
  naive <- function(x, n, f, na.rm) {
    out <- rep(NA_character_, length(x))
    for (i in seq_len(max(0L, length(x) - n + 1L))) {
      w <- x[i:(i + n - 1L)]
      w <- if (na.rm) w[!is.na(w)] else w
      if (length(w) > 0 && !anyNA(w)) out[i + n - 1L] <- as.character(f(w))
    }
    out
  }
  for (n in 1:3) for (na.rm in c(FALSE, TRUE)) {
    mx <- roll_max(x, n, na.rm)
    mn <- roll_min(x, n, na.rm)
    expect_s3_class(mx, "integer64")
    expect_null(names(mx))
    expect_identical(as.character(mx), naive(x, n, max, na.rm))
    expect_identical(as.character(mn), naive(x, n, min, na.rm))
  }
  expect_identical(as.character(roll_max(bit64::as.integer64(c(NA, NA, NA)), 2, na.rm = TRUE)),
                   rep(NA_character_, 3))
})

test_that("#171: frollmin()/frollmax() na.rm = TRUE give +-Inf on the scans and cudf paths", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  df <- tibble::tibble(
    g = c(1L, 1L, 1L, 1L, 2L, 2L, 3L, 3L, 3L),
    x = c(NaN, NA, 1, NA, NA, 2, NaN, NaN, NA),
    i = c(NA, NA, 4L, NA, NA, 2L, NA, NA, NA)
  )
  pipe <- function(d) {
    mutate(d, a = data.table::frollmax(x, 2, na.rm = TRUE), b = data.table::frollmin(i, 3, na.rm = TRUE),
           c = data.table::frollmin(x, 1, na.rm = TRUE))
  }
  for (path in c("scans", "cudf")) {
    withr::local_options(cuplyr.roll_path = path)
    p171e <- function(d) {
      withr::with_options(list(cuplyr.fallback = "error"), expect_same_as_dplyr(d, pipe))
      expect_same_as_dplyr_lazy(d, pipe)
    }
    p171e(df)
    withr::with_options(list(cuplyr.fallback = "error"),
                        expect_same_as_dplyr(df, function(d) pipe(group_by(d, g))))
    expect_same_as_dplyr_lazy(df, function(d) pipe(group_by(d, g)))
  }
})
