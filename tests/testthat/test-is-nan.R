# is.nan(). It is not in the IR: a call that names is.nan() of a column runs
# whole through dplyr, because on the GPU the call's other expressions would see
# a computed NaN as a number. A column-free is.nan() is folded in R.

# `pipes` give dplyr's `z` column. The other columns are not compared: a NaN
# that comes from a literal reaches the device as a null, so `y` may be NA where
# dplyr has NaN.
expect_same_z <- function(df, pipes) {
  for (nm in names(pipes)) {
    want <- pipes[[nm]](df)
    for (lazy in c(FALSE, TRUE)) {
      got <- collect(pipes[[nm]](tbl_gpu(df, lazy = lazy)))
      expect_identical(got[["z"]], want[["z"]], info = paste(nm, "lazy =", lazy))
      expect_identical(names(got), names(want), info = paste(nm, "lazy =", lazy))
    }
  }
}

nan_df <- tibble::tibble(x = c(1, 2, 3))

test_that("is.nan() is TRUE for an expression holding a NaN literal or NaN variable", {
  skip_if_no_gpu()
  th <- NaN
  pipes <- list(
    function(d) dplyr::filter(d, is.nan(x * th)),
    function(d) dplyr::filter(d, !is.nan(x + NaN)),
    function(d) dplyr::mutate(d,
      a = is.nan(x + NaN),
      b = is.nan(th) & x > 1,
      c = is.nan(x * th),
      e = is.nan(x)
    ),
    function(d) dplyr::summarise(d, n = sum(is.nan(x * th)), m = sum(is.nan(x))),
    function(d) dplyr::summarise(dplyr::group_by(d, g = x > 1), n = sum(is.nan(x * th)))
  )
  for (p in pipes) {
    expect_same_both_modes(nan_df, p)
  }
})

test_that("is.nan() of a column-free expression folds like base R", {
  skip_if_no_gpu()
  th <- NaN
  k <- NA_real_
  pipes <- list(
    function(d) dplyr::mutate(d, a = is.nan(th), b = is.nan(k), c = is.nan(0/0)),
    function(d) dplyr::filter(d, is.nan(th) & x > 1),
    function(d) dplyr::filter(d, is.nan(k) | x > 2)
  )
  for (p in pipes) {
    expect_same_both_modes(nan_df, p)
  }
})

test_that("is.nan() of a column-free argument folds and stays native", {
  skip_if_no_gpu()
  th <- NaN
  expect_native_both_modes(nan_df, function(d) {
    dplyr::mutate(d, a = is.nan(0/0), b = is.nan(-th))
  })
})

test_that("is.nan() of a column expression matches dplyr", {
  skip_if_no_gpu()
  expect_same_both_modes(nan_df, function(d) {
    dplyr::mutate(d, c = is.nan(x + 0/0), e = is.nan((x - x) / (x - x)))
  })
  expect_same_both_modes(nan_df, function(d) {
    dplyr::mutate(d, c = is.nan(dplyr::lag(x, default = NaN)))
  })
  # an integer column
  expect_same_both_modes(tibble::tibble(x = 1:3), function(d) {
    dplyr::mutate(d, c = is.nan(x + 0/0))
  })
})

test_that("is.nan() of an earlier dot built from a NaN literal matches dplyr", {
  skip_if_no_gpu()
  th <- NaN
  v <- c(NaN, 1, NaN)
  pipes <- list(
    p1 = function(d) dplyr::mutate(d, y = x * th, z = is.nan(y)),
    p2 = function(d) dplyr::mutate(d, y = dplyr::if_else(x > 1, NaN, x), z = is.nan(y)),
    p3 = function(d) dplyr::mutate(d, y = NaN, z = is.nan(y)),
    p4 = function(d) dplyr::mutate(d, y = 0/0, z = is.nan(y)),
    p5 = function(d) dplyr::transmute(d, y = x * th, z = is.nan(y)),
    p6 = function(d) dplyr::mutate(d, y = th, z = is.nan(y)),
    p7 = function(d) dplyr::mutate(d, y = v, z = is.nan(y)),
    # the null carries forward through a later dot
    p8 = function(d) dplyr::mutate(d, y = x * th, y2 = y + 1, z = is.nan(y2)),
    p9 = function(d) dplyr::mutate(d, y = x * th, z = !is.nan(y) & x > 1),
    p10 = function(d) dplyr::mutate(dplyr::group_by(d, g = x > 1), y = x * th, z = is.nan(y))
  )
  expect_same_z(nan_df, pipes)
})

test_that("verbs that parse dots through mutate() see is.nan() of an earlier NaN dot", {
  skip_if_no_gpu()
  th <- NaN
  pipes <- list(
    group_by = function(d) dplyr::ungroup(dplyr::group_by(d, y = x * th, z = is.nan(y))),
    count = function(d) dplyr::count(d, y = x * th, z = is.nan(y)),
    add_count = function(d) dplyr::add_count(d, y = x * th, z = is.nan(y)),
    distinct = function(d) dplyr::distinct(d, y = x * th, z = is.nan(y)),
    ns = function(d) dplyr::mutate(d, y = x * th, z = base::is.nan(y)),
    if_any = function(d) dplyr::mutate(d, y = x * th, z = dplyr::if_any(c(x, y), is.nan)),
    across = function(d) dplyr::mutate(d, y = x * th, dplyr::across(c(y), is.nan, .names = "z")),
    default = function(d) dplyr::mutate(d, y = dplyr::lag(x, default = th), z = is.nan(y))
  )
  expect_same_z(nan_df, pipes)
})

test_that("is.nan() computed from columns matches dplyr; calls without it stay native", {
  skip_if_no_gpu()
  th <- NaN
  expect_same_z(nan_df, list(
    before = function(d) dplyr::mutate(d, z = is.nan(x / x), y = x * th),
    earlier = function(d) dplyr::mutate(d, y = (x - x) / (x - x), z = is.nan(y)),
    computed = function(d) dplyr::mutate(d, y = (x - x) / (x - x), y2 = y + 1, z = is.nan(y2))
  ))
  # no is.nan() in the call: native
  withr::local_options(cuplyr.fallback = "error")
  for (lazy in c(FALSE, TRUE)) {
    got <- collect(dplyr::mutate(tbl_gpu(nan_df, lazy = lazy), y = x * th, y2 = y + 1))
    expect_identical(names(got), c("x", "y", "y2"), info = paste("lazy =", lazy))
  }
})

test_that("other dots of a call naming is.nan() see a computed NaN like dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L), x = c(0, 1, 2), y = c(0, 1, 1))
  pipes <- list(
    function(d) dplyr::mutate(d,
      miss = is.na(x / y), nan = is.nan(x / y), big = x / y > 1, r0 = dplyr::coalesce(x / y, 0)
    ),
    function(d) dplyr::summarise(d, n_na = sum(is.na(x / y)), n_nan = sum(is.nan(x / y))),
    function(d) dplyr::summarise(dplyr::group_by(d, g),
      n_na = sum(is.na(x / y)), n_nan = sum(is.nan(x / y))
    ),
    function(d) dplyr::filter(d, !is.nan(x / y) | is.na(x / y))
  )
  for (p in pipes) {
    expect_same_both_modes(df, p)
  }
})

test_that("reducers over row_number() stay native in summarise()", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L), x = c(1, 2, 3))
  expect_native_both_modes(df, function(d) {
    dplyr::summarise(dplyr::group_by(d, g),
                     m = max(dplyr::row_number()), s = sum(dplyr::row_number()))
  })
})

test_that("na.omit() drops rows holding a NaN computed on the GPU", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(0, 1, 2, NA), y = c(0, 1, 1, 1))
  want <- stats::na.omit(dplyr::mutate(df, r = x / y))
  attr(want, "na.action") <- NULL
  for (lazy in c(FALSE, TRUE)) {
    got <- collect(stats::na.omit(dplyr::mutate(tbl_gpu(df, lazy = lazy), r = x / y)))
    expect_equal(got, want, info = paste("lazy =", lazy))
    expect_equal(nrow(got), 2L)
  }
})
