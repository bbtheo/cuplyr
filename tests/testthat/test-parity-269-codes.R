# #269 acceptance tests: the factor-code remap is bounds-checked.
#
# gpu_remap_codes() (inst/binding/src/ops_bind.cpp) turns each 1-based factor
# code into a new code through a lookup (`map`, one entry per old level). It
# must not read outside that lookup whatever the codes and the map are: an
# empty map gives an all-NA column, and a code outside [1, length(map)] (0,
# negative, or past the levels of a malformed factor) gives NA, as does a null
# code or an NA entry of the map.
#
# A factor whose codes exceed its levels is malformed R input (R's
# `as.character()` and print() stop with "malformed factor"; vctrs' factor cast
# reads its level map without a bounds check, so dplyr has no defined result
# to compare with). cuplyr uploads it as it is; collect() already gives NA for
# a code outside the levels, and the remap must do the same.
#
# Cases here can fault the GPU context on a build without the fix, so this file
# holds only them and ends with a check that the session still works.

p269c_codes <- function(res) {
  as.integer(unclass(collect(res)$f))
}

test_that("a malformed factor uploads, and collect() gives NA for the code past its levels", {
  skip_if_no_gpu()
  bad <- structure(c(1L, 7L, NA, 2L), levels = c("a", "b"), class = "factor")
  for (lazy in c(FALSE, TRUE)) {
    out <- collect(tbl_gpu(tibble::tibble(f = bad), lazy = lazy))$f
    expect_identical(out, factor(c("a", NA, NA, "b"), levels = c("a", "b")))
  }
})

test_that("an empty map gives an all-NA column (NA codes, valid-looking codes, no rows)", {
  skip_if_no_gpu()
  all_na <- tbl_gpu(tibble::tibble(f = factor(c(NA, NA, NA))))
  expect_identical(p269c_codes(remap_factor_column(all_na, "f", character(), "a")),
                   rep(NA_integer_, 3))

  no_levels <- structure(c(1L, 2L, NA, 1L), levels = character(), class = "factor")
  g <- tbl_gpu(tibble::tibble(f = no_levels))
  expect_identical(p269c_codes(remap_factor_column(g, "f", character(), c("a", "b"))),
                   rep(NA_integer_, 4))

  empty <- tbl_gpu(tibble::tibble(f = factor()))
  expect_identical(p269c_codes(remap_factor_column(empty, "f", character(), "a")),
                   integer())
})

test_that("codes outside [1, length(map)] give NA; NA map entries give NA", {
  skip_if_no_gpu()
  bad <- structure(c(1L, 7L, NA, 0L, -3L, 2L, .Machine$integer.max),
                   levels = c("a", "b"), class = "factor")
  g <- tbl_gpu(tibble::tibble(f = bad, x = seq_along(bad)))
  res <- remap_factor_column(g, "f", c("a", "b"), c("b", "a"))
  expect_identical(p269c_codes(res), c(2L, NA, NA, NA, NA, 1L, NA))
  # the other columns are untouched
  expect_identical(collect(res)$x, seq_along(bad))

  # a map with an NA entry (an old level missing from the target)
  three <- factor(c("a", "b", "c", NA, "c"), levels = c("a", "b", "c"))
  g3 <- tbl_gpu(tibble::tibble(f = three))
  expect_identical(p269c_codes(remap_factor_column(g3, "f", c("a", "b", "c"), c("c", "a"))),
                   c(2L, NA, 1L, NA, 1L))
})

test_that("bind_rows() and union_all() map a code past the levels to NA", {
  skip_if_no_gpu()
  bad <- tibble::tibble(f = structure(c(1L, 7L, NA, 2L), levels = c("a", "b"), class = "factor"))
  z <- tibble::tibble(f = factor("z"))
  expected <- factor(c("a", NA, NA, "b", "z"), levels = c("a", "b", "z"))
  withr::local_options(list(cuplyr.fallback = "error"))
  for (lazy in c(FALSE, TRUE)) {
    gb <- tbl_gpu(bad, lazy = lazy)
    gz <- tbl_gpu(z, lazy = lazy)
    expect_identical(collect(bind_rows(gb, gz))$f, expected, info = paste("lazy =", lazy))
    expect_identical(collect(dplyr::union_all(gb, gz))$f, expected, info = paste("lazy =", lazy))
  }
})

test_that("group_trim() maps a code outside the levels to NA and keeps the valid ones", {
  skip_if_no_gpu()
  # group_trim() builds its own map from the codes it sees (R/group-by.R); a
  # code outside the levels must neither relabel valid rows nor add a level.
  cases <- list(
    list(codes = c(0L, 1L, 2L, 7L, -3L, NA), levels = c("a", "b"),
         f = factor(c(NA, "a", "b", NA, NA, NA), levels = c("a", "b")), groups = 3L),
    list(codes = c(1L, 7L, NA, 2L), levels = c("a", "b"),
         f = factor(c("a", NA, NA, "b"), levels = c("a", "b")), groups = 3L),
    list(codes = c(3L, 9L, NA, 3L), levels = c("a", "b", "c"),
         f = factor(c("c", NA, NA, "c"), levels = "c"), groups = 2L)
  )
  for (k in seq_along(cases)) {
    cs <- cases[[k]]
    df <- tibble::tibble(f = structure(cs$codes, levels = cs$levels, class = "factor"),
                         x = seq_along(cs$codes))
    for (lazy in c(FALSE, TRUE)) {
      for (drop in c(TRUE, FALSE)) {
        res <- group_trim(group_by(tbl_gpu(df, lazy = lazy), f, .drop = drop))
        info <- sprintf("case %d, lazy = %s, .drop = %s", k, lazy, drop)
        expect_identical(collect(ungroup(res))$f, cs$f, info = info)
        expect_identical(dplyr::n_groups(res), cs$groups, info = info)
      }
    }
  }
})

test_that("the GPU session still works after the remaps above", {
  skip_if_no_gpu()
  expect_equal(collect(tbl_gpu(data.frame(x = 1:3)))$x, 1:3)
})
