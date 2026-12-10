# #77: the group count (n_groups(), the print header, glimpse()) and the group
# data of a table whose `.drop` is not TRUE are dplyr's for the same tibble,
# and counting them downloads group keys, never row indices.

# n_groups(), nrow(group_data()) and group_keys() of `gpu` equal dplyr's of `tib`.
p77gd_expect_groups <- function(gpu, tib, label) {
  want <- dplyr::n_groups(tib)
  expect_identical(dplyr::n_groups(gpu), want, info = label)
  expect_identical(nrow(dplyr::group_data(gpu)), want, info = label)
  expect_equal(as.data.frame(dplyr::group_keys(gpu)), as.data.frame(dplyr::group_keys(tib)),
               ignore_attr = TRUE, info = label)
}

test_that("a `.drop = FALSE` or `.drop = NA` table has dplyr's groups, empty tables included", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    f = factor(c("a", NA, "b", "a", "b", NA), levels = c("a", "b", "c", "d")),
    g = factor(c("u", "v", "u", NA, "v", "u"), levels = c("v", "u", "w")),
    s = c("p", "q", "p", "q", NA, "p"),
    x = 1:6
  )
  # the unused-level table, a non-factor key beside a factor one, two factor
  # keys, a key only some of whose rows are NA
  cases <- list(
    f = "f", g = "g", fs = c("f", "s"), sf = c("s", "f"), fg = c("f", "g"),
    fgs = c("f", "g", "s")
  )
  for (drop in c(FALSE, NA)) {
    for (nm in names(cases)) {
      keys <- rlang::syms(cases[[nm]])
      label <- paste(nm, ".drop =", drop)
      gpu <- dplyr::group_by(tbl_gpu(df, lazy = FALSE), !!!keys, .drop = drop)
      tib <- dplyr::group_by(df, !!!keys, .drop = drop)
      p77gd_expect_groups(gpu, tib, label)
      # grouped after a filter to zero rows: no fixed keys, so the count comes
      # from the (empty) observed keys and the level expansion
      empty <- dplyr::group_by(dplyr::filter(tbl_gpu(df, lazy = FALSE), x > 100L), !!!keys, .drop = drop)
      expect_null(fixed_keys_of(empty))
      p77gd_expect_groups(empty, dplyr::group_by(dplyr::filter(df, x > 100L), !!!keys, .drop = drop),
                          paste(label, "empty"))
      # filtered to zero rows while grouped: dplyr keeps every group (for
      # `.drop = NA` too, which cuplyr's row slices don't do yet: not a count
      # question, so only FALSE here)
      if (isFALSE(drop)) {
        p77gd_expect_groups(dplyr::filter(gpu, x > 100L), dplyr::filter(tib, x > 100L),
                            paste(label, "filtered empty"))
      }
      # `.preserve = TRUE` keeps the groups of group_data(), unused levels too
      p77gd_expect_groups(dplyr::filter(gpu, x > 4L, .preserve = TRUE),
                          dplyr::filter(tib, x > 4L, .preserve = TRUE),
                          paste(label, "filter .preserve"))
      p77gd_expect_groups(dplyr::slice(gpu, 2L, .preserve = TRUE),
                          dplyr::slice(tib, 2L, .preserve = TRUE),
                          paste(label, "slice .preserve"))
    }
  }
  # a lazy table counts the same
  for (drop in c(FALSE, NA)) {
    lz <- dplyr::group_by(dplyr::mutate(tbl_gpu(df, lazy = TRUE), y = x + 1L), f, g, .drop = drop)
    expect_true(has_pending_ops(lz))
    expect_identical(dplyr::n_groups(lz),
                     dplyr::n_groups(dplyr::group_by(dplyr::mutate(df, y = x + 1L), f, g, .drop = drop)),
                     info = paste("lazy .drop =", drop))
  }
})

test_that("counting the groups of a .drop = FALSE table downloads group keys, never row indices", {
  skip_if_no_gpu()
  n <- 5000L
  big <- tibble::tibble(f = factor(rep(c("a", "b"), n / 2), levels = c("a", "b", "c")), x = seq_len(n))
  x <- dplyr::group_by(tbl_gpu(big, lazy = FALSE), f, .drop = FALSE)
  info_calls <- 0L
  real <- cuplyr:::gpu_group_info
  testthat::local_mocked_bindings(
    gpu_group_info = function(...) {
      info_calls <<- info_calls + 1L
      real(...)
    },
    .package = "cuplyr"
  )
  expect_identical(dplyr::n_groups(x), dplyr::n_groups(dplyr::group_by(big, f, .drop = FALSE)))
  expect_identical(info_calls, 0L)
})
