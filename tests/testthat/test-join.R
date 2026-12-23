# Joins compared with dplyr, row order included: full_join() keeps the left
# rows' order and appends the right-only rows, right_join() keeps the matched
# rows in x's order and appends the unmatched y rows.

join_fns <- list(
  left_join = dplyr::left_join, inner_join = dplyr::inner_join,
  full_join = dplyr::full_join, right_join = dplyr::right_join
)
id_x <- data.frame(id = c(1, 2, 3), x = c(10, 20, 30))
id_y <- data.frame(id = c(2, 3, 4), y = c(200, 300, 400))
renamed_x <- data.frame(a = c(1, 2, 3), x = c(10, 20, 30))
renamed_y <- data.frame(b = c(2, 3, 4), y = c(200, 300, 400))

for (fn in names(join_fns)) {
  test_that(paste0(fn, "() basic case matches dplyr oracle"), {
    skip_if_no_gpu()
    expected <- expect_join_same(id_x, id_y, join_fns[[fn]], by = "id")
    expect_equal(names(expected), c("id", "x", "y"))
  })

  test_that(paste0(fn, "() works with multi-column keys"), {
    skip_if_no_gpu()
    left_df <- data.frame(k1 = c(1, 1, 2), k2 = c(10, 20, 10), x = c(5, 6, 7))
    right_df <- data.frame(k1 = c(1, 2, 2), k2 = c(10, 10, 30), y = c(50, 70, 80))
    expect_join_same(left_df, right_df, join_fns[[fn]], by = c("k1", "k2"))
  })

  test_that(paste0(fn, "() works with renamed keys"), {
    skip_if_no_gpu()
    expect_join_same(renamed_x, renamed_y, join_fns[[fn]], by = c("a" = "b"))
  })

  test_that(paste0(fn, "() applies suffixes on non-key name collisions"), {
    skip_if_no_gpu()
    left_df <- data.frame(id = c(1, 2, 3), val = c(10, 20, 30))
    right_df <- data.frame(id = c(2, 3, 4), val = c(200, 300, 400))
    expected <- expect_join_same(left_df, right_df, join_fns[[fn]], by = "id")
    expect_equal(names(expected), c("id", "val.x", "val.y"))
  })

  test_that(paste0(fn, "() with keep = TRUE retains both key columns"), {
    skip_if_no_gpu()
    expected <- expect_join_same(renamed_x, renamed_y, join_fns[[fn]],
                                 by = c("a" = "b"), keep = TRUE)
    expect_true(all(c("a", "b") %in% names(expected)))
  })

  test_that(paste0(fn, "() with empty inputs returns expected shape"), {
    skip_if_no_gpu()
    empty_x <- data.frame(id = numeric(0), x = numeric(0))
    empty_y <- data.frame(id = numeric(0), y = numeric(0))
    some_x <- data.frame(id = c(1, 2), x = c(10, 20))
    some_y <- data.frame(id = c(1, 2), y = c(10, 20))
    expect_join_same(empty_x, some_y, join_fns[[fn]], by = "id", info = "left empty")
    expect_join_same(some_x, empty_y, join_fns[[fn]], by = "id", info = "right empty")
  })
}

test_that("join results match dplyr in eager and lazy modes (edge cases)", {
  skip_if_no_gpu()

  # both dplyr and cuplyr warn about the many-to-many relationship
  # (test-dplyr-join-rows.R)
  left_df <- data.frame(k = c(1, 1, 2), x = c(10, 20, 30))
  right_df <- data.frame(k = c(1, 1, 2), y = c(100, 200, 300))
  suppressWarnings(expect_join_same(left_df, right_df, dplyr::inner_join, by = "k"))

  left_df <- data.frame(k = c(1, NA, 2), x = c(10, 20, 30))
  right_df <- data.frame(k = c(NA, 2, 3), y = c(100, 200, 300))
  expect_join_same(left_df, right_df, dplyr::left_join, by = "k")
})

test_that("eager join result has no pending lazy ops", {
  skip_if_no_gpu()
  out <- dplyr::left_join(tbl_gpu(id_x, lazy = FALSE), tbl_gpu(id_y, lazy = FALSE), by = "id")
  expect_null(out$lazy_ops)
  expect_false(has_pending_ops(out))
})

test_that("a join with one eager and one lazy side is lazy and matches dplyr", {
  skip_if_no_gpu()
  expected <- dplyr::left_join(id_x, id_y, by = "id")
  for (x_lazy in c(FALSE, TRUE)) {
    out <- dplyr::left_join(tbl_gpu(id_x, lazy = x_lazy), tbl_gpu(id_y, lazy = !x_lazy),
                            by = "id")
    expect_true(is_lazy(out), info = paste("x lazy:", x_lazy))
    expect_true(has_pending_ops(out), info = paste("x lazy:", x_lazy))
    expect_equal(as.data.frame(collect(out)), expected, info = paste("x lazy:", x_lazy))
  }
})
