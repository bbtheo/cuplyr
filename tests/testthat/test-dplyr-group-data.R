# Parity tests for the grouping metadata API (group_data()/group_keys()/
# group_rows()/group_indices()/group_size()/n_groups()), computed group_by()
# columns, tbl_nongroup_vars()/group_by_drop_default(), and the dplyr backend
# extension contract (dplyr_row_slice()/dplyr_col_modify()/dplyr_reconstruct(),
# 1-d `[`). See R/group-by.R for the row order, the .drop scope and the
# computed-group desugar.

# =============================================================================
# group_data()
# =============================================================================

# group_data() of `df` grouped by the dots, eager and lazy, against dplyr's.
expect_same_group_data <- function(df, ..., .drop = TRUE) {
  oracle <- dplyr::group_data(dplyr::group_by(df, ..., .drop = .drop))
  for (lazy in c(FALSE, TRUE)) {
    gt <- dplyr::group_by(tbl_gpu(df, lazy = lazy), ..., .drop = .drop)
    expect_equal(tibble::as_tibble(dplyr::group_data(gt)), oracle, ignore_attr = TRUE,
                 info = paste("lazy =", lazy))
  }
}

test_that("group_data() on an ungrouped table is one row holding every row", {
  skip_if_no_gpu()
  for (x in list(1:3, integer())) {
    for (lazy in c(FALSE, TRUE)) {
      gd <- dplyr::group_data(tbl_gpu(tibble::tibble(x = x), lazy = lazy))
      expect_s3_class(gd, "tbl_df")
      expect_equal(gd, tibble::new_tibble(list(.rows = vctrs::list_of(x)), nrow = 1L), info = paste("lazy =", lazy))
    }
  }
})

test_that("group_data() on a single-key grouped table matches dplyr (ascending, NA last)", {
  skip_if_no_gpu()
  expect_same_group_data(tibble::tibble(x = c(2, 1, 2, NA, 1), y = 1:5), x)
})

test_that("group_data() on a multi-key grouped table matches dplyr", {
  skip_if_no_gpu()
  expect_same_group_data(tibble::tibble(x = c(1, 1, 2, 2, 1), y = c("b", "a", "a", "b", "a"), v = 1:5), x, y)
})

test_that("group_data() shuffled-row input still assigns rows to the right group", {
  skip_if_no_gpu()
  set.seed(1)
  expect_same_group_data(tibble::tibble(g = sample(rep(1:5, each = 20)), x = rnorm(100)), g)
})

test_that(".drop = FALSE expands unobserved factor levels, .drop = TRUE (default) never does", {
  skip_if_no_gpu()
  f <- factor(c("a", "a", "b"), levels = c("a", "b", "c"))
  expect_same_group_data(tibble::tibble(f = f), f, .drop = FALSE)
  expect_same_group_data(tibble::tibble(f = f), f)
  # beside a key that is not a factor, that key is NA in the added groups
  expect_same_group_data(tibble::tibble(f = f, n = c(1, 2, 1)), f, n, .drop = FALSE)
  # two factor keys: the full cross product
  two <- tibble::tibble(f = factor(c("a", "b"), levels = c("a", "b", "c")), g = factor(c("x", "x"), levels = c("x", "y")))
  expect_same_group_data(two, f, g, .drop = FALSE)
})

# =============================================================================
# group_rows(), group_keys(), group_indices(), group_size(), n_groups()
# =============================================================================

test_that("group_rows() and group_keys() partition group_data()", {
  skip_if_no_gpu()
  gt <- tbl_gpu(data.frame(x = 1:2, y = 1:2)) |> dplyr::group_by(x, y)
  gd <- dplyr::group_data(gt)
  expect_equal(dplyr::group_keys(gt), gd[1:2], ignore_attr = TRUE)
  expect_equal(dplyr::group_rows(gt), gd[[3]])
})

test_that("group_keys(...)/group_indices(...) with extra args are defunct", {
  skip_if_no_gpu()
  gt <- tbl_gpu(tibble::tibble(x = 1, y = 2))
  expect_error(dplyr::group_keys(gt, x), "defunct")
  expect_error(dplyr::group_indices(gt, x), "defunct")
})

test_that("group_indices() returns expected per-row group ids", {
  skip_if_no_gpu()
  gt <- tbl_gpu(tibble::tibble(x = c("b", "a", "b")))
  expect_equal(dplyr::group_indices(gt), c(1, 1, 1))
  expect_equal(dplyr::group_indices(dplyr::group_by(gt, x)), c(2, 1, 2))
  empty <- tbl_gpu(data.frame(x = integer(), y = integer())) |> dplyr::group_by(x)
  expect_equal(dplyr::group_indices(empty), integer())
})

test_that("n_groups() and group_size() count the groups; an ungrouped table is one", {
  skip_if_no_gpu()
  gt <- tbl_gpu(tibble::tibble(x = rep(1:3, each = 10), y = rep(1:6, each = 5)))
  expect_equal(dplyr::n_groups(gt), 1L)
  expect_equal(dplyr::group_size(gt), 30)
  grouped <- dplyr::group_by(gt, x)
  expect_equal(dplyr::n_groups(grouped), 3L)
  expect_equal(dplyr::group_size(grouped), rep(10, 3))
  # .drop = FALSE counts a level without rows
  levels4 <- tbl_gpu(tibble::tibble(x = factor(1:3, levels = 1:4)))
  expect_equal(dplyr::n_groups(dplyr::group_by(levels4, x, .drop = FALSE)), 4)
})

test_that("the grouping metadata functions never trigger a fallback", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  gt <- tbl_gpu(tibble::tibble(g = c(1, 1, 2), x = 1:3)) |> dplyr::group_by(g)
  expect_no_error(dplyr::group_data(gt))
  expect_no_error(dplyr::group_keys(gt))
  expect_no_error(dplyr::group_rows(gt))
  expect_no_error(dplyr::group_indices(gt))
  expect_no_error(dplyr::group_size(gt))
  expect_no_error(dplyr::n_groups(gt))
})

# =============================================================================
# Computed group_by() columns
# =============================================================================

test_that("group_by() computes its named and unnamed expressions as dplyr does", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:5, y = c(10, 20, 30, 40, 50))
  pipelines <- list(
    `a new column` = function(d) dplyr::group_by(d, g = x %/% 2),
    `a copy of a column` = function(d) dplyr::group_by(d, g = x),
    `an overwritten column` = function(d) dplyr::group_by(d, x = x %/% 2),
    `a dot that reads an earlier one` = function(d) dplyr::group_by(d, g = x %/% 2, h = g * 10),
    `a column, then a computed one` = function(d) dplyr::group_by(d, y, g = x %/% 2),
    `a computed one, then a column` = function(d) dplyr::group_by(d, g = x %/% 2, y),
    `.add = TRUE` = function(d) dplyr::group_by(dplyr::group_by(d, x), g = y %/% 10, .add = TRUE)
  )
  # (the oracle compares the groups, the columns and the values)
  for (case in names(pipelines)) expect_same_as_dplyr(df, pipelines[[case]], info = case)
})

test_that("group_by() with no dots clears existing groups, or keeps them with .add = TRUE", {
  skip_if_no_gpu()
  gt <- tbl_gpu(mtcars) |> dplyr::group_by(cyl)
  expect_equal(dplyr::group_vars(dplyr::group_by(gt)), character(0))
  expect_equal(dplyr::group_vars(dplyr::group_by(gt, .add = TRUE)), "cyl")
})

test_that("tbl_nongroup_vars() excludes the grouping columns", {
  skip_if_no_gpu()
  gt <- tbl_gpu(mtcars) |> dplyr::group_by(cyl, gear)
  expect_equal(dplyr::tbl_nongroup_vars(gt), setdiff(names(mtcars), c("cyl", "gear")))
})

test_that("group_by_drop_default() reflects the most recent .drop=", {
  skip_if_no_gpu()
  gt <- tbl_gpu(mtcars)
  expect_true(dplyr::group_by_drop_default(gt))
  expect_false(dplyr::group_by_drop_default(dplyr::group_by(gt, cyl, .drop = FALSE)))
})

# =============================================================================
# Extension contract: dplyr_row_slice() / dplyr_col_modify() /
# dplyr_reconstruct() / 1-d `[`
# =============================================================================

test_that("dplyr_row_slice() takes positions, in their order, or a logical mask", {
  skip_if_no_gpu()
  df <- data.frame(x = c(10, 20, 30, 40, 50))
  gt <- tbl_gpu(df)
  expect_equal(collect(dplyr::dplyr_row_slice(gt, c(3L, 1L)))$x, c(30, 10))
  expect_equal(collect(dplyr::dplyr_row_slice(gt, df$x > 20))$x, c(30, 40, 50))
})

test_that("dplyr_row_slice() recomputes group_data() for the survivors (default .drop = TRUE)", {
  skip_if_no_gpu()
  gf <- dplyr::group_by(tbl_gpu(data.frame(g = c(1, 1, 2, 2, 3, 3))), g)
  expect_equal(dplyr::group_data(dplyr::dplyr_row_slice(gf, c(1L, 3L, 5L)))$.rows, vctrs::list_of(1L, 2L, 3L))
  expect_equal(dplyr::group_data(dplyr::dplyr_row_slice(gf, c(4L, 3L)))$.rows, vctrs::list_of(c(1L, 2L)))
})

test_that("dplyr_col_modify() can add, remove, replace and recycle columns", {
  skip_if_no_gpu()
  modified <- function(df, cols) as.list(collect(dplyr::dplyr_col_modify(tbl_gpu(df), cols)))
  df <- data.frame(x = 1, y = 2)
  expect_equal(modified(df, list(y = NULL)), list(x = 1))
  expect_equal(modified(df, list(y = 3)), list(x = 1, y = 3))
  expect_equal(modified(df, list(z = 3)), list(x = 1, y = 2, z = 3))
  expect_equal(modified(data.frame(x = 1:2), list(y = 1)), list(x = 1:2, y = c(1, 1)))
  expect_error(modified(data.frame(x = 1:4), list(y = 1:2)), class = "vctrs_error_recycle_incompatible_size")
  # nothing to modify: the input itself
  gt <- tbl_gpu(df)
  expect_identical(dplyr::dplyr_col_modify(gt, list()), gt)
})

test_that("dplyr_reconstruct() is the identity for an already-built tbl_gpu", {
  skip_if_no_gpu()
  gt <- tbl_gpu(data.frame(x = 1))
  expect_true(is_tbl_gpu(dplyr::dplyr_reconstruct(gt, dplyr::group_by(gt, x))))
})

test_that("`[.tbl_gpu` selects columns by position, name, negation, and logical mask", {
  skip_if_no_gpu()
  gt <- tbl_gpu(data.frame(g = 1:3, x = c(10, 20, 30), s = letters[1:3]))
  expect_equal(names(collect(gt[1])), "g")
  expect_equal(names(collect(gt["x"])), "x")
  expect_equal(names(collect(gt[-1])), c("x", "s"))
  expect_equal(names(collect(gt[c(TRUE, FALSE, TRUE)])), c("g", "s"))
})

test_that("`[.tbl_gpu` 2-d indexing and its error on an undefined column match tibble", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = 1:3, x = 1:3)
  gt <- tbl_gpu(df)
  expect_identical(tibble::as_tibble(collect(gt[1, 2])), df[1, 2])
  err <- expect_error(gt["nope"], class = "vctrs_error_subscript_oob")
  oracle <- tryCatch(df["nope"], error = function(e) e)
  expect_identical(conditionMessage(err), conditionMessage(oracle))
})

# =============================================================================
# Which of the group functions are native
# =============================================================================

test_that("group_map(), group_modify(), group_nest() and nest_by() fall back, group_split() does not", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn")
  ungrouped <- tbl_gpu(tibble::tibble(g = c(1, 1, 2), x = 1:3))
  gt <- dplyr::group_by(ungrouped, g)
  expect_no_warning(dplyr::group_split(gt))
  expect_warning(dplyr::group_map(gt, ~ sum(.x$x)), "fell back to CPU evaluation")
  expect_warning(dplyr::group_modify(gt, ~ dplyr::summarise(.x, s = sum(x))), "fell back to CPU evaluation")
  expect_warning(dplyr::group_nest(gt), "fell back to CPU evaluation")
  expect_warning(dplyr::nest_by(ungrouped, g), "fell back to CPU evaluation")
})

test_that("rowwise() and group_trim() are native", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  expect_true(is_tbl_gpu(dplyr::rowwise(tbl_gpu(tibble::tibble(x = 1:3)))))
  gt <- tbl_gpu(tibble::tibble(g = c(1, 1, 2, 2, 3), x = 1:5)) |>
    dplyr::group_by(g) |>
    dplyr::filter(g != 2)
  expect_equal(collect(dplyr::group_trim(gt)), dplyr::group_trim(collect(gt)), ignore_attr = TRUE)
})
