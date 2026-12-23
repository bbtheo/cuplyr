# pick() inside a larger expression (`rowSums(pick(...))`) is a data frame of columns, which
# has no GPU representation: the whole call runs in dplyr (dots_need_fallback() in
# R/across.R). In group_by() and arrange() a pick() of columns is native.

test_that("pick() with an explicit column list, inside rowSums()", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn")

  df <- tibble::tibble(x = c(1, 2, 3), y = c(10, 20, 30))
  pipeline <- function(d) dplyr::mutate(d, total = rowSums(dplyr::pick(x, y)))

  expect_warning(result <- tbl_gpu(df) |> pipeline() |> collect(), "fell back to CPU evaluation")
  expect_equal(result, pipeline(df))
})

test_that("pick(everything()) excludes grouping columns", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn")

  df <- tibble::tibble(g = c(1, 1, 2), x = 1:3, y = 4:6)
  pipeline <- function(d) {
    dplyr::group_by(d, g) |> dplyr::mutate(total = rowSums(dplyr::pick(dplyr::everything())))
  }

  expect_warning(
    result <- tbl_gpu(df) |> pipeline() |> collect(),
    "fell back to CPU evaluation"
  )
  expect_equal(as.data.frame(result), as.data.frame(dplyr::ungroup(pipeline(df))))
})

test_that("pick() explicitly referencing a grouping column errors (matches real dplyr)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn")

  gt <- tbl_gpu(tibble::tibble(g = 1, x = 2)) |> dplyr::group_by(g)
  oracle <- tibble::tibble(g = 1, x = 2) |> dplyr::group_by(g)

  gpu_err <- tryCatch({
    dplyr::mutate(gt, total = rowSums(dplyr::pick(g, x)))
    NULL
  }, error = function(e) e)
  oracle_err <- tryCatch({
    dplyr::mutate(oracle, total = rowSums(dplyr::pick(g, x)))
    NULL
  }, error = function(e) e)

  expect_false(is.null(gpu_err))
  expect_false(is.null(oracle_err))
})

test_that("pick() with a tidyselect helper (starts_with)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn")

  df <- tibble::tibble(x1 = c(1, 2), x2 = c(3, 4), y = c(5, 6))
  pipeline <- function(d) dplyr::mutate(d, total = rowSums(dplyr::pick(dplyr::starts_with("x"))))

  expect_warning(result <- tbl_gpu(df) |> pipeline() |> collect(), "fell back to CPU evaluation")
  expect_equal(result, pipeline(df))
})

test_that("pick() with an empty match is a 0-column data frame (rowSums -> 0)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn")

  df <- tibble::tibble(x = c(1, 2, 3))
  pipeline <- function(d) {
    dplyr::mutate(d, total = rowSums(dplyr::pick(dplyr::starts_with("zzz"))))
  }

  expect_warning(result <- tbl_gpu(df) |> pipeline() |> collect(), "fell back to CPU evaluation")
  expect_equal(result, pipeline(df))
})

test_that("pick() used in summarise()", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn")

  df <- tibble::tibble(g = c(1, 1, 2), x = c(1, 2, 3), y = c(10, 20, 30))
  pipeline <- function(d) {
    dplyr::group_by(d, g) |> dplyr::summarise(total = sum(rowSums(dplyr::pick(x, y))))
  }

  expect_warning(
    result <- tbl_gpu(df) |> pipeline() |> collect(),
    "fell back to CPU evaluation"
  )
  expect_equal(
    dplyr::arrange(result, g),
    dplyr::arrange(tibble::as_tibble(dplyr::ungroup(pipeline(df))), g)
  )
})

# --- native pick() in group_by()/arrange(), and the `.by_group` arrange node ---

pne_df <- function() {
  tibble::tibble(
    g = c(1, NA, 2, 2),
    a = c(3L, 1L, 2L, 4L),
    b = c("x", "y", NA, "z")
  )
}

test_that("pick() symbols that aren't columns are resolved by dplyr", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  is_complete <- function(x) !anyNA(x)
  cols <- c("b", "a")
  # predicate symbol nested in a helper call
  expect_dplyr_both(pne_df(), function(d) dplyr::arrange(d, pick(c(is_complete, g))))
  expect_dplyr_both(pne_df(), function(d) dplyr::group_by(d, pick(-is_complete)))
  # external character vector (deprecated tidyselect usage)
  expect_dplyr_both(pne_df(), function(d) dplyr::arrange(d, pick(cols)))
  expect_dplyr_both(pne_df(), function(d) dplyr::group_by(d, pick(cols)))
})

test_that("pick() through a {{ }} wrapper checks the embedded expression", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  is_complete <- function(x) !anyNA(x)
  sort_by <- function(data, sel) dplyr::arrange(data, pick({{ sel }}))
  group_on <- function(data, sel) dplyr::group_by(data, pick({{ sel }}))
  expect_dplyr_both(pne_df(), function(d) sort_by(d, is_complete))
  expect_dplyr_both(pne_df(), function(d) group_on(d, is_complete))
  expect_dplyr_native(pne_df(), function(d) sort_by(d, c(b, a)))
  expect_dplyr_native(pne_df(), function(d) group_on(d, NULL))
})

test_that("constant pick() selections stay native", {
  skip_if_no_gpu()
  cols <- c("b", "a")
  expect_dplyr_native(pne_df(), function(d) dplyr::arrange(d, pick(!!cols)))
  expect_dplyr_native(pne_df(), function(d) dplyr::group_by(d, pick("a", 1)))
  expect_dplyr_native(pne_df(), function(d) dplyr::arrange(d, pick(g:a)))
})

test_that("arrange(pick(NULL), .by_group = TRUE) sorts by the groups natively", {
  skip_if_no_gpu()
  expect_dplyr_native(pne_df(), function(d) {
    dplyr::arrange(dplyr::group_by(d, b), pick(NULL), .by_group = TRUE)
  })
})

test_that("lazy .by_group arrange keeps the group column under a join and select", {
  skip_if_no_gpu()
  x <- tibble::tibble(g = c(2, 1, 2, 1), k = 1:4, v = c(10, 20, 30, 40))
  y <- tibble::tibble(k = 1:4, w = c("a", "b", "c", "d"))
  pipes <- list(
    # right side of the join
    function(x, y) {
      y |> dplyr::left_join(
        x |> dplyr::group_by(g) |> dplyr::arrange(.by_group = TRUE) |> dplyr::ungroup(),
        by = "k"
      ) |> dplyr::select(k, w, v)
    },
    # pick(NULL) node, inner join
    function(x, y) {
      x |> dplyr::group_by(g) |> dplyr::arrange(pick(NULL), .by_group = TRUE) |>
        dplyr::ungroup() |> dplyr::inner_join(y, by = "k") |> dplyr::select(w)
    }
  )
  for (f in pipes) {
    expected <- f(x, y)
    lazy <- f(tbl_gpu(x, lazy = TRUE), tbl_gpu(y, lazy = TRUE))
    expect_equal(tibble::as_tibble(dplyr::collect(lazy)), expected)
    expect_equal(tibble::as_tibble(dplyr::collect(dplyr::compute(lazy))), expected)
  }
})
