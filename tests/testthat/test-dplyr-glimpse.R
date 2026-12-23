# glimpse() of a tbl_gpu (R/glimpse.R) reads a bounded preview and doesn't copy
# pillar's formatting, so these tests pin its structure (row and column counts,
# grouping, names, types) and that no full gpu_collect() ever runs.

glimpse_df <- function() {
  tibble::tibble(
    g = c(1, 1, 2),
    x = c(10L, 20L, 30L),
    y = c(1.5, 2.5, 3.5),
    s = c("a", "b", "c")
  )
}

glimpse_lines <- function(x) capture.output(dplyr::glimpse(x))

test_that("glimpse() prints Rows/Columns and returns its input invisibly", {
  skip_if_no_gpu()
  gt <- tbl_gpu(glimpse_df())
  out <- capture.output(result <- dplyr::glimpse(gt))
  expect_true("Rows: 3" %in% out)
  expect_true("Columns: 4" %in% out)
  expect_identical(result, gt)
})

test_that("glimpse() prints every column name, its type (as dplyr labels it) and its values", {
  skip_if_no_gpu()
  out <- glimpse_lines(tbl_gpu(glimpse_df()))
  for (line in c("g\\s+<dbl>", "x\\s+<int>", "y\\s+<dbl>", "s\\s+<chr>.*\"a\".*\"b\".*\"c\"")) {
    expect_length(grep(paste0("^\\$ ", line), out), 1L)
  }
})

test_that("glimpse() prints a Groups line for a grouped table only", {
  skip_if_no_gpu()
  gt <- tbl_gpu(glimpse_df())
  expect_true("Groups: g [2]" %in% glimpse_lines(dplyr::group_by(gt, g)))
  expect_false(any(grepl("^Groups:", glimpse_lines(gt))))
})

test_that("glimpse() materializes pending lazy ops before reporting counts", {
  skip_if_no_gpu()
  out <- glimpse_lines(dplyr::filter(tbl_gpu(glimpse_df(), lazy = TRUE), g == 1))
  expect_true("Rows: 2" %in% out)
  expect_true("Columns: 4" %in% out)
})

test_that("glimpse() never triggers a fallback notification", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  gt <- tbl_gpu(glimpse_df())

  expect_no_error(capture.output(dplyr::glimpse(gt)))
})

test_that("glimpse() never calls gpu_collect() (no full-table collect)", {
  skip_if_no_gpu()
  gt <- tbl_gpu(glimpse_df())

  testthat::local_mocked_bindings(
    gpu_collect = function(...) stop("gpu_collect() should never be called by glimpse()"),
    .package = "cuplyr"
  )

  expect_no_error(capture.output(dplyr::glimpse(gt)))

  # Sanity check the mock is actually wired up: collect() SHOULD hit it.
  expect_error(collect(gt), "gpu_collect\\(\\) should never be called")
})

test_that("glimpse() stays fast on a large lazy table (no full materialize of preview data)", {
  skip_timing_under_check()
  skip_if_no_gpu()
  big <- tbl_gpu(data.frame(x = seq_len(2e6)))
  lazy_big <- as_lazy(big) |> dplyr::filter(x > 10)

  elapsed <- system.time(capture.output(dplyr::glimpse(lazy_big)))["elapsed"]

  expect_lt(unname(elapsed), 5)
})
