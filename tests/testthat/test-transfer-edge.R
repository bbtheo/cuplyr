# Uploads and collects of zero-row and zero-column data, for every column type.

zero_row_columns <- list(
  numeric = numeric(0),
  integer = integer(0),
  character = character(0),
  logical = logical(0),
  Date = as.Date(character(0)),
  POSIXct = as.POSIXct(character(0), tz = "UTC"),
  factor = factor(character(0), levels = c("a", "b", "c"))
)

test_that("zero-row columns of every type round-trip and filter", {
  skip_if_no_gpu()
  for (type in names(zero_row_columns)) {
    x <- zero_row_columns[[type]]
    gpu_df <- tbl_gpu(data.frame(x = x))
    expect_valid_tbl_gpu(gpu_df)
    expect_equal(dim(gpu_df), c(0L, 1L), info = type)

    result <- collect(gpu_df)
    expect_equal(nrow(result), 0, info = type)
    expect_identical(typeof(result$x), typeof(x), info = type)
    expect_identical(class(result$x), class(x), info = type)
    expect_identical(levels(result$x), levels(x), info = type)

    filtered <- if (type %in% c("numeric", "integer")) {
      dplyr::filter(gpu_df, x > 0L)
    } else {
      dplyr::filter(gpu_df, TRUE)
    }
    expect_equal(nrow(collect(filtered)), 0, info = type)
  }
})

test_that("zero-row table with all supported types round-trips together", {
  skip_if_no_gpu()
  df <- as.data.frame(zero_row_columns)
  gpu_df <- tbl_gpu(df)
  expect_valid_tbl_gpu(gpu_df)
  expect_equal(dim(gpu_df), c(0L, 7L))

  result <- collect(gpu_df)
  expect_equal(dim(result), c(0L, 7L))
  expect_equal(names(result), names(df))

  # print() reads the table through gpu_head()
  expect_no_error(print(gpu_df))
  expect_equal(nrow(collect(dplyr::filter(gpu_df, numeric > 0))), 0)
})

test_that("tbl_gpu() handles a zero-column data frame", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(data.frame())
  expect_valid_tbl_gpu(gpu_df)
  expect_equal(dim(gpu_df), c(0L, 0L))
  expect_equal(dim(collect(gpu_df)), c(0L, 0L))
})
