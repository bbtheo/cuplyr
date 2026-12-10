# #77: the preview of print(), format() and glimpse() writes counts with
# pillar's thousands mark and names columns as collect() names them.

test_that("a parquet preview of 100,000 rows uses pillar's thousands mark", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = as.double(seq_len(100000L)), b = rep(1:4, length.out = 100000L))
  path <- pq_write(df, row_group_size = 1000L)
  lz <- dplyr::select(read_parquet_gpu(path, lazy = TRUE), a, b)
  out <- format(lz)
  expect_true(any(grepl("100,000", out[1L], fixed = TRUE)), info = out[1L])
  expect_false(any(grepl("1e+05", out, fixed = TRUE)))
  g <- utils::capture.output(dplyr::glimpse(lz))
  expect_true("Rows: 100,000" %in% g)
  withr::with_options(list(OutDec = ","), {
    expect_true("Rows: 100.000" %in% utils::capture.output(dplyr::glimpse(lz)))
    expect_match(format(lz)[1L], "100.000", fixed = TRUE)
  })
})

test_that("a column with an NA name previews as collect() names it", {
  skip_if_no_gpu()
  df <- data.frame(a = 1.5, b = 2)
  names(df) <- c(NA, "b")
  x <- tbl_gpu(df, lazy = FALSE)
  want <- utils::capture.output(dplyr::glimpse(tibble::as_tibble(collect(x), .name_repair = "minimal")))
  expect_identical(utils::capture.output(dplyr::glimpse(x)), want)
  expect_false(any(grepl("`NA`", utils::capture.output(print(x)), fixed = TRUE)))
})
