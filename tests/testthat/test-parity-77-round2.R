# #77 round 2 (cuplyr's own checks, beside the PM's acceptance files): the group
# count of a `.drop = FALSE` table is the group data's row count without its
# row indices, and the thousands mark reaches a parquet preview.

test_that("count_groups() of a .drop = FALSE table is nrow(compute_group_data())", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    f = factor(c("a", NA, "b", "a", "b", NA), levels = c("a", "b", "c", "d")),
    g = factor(c("u", "v", "u", NA, "v", "u"), levels = c("v", "u", "w")),
    s = c("p", "q", "p", "q", NA, "p"),
    x = 1:6
  )
  # the unused-level table, an all-NA key, a non-factor key beside a factor
  # one, two factor keys, a key only some of whose rows are NA, an empty table
  cases <- list(
    f = "f", g = "g", fs = c("f", "s"), sf = c("s", "f"), fg = c("f", "g"),
    fgs = c("f", "g", "s")
  )
  for (nm in names(cases)) {
    x <- dplyr::group_by(tbl_gpu(df, lazy = FALSE), !!!rlang::syms(cases[[nm]]), .drop = FALSE)
    expect_identical(count_groups(x), nrow(compute_group_data(x)), info = nm)
    expect_identical(count_groups(dplyr::filter(x, x > 100L)),
                     nrow(compute_group_data(dplyr::filter(x, x > 100L))), info = paste(nm, "empty"))
  }
  # a lazy table counts the same
  lz <- dplyr::group_by(dplyr::mutate(tbl_gpu(df, lazy = TRUE), y = x + 1L), f, g, .drop = FALSE)
  expect_identical(count_groups(lz), nrow(dplyr::group_data(dplyr::group_by(df, f, g, .drop = FALSE))))
})

test_that("count_groups() of a .drop = FALSE table downloads group keys, never row indices", {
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
  expect_identical(count_groups(x), 3L)
  expect_identical(info_calls, 0L)
})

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
