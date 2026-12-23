# F50: factor conversions on the GPU.
#
# as.character(f) decodes the codes to their labels (a STRING column), and
# as.integer(f) / as.numeric(f) are the codes themselves, as in base R. The
# results are not factors, so everything downstream that works on strings or
# numbers works on them natively.

# ---------------------------------------------------------------------------
# as.character()
# ---------------------------------------------------------------------------

test_that("F50: mutate(as.character(f)) decodes labels on the GPU", {
  skip_if_no_gpu()
  expect_dplyr_native(f50_df, function(d) dplyr::mutate(d, s2 = as.character(f), s3 = as.character(o)))
})

test_that("F50: as.character(f) overwriting the factor column gives a character column", {
  skip_if_no_gpu()
  expect_dplyr_native(f50_df, function(d) dplyr::mutate(d, f = as.character(f)))
  # and a later verb sees a plain string column
  expect_dplyr_native(f50_df, function(d) dplyr::filter(dplyr::mutate(d, f = as.character(f)), f == "1" | nchar(f) > 1))
})

test_that("F50: string operations on as.character(f) run on the GPU", {
  skip_if_no_gpu()
  expect_dplyr_native(f50_df, function(d) dplyr::mutate(d,
    u = toupper(as.character(o)),
    n = nchar(as.character(f)),
    p = paste0(as.character(f), "_x")
  ))
  expect_dplyr_native(f50_df, function(d) dplyr::filter(d, as.character(f) == s))
  expect_dplyr_native(f50_df, function(d) dplyr::filter(d, nchar(as.character(f)) > 1))
  expect_dplyr_native(f50_df, function(d) dplyr::mutate(d, y = dplyr::if_else(as.character(f) == "10", "ten", "not")))
  expect_dplyr_native(f50_df, function(d) dplyr::mutate(d, y = dplyr::coalesce(as.character(f), "none")))
})

test_that("F50: as.character(f) inside summarise() aggregates on the GPU", {
  skip_if_no_gpu()
  expect_dplyr_native(f50_df, function(d) dplyr::summarise(d, k = dplyr::n_distinct(as.character(f))))
  expect_dplyr_native(f50_df, function(d) {
    dplyr::summarise(dplyr::group_by(d, g), k = dplyr::n_distinct(as.character(o), na.rm = TRUE))
  }, arrange_by = "g")
})

test_that("F50: across(where(is.factor), as.character) runs on the GPU", {
  skip_if_no_gpu()
  expect_dplyr_native(f50_df, function(d) dplyr::mutate(d, dplyr::across(dplyr::where(is.factor), as.character)))
  expect_dplyr_native(f50_df, function(d) {
    dplyr::mutate(d, dplyr::across(c(f, o), ~ as.character(.x), .names = "{.col}_chr"))
  })
})

test_that("F50: as.character(f) handles empty-string, spaced and non-ASCII labels, NA codes and 0 rows", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    f = factor(c("", "a b", "été", NA, "a b"), levels = c("a b", "", "été", "zz")),
    x = 1:5
  )
  expect_dplyr_native(df, function(d) dplyr::mutate(d, s = as.character(f)))
  expect_dplyr_native(df[0, ], function(d) dplyr::mutate(d, s = as.character(f)))
  dfna <- tibble::tibble(f = factor(c(NA, NA), levels = c("a", "b")))
  expect_dplyr_native(dfna, function(d) dplyr::mutate(d, s = as.character(f)))
})

# ---------------------------------------------------------------------------
# as.integer() / as.numeric(): the codes
# ---------------------------------------------------------------------------

test_that("F50: as.integer(f) and as.numeric(f) are the codes, natively, with base R's types", {
  skip_if_no_gpu()
  expect_dplyr_native(f50_df, function(d) dplyr::mutate(d, i = as.integer(f), n = as.numeric(f), d2 = as.double(o)))
  expect_dplyr_native(f50_df, function(d) dplyr::filter(d, as.integer(f) >= 2L))
  expect_dplyr_native(f50_df, function(d) dplyr::summarise(dplyr::group_by(d, g), m = max(as.integer(o), na.rm = TRUE)),
              arrange_by = "g")
})
