# The internal footer-layout hook marks the names and key-values it reads from
# a footer as UTF-8 (parquet strings are UTF-8).

test_that("parquet_footer_layout() marks footer strings as UTF-8", {
  skip_if_no_gpu()
  nm <- "café"
  df <- tibble::tibble(!!nm := factor(c("a", "b")), x = 1:2)
  path <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(df), path)
  lay <- parquet_footer_layout(path)

  expect_identical(lay$schema$name, c(nm, "x"))
  expect_identical(Encoding(lay$schema$name[[1]]), "UTF-8")
  expect_identical(Encoding(lay$chunks$column[lay$chunks$column != "x"]), "UTF-8")
  key <- paste0("cuplyr.levels.", nm)
  expect_true(key %in% names(lay$kv))
  expect_identical(Encoding(names(lay$kv)[names(lay$kv) == key]), "UTF-8")
})
