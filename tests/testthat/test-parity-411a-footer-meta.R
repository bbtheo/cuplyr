# #411: the factor levels and time zones of a footer, looked up for all columns at once.

fm_info <- function(names, types, kv) list(names = names, types = types, kv = kv)

test_that("factor levels and zones go to the columns whose keys the footer has", {
  skip_if_no_gpu()
  lv <- function(...) parquet_encode_netstrings(c(...))
  info <- fm_info(
    c("i", "f", "s", "o", "dup", "junk", "t1", "t2", "t3", "t4", "d"),
    c("INT32", rep("STRING", 5L), rep("TIMESTAMP_MICROSECONDS", 3L), "TIMESTAMP_NANOSECONDS", "TIMESTAMP_DAYS"),
    c(cuplyr.tz.t2 = "na", cuplyr.levels.o = lv("lo", "hi"), cuplyr.levels.f = lv("b", "a", "z"),
      cuplyr.levels.i = lv("x"), cuplyr.ordered.o = "true", cuplyr.levels.dup = lv("x", "x"),
      cuplyr.levels.junk = "nonsense", cuplyr.tz.t1 = "z:Europe/Helsinki", cuplyr.tz.t3 = "nonsense",
      cuplyr.tz.d = "z:Asia/Tokyo", cuplyr.levels.gone = lv("x"))
  )
  meta <- parquet_footer_meta(info)
  expect_identical(meta$levels, list(f = c("b", "a", "z"), o = structure(c("lo", "hi"), ordered = TRUE)))
  expect_identical(meta$tz, list(t1 = "Europe/Helsinki", t2 = NA_character_, t3 = "UTC", t4 = "UTC"))

  s <- parquet_schema_for(c("t2", "o", "s", "t1", "i"), info, meta)
  expect_identical(s$types, c("TIMESTAMP_MICROSECONDS", "DICTIONARY32", "STRING", "TIMESTAMP_MICROSECONDS", "INT32"))
  expect_identical(s$factor_levels, list(o = structure(c("lo", "hi"), ordered = TRUE)))
  expect_identical(s$tz, c(t2 = NA, t1 = "Europe/Helsinki"))
})

test_that("keys that fit no column say nothing, and files with and without them compare equal", {
  skip_if_no_gpu()
  none <- list(levels = list(), tz = list())
  types <- c("INT32", "STRING")
  expect_identical(parquet_footer_meta(fm_info(c("a", "b"), types, character())), none)
  expect_identical(parquet_footer_meta(fm_info(c("a", "b"), types, c(cuplyr.levels.b = "nonsense"))), none)
  # (no text column at all, and the key of a blank name)
  expect_identical(parquet_footer_meta(fm_info("a", "INT32", c(cuplyr.levels. = "1:x"))), none)
})

test_that("files that say the same share one entry of an open, whatever comes between them", {
  skip_if_no_gpu()
  dir <- withr::local_tempdir()
  put <- function(name, x) {
    f <- file.path(dir, paste0(name, ".parquet"))
    write_parquet_gpu(tbl_gpu(x), f)
    f
  }
  lv <- function(...) factor(c("a", "b"), levels = c("a", "b", ...))
  a <- put("a", data.frame(x = lv()))
  a2 <- put("a2", data.frame(x = lv()[c(2L, 1L, 1L)]))  # (other rows, same columns and levels)
  b <- put("b", data.frame(x = lv("c")))
  d <- put("d", data.frame(y = lv()))
  nested <- normalizePath(pq_fixture("arrow_nested.parquet"))  # (one the walk leaves to libcudf)
  out <- gpu_parquet_open(c(a, b, nested, a2, d, nested, b, a))
  expect_identical(out$fail, 0L)
  # a file libcudf opened has an entry of its own
  expect_identical(out$which, c(1L, 2L, 3L, 1L, 4L, 5L, 2L, 1L))
  expect_length(out$infos, 5L)
  expect_identical(out$nrow, c(2, 2, 3, 3, 2, 3, 2, 2))
  expect_identical(lapply(out$infos[c(1L, 2L, 4L)], `[[`, "names"), list("x", "x", "y"))
  expect_false(identical(out$infos[[1L]]$kv, out$infos[[2L]]$kv))
  # the error names the first file that differs, also when others before it share an entry
  err <- expect_error(read_parquet_gpu(c(a, a2, a, b, d), lazy = TRUE), class = "cuplyr_error_parquet_schema_mismatch")
  expect_match(conditionMessage(err), "b.parquet", fixed = TRUE)
})
