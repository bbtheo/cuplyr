# #414: files in which a BYTE_STREAM_SPLIT page seems to have no value and isn't right. The reader makes NA of such a
# page only when the page says so itself: a damaged one is an error, as before, and never NA for a value.

ed_read <- function(b, columns, threads) {
  f <- withr::local_tempfile(fileext = ".parquet")
  writeBin(b, f)
  ph_read(f, threads = threads, columns = columns)
}
# Where the definition levels of the first data page of a column chunk begin (1-based).
ed_levels <- function(b, rg, col, v2) {
  page <- ph_struct(b, ph_places(b, rg, col)$data_page_offset |> ed_value(b = b) + 1)
  page$end + if (v2) 0 else 4
}
ed_value <- function(place, b) {
  v <- ph_varint(b, place[["from"]])[1]
  if (v %% 2) -(v + 1) / 2 else v / 2
}

test_that("a page whose levels say there are values, and that has none, stays an error", {
  skip_if_no_gpu()
  # (26.02 decodes a page of this encoding without a look at its size, and can go on for ever on one of these)
  skip_if(numeric_version(cuplyr_build_versions()[["libcudf"]]) < "26.06", "this libcudf doesn't check such pages")
  for (name in c("split_empty_pages_v1_none", "split_empty_pages_v2_snappy", "split_empty_pages_v2_zstd")) {
    b <- ph_bytes(name)
    at <- ed_levels(b, 2L, 2L, v2 = grepl("_v2_", name))
    expect_identical(b[at + 1], as.raw(0), info = name)  # (the level of a run, or eight of them: missing)
    bad <- list(one = replace(b, at + 1, as.raw(1)))
    # a run that ends before the page does
    if (grepl("_v2_", name)) bad$short <- replace(b, at, as.raw(4))
    for (what in names(bad)) {
      for (threads in c(0, 4)) {
        got <- ed_read(bad[[what]], "f64", threads)
        expect_identical(got$class, "cuplyr_error_parquet_invalid", info = paste(name, what, threads))
      }
    }
    # (and the file as it was is read)
    got <- ed_read(b, "f64", 4)
    expect_identical(sum(is.na(got$data$f64)), 83L, info = name)
  }
})

test_that("a wrong null count in the footer makes no NA of a value", {
  skip_if_no_gpu()
  for (name in c("split_empty_pages_v1_snappy", "split_empty_pages_v2_zstd")) {
    b <- ph_bytes(name)
    want <- ed_read(b, "f64", 4)$data
    expect_identical(sum(is.na(want$f64)), 83L)
    n <- length(b)
    foot <- ph_struct(b, n - 7 - sum(as.integer(b[n - 7:4]) * 256^(0:3)))$fields
    null_count <- function(rg) {
      group <- ph_struct(b, ph_list(b, foot[["4"]][["from"]])$items[rg])$fields
      chunk <- ph_struct(b, ph_list(b, group[["1"]][["from"]])$items[2L])$fields
      meta <- ph_struct(b, chunk[["3"]][["from"]])$fields
      ph_struct(b, meta[["12"]][["from"]])$fields[["3"]]
    }
    expect_identical(ed_value(null_count(2), b), 60)
    expect_identical(ed_value(null_count(3), b), 2)
    for (threads in c(0, 4)) {
      # every value of a row group that has 58; a row group that has none
      for (to in list(c(3, 60), c(3, 0), c(2, 0), c(2, 59))) {
        got <- ed_read(ph_set(b, null_count(to[1]), to[2]), "f64", threads)
        info <- paste(name, threads, to[1], to[2])
        if (is.null(got$message)) expect_identical(got$data, want, info = info)
        else expect_identical(got$class, "cuplyr_error_parquet_invalid", info = info)
      }
      # (this one is right whatever the footer says)
      expect_identical(ed_read(ph_set(b, null_count(3), 60), "f64", threads)$data, want)
    }
  }
})
