# #411 (items 3 and 4): the host writes new page headers, so what is wrong with the old ones has to be found
# before: a damaged header that libcudf refuses is the same error on every route, never rows.
#
# Every byte of the first three page headers of a text column (its dictionary, then data pages) is changed,
# with version 1 and version 2 data pages (a file of each: what a header can say depends on that, not on the codec). The byte that says a field's type gets every other type.
#
# Left out are numbers with which libcudf alone (the option at 0) breaks the GPU for the session or never comes
# back, some of them only after other damaged files, by what those left in memory: the page's kind, its two sizes,
# its numbers of values and rows, and the encodings and lengths of its levels. (test-parity-411b-host-pages.R has
# the first header's.) The same goes for a field's type byte with another distance to the field before it.
#
# On tools/test-serial.txt, because damage like this can cost the process its GPU.

# The bytes to change in the page header at `at`, a list of list(at, values), and where the page begins and ends.
pd_header <- function(b, at) {
  top <- ph_struct(b, at)
  sub <- intersect(c("5", "7", "8"), names(top$fields))
  inner <- ph_struct(b, top$fields[[sub]][["from"]])
  cases <- list()
  add <- function(at, values) cases[[length(cases) + 1L]] <<- list(at = at, values = setdiff(values, as.integer(b[at])))
  fields <- function(s, no_value) {
    for (id in names(s$fields)) {
      f <- s$fields[[id]]
      type_at <- f[["from"]] - 1
      add(type_at, as.integer(b[type_at]) %/% 16 * 16 + 0:15)
      if (id %in% no_value) next
      for (k in seq(f[["from"]], length.out = f[["to"]] - f[["from"]])) {
        add(k, c((as.integer(b[k]) + c(1, 2, 255)) %% 256, 0x00, 0xff))
      }
    }
    add(s$end - 1, c(0x15, 0x1c, 0xff))
  }
  fields(inner, c("1", switch(sub, `5` = c("3", "4"), `8` = c("3", "5", "6"))))
  fields(top, c("1", "2", "3", sub))
  size <- ph_varint(b, top$fields[["3"]][["from"]])[1] / 2
  list(cases = cases, from = top$end, to = top$end + size)
}

test_that("no change of a text page's header gives rows where libcudf refuses it", {
  skip_if_no_gpu()
  skip_if(startsWith(as.character(cuplyr_build_versions()[["libcudf"]]), "26.02"),
          "libcudf 26.02 takes indices for the lengths of strings and breaks the GPU")
  f <- withr::local_tempfile(fileext = ".parquet")
  for (name in c("arrow_layout_snappy", "arrow_layout_zstd_v2")) {
    b <- ph_bytes(name)
    at <- ph_varint(b, ph_places(b, 1, 4)[["dictionary_page_offset"]][["from"]])[1] / 2 + 1
    refused <- 0L
    for (page in 1:3) {
      h <- pd_header(b, at)
      for (case in h$cases) {
        for (value in case$values) {
          bad <- b
          bad[case$at] <- as.raw(value)
          writeBin(bad, f)
          want <- ph_answer(f, threads = 0)
          refused <- refused + is.null(want$data)
          for (mode in c("all", "rewrite")) {
            got <- ph_answer(f, mode)
            if (!identical(got, want)) expect_identical(got, want, info = paste(name, page, case$at, value, mode))
          }
        }
      }
      at <- h$to
    }
    expect_gt(refused, 250L)
  }
})

test_that("a field of the wrong type in a version 2 header is an error by the rule too", {
  skip_if_no_gpu()
  b <- ph_bytes("arrow_layout_zstd_v2")
  # the type of repetition_levels_byte_length, an i32
  expect_identical(b[9418L], as.raw(0x15))
  b[9418L] <- as.raw(0x14)
  f <- withr::local_tempfile(fileext = ".parquet")
  writeBin(b, f)
  for (mode in c("rule", "all", "rewrite")) {
    expect_identical(ph_data(f, mode), "cuplyr_error_parquet_invalid", info = mode)
  }
})

test_that("a page of nulls has a bit width that can be, or is an error", {
  skip_if_no_gpu()
  # The first data page of `f`, version 1 and uncompressed: the length of its levels, the levels (bit-packed runs
  # of up to 63 bytes, each after its header), the bit width of the indices, the indices.
  b <- ph_bytes("arrow_layout_none")
  at <- ph_varint(b, ph_places(b, 1, 5)[["data_page_offset"]][["from"]])[1] / 2 + 1
  page <- ph_struct(b, at)$end
  size <- sum(as.integer(b[page + 0:3]) * 256^(0:3))
  k <- page + 4
  while (k < page + 4 + size) {
    run <- as.integer(b[k])
    expect_identical(run %% 2L, 1L)
    b[k + seq_len(run %/% 2)] <- as.raw(0)
    k <- k + 1 + run %/% 2
  }
  f <- withr::local_tempfile(fileext = ".parquet")
  for (width in c(as.integer(b[k]), 0L, 32L, 33L, 64L, 255L)) {
    b[k] <- as.raw(width)
    writeBin(b, f)
    want <- ph_answer(f, threads = 0)
    if (width > 32L) expect_identical(want$class, "cuplyr_error_parquet_invalid", info = width)
    else expect_true(all(is.na(want$data$f[1:1000])), info = width)
    for (mode in c("all", "rewrite")) expect_identical(ph_answer(f, mode), want, info = paste(width, mode))
  }
})
