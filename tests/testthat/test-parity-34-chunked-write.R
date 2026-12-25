# #34: write_parquet_gpu() writes through libcudf's chunked writer, in slices of
# whole row groups, so the memory a write needs beyond the table is a small
# multiple of one slice instead of a multiple of the table. The row groups, row
# counts, statistics, schema and footer key-values are those of a single write
# (the pages of a string column can be cut at other rows).
#
# Internal hooks these tests rely on:
#   parquet_write_slice_bytes(bytes)  the slice budget (bytes of table data per
#       slice); no argument returns it, a positive number (Inf = one slice) sets
#       it and returns the previous value invisibly.
#   parquet_last_write(reset = FALSE) NULL before any write since the last reset,
#       else list(slices, slice_rows, row_group_rows, nrow, table_bytes).
#   parquet_footer_layout(path)       the parsed footer: num_rows, kv, schema,
#       row_groups, chunks (statistics as lowercase hex).

# --- helpers ---

# Write `x` (a data frame or a tbl_gpu) with slice budget `bytes`; the file is
# deleted with the calling frame. Returns list(path, write = parquet_last_write()).
cw_write <- function(x, bytes, ..., envir = parent.frame()) {
  path <- tempfile(fileext = ".parquet")
  withr::defer(unlink(path), envir = envir)
  old <- parquet_write_slice_bytes(bytes)
  on.exit(parquet_write_slice_bytes(old), add = TRUE)
  parquet_last_write(reset = TRUE)
  if (!is_tbl_gpu(x)) x <- tbl_gpu(x, lazy = FALSE)
  write_parquet_gpu(x, path, ...)
  list(path = path, write = parquet_last_write())
}

cw_read <- function(path, lazy = FALSE) {
  tibble::as_tibble(collect(read_parquet_gpu(path, lazy = lazy)))
}

# The layout fields a sliced write must keep. Byte sizes only when asked: the
# pages of a string column may be cut at other rows.
cw_layout <- function(path, bytes = FALSE) {
  lay <- parquet_footer_layout(path)
  keep <- c("row_group", "column", "codec", "num_values", "null_count",
            "min", "max", "min_value", "max_value")
  out <- list(
    num_rows = lay$num_rows,
    kv = lay$kv,
    schema = lay$schema,
    rg_rows = lay$row_groups$num_rows,
    chunks = lay$chunks[keep]
  )
  if (bytes) out$rg_bytes <- lay$row_groups$total_byte_size
  out
}

# Lowercase hex of an int32, little endian (parquet's plain encoding).
cw_hex_i32 <- function(v) {
  paste(as.character(writeBin(as.integer(v), raw(), size = 4L, endian = "little")), collapse = "")
}

# The lower and upper statistic of a chunk, current fields first.
cw_stat <- function(ch, which) {
  cur <- ch[[paste0(which, "_value")]]
  ifelse(is.na(cur), ch[[which]], cur)
}

cw_df <- function(n = 10007L, seed = 34L) {
  set.seed(seed)
  tibble::tibble(
    id = seq_len(n),
    i = sample(c(-5000:5000, NA), n, replace = TRUE),
    d = c(NaN, Inf, -Inf, NA, runif(n - 4L)),
    s = sample(c("a", "bb", "", "é", NA, strrep("x", 50)), n, replace = TRUE),
    l = sample(c(TRUE, FALSE, NA), n, replace = TRUE),
    dt = as.Date("2020-01-01") + sample(c(0:1000, NA), n, replace = TRUE),
    ts = as.POSIXct("2021-03-04 05:06:07", tz = "America/New_York") +
      sample(c(seq(0, 1e6, by = 0.25), NA), n, replace = TRUE),
    f = factor(sample(c("lo", "mid", "hi", NA), n, replace = TRUE),
               levels = c("lo", "mid", "hi", "unused")),
    o = factor(sample(c("lo", "hi"), n, replace = TRUE), levels = c("lo", "hi"), ordered = TRUE)
  )
}

# A table of fixed-width columns only (no strings, no factors).
cw_fixed_df <- function(n = 10007L, seed = 7L) {
  set.seed(seed)
  tibble::tibble(
    id = seq_len(n),
    i = sample(c(-5000:5000, NA), n, replace = TRUE),
    d = c(NA, runif(n - 1L)),
    l = sample(c(TRUE, FALSE, NA), n, replace = TRUE),
    dt = as.Date("2020-01-01") + sample(c(0:1000, NA), n, replace = TRUE)
  )
}

# --- slicing ---

test_that("a write is cut into slices of whole row groups", {
  skip_if_no_gpu()
  df <- cw_df()
  tiny <- cw_write(df, 1, row_group_size = 1000L)
  expect_identical(tiny$write$slices, 11L)
  expect_identical(tiny$write$slice_rows, 1000)
  expect_identical(tiny$write$row_group_rows, 1000)
  expect_identical(tiny$write$nrow, 10007)

  one <- cw_write(df, Inf, row_group_size = 1000L)
  expect_identical(one$write$slices, 1L)
  expect_identical(one$write$nrow, 10007)

  # the budget is bytes of table data: room for 3.5 row groups is 3 per slice
  per_row <- one$write$table_bytes / one$write$nrow
  expect_gt(per_row, 4 + 4 + 8 + 1 + 4 + 8 + 4 + 4)  # the fixed-width part alone
  mid <- cw_write(df, 3.5 * 1000 * per_row, row_group_size = 1000L)
  expect_identical(mid$write$slice_rows, 3000)
  expect_identical(mid$write$slices, 4L)
})

test_that("slices never split a row group of the default size", {
  skip_if_no_gpu()
  small <- cw_write(data.frame(x = 1:5000), 1)
  expect_identical(small$write$slices, 1L)
  expect_identical(small$write$row_group_rows, 1e6)
  expect_identical(cw_layout(small$path)$rg_rows, 5000)

  big <- cw_write(data.frame(x = seq_len(1500000L)), 1)
  expect_identical(big$write$slices, 2L)
  expect_identical(big$write$slice_rows, 1e6)
  expect_identical(cw_layout(big$path)$rg_rows, c(1e6, 5e5))
  expect_identical(cw_read(big$path)$x, seq_len(1500000L))
})

test_that("a row count that is a multiple of the row-group size leaves no empty group", {
  skip_if_no_gpu()
  df <- cw_fixed_df(10000L)
  w <- cw_write(df, 1, row_group_size = 1000L)
  expect_identical(w$write$slices, 10L)
  expect_identical(cw_layout(w$path)$rg_rows, rep(1000, 10))
  expect_identical(cw_read(w$path), df)
})

# libcudf closes a row group only at a whole page fragment (min(row_group_size,
# 5000) rows when row_group_size is given), so a full group has
# F * floor(row_group_size / F) rows, and the last group of a single write takes
# every remaining row that fits in row_group_size.
test_that("slices follow the row groups libcudf makes for any row-group size", {
  skip_if_no_gpu()
  big <- data.frame(x = seq_len(200000L), y = c(NA, seq_len(199999L)))
  for (rgs in c(4999L, 5000L, 7000L, 12345L, 65536L)) {
    sliced <- cw_write(big, 1, row_group_size = rgs)
    single <- cw_write(big, Inf, row_group_size = rgs)
    rows <- cw_layout(single$path)$rg_rows
    expect_gt(sliced$write$slices, 1L)
    expect_identical(cw_layout(sliced$path), cw_layout(single$path), info = paste("row_group_size", rgs))
    expect_identical(sliced$write$row_group_rows, max(rows), info = paste("row_group_size", rgs))
    expect_identical(cw_read(sliced$path), tibble::as_tibble(big), info = paste("row_group_size", rgs))
  }
  expect_identical(cw_layout(single$path)$rg_rows, c(65000, 65000, 65000, 5000))

  # several row groups per slice
  one <- cw_write(big, Inf, row_group_size = 65536L)
  per_row <- one$write$table_bytes / one$write$nrow
  mid <- cw_write(big, 2.5 * 65000 * per_row, row_group_size = 65536L)
  expect_identical(mid$write$slice_rows, 130000)
  expect_identical(mid$write$slices, 2L)
  expect_identical(cw_layout(mid$path), cw_layout(one$path))

  # the last group of a single write is longer than the others
  tail <- data.frame(x = seq_len(21000L), y = c(NA, seq_len(20999L)))
  single <- cw_write(tail, Inf, row_group_size = 7000L)
  expect_identical(cw_layout(single$path)$rg_rows, c(5000, 5000, 5000, 6000))
  for (bytes in c(1, 2.5 * 5000 * per_row)) {
    sliced <- cw_write(tail, bytes, row_group_size = 7000L)
    expect_gt(sliced$write$slices, 1L)
    expect_identical(cw_layout(sliced$path), cw_layout(single$path), info = paste("budget", bytes))
  }

  # the tail exactly at row_group_size: one group of 7000 at the end
  edge <- data.frame(x = seq_len(22000L), y = c(NA, seq_len(21999L)))
  single <- cw_write(edge, Inf, row_group_size = 7000L)
  expect_identical(cw_layout(single$path)$rg_rows, c(5000, 5000, 5000, 7000))
  sliced <- cw_write(edge, 1, row_group_size = 7000L)
  expect_identical(cw_layout(sliced$path), cw_layout(single$path))

  # long strings (pages of 512 KB are cut inside each 5000-row fragment)
  long <- data.frame(s = strrep("x", 400), i = seq_len(21000L))
  sliced <- cw_write(long, 1, row_group_size = 7000L)
  single <- cw_write(long, Inf, row_group_size = 7000L)
  expect_gt(sliced$write$slices, 1L)
  expect_identical(cw_layout(sliced$path), cw_layout(single$path))
})

test_that("a row group larger than the table is one slice", {
  skip_if_no_gpu()
  df <- cw_df(10007L)
  w <- cw_write(df, 1, row_group_size = 50000L)
  expect_identical(w$write$slices, 1L)
  expect_identical(cw_layout(w$path)$rg_rows, 10007)
  expect_identical(cw_read(w$path), df)
})

test_that("the slice budget is finite by default and can be set", {
  skip_if_no_gpu()
  b <- parquet_write_slice_bytes()
  expect_true(is.double(b) && length(b) == 1L && is.finite(b) && b > 0)
  expect_lte(b, 2^30)
  expect_gte(b, 2^24)
  old <- parquet_write_slice_bytes(123456)
  expect_identical(old, b)
  expect_identical(parquet_write_slice_bytes(), 123456)
  expect_identical(parquet_write_slice_bytes(b), 123456)
  expect_identical(parquet_write_slice_bytes(), b)
})

# --- the file is the file a single write gives ---

test_that("every type round-trips through a sliced write, eager and lazy read", {
  skip_if_no_gpu()
  df <- cw_df()
  w <- cw_write(df, 1, row_group_size = 1000L)
  expect_identical(w$write$slices, 11L)
  for (lazy in c(FALSE, TRUE)) {
    expect_identical(cw_read(w$path, lazy = lazy), df)
  }
  got <- collect(read_parquet_gpu(w$path, lazy = FALSE))
  expect_identical(levels(got$f), c("lo", "mid", "hi", "unused"))
  expect_true(is.ordered(got$o))
  expect_identical(attr(got$ts, "tzone"), "America/New_York")
})

test_that("a sliced write keeps the row groups, statistics, schema and key-values", {
  skip_if_no_gpu()
  df <- cw_df()
  sliced <- cw_write(df, 1, row_group_size = 1000L)
  single <- cw_write(df, Inf, row_group_size = 1000L)
  expect_identical(cw_layout(sliced$path), cw_layout(single$path))

  lay <- parquet_footer_layout(sliced$path)
  expect_identical(lay$num_rows, 10007)
  expect_identical(lay$row_groups$num_rows, c(rep(1000, 10), 7))
  expect_true(all(c("cuplyr.levels.f", "cuplyr.levels.o", "cuplyr.ordered.o", "cuplyr.tz.ts") %in%
                    names(lay$kv)))
  expect_identical(lay$schema$name, names(df))
  # a column with missing values is OPTIONAL (1), one without is REQUIRED (0),
  # as in a single write
  expect_identical(lay$schema$repetition[lay$schema$name == "i"], 1L)
  expect_identical(lay$schema$repetition[lay$schema$name == "id"], 0L)

  # the statistics are the data's, per row group
  rg <- (seq_len(nrow(df)) - 1L) %/% 1000L + 1L
  ci <- lay$chunks[lay$chunks$column == "i", ]
  ci <- ci[order(ci$row_group), ]
  expect_identical(ci$row_group, 1:11)
  expect_identical(ci$num_values, as.numeric(tabulate(rg)))
  expect_identical(ci$null_count, as.numeric(tapply(is.na(df$i), rg, sum)))
  expect_identical(cw_stat(ci, "min"),
                   unname(vapply(split(df$i, rg), function(v) cw_hex_i32(min(v, na.rm = TRUE)), "")))
  expect_identical(cw_stat(ci, "max"),
                   unname(vapply(split(df$i, rg), function(v) cw_hex_i32(max(v, na.rm = TRUE)), "")))
  cs <- lay$chunks[lay$chunks$column == "s", ]
  cs <- cs[order(cs$row_group), ]
  expect_identical(cs$null_count, as.numeric(tapply(is.na(df$s), rg, sum)))
})

# (Files are not compared byte for byte: libcudf's dictionary order is not
# deterministic, so two single writes of a column with a dictionary differ.)
test_that("a sliced write with the default row-group size keeps the layout", {
  skip_if_no_gpu()
  d <- cw_fixed_df(1500000L)
  sliced <- cw_write(d, 1)
  single <- cw_write(d, Inf)
  expect_identical(sliced$write$slices, 2L)
  expect_identical(single$write$slices, 1L)
  expect_identical(cw_layout(sliced$path), cw_layout(single$path))
  expect_identical(cw_layout(sliced$path)$rg_rows, c(1e6, 5e5))
  expect_identical(cw_read(sliced$path), d)
})

test_that("every compression gives the single write's layout", {
  skip_if_no_gpu()
  df <- cw_df(5003L)
  # parquet's CompressionCodec: UNCOMPRESSED 0, SNAPPY 1, ZSTD 6, LZ4_RAW 7
  codec <- c(snappy = 1L, zstd = 6L, lz4 = 7L, none = 0L)
  for (comp in c("snappy", "zstd", "lz4", "none")) {
    sliced <- cw_write(df, 1, row_group_size = 500L, compression = comp)
    single <- cw_write(df, Inf, row_group_size = 500L, compression = comp)
    expect_identical(sliced$write$slices, 11L, info = comp)
    # (libcudf leaves a chunk uncompressed when compressing doesn't make it smaller)
    used <- parquet_footer_layout(sliced$path)$chunks$codec
    expect_true(all(used %in% c(0L, codec[[comp]])), info = comp)
    expect_true(any(used == codec[[comp]]), info = comp)
    expect_identical(cw_layout(sliced$path), cw_layout(single$path), info = comp)
    expect_identical(cw_read(sliced$path), df, info = comp)
  }
})

test_that("a zero-row table writes its schema", {
  skip_if_no_gpu()
  df <- cw_df()[0, ]
  sliced <- cw_write(df, 1, row_group_size = 1000L)
  single <- cw_write(df, Inf, row_group_size = 1000L)
  expect_lte(sliced$write$slices, 1L)
  expect_identical(sliced$write$nrow, 0)
  expect_identical(cw_layout(sliced$path), cw_layout(single$path))
  expect_identical(parquet_footer_layout(sliced$path)$num_rows, 0)
  for (lazy in c(FALSE, TRUE)) {
    expect_identical(cw_read(sliced$path, lazy = lazy), df)
  }
})

test_that("a one-row table writes one row group", {
  skip_if_no_gpu()
  df <- cw_df()[1, ]
  w <- cw_write(df, 1, row_group_size = 1000L)
  expect_identical(w$write$slices, 1L)
  expect_identical(cw_layout(w$path)$rg_rows, 1)
  expect_identical(cw_read(w$path), df)
})

# --- inputs ---

test_that("a lazy plan and a grouped table are written in slices too", {
  skip_if_no_gpu()
  df <- cw_df()
  want <- df |> dplyr::filter(i > 0L) |> dplyr::mutate(k = i * 2L)
  lz <- tbl_gpu(df, lazy = TRUE) |> dplyr::filter(i > 0L) |> dplyr::mutate(k = i * 2L)
  w <- cw_write(lz, 1, row_group_size = 1000L)
  expect_identical(w$write$slices, as.integer(ceiling(nrow(want) / 1000)))
  expect_identical(cw_read(w$path), want)
  # the table passed in keeps its pending plan
  expect_true(is_lazy(lz))
  expect_true(has_pending_ops(lz))

  g <- dplyr::group_by(tbl_gpu(df, lazy = FALSE), s)
  wg <- cw_write(g, 1, row_group_size = 1000L)
  wu <- cw_write(df, 1, row_group_size = 1000L)
  expect_identical(cw_layout(wg$path), cw_layout(wu$path))
  expect_identical(cw_read(wg$path), df)
})

# --- readers ---

test_that("pushdown over a sliced file skips the same row groups", {
  skip_if_no_gpu()
  df <- cw_df()
  sliced <- cw_write(df, 1, row_group_size = 1000L)
  single <- cw_write(df, Inf, row_group_size = 1000L)
  run <- function(path) {
    withr::local_options(cuplyr.parquet_pushdown = TRUE)
    parquet_last_read(reset = TRUE)
    out <- tibble::as_tibble(collect(dplyr::filter(read_parquet_gpu(path, lazy = TRUE), id > 9500L)))
    list(result = out, read = parquet_last_read())
  }
  a <- run(sliced$path)
  b <- run(single$path)
  expect_identical(a$result, dplyr::filter(df, id > 9500L))
  expect_identical(a$result, b$result)
  expect_identical(a$read$row_groups_total, 11L)
  expect_identical(a$read$row_groups_after_stats, 2L)
  expect_identical(a$read$row_groups_after_stats, b$read$row_groups_after_stats)
})

test_that("arrow reads a sliced file", {
  skip_if_no_gpu()
  skip_if_not_installed("arrow")
  df <- cw_df()
  sliced <- cw_write(df, 1, row_group_size = 1000L)
  single <- cw_write(df, Inf, row_group_size = 1000L)
  a <- tibble::as_tibble(arrow::read_parquet(sliced$path))
  expect_identical(a, tibble::as_tibble(arrow::read_parquet(single$path)))
  expect_identical(a$i, df$i)
  expect_identical(a$s, df$s)
})

# --- memory ---

test_that("a sliced write needs far less GPU memory than a single write", {
  skip_if_no_gpu()
  set.seed(1)
  n <- 400000L
  df <- as.data.frame(stats::setNames(replicate(10, runif(n), simplify = FALSE), paste0("d", 1:10)))
  g <- tbl_gpu(df, lazy = FALSE)
  table_bytes <- n * 10 * 8
  peak <- function(bytes, compression) {
    path <- withr::local_tempfile(fileext = ".parquet")
    old <- parquet_write_slice_bytes(bytes)
    on.exit(parquet_write_slice_bytes(old), add = TRUE)
    gc()
    gpu_gc(verbose = FALSE)
    gpu_alloc_tracking(
      write_parquet_gpu(g, path, compression = compression, row_group_size = 20000L)
    )$peak_bytes
  }
  # snappy: a single write holds encode buffers for the whole table at once,
  # a sliced one for one row group (1/20 of the table) at a time
  single <- peak(Inf, "snappy")
  sliced <- peak(1, "snappy")
  expect_gt(single, table_bytes)
  expect_lt(sliced, 0.25 * single)
  expect_lt(sliced, 0.5 * table_bytes)
  # zstd: nvcomp's workspace is a floor of over 100 MB per write call (a
  # 1000-row column peaks there too), so the saving is smaller at this size
  single <- peak(Inf, "zstd")
  sliced <- peak(1, "zstd")
  expect_gt(single, table_bytes)
  expect_lt(sliced, single)
})

# --- failures ---

test_that("a failed write leaves the existing file and no temporary file", {
  skip_if_no_gpu()
  dir <- withr::local_tempdir()
  path <- file.path(dir, "out.parquet")
  write_parquet_gpu(tbl_gpu(data.frame(x = 1:3), lazy = FALSE), path)
  before <- readBin(path, "raw", file.size(path))
  # (no factor column: decoding it would take the injected failure before the
  # writer runs)
  g <- tbl_gpu(cw_fixed_df(), lazy = FALSE)
  old <- parquet_write_slice_bytes(1)
  withr::defer(parquet_write_slice_bytes(old))
  parquet_last_write(reset = TRUE)
  withr::defer(gpu_oom_inject(0L))
  gpu_oom_inject(100000L)
  err <- expect_error(write_parquet_gpu(g, path, row_group_size = 1000L), class = "cuplyr_error_gpu_oom")
  # (the failure is the writer's, not an earlier step's)
  expect_match(conditionMessage(err), "writing parquet file", fixed = TRUE)
  gpu_oom_inject(0L)
  expect_identical(readBin(path, "raw", file.size(path)), before)
  expect_identical(list.files(dir, all.files = TRUE, no.. = TRUE), "out.parquet")
  expect_null(parquet_last_write())
})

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
