# #411: files that aren't in the page cache, and filters that leave out row groups. The host route asks the disk ahead
# for what will be read, for nothing else, and reads few page headers to choose its column chunks. What was
# wrong with that was slow, not wrong, so the tests count: parquet_footer_counts() has `rule_header`, the page headers
# read to choose, and `read_ahead`, the column chunks asked for ahead; /proc/self/io has the bytes read.

pc_counts <- function() parquet_footer_counts()[c("rule_header", "read_ahead")]
pc_reset <- function() invisible(parquet_footer_counts(reset = TRUE))

# A read of a file made cold, with its counts and how much of the file came from the disk.
pc_cold <- function(path, ...) {
  if (!all(vapply(path, ph_evict, NA))) skip("the file couldn't be dropped from the page cache")
  from_disk <- function() {
    io <- readLines("/proc/self/io")
    as.numeric(sub("^read_bytes: ", "", io[startsWith(io, "read_bytes")]))
  }
  pc_reset()
  before <- from_disk()
  got <- ph_read(path, ...)
  # (the counts are those of a thread that has ended with the read)
  c(got, share = (from_disk() - before) / sum(file.size(path)), as.list(pc_counts()))
}

test_that("a file that isn't in the page cache reads the same", {
  skip_if_no_gpu()
  out <- file.path(ph_disk_dir(), "a.parquet")
  df <- list(x = sqrt(1:300000), s = paste0("s", 1:300000 %% 1000L))
  for (codec in c("snappy", "zstd", "none")) {
    write_parquet_gpu(tbl_gpu(as.data.frame(df)), out, compression = codec)
    for (mode in c("rule", "all", "rewrite")) {
      for (threads in c(4, 0)) {
        expect_identical(pc_cold(out, mode, threads)$data, df, info = paste(codec, mode, threads))
      }
    }
  }
})

test_that("the disk is asked ahead for every column chunk of a cold file, each time, and of a warm one for none", {
  skip_if_no_gpu()
  out <- file.path(ph_disk_dir(), "a.parquet")
  # (about 700 KB: of a file below 100 KB or so all is there once the footer has been read)
  df <- list(g = withr::with_seed(1, paste("group", sample(1000L, 500000L, TRUE))))
  write_parquet_gpu(tbl_gpu(as.data.frame(df)), out)
  # (asked twice whether a file is cold, the kernel says no the second time, now and then)
  for (k in 1:12) {
    got <- pc_cold(out, "all")
    expect_identical(got[c("chunks", "read_ahead")], list(chunks = 1L, read_ahead = 1), info = paste("read", k))
  }
  pc_reset()
  expect_identical(ph_read(out, "all")$data, df)
  expect_identical(pc_counts()[["read_ahead"]], 0)
  # turned off, nothing is
  expect_identical(pc_cold(out, threads = 0)$read_ahead, 0)
})

test_that("a filter on a cold file reads the row groups it needs, not the file", {
  skip_if_no_gpu()
  out <- file.path(ph_disk_dir(), "a.parquet")
  n <- 800000L
  df <- data.frame(id = seq_len(n), x = seq_len(n) / 4, y = seq_len(n) %/% 3 + 0.5)
  write_parquet_gpu(tbl_gpu(df), out, row_group_size = 100000)
  q <- function(x) filter(x, id > 250000L, id <= 250010L)
  want <- as.list(df[250001:250010, ])
  # (libcudf stores a chunk that hardly compresses as it is, and that isn't the host's)
  each <- ph_read(out, "all")$chunks / 8
  expect_gte(each, 2)
  for (mode in c("rule", "all")) {
    got <- pc_cold(out, mode, lazy = TRUE, query = q)
    expect_identical(got$data, want, ignore_attr = TRUE, info = mode)
    expect_equal(got$read_ahead, each, info = mode)
    # one of 8 row groups, and what the kernel adds at its ends
    expect_lt(got$share, 0.35)
  }
  expect_equal(got$chunks, each)
})

test_that("a bloom filter that leaves out row groups keeps them off the disk too", {
  skip_if_no_gpu()
  out <- file.path(ph_disk_dir(), "a.parquet")
  # the values of `k` are spread over the whole range in each row group, 20 rows each: DuckDB writes bloom filters
  file.copy(ph_duck("SELECT (hash(i // 20) % 2000000000)::INTEGER AS k, i::INTEGER AS i, sin(i) AS x, cos(i) AS y
                     FROM range(983040) r(i)"), out)
  all <- ph_read(out, threads = 0)$data
  value <- all$k[[500001L]]
  at <- which(all$k == value)
  q <- function(x) filter(x, k == !!value)
  got <- pc_cold(out, "all", lazy = TRUE, query = q)
  expect_identical(got$data, lapply(all, `[`, at))
  skip_if(is.na(parquet_last_read()$row_groups_after_bloom), "DuckDB wrote no bloom filters")
  expect_identical(c(got$chunks, got$read_ahead), c(4, 4))
  expect_lt(got$share, 0.4)
})

test_that("few page headers are read to choose, and none when the footer is enough", {
  skip_if_no_gpu()
  out <- withr::local_tempfile(fileext = ".parquet")
  n <- 300000L
  i <- seq_len(n)
  # 30 row groups with a dictionary of 5,000 strings of 20 characters in each of two columns
  df <- data.frame(i = i, a = sprintf("a%019d", i %/% 2L), b = sprintf("b%019d", i %/% 2L + i %% 2L))
  write_parquet_gpu(tbl_gpu(df), out, row_group_size = 10000)
  pc_reset()
  got <- ph_read(out)
  expect_identical(got$data, as.list(df))
  expect_identical(got$text, 0L)
  expect_identical(pc_counts()[["rule_header"]], 0)
  # one row group: the strings' length decides. A header for each of the two columns, not for each chunk
  write_parquet_gpu(tbl_gpu(df), out, row_group_size = 100000)
  pc_reset()
  expect_identical(ph_read(out)$data, as.list(df))
  expect_lte(pc_counts()[["rule_header"]], 2)
})

test_that("the row groups a filter leaves out don't count when the host's chunks are chosen", {
  skip_if_no_gpu()
  # 40 row groups with a page of 20,480 different strings in each: too much to rewrite, but not for one of them
  f <- ph_duck("SELECT i::INTEGER AS i, 'order ' || i || ' of customer ' || (i * 7919 % 100003) AS s FROM range(819200) r(i)",
               ", ROW_GROUP_SIZE 20480")
  got <- ph_read(f, lazy = TRUE, query = function(x) filter(x, i >= 100000L, i < 100010L))
  i <- 100000:100009
  expect_identical(got$data, list(i = i, s = paste0("order ", i, " of customer ", (i * 7919) %% 100003)))
  expect_identical(parquet_last_read()$row_groups_after_stats, 1L)
  expect_identical(got$text, 1L)
})

test_that("the row groups left to libcudf are the ones it leaves out itself, for every condition", {
  skip_if_no_gpu()
  n <- 10000L
  df <- data.frame(
    i = seq_len(n), l = seq_len(n) * 1e10, day = as.Date("2020-01-01") + seq_len(n),
    t = as.POSIXct("2020-01-01", tz = "UTC") + seq_len(n), same = rep(1:10, each = 1000L), gaps = rep(c(1:9, NA), each = 1000L)
  )
  f <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(mutate(tbl_gpu(df), l = bit64::as.integer64(l)), f, row_group_size = 1000, compression = "zstd")
  each <- ph_read(f, "all")$chunks / 10L
  expect_gte(each, 3)
  # (values at the bounds of the third row group, 2001 to 3000, and on either side)
  at <- c(2000L, 2001L, 2500L, 3000L, 3001L, 0L, 20000L)
  literals <- list(i = at, day = as.Date("2020-01-01") + at, t = as.POSIXct("2020-01-01", tz = "UTC") + at,
                   same = 0:11, gaps = 0:11)
  read <- 0L
  for (col in names(literals)) {
    for (k in seq_along(literals[[col]])) {
      for (op in c("==", "!=", "<", "<=", ">", ">=")) {
        cond <- rlang::call2(op, as.name(col), literals[[col]][k])
        got <- ph_read(f, "all", lazy = TRUE, query = function(x) filter(x, !!cond))
        info <- rlang::expr_deparse(cond)
        want <- filter(df, !!cond)
        expect_identical(got$data[["i"]], want$i, info = info)
        after <- parquet_last_read()$row_groups_after_stats
        expect_false(is.na(after), info = info)
        expect_equal(got$chunks, each * after, info = info)
        read <- read + after
      }
    }
  }
  expect_gt(read, 0L)
})
