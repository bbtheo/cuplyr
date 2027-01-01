# #411: files that aren't in the page cache, and filters that leave out row groups. The host route asks the disk ahead
# for what will be read, for nothing else, and reads few page headers to choose its column chunks. What was
# wrong with that was slow, not wrong, so the tests count: parquet_footer_counts() has `rule_header`, the page headers
# read to choose, and `read_ahead`, the column chunks asked for ahead; /proc/self/io has the bytes read.

pc_counts <- function() parquet_footer_counts()[c("rule_header", "read_ahead")]
pc_reset <- function() invisible(parquet_footer_counts(reset = TRUE))

# What `run` gives with the files made cold, with its counts and how much of the files came from the disk.
pc_run <- function(path, run) {
  if (!all(vapply(path, ph_evict, NA))) skip("the file couldn't be dropped from the page cache")
  from_disk <- function() {
    io <- readLines("/proc/self/io")
    as.numeric(sub("^read_bytes: ", "", io[startsWith(io, "read_bytes")]))
  }
  pc_reset()
  before <- from_disk()
  got <- run()
  # (the counts are those of a thread that has ended with the read)
  c(got, share = (from_disk() - before) / sum(file.size(path)), as.list(pc_counts()))
}

# A read of cold files.
pc_cold <- function(path, ...) pc_run(path, function() ph_read(path, ...))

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

test_that("a filter does that too when libcudf refuses a page at first", {
  skip_if_no_gpu()
  out <- file.path(ph_disk_dir(), "a.parquet")
  # (#414: `x` has no value in row group 100, one of the 40 of 200 that the filter keeps. Every other one has missing
  # values as well, or its footer would do. `g` has one value per row group, which DuckDB makes a dictionary: libcudf
  # 26.02 can't read the other encoding that V2 has for whole numbers.)
  file.copy(ph_duck("SELECT (i // 2048)::INTEGER AS g, CASE WHEN i % 10 > 0 AND i // 2048 <> 100 THEN cos(i) END AS x,
                            CASE WHEN i % 10 > 1 THEN sin(i) END AS a, CASE WHEN i % 10 > 2 THEN sin(2 * i) END AS b,
                            CASE WHEN i % 10 > 3 THEN sin(3 * i) END AS c, CASE WHEN i % 10 > 4 THEN sin(4 * i) END AS d
                     FROM range(409600) r(i)", ", PARQUET_VERSION V2, ROW_GROUP_SIZE 2048"), out)
  i <- 204800:286719
  k <- i %% 10
  want <- list(g = i %/% 2048L, x = ifelse(k > 0 & i >= 206848, cos(i), NA), a = ifelse(k > 1, sin(i), NA),
               b = ifelse(k > 2, sin(2 * i), NA), c = ifelse(k > 3, sin(3 * i), NA), d = ifelse(k > 4, sin(4 * i), NA))
  refused <- grepl("^26[.](06|08|10|12)[.]", cuplyr_build_versions()[["libcudf"]])
  for (threads in c(4, 0)) {
    got <- pc_cold(out, threads = threads, lazy = TRUE, query = function(x) filter(x, g >= 100L, g < 140L))
    reads <- parquet_footer_counts()[["libcudf_footer"]]
    expect_equal(got$data, want, tolerance = 1e-12, info = threads)
    # (with threads the host may have made that chunk in the first read already)
    if (threads == 0) expect_equal(reads, 1 + refused) else expect_lte(reads, 2)
    # a fifth of the file, and of its 1,200 column chunks, which the second read may ask for again
    expect_lt(got$share, 0.35)
    expect_lte(got$read_ahead, 2 * 240)
  }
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

# What a user sees of a lazy table over cold files.
pc_show <- function(path, show, ..., threads = 4) {
  x <- read_parquet_gpu(path, ..., lazy = TRUE)
  withr::local_options(cuplyr.parquet_host_threads = threads)
  pc_run(path, function() list(shown = capture.output(show(x))))
}

test_that("printing a lazy table over a cold file asks the disk for the first rows only", {
  skip_if_no_gpu()
  dir <- ph_disk_dir()
  out <- file.path(dir, "a.parquet")
  # 100 row groups of 10,000 rows, 19 MB. (Around what it is asked for the kernel reads more: up to 4 MB on btrfs.)
  n <- 1000000L
  df <- withr::with_seed(1, data.frame(id = seq_len(n), k = sample(50000L, n, TRUE), y = sample(1e6L, n, TRUE) / 4,
                                       s = paste("name", sample(1e5L, n, TRUE))))
  write_parquet_gpu(tbl_gpu(df), out, row_group_size = 10000)
  each <- ph_read(out, "all")$chunks / 100
  expect_gte(each, 2)
  shows <- list(print = print, glimpse = glimpse, select = function(x) print(select(x, k, y)))
  for (nm in names(shows)) {
    got <- pc_show(out, shows[[nm]])
    expect_lte(got$read_ahead, each)
    expect_lt(got$share, 0.5)
    # the same table, and no more from the disk, as with the option at 0
    off <- pc_show(out, shows[[nm]], threads = 0)
    expect_identical(got$shown, off$shown, info = nm)
    expect_lt(got$share, off$share + 0.1)
  }
  # rows of more than one row group
  x <- read_parquet_gpu(out, lazy = TRUE)
  got <- pc_run(out, function() list(rows = collect(scan_preview_table(x, 25000))))
  expect_identical(got$rows$id, 1:25000)
  expect_equal(got$read_ahead, 3 * each)

  # several files: rows are counted from the first one on, and the footers of all are read
  parts <- file.path(dir, sprintf("part%02d.parquet", 1:10))
  small <- df[1:100000, ]
  write_parquet_gpu(tbl_gpu(small), parts[1], row_group_size = 10000)
  file.copy(parts[1], parts[-1])
  got <- pc_show(parts, print)
  expect_lte(got$read_ahead, each)
  off <- pc_show(parts, print, threads = 0)
  expect_identical(got$shown, off$shown)
  expect_lt(got$share, off$share + 0.1)
})

test_that("a preview has the right rows wherever it ends, pages of several gzip members among them", {
  skip_if_no_gpu()
  # two files of two or more row groups each; only the second has such pages
  paths <- ph_file(c("arrow_layout_gzip_v2", "gzip_members_some"))
  rows <- unlist(lapply(paths, function(p) parquet_footer_layout(p)$row_groups$num_rows))
  first <- parquet_footer_layout(paths[1])$num_rows
  expect_gt(length(rows), 3L)
  all <- as.data.frame(collect(read_parquet_gpu(paths)))
  x <- read_parquet_gpu(paths, lazy = TRUE)
  ends <- cumsum(rows)
  for (n in sort(unique(c(0, 1, ends - 1, ends, ends + 1)))) {
    invisible(parquet_last_read(reset = TRUE))
    got <- as.data.frame(collect(scan_preview_table(x, n)))
    expect_identical(got, all[seq_len(min(n, sum(rows))), ], ignore_attr = "row.names", info = n)
    expect_identical(parquet_last_read()$host_chunks > 0L, n > first, info = n)
  }
})

test_that("a read of a few columns of a cold file asks the disk for these", {
  skip_if_no_gpu()
  out <- file.path(ph_disk_dir(), "a.parquet")
  n <- 1000000L
  # 8 columns of about 2.5 MB, in one row group
  df <- withr::with_seed(1, as.data.frame(lapply(setNames(1:8, letters[1:8]), function(i) sample(1000000L, n, TRUE) %/% 8L)))
  write_parquet_gpu(tbl_gpu(df), out, row_group_size = n, compression = "zstd")
  expect_identical(ph_read(out, "all")$chunks, 8L)
  for (mode in c("rule", "all")) {
    got <- pc_cold(out, mode, columns = c("b", "g"))
    expect_identical(got$data, as.list(df[c("b", "g")]), info = mode)
    expect_identical(got$read_ahead, 2)
    expect_lt(got$share, 0.6)
    got <- pc_cold(out, mode, lazy = TRUE, query = function(x) select(x, g))
    expect_identical(got$data, as.list(df["g"]), info = mode)
    expect_identical(got$read_ahead, 1)
    expect_lt(got$share, 0.5)
  }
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
