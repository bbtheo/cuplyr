# #411 (item 3): which column chunks the host threads take, how many, and what is left behind
# when a read fails. The values are test-parity-411b-host-pages.R's matter; the hooks
# (parquet_host_pages(), parquet_last_read()$host_chunks) are described there.

hr_duck <- function(sql, options = "", envir = parent.frame()) {
  skip_if_not_installed("duckdb")
  path <- withr::local_tempfile(fileext = ".parquet", .local_envir = envir)
  con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
  DBI::dbExecute(con, sprintf("COPY (%s) TO '%s' (FORMAT parquet%s)", sql, path, options))
  path
}

# The columns of a read and how many column chunks the host took.
hr_read <- function(path, mode = "rule", threads = 4, ...) {
  withr::local_options(cuplyr.parquet_host_threads = threads)
  old <- parquet_host_pages(mode)
  on.exit(parquet_host_pages(old), add = TRUE)
  g <- read_parquet_gpu(path, ..., lazy = FALSE)
  chunks <- parquet_last_read()$host_chunks
  list(data = as.list(collect(g)), chunks = chunks)
}

test_that("the rule sends large pages to the host and leaves small ones on the GPU", {
  skip_if_no_gpu()
  # one page of 2 MB per column: slow on any GPU
  sql <- "SELECT i::DOUBLE / 7 AS x, (i * 7919 % 245760)::INTEGER AS k FROM range(245760) r(i)"
  want <- list(x = (0:245759) / 7, k = as.integer((0:245759 * 7919) %% 245760))
  for (z in c("snappy", "zstd", "gzip")) {
    f <- hr_duck(sql, sprintf(", COMPRESSION %s, ROW_GROUP_SIZE 245760", z))
    got <- hr_read(f)
    expect_identical(got$chunks, 2L, info = z)
    expect_identical(got$data, want, info = z)
    # by column, and turned off
    expect_identical(hr_read(f, columns = "k"), list(data = want["k"], chunks = 1L), info = z)
    expect_identical(hr_read(f, threads = 0), list(data = want, chunks = 0L), info = z)
  }
  # much text in small pages: cheap for the GPU to decompress, and much work to rewrite
  f <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(data.frame(s = sprintf("a note about the order %d of the customer with the number %d", 1:700000, 1:700000 %% 977L))), f)
  expect_identical(hr_read(f)$chunks, 0L)
  expect_identical(hr_read(f, "all")$chunks, 1L)
})

test_that("a page larger than the buffers comes through, for every codec and number of threads", {
  skip_if_no_gpu()
  # 5.2 MB of doubles in one page: four times a buffer
  sql <- "SELECT CASE WHEN i % 10 = 3 THEN NULL ELSE i::DOUBLE / 3 END AS x, i::INTEGER AS i FROM range(655360) r(i)"
  want <- list(x = ifelse(0:655359 %% 10 == 3, NA, 0:655359 / 3), i = 0:655359)
  for (z in c("snappy", "zstd", "gzip")) {
    f <- hr_duck(sql, sprintf(", COMPRESSION %s, ROW_GROUP_SIZE 655360", z))
    for (n in c(1, 3, 16)) {
      expect_identical(hr_read(f, "all", threads = n), list(data = want, chunks = 2L), info = paste(z, n))
    }
  }
})

test_that("more column chunks than the threads can hold in their buffers", {
  skip_if_no_gpu()
  df <- as.data.frame(stats::setNames(lapply(1:60, function(j) (1:3000 * j) %% 997L), sprintf("c%02d", 1:60)))
  f <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(df), f, row_group_size = 500, compression = "zstd")
  got <- hr_read(f, "all")
  expect_identical(got, list(data = as.list(df), chunks = 360L))
  # the same buffers, read after read
  for (k in 1:5) expect_identical(hr_read(f, "all")$data, got$data)
  # a printed table reads the first rows only, with libcudf alone
  withr::local_options(cuplyr.parquet_host_threads = 4)
  old <- parquet_host_pages("rule")
  on.exit(parquet_host_pages(old), add = TRUE)
  invisible(utils::capture.output(print(read_parquet_gpu(f, lazy = TRUE))))
  expect_identical(parquet_last_read()$host_chunks, 0L)
})

test_that("a page the host refuses is read by libcudf alone, and the next read is as before", {
  skip_if_no_gpu()
  src <- normalizePath(pq_fixture("arrow_layout_snappy.parquet"))
  b <- readBin(src, "raw", file.size(src))
  # a page header that starts with a field no header has: libcudf refuses it too
  expect_identical(b[5L], as.raw(0x15))
  b[5L] <- as.raw(0xff)
  f <- withr::local_tempfile(fileext = ".parquet")
  writeBin(b, f)
  said <- function(mode, threads) {
    e <- expect_error(hr_read(f, mode, threads), class = "cuplyr_error_parquet_invalid")
    conditionMessage(e)
  }
  expect_identical(said("all", 4), said("rule", 0))
  expect_identical(hr_read(src, "all")$data, hr_read(src, threads = 0)$data)
})

hr_used <- function() {
  gc()
  gc()
  gpu_sync()
  gpu_alloc_used_bytes()
}

test_that("failed reads leave nothing on the GPU, through the host or not", {
  skip_if_no_gpu()
  src <- normalizePath(pq_fixture("gzip_members_two.parquet"))
  b <- readBin(src, "raw", file.size(src))
  b[8:9] <- as.raw(c((2 * 4103) %% 128 + 128, (2 * 4103) %/% 128))  # a page of another size than its members'
  f <- withr::local_tempfile(fileext = ".parquet")
  writeBin(b, f)
  try(hr_read(f), silent = TRUE)
  before <- hr_used()
  for (threads in c(4, 0)) {
    expect_error(hr_read(f, threads = threads), class = "cuplyr_error_parquet_invalid")
    expect_identical(hr_used(), before)
  }
  invisible(hr_read(src, "all"))
  expect_identical(hr_used(), before)
})

test_that("a read that stops with its columns on the GPU frees them", {
  skip_if_no_gpu()
  n <- 1e5L
  f <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(data.frame(x = seq_len(n) / 2)), f)
  # (the binding holds what libcudf returned to the names and types that R expects)
  read <- function(name = "x", type = "FLOAT64") {
    gpu_parquet_read(f, NULL, -1, "FLOAT64", list(NULL), list(), name, type, character(), 4, "all")
  }
  p <- read()
  expect_identical(attr(p, "host_chunks"), 1L)
  rm(p)
  before <- hr_used()
  for (k in 1:3) {
    expect_error(read(name = "y"), "'x' where 'y' was expected")
    expect_error(read(type = "INT32"), "as FLOAT64 where INT32 was expected")
  }
  expect_identical(hr_used(), before)
})
