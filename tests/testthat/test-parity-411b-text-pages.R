# #411 (item 4): text whose pages the host rewrites (`parquet_host_pages("rewrite")`, or by the
# rule). The hooks are described in test-parity-411b-host-pages.R. The tests here are about
# which chunks are rewritten, and about pages of a shape that file doesn't have.

tp_read <- function(path, mode = "rule", threads = 4, ...) {
  withr::local_options(cuplyr.parquet_host_threads = threads)
  old <- parquet_host_pages(mode)
  on.exit(parquet_host_pages(old), add = TRUE)
  invisible(parquet_last_read(reset = TRUE))
  tryCatch({
    x <- as.list(collect(read_parquet_gpu(path, ..., lazy = FALSE)))
    x <- lapply(x, function(v) if (inherits(v, "integer64")) as.numeric(as.character(v)) else v)
    list(data = x, text = parquet_last_read()$host_text)
  }, error = function(e) class(e)[[1L]])
}

tp_duck <- function(sql, options = "", envir = parent.frame()) {
  skip_if_not_installed("duckdb")
  path <- withr::local_tempfile(fileext = ".parquet", .local_envir = envir)
  con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
  DBI::dbExecute(con, sprintf("COPY (%s) TO '%s' (FORMAT parquet%s)", sql, path, options))
  path
}

test_that("pages of several gzip members come out whole when their text is rewritten, or are the error", {
  skip_if_no_gpu()
  for (name in c("gzip_members", "gzip_members_v2", "gzip_members_some", "zstd_frames_some")) {
    f <- normalizePath(pq_fixture(paste0(name, ".parquet")))
    got <- tp_read(f, "rewrite")
    expect_identical(got$text, 4L, info = name)
    i <- seq_len(2000L)
    expect_identical(got$data$s, ifelse(i %% 7L == 4L, NA, paste("value", i)), info = name)
    expect_identical(got$data, tp_read(f, "all")$data, info = name)
  }
  # each member's checksum, the 4 bytes that end 4 bytes before the next member
  b <- readBin(pq_fixture("gzip_members.parquet"), "raw", 1e6)
  n <- length(b)
  starts <- which(b[1:(n - 3)] == as.raw(0x1f) & b[2:(n - 2)] == as.raw(0x8b) & b[3:(n - 1)] == as.raw(8) & b[4:n] == as.raw(0))
  second <- starts[seq(2, length(starts), by = 3)]  # (every page is three members)
  expect_gt(length(second), 20L)
  f <- withr::local_tempfile(fileext = ".parquet")
  for (at in second[seq(1, length(second), by = 3)]) {
    bad <- b
    bad[at - 6L] <- xor(bad[at - 6L], as.raw(1))
    writeBin(bad, f)
    for (mode in c("rewrite", "rule")) {
      expect_identical(tp_read(f, mode), "cuplyr_error_parquet_invalid", info = paste(at, mode))
    }
  }
})

test_that("by the rule, text of few values is rewritten when a page has very many rows, and only then", {
  skip_if_no_gpu()
  want <- list(g = paste0("group ", 0:499999 %% 40L))
  # one page of 500,000 dictionary indices, and 25 of 20,480
  f <- tp_duck("SELECT 'group ' || (i % 40) AS g FROM range(500000) r(i)", ", ROW_GROUP_SIZE 1000000")
  expect_identical(tp_read(f), list(data = want, text = 1L))
  f <- tp_duck("SELECT 'group ' || (i % 40) AS g FROM range(500000) r(i)", ", ROW_GROUP_SIZE 20480")
  expect_identical(tp_read(f), list(data = want, text = 0L))
  # cuplyr's own files have pages the GPU reads well
  own <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(as.data.frame(want)), own)
  expect_identical(tp_read(own), list(data = want, text = 0L))
})

test_that("text that would grow very much stays as it is", {
  skip_if_no_gpu()
  # 20,000 times the same 5,000 characters in a few KB
  f <- tp_duck("SELECT repeat('0123456789', 500) AS s FROM range(20000) r(i)")
  expect_lt(file.size(f), 20000)
  got <- tp_read(f, "rewrite", columns = "s")
  expect_identical(got$text, 0L)
  expect_identical(unique(got$data$s), strrep("0123456789", 500))
  expect_length(got$data$s, 20000L)
})

test_that("text inside a list or struct, and other encodings, are read as before", {
  skip_if_no_gpu()
  f <- tp_duck("SELECT 'name ' || i AS s, i AS i, {'a': 'in ' || i} AS st, ['x' || i, 'y'] AS li FROM range(3000) r(i)")
  for (mode in c("rule", "all", "rewrite")) {
    got <- tp_read(f, mode, columns = c("i", "s"))
    expect_identical(got$data$s, paste("name", 0:2999), info = mode)
    expect_identical(got$text, as.integer(mode == "rewrite"))
  }
  # version 2 of DuckDB's writer uses the DELTA encodings for distinct text
  f <- tp_duck("SELECT 'name ' || (i * 7919 % 100003) || '-' || i AS s FROM range(50000) r(i)", ", PARQUET_VERSION V2")
  # (which libcudf 26.02 can't read, on either route)
  want <- tp_read(f, threads = 0)
  i <- 0:49999
  if (is.list(want)) expect_identical(want$data, list(s = paste0("name ", (i * 7919) %% 100003, "-", i)))
  for (mode in c("rule", "all", "rewrite")) expect_identical(tp_read(f, mode), want, info = mode)
})

test_that("a filter, a rename and a factor column see the rewritten text", {
  skip_if_no_gpu()
  df <- data.frame(id = 1:5000, s = paste0("k", 1:5000 %% 1234L), f = factor(paste0("lev", 1:5000 %% 9L)))
  df$s[df$id %% 10L == 0L] <- NA
  f <- withr::local_tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(df), f, row_group_size = 1000)
  read <- function(mode, threads) {
    withr::local_options(cuplyr.parquet_host_threads = threads)
    old <- parquet_host_pages(mode)
    on.exit(parquet_host_pages(old), add = TRUE)
    read_parquet_gpu(f, lazy = TRUE) |>
      filter(id > 2500L, s == "k17" | is.na(s)) |>
      select(name = s, f, id) |>
      collect() |>
      as.data.frame()
  }
  got <- read("rewrite", 4)
  expect_gt(parquet_last_read()$host_text, 0L)
  keep <- df$id > 2500L & (is.na(df$s) | df$s == "k17")
  expect_identical(got, data.frame(name = df$s, f = df$f, id = df$id)[keep, ], ignore_attr = "row.names")
  expect_identical(got, read("rule", 0))
})
