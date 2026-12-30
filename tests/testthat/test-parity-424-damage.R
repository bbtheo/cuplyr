# #424: pages of several gzip members with bytes changed at random. The host decompresses
# such pages whatever the options say, from bytes it can't trust. Every member has a checksum,
# so a damaged file gives an error of cuplyr's or the right values, in the same way with and
# without threads, and the session goes on.

test_that("damaged gzip members are an error or the right values, the same with every number of threads", {
  skip_if_no_gpu()
  # one page of 100 members, one INT64 column, 1 to 513
  src <- normalizePath(pq_fixture("gzip_members_long.parquet"))
  b <- readBin(src, "raw", file.size(src))
  footer <- sum(as.integer(b[length(b) - 7:4]) * 256^(0:3)) + 8
  f <- withr::local_tempfile(fileext = ".parquet")
  read <- function(threads) {
    withr::local_options(cuplyr.parquet_host_threads = threads)
    tryCatch(as.numeric(as.character(collect(read_parquet_gpu(f, lazy = FALSE))[[1L]])), error = function(e) class(e)[[1L]])
  }
  refused <- 0L
  for (i in 1:60) {
    # 1, 3 or 20 bytes in front of the footer
    run <- seq_len(c(1, 1, 3, 20)[i %% 4 + 1])
    x <- b
    x[4 + (i * 7919) %% (length(b) - footer - 24) + run] <- as.raw((i * 31 + 7 * run) %% 256)
    writeBin(x, f)
    got <- read(4)
    expect_identical(read(0), got, info = i)
    if (is.character(got)) {
      refused <- refused + 1L
      expect_identical(got, "cuplyr_error_parquet_invalid", info = i)
    } else {
      expect_identical(got, as.numeric(1:513), info = i)
    }
  }
  expect_gt(refused, 30L)
  writeBin(b, f)
  expect_identical(read(4), as.numeric(1:513))
})

test_that("bytes after the last member and an empty last member are ignored, as gzip does", {
  skip_if_no_gpu()
  # The page's bytes as gzip members of our own (gzfile() writes them), in the fixture's file:
  # the page header's compressed size and the footer's offsets can't change, so the members
  # have to fit into the old page, and the rest is filled.
  src <- normalizePath(pq_fixture("gzip_members_long.parquet"))
  b <- readBin(src, "raw", file.size(src))
  starts <- which(b[-length(b)] == as.raw(0x1f) & b[-1L] == as.raw(0x8b))
  page <- starts[[1L]]
  member <- function(bytes) {
    p <- withr::local_tempfile()
    con <- gzfile(p, "wb")
    writeBin(bytes, con)
    close(con)
    readBin(p, "raw", file.size(p))
  }
  p <- withr::local_tempfile()
  writeBin(b[page:length(b)], p)
  con <- gzfile(p, "rb")
  whole <- readBin(con, "raw", 1e5)  # every member (and what follows is no member: a warning-free stop)
  close(con)
  skip_if(length(whole) < 4111L, "gzfile() read one member only")
  whole <- whole[1:4111]
  two <- c(member(whole[1:2000]), member(whole[2001:4111]))
  comp <- as.integer(b[length(b) - 7:4])
  room <- length(b) - (sum(comp * 256^(0:3)) + 8) - page + 1
  for (tail in list(raw(0), member(raw(0)))) {
    x <- b
    new <- c(two, tail)
    expect_lt(length(new), room)
    x[page - 1 + seq_len(room)] <- c(new, rep(as.raw(0xa5), room - length(new)))
    f <- withr::local_tempfile(fileext = ".parquet")
    writeBin(x, f)
    for (threads in c(4, 0)) {
      withr::local_options(cuplyr.parquet_host_threads = threads)
      expect_identical(as.numeric(as.character(collect(read_parquet_gpu(f))[[1L]])), as.numeric(1:513))
    }
  }
})
