# #411 and #424: what happens to a read when the machine is short of something the host route
# uses. It may get slower, never wrong: a page of several gzip members gives its values or an
# error, and an ordinary file reads as before.

hl_file <- function(name) normalizePath(pq_fixture(paste0(name, ".parquet")))

# `n` copies of a fixture.
hl_copies <- function(name, n, envir = parent.frame()) {
  dir <- withr::local_tempdir(.local_envir = envir)
  out <- file.path(dir, sprintf("%s%03d.parquet", name, seq_len(n)))
  stopifnot(all(file.copy(hl_file(name), out)))
  out
}

hl_read <- function(paths, mode = "rule", threads = 4, ...) {
  withr::local_options(cuplyr.parquet_host_threads = threads)
  old <- parquet_host_pages(mode)
  on.exit(parquet_host_pages(old), add = TRUE)
  tryCatch({
    x <- as.list(collect(read_parquet_gpu(paths, ..., lazy = FALSE)))
    lapply(x, function(v) if (inherits(v, "integer64")) as.numeric(as.character(v)) else v)
  }, error = function(e) class(e)[[1L]])
}

# Lets the host route's pinned allocations, threads or open() calls fail until the test ends.
hl_simulate <- function(what, envir = parent.frame()) {
  old <- gpu_parquet_host_simulate(what)
  withr::defer(gpu_parquet_host_simulate(old), envir = envir)
}

test_that("with few free file descriptors a page of several members is right, never half", {
  skip_if_no_gpu()
  skip_if_not(nzchar(Sys.which("prlimit")) && dir.exists("/proc/self/fd"), "no prlimit or /proc")
  members <- hl_copies("gzip_members_two", 60)
  ordinary <- hl_copies("arrow_layout_zstd_v2", 60)
  want <- list(long_col = rep(as.numeric(1:513), 60))
  usual <- hl_read(ordinary)
  expect_length(usual$i, 60L * 2000L)
  old <- system(sprintf("prlimit --pid %d --nofile --output SOFT --noheadings", Sys.getpid()), intern = TRUE)
  limit <- function(n) system(sprintf("prlimit --pid %d --nofile=%s:", Sys.getpid(), format(n, scientific = FALSE)))
  withr::defer(limit(as.numeric(old)))
  used <- length(list.files("/proc/self/fd"))
  read_all <- 0L
  # (libcudf holds two descriptors per file: below 120 more it can't open them, which is an error)
  for (free in c(100, 124, 130, 150, 170, 200)) {
    limit(used + free)
    got <- list(hl_read(members), hl_read(members, threads = 0), hl_read(members, "all"),
                hl_read(ordinary), hl_read(ordinary, threads = 0), hl_read(ordinary, "all"))
    limit(as.numeric(old))
    for (k in 1:6) {
      if (is.character(got[[k]])) {
        expect_identical(got[[k]], "cuplyr_error_parquet_invalid", info = paste(free, k))
        expect_lt(free, 130)
      } else {
        expect_identical(got[[k]], if (k <= 3) want else usual, info = paste(free, k))
        read_all <- read_all + 1L
      }
    }
  }
  expect_gte(read_all, 24L)
})

test_that("without an open file, pinned memory or threads of its own the host route gives the same", {
  skip_if_no_gpu()
  files <- c("arrow_layout_snappy", "arrow_layout_gzip_v2", "arrow_layout_zstd_v2", "gzip_members_some",
             "gzip_members_long", "zstd_frames_some")
  want <- lapply(files, function(f) hl_read(hl_file(f)))
  big <- withr::local_tempfile(fileext = ".parquet")
  df <- list(x = as.numeric(seq_len(400000) %% 9973L), y = seq_len(400000))
  write_parquet_gpu(tbl_gpu(as.data.frame(df)), big, compression = "zstd")
  for (what in c("open", "pinned", "threads")) {
    hl_simulate(what)
    for (mode in c("rule", "all", "rewrite")) {
      for (threads in c(4, 0)) {
        for (i in seq_along(files)) {
          expect_identical(hl_read(hl_file(files[i]), mode, threads), want[[i]], info = paste(what, mode, threads, files[i]))
        }
        expect_identical(hl_read(big, mode, threads), df, info = paste(what, mode, threads))
      }
    }
    if (what == "pinned") expect_identical(gpu_parquet_host_pinned(FALSE), 0)
    gpu_parquet_host_simulate("none")
  }
  expect_error(gpu_parquet_host_simulate("else"), "must be")
})

test_that("the pinned memory is bounded, is given back and comes again", {
  skip_if_no_gpu()
  f <- hl_file("arrow_layout_snappy")
  want <- hl_read(f, "all")
  expect_gt(gpu_parquet_host_pinned(FALSE), 0)
  invisible(hl_read(hl_copies("arrow_layout_gzip_v2", 20), "rewrite"))
  # two slots of 1.25 MB per thread, and eight for the ranges that are looked at
  invisible(hl_read(hl_copies("arrow_layout_gzip_v2", 20), "all"))
  invisible(hl_read(hl_copies("arrow_layout_gzip_v2", 20)))
  expect_lte(gpu_parquet_host_pinned(FALSE), (2 * 4 + 8) * 1.25 * 2^20)
  freed <- gpu_parquet_host_pinned(TRUE)
  expect_gt(freed, 0)
  expect_identical(gpu_parquet_host_pinned(FALSE), 0)
  expect_identical(hl_read(f, "all"), want)
})

test_that("a file that isn't in the page cache reads the same", {
  skip_if_no_gpu()
  skip_if_not(nzchar(Sys.which("dd")), "no dd")
  out <- withr::local_tempfile(fileext = ".parquet")
  df <- list(x = sqrt(1:300000), s = paste0("s", 1:300000 %% 1000L))
  for (codec in c("snappy", "zstd")) {
    write_parquet_gpu(tbl_gpu(as.data.frame(df)), out, compression = codec)
    for (mode in c("rule", "all", "rewrite")) {
      for (threads in c(4, 0)) {
        # (written out and dropped from the page cache, where the file system has one)
        system2("dd", c(paste0("of=", out), "oflag=nocache", "conv=notrunc,fdatasync", "count=0", "status=none"),
                stdin = "/dev/null", stderr = FALSE)
        expect_identical(hl_read(out, mode, threads), df, info = paste(codec, mode, threads))
      }
    }
  }
})

# The one page of gzip_members_two.parquet: a header of its own, two members, then the footer.
hl_members <- function() {
  b <- readBin(hl_file("gzip_members_two"), "raw", 1e6)
  footer <- sum(as.integer(b[length(b) - 7:4]) * 256^(0:3)) + 8
  starts <- which(b[-length(b)] == as.raw(0x1f) & b[-1L] == as.raw(0x8b))
  list(bytes = b, end = length(b) - footer, starts = starts)
}

test_that("a wrong checksum of any member is the error of a page that can't be decompressed", {
  skip_if_no_gpu()
  m <- hl_members()
  expect_length(m$starts, 2L)
  f <- withr::local_tempfile(fileext = ".parquet")
  # each member ends with its CRC-32 and its size: 8 bytes before the next one, or the page's end
  for (crc in c(m$starts[2] - 8L, m$end - 7L)) {
    for (k in 0:3) {
      bad <- m$bytes
      bad[crc + k] <- xor(bad[crc + k], as.raw(0x10))
      writeBin(bad, f)
      for (threads in c(4, 0)) {
        expect_identical(hl_read(f, threads = threads), "cuplyr_error_parquet_invalid", info = paste(crc, k, threads))
      }
    }
  }
})

test_that("an argument R can't translate leaves nothing on the GPU", {
  skip_if_no_gpu()
  used <- function() {
    gc()
    gc()
    gpu_sync()
    gpu_alloc_used_bytes()
  }
  f <- hl_file("arrow_layout_snappy")
  bad <- "\xff"
  Encoding(bad) <- "bytes"
  atom <- list(list(col = "i", op = "GREATER", type = "INT32", value = 5))
  read <- function() gpu_parquet_read(f, bad, -1, "INT32", list(NULL), atom, "i", "INT32", character(), 4, "rule")
  try(read(), silent = TRUE)
  before <- used()
  for (k in 1:5) expect_error(read())
  expect_identical(used(), before)
})
