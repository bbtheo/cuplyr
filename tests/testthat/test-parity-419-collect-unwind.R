# #419: an R error inside collect(), print() or pull() leaves nothing behind.
#
# R raises an embedded NUL byte (Rf_mkCharLenCE()) and an allocation it cannot make
# by jumping out of the C++ code (longjmp), past C++ destructors. Before the fix the
# exports held the table as an Rcpp::XPtr and the results as Rcpp vectors, all in
# Rcpp's precious list until their destructors ran: after the jump the table stayed
# on the GPU for the session, and the columns already made stayed in R's memory.
# Each test drops the table and checks that the GPU and R both get their memory
# back, and that the error the user sees is the one R raised.

# A parquet file of `n` rows: string column `s` ("x<i>", row 8 is "a<NUL>b") and a
# double `y`. Only duckdb can write the NUL byte (R strings can't hold one).
p419_nul_parquet <- function(n = 50000L, env = parent.frame()) {
  skip_if_not_installed("duckdb")
  skip_if_not_installed("DBI")
  f <- withr::local_tempfile(fileext = ".parquet", .local_envir = env)
  con <- DBI::dbConnect(duckdb::duckdb(), dbdir = ":memory:")
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
  DBI::dbExecute(con, sprintf(paste(
    "copy (select case when i = 7 then chr(97) || chr(0) || chr(98) else 'x' || i end as s,",
    "i::double as y from range(%d) t(i)) to '%s' (format parquet)"), n, f))
  f
}

# Allocator bytes in use once R has collected everything it can.
p419_used <- function() {
  gc()
  gc()
  gpu_sync()
  gpu_alloc_used_bytes()
}

# R's vector memory in use (Vcells, 8 bytes each), after a full collection.
p419_r_used <- function() {
  gc()
  gc()[2L, 1L] * 8
}

# Today's text route (each row's string looked up), or the encoded route of #410,
# until the caller returns.
p419_text_route <- function(encoded, env = parent.frame()) {
  old_rows <- gpu_sorted_min_rows(c(collect_text = if (encoded) 0L else .Machine$integer.max))
  withr::defer(gpu_sorted_min_rows(old_rows), envir = env)
  old_share <- gpu_collect_text_max_share(if (encoded) 2 else 0.7)
  withr::defer(gpu_collect_text_max_share(old_share), envir = env)
  invisible(NULL)
}

p419_expect_nul_error <- function(e) {
  expect_s3_class(e, "error")
  expect_match(conditionMessage(e), "embedded nul in string: 'a\\0b'", fixed = TRUE)
}

test_that("a NUL byte in collect() leaves no table on the GPU", {
  skip_if_no_gpu()
  f <- p419_nul_parquet()
  for (encoded in c(FALSE, TRUE)) {
    local({
      p419_text_route(encoded)
      before <- p419_used()
      for (k in 1:3) {
        g <- read_parquet_gpu(f, lazy = FALSE)
        p419_expect_nul_error(tryCatch(collect(g), error = function(e) e))
        rm(g)
        expect_identical(p419_used(), before, info = paste("encoded", encoded, "attempt", k))
      }
    })
  }
})

test_that("the error is the same every time, for collect() and for its lazy form", {
  skip_if_no_gpu()
  f <- p419_nul_parquet()
  before <- p419_used()
  eager <- tryCatch(collect(read_parquet_gpu(f, lazy = FALSE)), error = function(e) e)
  lazy <- tryCatch(collect(filter(read_parquet_gpu(f, lazy = TRUE), y >= 0)),
                   error = function(e) e)
  again <- tryCatch(collect(read_parquet_gpu(f, lazy = FALSE)), error = function(e) e)
  p419_expect_nul_error(eager)
  p419_expect_nul_error(lazy)
  expect_identical(class(again), class(eager))
  expect_identical(conditionMessage(again), conditionMessage(eager))
  expect_identical(conditionMessage(lazy), conditionMessage(eager))
  expect_identical(p419_used(), before)
})

test_that("a NUL byte in print() leaves no table on the GPU", {
  skip_if_no_gpu()
  f <- p419_nul_parquet()
  before <- p419_used()
  for (k in 1:3) {
    g <- read_parquet_gpu(f, lazy = FALSE)
    out <- capture.output(print(g))
    expect_true(any(grepl("tbl_gpu", out)))
    rm(g)
    expect_identical(p419_used(), before, info = paste("attempt", k))
  }
})

test_that("a NUL byte in pull() leaves no table on the GPU", {
  skip_if_no_gpu()
  f <- p419_nul_parquet()
  before <- p419_used()
  for (k in 1:3) {
    g <- read_parquet_gpu(f, lazy = FALSE)
    p419_expect_nul_error(tryCatch(pull(g, s), error = function(e) e))
    # the column without the NUL still comes back
    expect_identical(pull(g, y)[1:3], c(0, 1, 2))
    rm(g)
    expect_identical(p419_used(), before, info = paste("attempt", k))
  }
})

test_that("a NUL byte in a slice of the table leaves no table on the GPU", {
  skip_if_no_gpu()
  f <- p419_nul_parquet()
  before <- p419_used()
  g <- read_parquet_gpu(f, lazy = FALSE)
  ptr <- unclass(g)$ptr
  p419_expect_nul_error(tryCatch(gpu_collect_slice(ptr, c("s", "y"), 5L, 20L),
                                 error = function(e) e))
  expect_identical(gpu_collect_slice(ptr, c("s", "y"), 8L, 10L)$s, c("x8", "x9"))
  rm(g, ptr)
  expect_identical(p419_used(), before)
})

test_that("collect() works as before after a failed one", {
  skip_if_no_gpu()
  f <- p419_nul_parquet()
  g <- read_parquet_gpu(f, lazy = FALSE)
  expect_error(collect(g), "embedded nul")
  ok <- filter(g, s != "x1")   # a GPU string comparison never makes an R string
  ok <- filter(ok, y != 7)
  got <- collect(ok)
  expect_identical(nrow(got), 49998L)
  expect_identical(got$s[1:3], c("x0", "x2", "x3"))
  df <- tibble::tibble(a = c(1.5, NA, 3), b = c("p", NA, "q"), d = as.Date("2026-01-01") + 0:2)
  expect_identical(tibble::as_tibble(collect(tbl_gpu(df, lazy = FALSE))), df)
})

# `code`'s value, or its error's message, with `room` MB of R's vector memory
# left (the method of test-parity-410-r-memory.R): mem.maxVSize() can't go below
# R's current heap, so the limit is set at the heap and a ballast vector fills it
# up to `room` MB below the limit.
p419_with_room <- function(room, code) {
  g <- gc()
  used <- g[2L, 1L]
  heap <- g[2L, 3L]
  old <- mem.maxVSize()
  on.exit(mem.maxVSize(old))
  mem.maxVSize(heap * 8 / 2^20)
  ballast <- numeric(max(0, heap - used - room * 2^20 / 8 - 1e4))
  tryCatch(force(code), error = function(e) {
    ballast <<- NULL
    conditionMessage(e)
  })
}

p419_skip_big_heap <- function() {
  # R lowers its collection trigger by a fifth per full collection, so a heap an
  # earlier file grew comes back to the startup size; only a heap made large up
  # front (R_VSIZE) stays, which would need as large a ballast
  for (k in 1:25) g <- gc()
  skip_if((g[2L, 3L] - g[2L, 1L]) * 8 > 2^30, "R's vector heap has over 1 GB free (R_VSIZE)")
}

test_that("R running out of memory in collect() leaves nothing on the GPU or in R", {
  skip_if_no_gpu()
  p419_skip_big_heap()
  n <- 2.5e5L   # each double column 2 MB, the integer and logical 1 MB, the dates 2 MB
  df <- data.frame(
    x = as.numeric(seq_len(n)), i = seq_len(n), l = rep(c(TRUE, NA), length.out = n),
    d = as.Date("2026-01-01") + seq_len(n) %% 1000L,
    t = as.POSIXct("2026-01-01", tz = "UTC") + seq_len(n)
  )
  # the first upload expands df's sequences (ALTREP) in R for good: before measuring
  g <- tbl_gpu(df, lazy = FALSE)
  rm(g)
  want <- tibble::as_tibble(df)
  before <- p419_used()
  r_before <- p419_r_used()
  failed <- 0L
  # rooms below the 10 MB result fail at the first, a middle and the last column
  for (room in c(0.5, 3, 5, 7, 9, 20)) {
    g <- tbl_gpu(df, lazy = FALSE)
    got <- p419_with_room(room, collect(g))
    if (is.character(got)) {
      failed <- failed + 1L
      expect_match(got, "memory|allocate", info = paste(room, "MB"))
    } else {
      expect_identical(tibble::as_tibble(got), want, info = paste(room, "MB"))
    }
    rm(g, got)
    expect_identical(p419_used(), before, info = paste(room, "MB"))
    # a column already made must not stay behind in R (each is at least 1 MB)
    expect_lt(p419_r_used() - r_before, 0.5 * 2^20)
  }
  expect_gt(failed, 1L)
})

test_that("R running out of memory while collect() makes strings leaves nothing behind", {
  skip_if_no_gpu()
  p419_skip_big_heap()
  p419_text_route(encoded = FALSE)
  n <- 2e5L
  # R keeps one copy of each string (its global cache): with the strings still
  # alive in R, collect() would find every one there and allocate none. So no
  # copy survives the upload.
  make_g <- function() {
    tbl_gpu(data.frame(y = as.numeric(seq_len(n)), s = sprintf("u419-%07d", seq_len(n))),
            lazy = FALSE)
  }
  ends <- c(1L, 2L, n)
  # the first upload of these strings grows R's global string table for good: before
  # measuring
  g <- make_g()
  rm(g)
  before <- p419_used()
  r_before <- p419_r_used()
  failed <- 0L
  # the result: 1.6 MB of doubles, 1.6 MB of pointers, about 11 MB of strings
  for (room in c(2, 3.5, 5, 8, 12, 30)) {
    g <- make_g()
    got <- p419_with_room(room, collect(g))
    if (is.character(got)) {
      failed <- failed + 1L
      expect_match(got, "memory|allocate", info = paste(room, "MB"))
    } else {
      expect_identical(got$y[ends], as.numeric(ends), info = paste(room, "MB"))
      expect_identical(got$s[ends], sprintf("u419-%07d", ends), info = paste(room, "MB"))
    }
    rm(g, got)
    expect_identical(p419_used(), before, info = paste(room, "MB"))
    expect_lt(p419_r_used() - r_before, 0.5 * 2^20)
  }
  expect_gt(failed, 1L)
})

test_that("R running out of memory in print() leaves nothing on the GPU", {
  skip_if_no_gpu()
  p419_skip_big_heap()
  n <- 2e5L
  df <- data.frame(y = as.numeric(seq_len(n)), s = sprintf("v419-%07d", seq_len(n)))
  before <- p419_used()
  g <- tbl_gpu(df, lazy = FALSE)
  ptr <- unclass(g)$ptr
  for (room in c(0.01, 0.05)) {
    got <- p419_with_room(room, gpu_head(ptr, n, c("y", "s")))
    expect_true(is.character(got), info = paste(room, "MB"))
    expect_match(got, "memory|allocate", info = paste(room, "MB"))
  }
  expect_identical(gpu_head(ptr, 2L, c("y", "s"))$s, c("v419-0000001", "v419-0000002"))
  rm(g, ptr)
  expect_identical(p419_used(), before)
})

# collect() finishes two column types in R, through helpers of the binding that take the
# collected vector and allocate another of its length: a factor's codes, and an
# integer64 column when bit64 is absent. A failed allocation there must not keep the
# vector it was given.
test_that("R running out of memory while a column is finished leaves nothing in R", {
  skip_if_no_gpu()
  p419_skip_big_heap()
  n <- 5e5L
  codes <- rep_len(1:3, n)
  bits <- as.numeric(rep_len(1:3, n))
  # the helper's result needs more than the 0.5 MB left (2 MB of codes, 4 MB of doubles)
  for (k in 1:2) {
    r_before <- p419_r_used()
    own_codes <- codes + 0L
    own_bits <- bits + 0
    for (j in 1:3) {
      expect_match(p419_with_room(0.5, factor_from_codes_cpp(own_codes, c("a", "b", "c"), FALSE)),
                   "memory|allocate")
      expect_match(p419_with_room(0.5, int64_bits_to_double(own_bits)), "memory|allocate")
    }
    rm(own_codes, own_bits)
    expect_lt(p419_r_used() - r_before, 0.5 * 2^20)
  }
})

test_that("R running out of memory in collect() of factors leaves nothing behind", {
  skip_if_no_gpu()
  p419_skip_big_heap()
  n <- 5e5L   # each factor's codes 2 MB, made again in R
  lv <- c("lo", "mid", "hi")
  df <- data.frame(f = factor(lv[rep_len(1:3, n)], levels = lv),
                   h = factor(lv[rep_len(c(2L, NA), n)], levels = lv))
  g <- tbl_gpu(df, lazy = FALSE)
  rm(g)
  want <- tibble::as_tibble(df)
  before <- p419_used()
  r_before <- p419_r_used()
  failed <- 0L
  for (room in c(1, 3, 5, 7, 9, 11, 40)) {
    g <- tbl_gpu(df, lazy = FALSE)
    got <- p419_with_room(room, collect(g))
    if (is.character(got)) {
      failed <- failed + 1L
      expect_match(got, "memory|allocate", info = paste(room, "MB"))
    } else {
      expect_identical(tibble::as_tibble(got), want, info = paste(room, "MB"))
    }
    rm(g, got)
    expect_identical(p419_used(), before, info = paste(room, "MB"))
    expect_lt(p419_r_used() - r_before, 0.5 * 2^20)
  }
  expect_gt(failed, 2L)
})

test_that("every column type comes back intact under gctorture", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    x = c(1.5, NA, -2, 0),
    i = c(1L, NA, 3L, 4L),
    l = c(TRUE, NA, FALSE, TRUE),
    s = c("a", NA, "caf\u00e9", ""),
    f = factor(c("p", "q", NA, "p")),
    d = as.Date(c("2026-01-01", NA, "1970-01-01", "1900-03-01")),
    t = as.POSIXct(c("2026-01-01 10:00:00", NA, "1970-01-01 00:00:01", "2000-02-29 23:59:59"),
                   tz = "UTC")
  )
  g <- tbl_gpu(df, lazy = FALSE)
  ptr <- unclass(g)$ptr
  nms <- names(df)
  withr::defer(gctorture(FALSE))
  gctorture(TRUE)
  whole <- gpu_collect(ptr, nms)
  head2 <- gpu_head(ptr, 2L, nms)
  part <- gpu_collect_slice(ptr, nms, 1L, 3L)
  gctorture(FALSE)
  expect_identical(tibble::as_tibble(collect(g)), df)
  expect_identical(whole$x, df$x)
  expect_identical(whole$s, df$s)
  expect_identical(whole$l, df$l)
  expect_identical(head2$i, df$i[1:2])
  expect_identical(part$s, df$s[2:3])
  expect_identical(part$x, df$x[2:3])
})
