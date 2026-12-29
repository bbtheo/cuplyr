# #419, more column types: R running out of memory while collect() makes an integer64
# or a factor column leaves no table on the GPU and nothing in R. Both are made through
# the same Slot::make() as the types test-parity-419-collect-unwind.R covers; this
# checks that they are (a factor's codes come with levels, an integer64 with a class).

# Allocator bytes in use once R has collected everything it can.
p419t_used <- function() {
  gc()
  gc()
  gpu_sync()
  gpu_alloc_used_bytes()
}

# R's vector memory in use (Vcells, 8 bytes each), after a full collection.
p419t_r_used <- function() {
  gc()
  gc()[2L, 1L] * 8
}

# `code`'s value, or its error's message, with `room` MB of R's vector memory left (the
# method of test-parity-410-r-memory.R): mem.maxVSize() can't go below R's current heap,
# so the limit is set at the heap and a ballast vector fills it up to `room` MB below it.
p419t_with_room <- function(room, code) {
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

p419t_skip_big_heap <- function() {
  for (k in 1:25) g <- gc()
  skip_if((g[2L, 3L] - g[2L, 1L]) * 8 > 2^30, "R's vector heap has over 1 GB free (R_VSIZE)")
}

# df's expensive first upload (ALTREP sequences expand for good), then the table
p419t_run <- function(df, rooms, check, run = function(g) collect(g)) {
  g <- tbl_gpu(df, lazy = FALSE)
  rm(g)
  before <- p419t_used()
  r_before <- p419t_r_used()
  failed <- 0L
  for (room in rooms) {
    g <- tbl_gpu(df, lazy = FALSE)
    got <- p419t_with_room(room, run(g))
    if (is.character(got)) {
      failed <- failed + 1L
      expect_match(got, "memory|allocate", info = paste(room, "MB"))
    } else {
      check(got, room)
    }
    rm(g, got)
    expect_identical(p419t_used(), before, info = paste(room, "MB"))
    expect_lt(p419t_r_used() - r_before, 0.5 * 2^20)
  }
  expect_gt(failed, 1L)
}

test_that("R running out of memory in collect() of integer64 columns leaves nothing behind", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  p419t_skip_big_heap()
  n <- 2.5e5L   # each integer64 column 2 MB
  v <- bit64::as.integer64(seq_len(n)) * bit64::as.integer64(3e9)
  v[c(1L, n)] <- NA
  df <- tibble::tibble(a = v, b = v + bit64::as.integer64(1), x = as.numeric(seq_len(n)))
  p419t_run(df, c(0.5, 1.5, 3, 5, 20), function(got, room) {
    expect_identical(tibble::as_tibble(got), df, info = paste(room, "MB"))
  })
})

test_that("R running out of memory in gpu_collect() of factor columns leaves nothing behind", {
  skip_if_no_gpu()
  p419t_skip_big_heap()
  n <- 2.5e5L   # each factor's codes 1 MB, copied again in R
  lv <- c("lo", "mid", "hi")
  f1 <- factor(lv[seq_len(n) %% 3L + 1L], levels = lv)
  f2 <- factor(lv[seq_len(n) %% 2L + 1L], levels = lv)
  f1[c(1L, n)] <- NA
  df <- tibble::tibble(f1 = f1, f2 = f2, x = as.numeric(seq_len(n)))
  # gpu_collect() is the export (its factor codes are what the C++ makes); collect() goes on
  # in R (a factor's codes are copied again), which this test does not cover
  p419t_run(df, c(0.5, 1.5, 3, 5, 20),
            function(got, room) {
              expect_identical(as.integer(got$f1), as.integer(df$f1), info = paste(room, "MB"))
              expect_identical(as.integer(got$f2), as.integer(df$f2), info = paste(room, "MB"))
              expect_identical(got$x, df$x, info = paste(room, "MB"))
            },
            run = function(g) gpu_collect(unclass(g)$ptr, names(df)))
})
