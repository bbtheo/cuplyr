# #419, more column types: R running out of memory while collect() makes an integer64
# column leaves no table on the GPU and nothing in R (test-parity-419-collect-unwind.R has
# the other types, factors included), and the two helpers that finish a column in R take
# only the type they are written for.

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
p419t_run <- function(df, rooms, check) {
  g <- tbl_gpu(df, lazy = FALSE)
  rm(g)
  before <- p419t_used()
  r_before <- p419t_r_used()
  failed <- 0L
  for (room in rooms) {
    g <- tbl_gpu(df, lazy = FALSE)
    got <- p419t_with_room(room, collect(g))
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

test_that("the helpers that finish a column refuse another type", {
  skip_if_no_gpu()
  # their argument is not coerced: a wrong type must not be read as the right one
  expect_error(factor_from_codes_cpp(c(1, 2), c("a", "b"), FALSE),
               "`codes` must be an integer vector, not double")
  expect_error(int64_bits_to_double(1:2), "`x` must be a double vector, not integer")
  # factor_from_codes() is what R code calls: it converts the codes first
  lv <- c("a", "b")
  expect_identical(factor_from_codes(c(2, NA, 1, 3), lv), factor(c("b", NA, "a", NA), levels = lv))
  expect_identical(factor_from_codes(2:1, structure(lv, ordered = TRUE)),
                   factor(c("b", "a"), levels = lv, ordered = TRUE))
  expect_identical(factor_from_codes(integer(), lv), factor(character(), levels = lv))
})
