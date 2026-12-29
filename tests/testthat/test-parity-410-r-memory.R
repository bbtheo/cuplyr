# #410: R running out of memory while collect()'s text route makes its strings
# leaves nothing on the GPU. The route holds a device dictionary (keys and
# codes) while R makes one string per key; an R memory error is a longjmp that
# skips C++ destructors, so the route has to turn it into a C++ unwind that
# frees the dictionary before R's error reaches the caller.
#
# R's vector-memory limit makes an allocation fail at a chosen point.
# mem.maxVSize() can't go below R's current vector heap, so the limit is set at
# the heap and a ballast vector fills it up to `room` MB below the limit. With
# 2e5 keys of 12 characters the result vector takes 1.6 MB, the vector of key
# strings 1.6 MB more and the strings about 3 MB: the rooms tried below fail
# the result vector, the key vector, a string partway through, or nothing.

# `code`'s value, or its error's message, with `room` MB of R's vector memory left
p410m_with_room <- function(room, code) {
  g <- gc()
  used <- g[2L, 1L]   # Vcells, 8 bytes each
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

test_that("an R memory error on the text route leaves nothing on the GPU", {
  skip_if_no_gpu()
  # R lowers its collection trigger by a fifth per full collection, so a heap an
  # earlier file in this process grew comes back to the startup size; only a heap
  # made large up front (R_VSIZE), which would need as large a ballast, stays
  for (k in 1:25) g <- gc()
  skip_if((g[2L, 3L] - g[2L, 1L]) * 8 > 2^30, "R's vector heap has over 1 GB free (R_VSIZE)")
  old_rows <- gpu_sorted_min_rows(c(collect_text = 0L))
  withr::defer(gpu_sorted_min_rows(old_rows))
  old_share <- gpu_collect_text_max_share(2)
  withr::defer(gpu_collect_text_max_share(old_share))

  n <- 2e5L
  want <- sprintf("m410-%07d", c(1L, 2L, n))
  ptr <- unclass(tbl_gpu(data.frame(g = sprintf("m410-%07d", seq_len(n))), lazy = FALSE))$ptr
  hits <- gpu_sorted_hits()[["collect_text"]]
  expect_identical(gpu_collect(ptr, "g")$g[c(1L, 2L, n)], want)
  expect_identical(gpu_sorted_hits()[["collect_text"]] - hits, 1)
  # R's copies of the strings go here, so the route has to make every one again
  gc()
  before <- gpu_alloc_used_bytes()

  failed <- 0L
  # from 1.5 MB on: smaller rooms fail at the result vector, before the route
  for (room in c(1.5, 2, 2.5, 3, 4, 5, 6, 8)) {
    got <- p410m_with_room(room, gpu_collect(ptr, "g")$g[c(1L, 2L, n)])
    if (identical(got, want)) {
      succeed()
    } else {
      failed <- failed + 1L
      expect_match(got, "memory|allocate", info = paste(room, "MB"))
    }
    gc()
    expect_identical(gpu_alloc_used_bytes(), before, info = paste(room, "MB"))
  }
  expect_gt(failed, 0L)

  # and the route works afterwards
  hits <- gpu_sorted_hits()[["collect_text"]]
  expect_identical(gpu_collect(ptr, "g")$g[c(1L, 2L, n)], want)
  expect_identical(gpu_sorted_hits()[["collect_text"]] - hits, 1)
})
