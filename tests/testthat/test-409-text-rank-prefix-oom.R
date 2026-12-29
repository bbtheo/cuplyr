# #409: a text sort key after other keys is judged by estimates of those keys and of the
# text before anything is ranked. Out of GPU memory in those estimates, the route gives up:
# the string sort runs, no hit is counted, and the out-of-memory retry is not involved.

test_that("arrange() out of GPU memory in the estimate of the keys before a text key sorts the text", {
  skip_if_no_gpu()
  old <- gpu_sorted_min_rows(c(text_rank = 10000L, arrange = 4000000L,
                               arrange_string = .Machine$integer.max))
  withr::defer(gpu_sorted_min_rows(old))
  withr::local_options(cuplyr.fallback = "error")
  withr::defer(gpu_oom_inject(0L))
  withr::local_seed(14)
  n <- 12000L
  d <- tibble::tibble(k = sample.int(9L, n, TRUE),
                      g = sample(c("b", "a", "c", NA, "aa", "\u00e9"), n, TRUE),
                      i = seq_len(n))
  g <- tbl_gpu(d, lazy = FALSE)
  # the same call without the fault ranks g: the fault, not the rule, leaves it as text
  expect_equal(p16_hits("text_rank", collect(arrange(g, k, g))), 1)
  orig <- gpu_arrange
  armed <- TRUE
  local_mocked_bindings(gpu_arrange = function(...) {
    if (armed) {
      armed <<- FALSE
      # k is no text and ascending without nulls: the first allocation is the estimate of k
      gpu_oom_inject(1L)
    }
    orig(...)
  })
  gc()
  before <- gpu_alloc_used_bytes()
  hits <- p16_hits("text_rank", res <- collect(arrange(g, k, g)))
  expect_false(armed)
  expect_identical(gpu_oom_inject_remaining(), 0L)
  expect_equal(hits, 0)
  expect_equal(tibble::as_tibble(res), dplyr::arrange(d, k, g))
  gc()
  expect_lte(gpu_alloc_used_bytes(), before)
})
