# #9, second round: what the review of the first one asked for, beside the
# acceptance tests (test-parity-9-decide.R pins the == and head() cases).

r9_write <- function(df, row_group_size = 1000L, envir = parent.frame()) {
  pq_write(df, row_group_size = row_group_size, envir = envir)
}

# The first version of the sample's order and pick, which grew its vectors.
r9_spread_ref <- function(n) {
  if (n <= 2L) return(seq_len(n))
  out <- c(1L, n)
  gaps <- list(c(1L, n))
  while (length(gaps) > 0L) {
    mids <- integer()
    nxt <- list()
    for (g in gaps) {
      if (g[[2L]] - g[[1L]] < 2L) next
      m <- (g[[1L]] + g[[2L]]) %/% 2L
      mids <- c(mids, m)
      nxt <- c(nxt, list(c(g[[1L]], m), c(m, g[[2L]])))
    }
    out <- c(out, mids)
    gaps <- nxt
  }
  out
}

r9_pick_ref <- function(est, limit) {
  pick <- integer()
  acc <- 0
  for (i in r9_spread_ref(length(est$hi))) {
    b <- est$str_hi[[i]]
    if (length(pick) == 0L || acc + b <= limit) {
      pick <- c(pick, i)
      acc <- acc + b
    }
    if (acc >= limit) break
  }
  sort(pick)
}

test_that("the sample's order is the same as before and is built round by round", {
  for (n in c(0L, 1L, 2L, 3L, 4L, 5L, 8L, 9L, 17L, 100L, 1000L, 4097L)) {
    nxt <- stream_spread(n)
    got <- integer()
    repeat {
      round <- nxt()
      if (length(round) == 0L) break
      got <- c(got, round)
    }
    expect_identical(got, r9_spread_ref(n), info = n)
    expect_setequal(got, seq_len(n))
  }
  set.seed(9)
  for (n in c(1L, 2L, 7L, 50L, 400L)) {
    est <- list(hi = numeric(n), str_hi = round(runif(n, 0, 100)))
    for (limit in c(0, 30, 250, 2000, 1e9)) {
      expect_identical(stream_pick_sample(est, limit), r9_pick_ref(est, limit), info = paste(n, limit))
    }
  }
  # a sample that stops early doesn't build the rest of a large file's order
  est <- list(hi = numeric(2e5), str_hi = rep(100, 2e5))
  expect_length(stream_pick_sample(est, 450), 4L)
})

test_that("a summary streams when the footer says the file is over the budget, though the sample says it fits", {
  skip_if_no_gpu()
  n <- 20000L
  # row groups 6 to 10 hold long strings (4 distinct values, so dictionary
  # encoded: the footer counts every row at 300 bytes); the others, "a". The
  # sample skips the long ones as too large for it and sees only short ones.
  s <- rep("a", n)
  long <- 5001:10000
  s[long] <- strrep(c("p", "q", "r", "t"), 300L)[long %% 4L + 1L]
  df <- data.frame(id = seq_len(n), x = seq_len(n) / 3, s = s, stringsAsFactors = FALSE)
  path <- r9_write(df)
  # ~1.9 MB of columns, mostly in the long row groups
  budget <- 1024 * 1024
  pipeline <- function(tb) tb |> summarise(n = n(), sx = sum(x), longest = max(s))
  withr::local_options(cuplyr.stream_budget = budget)
  says <- paste(capture.output(explain(pipeline(read_parquet_gpu(path, lazy = TRUE)))), collapse = "\n")
  expect_match(says, "streamed", fixed = TRUE)
  stream_last_run(reset = TRUE)
  got <- oracle_normalize(collect(pipeline(read_parquet_gpu(path, lazy = TRUE))))
  run <- stream_last_run()
  expect_false(is.null(run))
  expect_gt(run$chunks, 1L)
  expect_equal(got, oracle_normalize(pipeline(tibble::as_tibble(df))))
  # a plan that is not a summary is read in one piece (it fits as far as
  # anything counted shows), never refused for the footer's guess
  stream_last_run(reset = TRUE)
  got <- oracle_normalize(collect(read_parquet_gpu(path, lazy = TRUE) |> filter(id > 19990L)))
  expect_equal(got, oracle_normalize(filter(tibble::as_tibble(df), id > 19990L)))
  expect_null(stream_last_run())
})

test_that("the sample and the count read the files' footers once", {
  skip_if_no_gpu()
  n <- 20000L
  s <- rep("a", n)
  s[seq(1L, n, by = 1000L)] <- strrep("z", 300L)
  df <- data.frame(id = seq_len(n), s = s, stringsAsFactors = FALSE)
  path <- r9_write(df)
  probes <- 0L
  probe <- parquet_probe
  local_mocked_bindings(parquet_probe = function(paths) {
    probes <<- probes + 1L
    probe(paths)
  })
  # the footer says ~6 MB, the data ~110 KB: refused at 32 KB only after the
  # unsampled row groups are counted, in several reads
  withr::local_options(cuplyr.stream_budget = 32 * 1024)
  expect_error(collect(read_parquet_gpu(path, lazy = TRUE)), class = "cuplyr_error_stream_too_large")
  # (the scan's own open probes the footer once; the reads of the sample and of
  # the count together once more)
  expect_lte(probes, 3L)
})

test_that("an out-of-memory error after a scan streamed is final, but memory is freed first", {
  skip_if_no_gpu()
  i <- seq_len(20000L)
  df <- data.frame(id = i, g = (i * 7L) %% 13L, x = (i %% 101L) / 4, y = i / 7)
  path <- r9_write(df)
  withr::defer(gpu_oom_inject(0))
  # ~400 KB of columns: within the budget but over half of it, so the summary
  # streams, and the chunk that runs out of memory is not split away
  withr::local_options(cuplyr.stream_budget = 600 * 1024)
  gc_calls <- 0L
  local_mocked_bindings(gpu_gc = function(...) {
    gc_calls <<- gc_calls + 1L
    invisible(NULL)
  })
  stream_last_run(reset = TRUE)
  gpu_oom_inject(1000)
  expect_error(collect(read_parquet_gpu(path, lazy = TRUE) |> group_by(g) |> summarise(s = sum(x), t = sum(y))))
  gpu_oom_inject(0)
  expect_identical(stream_last_run()$runs, 1L)
  expect_gte(gc_calls, 1L)
})
