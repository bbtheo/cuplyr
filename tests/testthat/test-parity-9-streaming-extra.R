# #9: streaming of parquet plans, beyond the acceptance tests: the chunk loop's
# own behaviour (an out-of-memory chunk split in two, files with different row
# group sizes, what is raised once), the merge of NaN and na.rm, the plan
# notice of a summary at the verb, the memory cap hooks and the option.
#
# Streaming is forced with `cuplyr.stream_budget` over files of a few hundred KB
# in 1000-row row groups (about 28 KB each on the device).

x9_budget <- 64 * 1024

x9_df <- function(n = 20000L) {
  i <- seq_len(n)
  data.frame(
    id = i,
    g = (i * 7L) %% 13L,
    x = ifelse(i %% 29L == 0L, NA, (i %% 101L) / 4),
    z = ifelse(i %% 31L == 0L, NaN, (i %% 53L) / 8),
    y = i %% 1000L,
    b = i %% 3L == 0L
  )
}

x9_write <- function(df, row_group_size = 1000L, envir = parent.frame()) {
  pq_write(df, row_group_size = row_group_size, envir = envir)
}

# `pipeline` over a lazy read of `path` under `budget`, with the run it made
x9_run <- function(path, pipeline, budget = x9_budget) {
  withr::local_options(cuplyr.stream_budget = budget)
  stream_last_run(reset = TRUE)
  got <- oracle_normalize(collect(pipeline(read_parquet_gpu(path, lazy = TRUE))))
  list(got = got, run = stream_last_run())
}

test_that("na.rm = TRUE means, sums and extremes with NaN and NA values merge as in one piece", {
  skip_if_no_gpu()
  df <- x9_df()
  path <- x9_write(df)
  for (pipeline in list(
    function(tb) tb |> group_by(g) |> summarise(m = mean(z, na.rm = TRUE), s = sum(z, na.rm = TRUE), n = n()),
    function(tb) tb |> group_by(g) |> summarise(m = mean(x, na.rm = TRUE), mn = min(z, na.rm = TRUE), mx = max(z, na.rm = TRUE)),
    function(tb) tb |> summarise(m = mean(z), s = sum(z, na.rm = TRUE), mn = min(y), mx = max(y, na.rm = TRUE)),
    function(tb) tb |> filter(g == 3L) |> summarise(m = mean(y, na.rm = TRUE), a = any(b), al = all(b, na.rm = TRUE))
  )) {
    want <- oracle_normalize(pipeline(tibble::as_tibble(df)))
    r <- x9_run(path, pipeline)
    expect_gt(r$run$chunks, 1L)
    expect_equal(r$got, want)
    oracle_expect_exact(r$got, want)
  }
})

test_that("a chunk that runs out of memory is read again in two halves", {
  skip_if_no_gpu()
  df <- x9_df()
  path <- x9_write(df)
  pipeline <- function(tb) tb |> filter(id %% 500L == 0L) |> select(id, g, x)
  want <- oracle_normalize(pipeline(tibble::as_tibble(df)))
  # a budget that gives chunks of about three row groups (the plan reads 3 columns
  # of 16 bytes a row: 328 KB in all)
  withr::defer(gpu_oom_inject(0))
  base <- x9_run(path, pipeline, budget = 500 * 1024)
  gpu_oom_inject(1)
  split <- x9_run(path, pipeline, budget = 500 * 1024)
  expect_identical(gpu_oom_inject_remaining(), 0L)
  expect_equal(split$run$chunks, base$run$chunks + 1L)
  expect_equal(split$run$rows_read, base$run$rows_read)
  expect_equal(split$got, want)
  oracle_expect_exact(split$got, want)
})

test_that("a row group that does not fit even alone is a classed error", {
  skip_if_no_gpu()
  path <- x9_write(x9_df())
  withr::defer(gpu_oom_inject(0))
  withr::local_options(cuplyr.stream_budget = 700 * 1024)
  gpu_oom_inject(100)
  expect_error(collect(read_parquet_gpu(path, lazy = TRUE) |> filter(id %% 500L == 0L)),
               class = "cuplyr_error_stream_too_large", regexp = "row group")
  gpu_oom_inject(0)
  # the session still works
  expect_equal(nrow(collect(read_parquet_gpu(path, lazy = TRUE) |> filter(id == 5L))), 1L)
})

test_that("files with different row group sizes stream as one table", {
  skip_if_no_gpu()
  df <- x9_df()
  paths <- c(x9_write(df[1:7000, ], row_group_size = 2500L),
             x9_write(df[7001:12000, ], row_group_size = 700L),
             x9_write(df[12001:20000, ], row_group_size = 1000L))
  pipeline <- function(tb) tb |> filter(y > 10L) |> group_by(g) |> summarise(n = n(), s = sum(x, na.rm = TRUE))
  want <- oracle_normalize(pipeline(tibble::as_tibble(df)))
  withr::local_options(cuplyr.stream_budget = x9_budget)
  stream_last_run(reset = TRUE)
  got <- oracle_normalize(collect(pipeline(read_parquet_gpu(paths, lazy = TRUE))))
  expect_gt(stream_last_run()$chunks, 3L)
  expect_equal(got, want)
  oracle_expect_exact(got, want)
  # in file order, a chunk running over a file boundary
  pipeline2 <- function(tb) tb |> filter(id %% 777L == 0L) |> select(id)
  got2 <- oracle_normalize(collect(pipeline2(read_parquet_gpu(paths, lazy = TRUE))))
  expect_equal(got2, oracle_normalize(pipeline2(tibble::as_tibble(df))))
})

test_that("a join of two streamed inputs and a streamed input under a join", {
  skip_if_no_gpu()
  df <- x9_df()
  path <- x9_write(df)
  right <- data.frame(id = seq(200L, 20000L, by = 200L), tag = sprintf("t%03d", seq(200L, 20000L, by = 200L)))
  withr::local_options(cuplyr.stream_budget = x9_budget)
  stream_last_run(reset = TRUE)
  got <- collect(
    read_parquet_gpu(path, lazy = TRUE) |>
      filter(id %% 400L == 0L) |>
      inner_join(read_parquet_gpu(x9_write(right), lazy = TRUE), by = "id") |>
      select(id, g, tag)
  )
  expect_false(is.null(stream_last_run()))
  want <- tibble::as_tibble(df) |> filter(id %% 400L == 0L) |> inner_join(right, by = "id") |> select(id, g, tag)
  expect_equal(oracle_normalize(got), oracle_normalize(want))
})

test_that("a warning of the chain is raised once for the whole scan", {
  skip_if_no_gpu()
  df <- x9_df()
  df$y[df$y > 995L] <- 2000000000L
  path <- x9_write(df)
  pipeline <- function(tb) tb |> mutate(w = y + y) |> group_by(g) |> summarise(s = sum(w, na.rm = TRUE))
  want <- withCallingHandlers(
    oracle_normalize(pipeline(tibble::as_tibble(df))),
    warning = function(w) invokeRestart("muffleWarning")
  )
  withr::local_options(cuplyr.stream_budget = x9_budget)
  ws <- character()
  got <- withCallingHandlers(
    oracle_normalize(collect(pipeline(read_parquet_gpu(path, lazy = TRUE)))),
    warning = function(w) {
      ws[[length(ws) + 1L]] <<- conditionMessage(w)
      invokeRestart("muffleWarning")
    }
  )
  expect_equal(got, want)
  expect_length(ws, 1L)
})

test_that("an integer sum() at the verb streams and its notice is still given", {
  skip_if_no_gpu()
  df <- x9_df()
  path <- x9_write(df)
  withr::local_options(cuplyr.stream_budget = x9_budget, cuplyr.plan_break = "warn")
  stream_last_run(reset = TRUE)
  expect_warning(
    res <- read_parquet_gpu(path, lazy = TRUE) |> filter(id > 100L) |> group_by(g) |> summarise(s = sum(y)),
    class = "cuplyr_warning_plan_break"
  )
  # the sum ran at the verb, in chunks
  expect_gt(stream_last_run()$chunks, 1L)
  want <- tibble::as_tibble(df) |> filter(id > 100L) |> group_by(g) |> summarise(s = sum(y))
  got <- oracle_normalize(collect(res))
  expect_equal(got, oracle_normalize(want))
  oracle_expect_exact(got, oracle_normalize(want))
})

test_that("a streamed plan under the memory cap stays under it", {
  skip_if_no_gpu()
  n <- 400000L
  i <- seq_len(n)
  df <- data.frame(g = (i * 7L) %% 13L, x = (i %% 101L) / 4, y = i %% 1000L)
  path <- x9_write(df, row_group_size = 20000L)
  withr::local_options(cuplyr.stream_budget = NULL)
  withr::local_envvar(CUPLYR_STREAM_BUDGET = NA)
  # the plan reads 20 bytes a row: 8 MB, against a cap of 8 MB
  cap <- 8 * 1024^2
  gpu_test_memory_cap(cap)
  withr::defer(gpu_test_memory_cap(0))
  expect_lte(gpu_allocatable_bytes(), cap)
  stream_last_run(reset = TRUE)
  got <- collect(read_parquet_gpu(path, lazy = TRUE) |>
                   filter(y > 5L) |> group_by(g) |> summarise(n = n(), s = sum(x)))
  expect_gt(stream_last_run()$chunks, 1L)
  expect_lte(gpu_test_memory_cap_state()$peak, cap)
  expect_gt(gpu_test_memory_cap_state()$peak, 0)
  want <- tibble::as_tibble(df) |> filter(y > 5L) |> group_by(g) |> summarise(n = n(), s = sum(x))
  expect_equal(oracle_normalize(got), oracle_normalize(want))
  gpu_test_memory_cap(0)
  expect_identical(as.numeric(gpu_test_memory_cap_state()$cap), 0)
})

test_that("the budget is read as bytes: 0 streams every scan, a single row group never does", {
  skip_if_no_gpu()
  df <- x9_df()
  withr::local_options(cuplyr.stream_budget = 0)
  path <- x9_write(df)
  stream_last_run(reset = TRUE)
  # nothing may be kept at a budget of 0
  expect_error(collect(read_parquet_gpu(path, lazy = TRUE) |> filter(id <= 3L)),
               class = "cuplyr_error_stream_too_large")
  one <- x9_write(df, row_group_size = 1e6)
  stream_last_run(reset = TRUE)
  withr::local_options(cuplyr.stream_budget = x9_budget)
  expect_equal(nrow(collect(read_parquet_gpu(one, lazy = TRUE) |> filter(id <= 3L))), 3L)
  expect_null(stream_last_run())
})

test_that("explain() counts the chunks and names the budget", {
  skip_if_no_gpu()
  path <- x9_write(x9_df())
  withr::local_options(cuplyr.stream_budget = x9_budget)
  out <- paste(capture.output(explain(read_parquet_gpu(path, lazy = TRUE) |> filter(id > 5L))), collapse = "\n")
  expect_match(out, "streamed: [0-9]+ chunks of row groups, budget 64 KB")
})
