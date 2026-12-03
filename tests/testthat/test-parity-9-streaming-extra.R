# #9: streaming of parquet plans, beyond the acceptance tests: the chunk loop's
# own behaviour (an out-of-memory chunk split in two, files with different row
# group sizes, what is raised once, the folded groups of a summary), the row
# groups a pushed filter skips, the merge of NaN and na.rm, the plan notice of a
# summary at the verb, explain() lines, the verb an error names, the memory cap
# hooks and the option.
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
  pipeline <- function(tb) tb |> filter(id %% 500L == 0L)
  want <- oracle_normalize(pipeline(tibble::as_tibble(df)))
  # a budget that gives chunks of two row groups (the plan reads 6 columns of
  # about 30 bytes a row: 595 KB in all, so it streams)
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
  # (595 KB of columns against 500 KB: the scan is over the budget, so it streams)
  withr::local_options(cuplyr.stream_budget = 500 * 1024)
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

test_that("the budget is read as bytes: 0 streams every scan, a file that fits never does", {
  skip_if_no_gpu()
  df <- x9_df()
  path <- x9_write(df)
  withr::local_options(cuplyr.stream_budget = 0)
  stream_last_run(reset = TRUE)
  # nothing may be kept at a budget of 0
  expect_error(collect(read_parquet_gpu(path, lazy = TRUE) |> filter(id <= 3L)),
               class = "cuplyr_error_stream_too_large")
  # one row group is one chunk when its columns are over the budget
  one <- x9_write(df, row_group_size = 1e6)
  stream_last_run(reset = TRUE)
  withr::local_options(cuplyr.stream_budget = x9_budget)
  expect_error(collect(read_parquet_gpu(one, lazy = TRUE) |> filter(id <= 3L) |> mutate(w = id + 1L)),
               NA)
  expect_equal(stream_last_run()$chunks, 1L)
  # and a plan whose scan fits the budget is read as it always was
  withr::local_options(cuplyr.stream_budget = 1024^2)
  stream_last_run(reset = TRUE)
  expect_equal(nrow(collect(read_parquet_gpu(path, lazy = TRUE) |> filter(id <= 3L))), 3L)
  expect_null(stream_last_run())
})

test_that("explain() counts the chunks and names the budget", {
  skip_if_no_gpu()
  path <- x9_write(x9_df())
  withr::local_options(cuplyr.stream_budget = x9_budget)
  out <- paste(capture.output(explain(read_parquet_gpu(path, lazy = TRUE) |> filter(id > 5L))), collapse = "\n")
  expect_match(out, "streamed: [0-9]+ chunks of row groups, budget 64 KB")
})

# --- round 2: the rule for what streams, the one-piece guard, the safety net ------

test_that("head() of a streamed chain stops reading once it has its rows", {
  skip_if_no_gpu()
  df <- x9_df()
  path <- x9_write(df)
  pipeline <- function(tb) tb |> filter(id %% 2L == 0L) |> head(5)
  want <- oracle_normalize(pipeline(tibble::as_tibble(df)))
  r <- x9_run(path, pipeline)
  expect_equal(r$got, want)
  # the first row group holds 500 matching rows: nothing else is read
  expect_lt(r$run$rows_read, 20000)
  expect_equal(r$run$chunks, 1L)
  # rows only later row groups have: the early ones are skipped by their
  # statistics, the first one kept has the rows and the rest is not read
  pipeline2 <- function(tb) tb |> filter(id > 9500L) |> mutate(w = id * 2L) |> slice_head(n = 7)
  r2 <- x9_run(path, pipeline2)
  expect_equal(r2$got, oracle_normalize(pipeline2(tibble::as_tibble(df))))
  expect_lte(r2$run$rows_read, 1000)
  expect_equal(r2$run$chunks, 1L)
  # rows a filter the reader can't take finds only late: the early chunks are
  # read, the rest are not
  pipeline2b <- function(tb) tb |> filter(id * 2L > 19000L) |> mutate(w = id * 2L) |> slice_head(n = 7)
  r2b <- x9_run(path, pipeline2b)
  expect_equal(r2b$got, oracle_normalize(pipeline2b(tibble::as_tibble(df))))
  expect_lt(r2b$run$rows_read, 20000)
  expect_gt(r2b$run$chunks, 1L)
  # a head() over more rows than the file has
  r3 <- x9_run(path, function(tb) tb |> filter(id <= 30L) |> head(100))
  expect_equal(nrow(r3$got), 30L)
  # other slices keep naming the verb the user wrote
  withr::local_options(cuplyr.stream_budget = x9_budget)
  cnd <- expect_error(collect(read_parquet_gpu(path, lazy = TRUE) |> slice_tail(n = 3)),
                      class = "cuplyr_error_stream_too_large")
  expect_match(cnd$verb, "tail")
})

test_that("a grouped filter that calls a window function does not stream, one that doesn't does", {
  skip_if_no_gpu()
  df <- x9_df()
  path <- x9_write(df)
  withr::local_options(cuplyr.stream_budget = x9_budget)
  cnd <- expect_error(
    collect(read_parquet_gpu(path, lazy = TRUE) |> group_by(g) |> filter(n() > 5L) |> summarise(s = sum(x))),
    class = "cuplyr_error_stream_too_large"
  )
  expect_match(cnd$verb, "window")
  stream_last_run(reset = TRUE)
  got <- collect(read_parquet_gpu(path, lazy = TRUE) |> group_by(g) |> filter(y > 3L) |>
                   summarise(n = n(), s = sum(x, na.rm = TRUE)))
  expect_gt(stream_last_run()$chunks, 1L)
  want <- tibble::as_tibble(df) |> group_by(g) |> filter(y > 3L) |> summarise(n = n(), s = sum(x, na.rm = TRUE))
  expect_equal(oracle_normalize(got), oracle_normalize(want))
})

test_that("a plan that streams records what it read even when it then fails", {
  skip_if_no_gpu()
  path <- x9_write(x9_df())
  withr::local_options(cuplyr.stream_budget = x9_budget)
  stream_last_run(reset = TRUE)
  expect_error(collect(read_parquet_gpu(path, lazy = TRUE) |> arrange(x)), class = "cuplyr_error_stream_too_large")
  expect_gte(stream_last_run()$chunks, 1L)
  expect_gt(stream_last_run()$rows_read, 0)
})

test_that("a table a plan uses twice is read in one piece, so a large one is refused first", {
  skip_if_no_gpu()
  df <- x9_df()
  path <- x9_write(df)
  withr::local_options(cuplyr.stream_budget = x9_budget)
  a <- read_parquet_gpu(path, lazy = TRUE)
  cnd <- expect_error(collect(a |> inner_join(a, by = "id")), class = "cuplyr_error_stream_too_large")
  expect_match(conditionMessage(cnd), "one piece")
  # the same plan with room is the self-join dplyr gives
  withr::local_options(cuplyr.stream_budget = 1024^3)
  a <- read_parquet_gpu(path, lazy = TRUE)
  got <- collect(a |> select(id, g) |> inner_join(a |> select(id, y), by = "id"))
  want <- tibble::as_tibble(df) |> select(id, g) |> inner_join(tibble::as_tibble(df) |> select(id, y), by = "id")
  expect_equal(oracle_normalize(got), oracle_normalize(want))
})

test_that("a plan that was not streamed and runs out of memory is not run again streamed", {
  skip_if_no_gpu()
  df <- x9_df()
  path <- x9_write(df)
  withr::local_options(cuplyr.stream_budget = NULL)
  withr::local_envvar(CUPLYR_STREAM_BUDGET = NA)
  withr::defer(gpu_oom_inject(0))
  pipeline <- function(tb) tb |> filter(id %% 1000L == 0L) |> select(id, g)
  stream_last_run(reset = TRUE)
  # (the step's own retry fails too): today's out-of-memory error, nothing streamed
  gpu_oom_inject(2)
  expect_error(collect(pipeline(read_parquet_gpu(path, lazy = TRUE))), class = "cuplyr_error_gpu_oom")
  gpu_oom_inject(0)
  expect_null(stream_last_run())
  # and with one failure the step's retry gives the answer
  gpu_oom_inject(1)
  got <- oracle_normalize(collect(pipeline(read_parquet_gpu(path, lazy = TRUE))))
  gpu_oom_inject(0)
  expect_null(stream_last_run())
  expect_equal(got, oracle_normalize(pipeline(tibble::as_tibble(df))))
})

test_that("the footer estimate of a dictionary-encoded string column is not the pages' size", {
  skip_if_no_gpu()
  skip_if_not_installed("duckdb")
  skip_if_not_installed("DBI")
  n <- 20000L
  i <- seq_len(n)
  labels <- paste0(strrep("x", 95L), "-", letters[1:8])
  df <- data.frame(k = labels[(i %% 8L) + 1L], u = paste0("id-", i), stringsAsFactors = FALSE)
  chars <- sum(nchar(df$k))
  duck <- withr::local_tempfile(fileext = ".parquet")
  con <- DBI::dbConnect(duckdb::duckdb())
  duckdb::duckdb_register(con, "x9d", df)
  DBI::dbExecute(con, sprintf("COPY x9d TO '%s' (FORMAT PARQUET, ROW_GROUP_SIZE 5000)", duck))
  duckdb::duckdb_unregister(con, "x9d")
  DBI::dbDisconnect(con, shutdown = TRUE)
  paths <- c(duckdb = duck, gpu = pq_write(df, row_group_size = 5000L))
  for (nm in names(paths)) {
    est <- stream_estimate(read_parquet_gpu(paths[[nm]], lazy = TRUE)$lazy_ops$scan)
    # `lo` is what the pages hold (not the 1.9 MB the column decodes to); `hi`
    # sizes the dictionary column by its values' lengths, so it is not under it
    expect_gt(sum(est$hi), 0.95 * chars, label = paste(nm, "hi"))
    expect_lt(sum(est$lo), sum(est$hi) / 2, label = paste(nm, "lo"))
  }
  # a streamed plan over it is the dplyr answer, in several chunks
  run <- x9_run(paths[["duckdb"]], function(tb) tb |> group_by(k) |> summarise(n = n()), budget = 512 * 1024)
  expect_gt(run$run$chunks, 2L)
  expect_equal(run$got, oracle_normalize(tibble::as_tibble(df) |> group_by(k) |> summarise(n = n())))
})

test_that("explain() leaves out the scans a plan reads whole, and prints what the run does for both plans", {
  skip_if_no_gpu()
  path <- x9_write(x9_df())
  withr::local_options(cuplyr.stream_budget = x9_budget)
  text <- function(x, ...) paste(capture.output(explain(x, ...)), collapse = "\n")
  a <- read_parquet_gpu(path, lazy = TRUE)
  expect_no_match(text(a |> inner_join(a, by = "id")), "stream")
  q <- read_parquet_gpu(path, lazy = TRUE) |> filter(id > 5L) |> group_by(g) |> summarise(n = n())
  expect_match(text(q, optimized = TRUE), "streamed: [0-9]+ chunks")
  expect_match(text(q, optimized = FALSE), "streamed: [0-9]+ chunks")
  # a scan the optimized plan reads one column of fits, and so does not stream
  withr::local_options(cuplyr.stream_budget = 120 * 1024)
  q2 <- read_parquet_gpu(path, lazy = TRUE) |> select(b) |> filter(b)
  expect_no_match(text(q2, optimized = TRUE), "stream")
  expect_no_match(text(q2, optimized = FALSE), "stream")
})

test_that("a step that runs on the CPU names itself when its input is too large", {
  skip_if_no_gpu()
  df <- x9_df()
  path <- x9_write(df)
  withr::local_options(cuplyr.stream_budget = x9_budget, cuplyr.fallback = "silent")
  q <- function() read_parquet_gpu(path, lazy = TRUE)
  cnd <- expect_error(collect(q() |> mutate(z = rev(x))), class = "cuplyr_error_stream_too_large")
  expect_identical(cnd$verb, "mutate()")
  cnd <- expect_error(collect(q() |> slice_sample(n = 3)), class = "cuplyr_error_stream_too_large")
  expect_identical(cnd$verb, "slice_sample()")
  # with the rows filtered first it runs on the CPU as it does for any table
  got <- collect(q() |> filter(id %% 1000L == 0L) |> mutate(z = rev(x)))
  want <- tibble::as_tibble(df) |> filter(id %% 1000L == 0L) |> mutate(z = rev(x))
  expect_equal(oracle_normalize(got), oracle_normalize(want))
})

# --- round 3: row groups skipped by statistics, folds, explain() per scan, verbs --

test_that("only the row groups the pushed filter keeps are sized and read", {
  skip_if_no_gpu()
  df <- x9_df()
  path <- x9_write(df)
  # id > 17000 keeps the last 3 of 20 row groups (about 49 KB of the columns
  # read): over half of the budget, so the summary streams, over those only
  pipeline <- function(tb) tb |> filter(id > 17000L) |> group_by(g) |> summarise(n = n(), s = sum(x, na.rm = TRUE))
  r <- x9_run(path, pipeline)
  expect_false(is.null(r$run))
  expect_equal(r$run$rows_read, 3000)
  expect_equal(r$got, oracle_normalize(pipeline(tibble::as_tibble(df))))
  # the estimate of the optimized scan, before and after the pruning
  node <- optimize_ast(pipeline(read_parquet_gpu(path, lazy = TRUE))$lazy_ops)
  while (!identical(node$type, "source")) node <- node$input
  scan <- node$scan
  est <- stream_estimate(scan)
  kept <- stream_prune(scan, est)
  expect_length(est$hi, 20L)
  expect_identical(kept$index, 17:19)
  # a filter that keeps no row group: nothing to stream, the empty answer
  pipeline0 <- function(tb) tb |> filter(id > 50000L) |> select(id, x)
  r0 <- x9_run(path, pipeline0)
  expect_null(r0$run)
  expect_equal(nrow(r0$got), 0L)
})

test_that("a summary whose groups are too many to hold is refused when folded, naming summarise()", {
  skip_if_no_gpu()
  df <- x9_df()
  path <- x9_write(df)
  withr::local_options(cuplyr.stream_budget = x9_budget)
  stream_last_run(reset = TRUE)
  # every id is its own group: the partials only grow as they are combined
  cnd <- expect_error(
    collect(read_parquet_gpu(path, lazy = TRUE) |> group_by(id) |> summarise(s = sum(x, na.rm = TRUE))),
    class = "cuplyr_error_stream_too_large", regexp = "groups of the summary"
  )
  expect_identical(cnd$verb, "summarise()")
  expect_gt(stream_last_run()$chunks, 1L)
  # with fewer groups the folds stay small and the answer is dplyr's
  pipeline <- function(tb) tb |> mutate(k = id %% 300L) |> group_by(k) |> summarise(s = sum(x, na.rm = TRUE), n = n())
  r <- x9_run(path, pipeline)
  expect_gt(r$run$chunks, 1L)
  expect_equal(r$got, oracle_normalize(pipeline(tibble::as_tibble(df))))
})

test_that("explain() puts the stream line under the scan that streams, not every scan of its file", {
  skip_if_no_gpu()
  df <- x9_df()
  path <- x9_write(df)
  withr::local_options(cuplyr.stream_budget = x9_budget)
  # the left scan keeps one row group by its filter and is read whole; the
  # right one (every row) streams its count
  q <- function() {
    read_parquet_gpu(path, lazy = TRUE) |>
      filter(id <= 1000L) |>
      left_join(read_parquet_gpu(path, lazy = TRUE) |> count(g), by = "g")
  }
  for (optimized in c(TRUE, FALSE)) {
    out <- capture.output(explain(q(), optimized = optimized))
    expect_identical(sum(grepl("streamed:", out)), 1L, info = optimized)
  }
  stream_last_run(reset = TRUE)
  got <- collect(q())
  expect_false(is.null(stream_last_run()))
  want <- tibble::as_tibble(df) |> filter(id <= 1000L) |> left_join(tibble::as_tibble(df) |> count(g), by = "g")
  expect_equal(oracle_normalize(got, arrange_by = "id"), oracle_normalize(want, arrange_by = "id"))
})

test_that("a collect() inside a verb on a data frame is named collect(), not that verb", {
  skip_if_no_gpu()
  path <- x9_write(x9_df())
  withr::local_options(cuplyr.stream_budget = x9_budget)
  big <- read_parquet_gpu(path, lazy = TRUE) |> mutate(x1 = x + 1)
  got <- NULL
  dplyr::mutate(data.frame(a = 1), n = {
    got <<- tryCatch(collect(big), cuplyr_error_stream_too_large = function(e) e)
    1
  })
  expect_s3_class(got, "cuplyr_error_stream_too_large")
  expect_identical(got$verb, "collect() or compute()")
  # and a summary computed at the verb names summarise() wherever it is called from
  f <- function(tb) tb |> group_by(g) |> summarise(s = sum(y), md = median(x))
  cnd <- expect_error(collect(f(read_parquet_gpu(path, lazy = TRUE))), class = "cuplyr_error_stream_too_large")
  expect_identical(cnd$verb, "summarise()")
})

test_that("a streamed summary of a scan that fits the budget refuses nothing", {
  skip_if_no_gpu()
  df <- x9_df()
  path <- x9_write(df)
  # 20 row groups of id, x: 245 KB, over half of a 400 KB budget, so the summary
  # streams; its 20,000 groups take more than a quarter of the budget, which
  # would be refused for a scan over the budget
  pipeline <- function(tb) tb |> group_by(id) |> summarise(s = sum(x, na.rm = TRUE))
  r <- x9_run(path, pipeline, budget = 400 * 1024)
  expect_false(is.null(r$run))
  expect_equal(r$got, oracle_normalize(pipeline(tibble::as_tibble(df))))
})

test_that("chunks a filter the reader can't take empties: a summary of no rows, a table of none", {
  skip_if_no_gpu()
  df <- x9_df()
  path <- x9_write(df)
  # (`id * 2L < 0L` is not a comparison of a column with a value, so the reader
  # skips no row group by it: every chunk is read and comes out empty)
  for (pipeline in list(
    function(tb) tb |> filter(id * 2L < 0L) |> summarise(n = n(), s = sum(x), m = mean(x), a = any(b)),
    function(tb) tb |> filter(id * 2L < 0L) |> group_by(g) |> summarise(n = n(), mn = min(z)),
    function(tb) tb |> filter(id * 2L > 31000L) |> group_by(g) |> summarise(n = n(), s = sum(y)),
    function(tb) tb |> filter(id * 2L < 0L) |> select(id, x)
  )) {
    want <- withCallingHandlers(
      oracle_normalize(pipeline(tibble::as_tibble(df))),
      warning = function(w) invokeRestart("muffleWarning")
    )
    r <- withCallingHandlers(x9_run(path, pipeline), warning = function(w) invokeRestart("muffleWarning"))
    expect_gt(r$run$chunks, 1L)
    expect_equal(r$got, want)
    oracle_expect_exact(r$got, want)
  }
})
