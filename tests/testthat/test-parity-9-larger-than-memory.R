# #9: a lazy parquet plan over a file larger than GPU memory.
#
# The GPU is simulated small: `gpu_test_memory_cap(bytes)` caps the device
# memory cuplyr may allocate (an RMM node that throws out_of_memory past the
# cap); `gpu_test_memory_cap(0)` removes it and `gpu_test_memory_cap_state()`
# gives list(cap, used, peak) in bytes. The file holds about three times the
# cap (9e7 rows, ~1.6 GB on the device), so it can only be answered by
# streaming. The cap also keeps a streaming bug from using the real card: it
# fails as an out-of-memory error at 512 MB instead.
#
# On tools/test-serial.txt: it writes a ~1.6 GB-in-memory file (duckdb, on the
# CPU) under the source tree, holds ~5 GB of host memory while it builds dplyr's
# answer, and installs a cap on its process's memory resource.

big9_cap <- 512 * 1024^2
big9_rows <- 9e7
big9 <- new.env(parent = emptyenv())

big9_done_query <- function(tb) {
  tb |>
    filter(y > 1000L) |>
    group_by(g) |>
    summarise(n = n(), s = sum(x, na.rm = TRUE), m = mean(x, na.rm = TRUE),
              mn = min(y), sy = sum(y), mx = max(x, na.rm = TRUE),
              a = any(b, na.rm = TRUE), al = all(b))
}

big9_select_query <- function(tb) {
  tb |> filter(y == 777L) |> select(g, x, y)
}

# The file, written once per test file, and dplyr's answers to the queries
# above, computed on the same rows in R before the file is read on the GPU.
big9_setup <- function() {
  if (!is.null(big9$path)) return(big9)
  skip_if_not_installed("duckdb")
  skip_if_not_installed("DBI")
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = TRUE)
  dir <- tempfile("stream9-", tmpdir = root)
  dir.create(dir)
  withr::defer(unlink(dir, recursive = TRUE), envir = testthat::teardown_env())

  i <- seq_len(big9_rows)
  df <- data.frame(
    g = (i * 7L) %% 101L,
    x = (i %% 10007L) / 8,
    y = i %% 50000L,
    b = i %% 3L == 0L
  )
  rm(i)
  df$g[seq(1009L, big9_rows, by = 1009L)] <- NA
  df$x[seq(997L, big9_rows, by = 997L)] <- NA
  df$b[seq(499L, big9_rows, by = 499L)] <- NA

  path <- file.path(dir, "big.parquet")
  con <- DBI::dbConnect(duckdb::duckdb())
  duckdb::duckdb_register(con, "big9", df)
  DBI::dbExecute(con, "SET preserve_insertion_order = true")
  DBI::dbExecute(con, sprintf(
    "COPY big9 TO '%s' (FORMAT PARQUET, ROW_GROUP_SIZE 1000000, COMPRESSION 'snappy')", path))
  duckdb::duckdb_unregister(con, "big9")
  DBI::dbDisconnect(con, shutdown = TRUE)

  big9$done <- big9_done_query(tibble::as_tibble(df))
  big9$select <- big9_select_query(tibble::as_tibble(df))
  rm(df)
  gc()
  big9$path <- path
  big9
}

# Run `code` with the cap installed; stop if it isn't (nothing may read the
# file on an uncapped card).
with_big9_cap <- function(code) {
  withr::local_options(cuplyr.stream_budget = NULL)
  withr::local_envvar(CUPLYR_STREAM_BUDGET = NA)
  gpu_test_memory_cap(big9_cap)
  on.exit(gpu_test_memory_cap(0), add = TRUE)
  st <- gpu_test_memory_cap_state()
  if (!identical(as.numeric(st$cap), as.numeric(big9_cap))) {
    stop("the memory cap is not installed; refusing to read the large file")
  }
  force(code)
}

test_that("the cap makes an allocation larger than it fail as out of memory", {
  skip_if_no_gpu()
  with_big9_cap({
    expect_error(tbl_gpu(data.frame(v = numeric(1e8)), lazy = FALSE),
                 class = "cuplyr_error_gpu_oom")
    st <- gpu_test_memory_cap_state()
    expect_lte(st$peak, big9_cap)
  })
  expect_identical(as.numeric(gpu_test_memory_cap_state()$cap), 0)
})

test_that("a filter plus grouped summary over a file larger than GPU memory returns dplyr's answer", {
  skip_if_no_gpu()
  b <- big9_setup()
  with_big9_cap({
    stream_last_run(reset = TRUE)
    res <- big9_done_query(read_parquet_gpu(b$path, lazy = TRUE))
    got <- collect(res)
    run <- stream_last_run()
    expect_false(is.null(run))
    expect_gt(run$chunks %||% 0L, 2L)
    expect_equal(oracle_group_vars(res), oracle_group_vars(b$done))
    got <- oracle_normalize(got)
    want <- oracle_normalize(b$done)
    expect_equal(got, want)
    oracle_expect_exact(got, want)
    st <- gpu_test_memory_cap_state()
    expect_lte(st$peak, big9_cap)
    expect_gt(st$peak, 0)
  })
})

test_that("a filter-only plan over the large file is refused, and its first rows stream", {
  skip_if_no_gpu()
  b <- big9_setup()
  with_big9_cap({
    # (only a plan ending in a mergeable summary or a head() streams: the
    # filtered rows would have to be held whole)
    stream_last_run(reset = TRUE)
    cnd <- expect_error(collect(big9_select_query(read_parquet_gpu(b$path, lazy = TRUE))),
                        class = "cuplyr_error_stream_too_large")
    expect_identical(cnd$verb, "collect() or compute()")
    expect_null(stream_last_run())
    got <- oracle_normalize(collect(big9_select_query(read_parquet_gpu(b$path, lazy = TRUE)) |> head(40)))
    run <- stream_last_run()
    expect_false(is.null(run))
    expect_lt(run$rows_read, big9_rows / 4)
    want <- oracle_normalize(utils::head(b$select, 40))
    expect_equal(got, want)
    oracle_expect_exact(got, want)
    expect_lte(gpu_test_memory_cap_state()$peak, big9_cap)
  })
})

test_that("arrange() of the whole large file and an eager read are classed errors, not OOM", {
  skip_if_no_gpu()
  b <- big9_setup()
  with_big9_cap({
    expect_error(collect(read_parquet_gpu(b$path, lazy = TRUE) |> arrange(x)),
                 class = "cuplyr_error_stream_too_large", regexp = "arrange")
    expect_error(read_parquet_gpu(b$path, lazy = FALSE),
                 class = "cuplyr_error_stream_too_large", regexp = "lazy = TRUE")
    expect_lte(gpu_test_memory_cap_state()$peak, big9_cap)
    # the session still works under the cap afterwards
    expect_equal(collect(tbl_gpu(data.frame(v = 1:3), lazy = TRUE) |> summarise(s = sum(v)))$s, 6L)
  })
})

# --- added after the first review ------------------------------------------------

# Run `code` under a cap of `cap` bytes (smaller than the large file's).
with_small_cap <- function(cap, code) {
  withr::local_options(cuplyr.stream_budget = NULL)
  withr::local_envvar(CUPLYR_STREAM_BUDGET = NA)
  gpu_test_memory_cap(cap)
  on.exit(gpu_test_memory_cap(0), add = TRUE)
  if (!identical(as.numeric(gpu_test_memory_cap_state()$cap), as.numeric(cap))) {
    stop("the memory cap is not installed; refusing to read the file")
  }
  force(code)
}

test_that("a file of long categorical strings larger than the cap streams (dictionary encoding)", {
  skip_if_no_gpu()
  skip_if_not_installed("duckdb")
  skip_if_not_installed("DBI")
  i <- seq_len(2e6)
  labels <- paste0(strrep("x", 95L), "-", letters[1:8])
  df <- data.frame(k = labels[(i %% 8L) + 1L], v = i %% 1000L, stringsAsFactors = FALSE)
  dir <- tempfile("stream9-str-", tmpdir = normalizePath(testthat::test_path("..", "..")))
  dir.create(dir)
  withr::defer(unlink(dir, recursive = TRUE))
  path <- file.path(dir, "strings.parquet")
  con <- DBI::dbConnect(duckdb::duckdb())
  duckdb::duckdb_register(con, "s9", df)
  DBI::dbExecute(con, sprintf(
    "COPY s9 TO '%s' (FORMAT PARQUET, ROW_GROUP_SIZE 100000, COMPRESSION 'snappy')", path))
  duckdb::duckdb_unregister(con, "s9")
  DBI::dbDisconnect(con, shutdown = TRUE)
  query <- function(tb) tb |> group_by(k) |> summarise(n = n(), m = mean(v))
  want <- oracle_normalize(query(tibble::as_tibble(df)))
  rm(df)

  # ~210 MB decoded against a 64 MB cap
  with_small_cap(64 * 1024^2, {
    stream_last_run(reset = TRUE)
    got <- oracle_normalize(collect(query(read_parquet_gpu(path, lazy = TRUE))))
    expect_gt(stream_last_run()$chunks %||% 0L, 2L)
    expect_equal(got, want)
    oracle_expect_exact(got, want)
    # all of it can't be held: a classed error, not an out-of-memory one
    expect_error(collect(read_parquet_gpu(path, lazy = TRUE)), class = "cuplyr_error_stream_too_large")
  })
})

test_that("a file that fits the memory is read whole by any plan, at the default budget", {
  skip_if_no_gpu()
  i <- seq_len(5.6e6)
  df <- data.frame(a = i %% 100L, x = (i %% 1000L) / 8)
  dir <- tempfile("stream9-fit-", tmpdir = normalizePath(testthat::test_path("..", "..")))
  dir.create(dir)
  withr::defer(unlink(dir, recursive = TRUE))
  path <- file.path(dir, "fits.parquet")
  write_parquet_gpu(tbl_gpu(df, lazy = FALSE), path, row_group_size = 5e5)
  gc()
  gpu_gc()

  # ~68 MB on the device against a 128 MB cap
  with_small_cap(128 * 1024^2, {
    got <- collect(read_parquet_gpu(path, lazy = TRUE))
    expect_equal(nrow(got), nrow(df))
    expect_equal(oracle_normalize(got), oracle_normalize(df))
    got <- collect(read_parquet_gpu(path, lazy = TRUE) |> filter(a < 20L))
    expect_equal(nrow(got), sum(df$a < 20L))
  })
})

test_that("an out-of-memory error that isn't the scan's stays an out-of-memory error", {
  skip_if_no_gpu()
  i <- seq_len(3e6)
  df <- data.frame(g = i %% 10L, v = (i %% 977L) / 3)
  dir <- tempfile("stream9-oom-", tmpdir = normalizePath(testthat::test_path("..", "..")))
  dir.create(dir)
  withr::defer(unlink(dir, recursive = TRUE))
  path <- file.path(dir, "join.parquet")
  write_parquet_gpu(tbl_gpu(df, lazy = FALSE), path, row_group_size = 5e5)
  rm(df)
  gc()
  gpu_gc()
  lk <- data.frame(g = rep(0:9, each = 20L), w = 1:200)

  # a ~37 MB scan that fits a 128 MB cap; the many-to-many join (6e7 rows) doesn't
  with_small_cap(128 * 1024^2, {
    expect_error(
      collect(read_parquet_gpu(path, lazy = TRUE) |>
                inner_join(tbl_gpu(lk, lazy = TRUE), by = "g", relationship = "many-to-many")),
      class = "cuplyr_error_gpu_oom"
    )
  })
})

# --- added after the third review ------------------------------------------------

test_that("memory held by tables R hasn't collected yet doesn't refuse a plan that fits", {
  skip_if_no_gpu()
  i <- seq_len(3.5e6)
  df <- data.frame(a = i, x = i / 7)
  dir <- tempfile("stream9-gc-", tmpdir = normalizePath(testthat::test_path("..", "..")))
  dir.create(dir)
  withr::defer(unlink(dir, recursive = TRUE))
  path <- file.path(dir, "gc.parquet")
  write_parquet_gpu(tbl_gpu(df, lazy = FALSE), path, row_group_size = 5e5)
  gc()
  gpu_gc()

  # ~41 MB to read under a 128 MB cap, after a 96 MB table that nothing refers to
  with_small_cap(128 * 1024^2, {
    make_garbage <- function() {
      junk <- tbl_gpu(data.frame(v = as.double(seq_len(1.2e7))), lazy = FALSE)
      NULL
    }
    make_garbage()
    got <- collect(read_parquet_gpu(path, lazy = TRUE))
    expect_equal(oracle_normalize(got), oracle_normalize(df))
    make_garbage()
    got <- collect(read_parquet_gpu(path, lazy = FALSE))
    expect_equal(nrow(got), nrow(df))
  })
})

test_that("a long outlier in a dictionary string column doesn't refuse a file that fits the cap", {
  skip_if_no_gpu()
  n <- 3e6
  s <- rep("a", n)
  s[seq(1, n, by = 5e5)] <- strrep("z", 300L)
  df <- data.frame(id = seq_len(n), x = (seq_len(n) %% 977L) / 3, s = s, stringsAsFactors = FALSE)
  dir <- tempfile("stream9-outlier-", tmpdir = normalizePath(testthat::test_path("..", "..")))
  dir.create(dir)
  withr::defer(unlink(dir, recursive = TRUE))
  path <- file.path(dir, "outlier.parquet")
  write_parquet_gpu(tbl_gpu(df, lazy = FALSE), path, row_group_size = 5e5)
  gc()
  gpu_gc()

  # ~50 MB on the device against a 128 MB cap
  with_small_cap(128 * 1024^2, {
    got <- collect(read_parquet_gpu(path, lazy = TRUE))
    expect_equal(oracle_normalize(got), oracle_normalize(df))
  })
})

# --- second design: decided after the first read; only summaries and head() stream --

# `df` written by cuplyr under the source tree (not /tmp) in row groups of
# `rgs` rows; deleted with the calling frame.
big9_write_local <- function(df, rgs, name, envir = parent.frame()) {
  dir <- tempfile(paste0("stream9-", name, "-"), tmpdir = normalizePath(testthat::test_path("..", "..")))
  dir.create(dir)
  withr::defer(unlink(dir, recursive = TRUE), envir = envir)
  path <- file.path(dir, paste0(name, ".parquet"))
  write_parquet_gpu(tbl_gpu(df, lazy = FALSE), path, row_group_size = rgs)
  gc()
  gpu_gc()
  path
}

test_that("a long value only in the last row group: a file that fits is read whole, in its memory", {
  skip_if_no_gpu()
  n <- 3e6
  s <- rep("a", n)
  s[n] <- strrep("z", 300L)
  df <- data.frame(id = seq_len(n), x = (seq_len(n) %% 977L) / 3, s = s, stringsAsFactors = FALSE)
  path <- big9_write_local(df, 5e5, "last")
  want <- oracle_normalize(df)

  # ~51 MB on the device (about 65 MB at the peak of the read); the footer's
  # guess for `s` is 300 bytes a row, 900 MB
  with_small_cap(128 * 1024^2, {
    stream_last_run(reset = TRUE)
    got <- oracle_normalize(collect(read_parquet_gpu(path, lazy = TRUE)))
    expect_null(stream_last_run())
    expect_equal(got, want)
    summ <- function(tb) tb |> group_by(s) |> summarise(n = n(), m = mean(x))
    expect_equal(oracle_normalize(collect(summ(read_parquet_gpu(path, lazy = TRUE)))),
                 oracle_normalize(summ(tibble::as_tibble(df))))
  })
  # streaming it and holding the chunks would need about twice the read
  with_small_cap(80 * 1024^2, {
    stream_last_run(reset = TRUE)
    got <- oracle_normalize(collect(read_parquet_gpu(path, lazy = TRUE)))
    expect_null(stream_last_run())
    expect_equal(got, want)
    expect_lte(gpu_test_memory_cap_state()$peak, 80 * 1024^2)
  })
})

big9_b3 <- function(envir = parent.frame()) {
  n <- 1e7
  i <- seq_len(n)
  df <- data.frame(id = i, k = i %% 1000L, x = i / 3)
  path <- big9_write_local(df, 1e6, "b3", envir = envir)
  list(df = df, path = path)
}

test_that("a filter the reader applies doesn't hide a scan larger than the memory", {
  skip_if_no_gpu()
  b <- big9_b3()
  # 1e7 rows of id, k, x: 156 MB on the device, against a 128 MB cap; the
  # reader's filter keeps ~45% of the rows of every row group
  with_small_cap(128 * 1024^2, {
    q <- function() read_parquet_gpu(b$path, lazy = TRUE)
    stream_last_run(reset = TRUE)
    cnd <- expect_error(collect(q() |> filter(k < 450L)), class = "cuplyr_error_stream_too_large")
    expect_identical(cnd$verb, "collect() or compute()")
    cnd <- expect_error(collect(q() |> filter(k < 400L) |> arrange(desc(x))),
                        class = "cuplyr_error_stream_too_large")
    expect_identical(cnd$verb, "arrange()")
    expect_null(stream_last_run())
    # a summary of it streams
    pipeline <- function(tb) tb |> filter(k < 450L) |> group_by(k) |> summarise(n = n(), s = sum(x))
    got <- oracle_normalize(collect(pipeline(q())))
    expect_identical(stream_last_run()$runs, 1L)
    want <- oracle_normalize(pipeline(tibble::as_tibble(b$df)))
    expect_equal(got, want)
    oracle_expect_exact(got, want)
    expect_lte(gpu_test_memory_cap_state()$peak, 128 * 1024^2)
  })
})

test_that("an out-of-memory error above streamed scans doesn't stream them again", {
  skip_if_no_gpu()
  b <- big9_b3()
  with_small_cap(128 * 1024^2, {
    q <- function() read_parquet_gpu(b$path, lazy = TRUE)
    # two streamed summaries of 20,000 groups each (key 0 or 1; double columns
    # only, so neither runs at the verb), joined on the
    # key: 2e8 rows, far more than the cap
    a <- q() |> mutate(key = id %% 2L, m = id %% 20000L) |> group_by(key, m) |>
      summarise(s = sum(x), mk = max(x), .groups = "drop")
    z <- q() |> mutate(key = id %% 2L, j = id %% 20000L) |> group_by(key, j) |>
      summarise(t = sum(x), .groups = "drop")
    stream_last_run(reset = TRUE)
    expect_error(collect(inner_join(a, z, by = "key", relationship = "many-to-many")),
                 class = "cuplyr_error_gpu_oom")
    # each scan streamed once
    expect_identical(stream_last_run()$runs, 2L)
    expect_lte(gpu_test_memory_cap_state()$peak, 128 * 1024^2)
  })
})
