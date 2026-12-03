# #9: when a parquet plan streams, and when it is refused.
#
# The decision is taken from what the file holds, not from the footer's guess:
# fixed-width columns are counted exactly from the row counts (before any filter
# the reader applies), and string columns from a read of a sample of their row
# groups, extrapolated per row. Only a plan whose streamed part ends in a
# mergeable summary or a head() streams. Any other plan over the budget is
# refused with `cuplyr_error_stream_too_large`, and only when the file is over
# the budget as counted from its data (a file that fits is never refused,
# however its footer looks); nothing is streamed and then held whole.
#
# Internal hooks: `stream_last_run(reset = FALSE)` is NULL when no scan streamed
# since the last reset, else `list(chunks, rows_read, runs)`, `runs` being the
# number of streamed scans since the reset.

d9_write <- function(df, row_group_size = 1000L, envir = parent.frame()) {
  pq_write(df, row_group_size = row_group_size, envir = envir)
}

# A copy of `df` written by duckdb (dictionary-encoded strings, its own row
# groups), or NULL when duckdb is not installed.
d9_write_duckdb <- function(df, envir = parent.frame()) {
  if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    return(NULL)
  }
  path <- withr::local_tempfile(fileext = ".parquet", .local_envir = envir)
  con <- DBI::dbConnect(duckdb::duckdb())
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
  DBI::dbExecute(con, "SET preserve_insertion_order = true")
  duckdb::duckdb_register(con, "d9", df)
  DBI::dbExecute(con, sprintf("COPY d9 TO '%s' (FORMAT PARQUET, ROW_GROUP_SIZE 1000)", path))
  duckdb::duckdb_unregister(con, "d9")
  path
}

# `pipeline` over a lazy read of `path` under `budget`: the collected result and
# the run it made.
d9_run <- function(path, pipeline, budget) {
  withr::local_options(cuplyr.stream_budget = budget)
  stream_last_run(reset = TRUE)
  got <- oracle_normalize(collect(pipeline(read_parquet_gpu(path, lazy = TRUE))))
  list(got = got, run = stream_last_run())
}

d9_paths <- function(df, envir = parent.frame()) {
  out <- c(cuplyr = d9_write(df, envir = envir))
  duck <- d9_write_duckdb(df, envir = envir)
  if (!is.null(duck)) out <- c(out, duckdb = duck)
  out
}

test_that("a long value only in the last row group doesn't refuse a file that fits", {
  skip_if_no_gpu()
  n <- 20000L
  s <- rep("a", n)
  s[n] <- strrep("z", 300L)
  df <- data.frame(id = seq_len(n), x = seq_len(n) / 3, s = s, stringsAsFactors = FALSE)
  # ~340 KB to hold; the footer's guess counts every `s` at 300 bytes (~6 MB)
  budget <- 512 * 1024
  for (nm in names(paths <- d9_paths(df))) {
    r <- d9_run(paths[[nm]], identity, budget)
    expect_null(r$run, label = paste(nm, "collect() streamed"))
    expect_equal(r$got, oracle_normalize(df), info = nm)
    r <- d9_run(paths[[nm]], function(tb) tb |> arrange(desc(id)), budget)
    expect_null(r$run, label = paste(nm, "arrange() streamed"))
    expect_equal(r$got, oracle_normalize(dplyr::arrange(tibble::as_tibble(df), desc(id))), info = nm)
    withr::with_options(list(cuplyr.stream_budget = budget), {
      expect_equal(oracle_normalize(collect(read_parquet_gpu(paths[[nm]], lazy = FALSE))),
                   oracle_normalize(df), info = nm)
    })
  }
})

test_that("long values only in the first row group don't refuse a file that fits, and refuse one that doesn't", {
  skip_if_no_gpu()
  n <- 20000L
  s <- rep("a", n)
  s[seq_len(1000L)] <- strrep("z", 300L)
  df <- data.frame(id = seq_len(n), x = seq_len(n) / 3, s = s, stringsAsFactors = FALSE)
  # ~640 KB to hold: 300 KB of `s` in the first row group, 19 KB in the other 19
  summ <- function(tb) tb |> group_by(s) |> summarise(n = n(), m = mean(x))
  for (nm in names(paths <- d9_paths(df))) {
    path <- paths[[nm]]
    fits <- 1024 * 1024
    r <- d9_run(path, identity, fits)
    expect_null(r$run, label = paste(nm, "collect() streamed"))
    expect_equal(r$got, oracle_normalize(df), info = nm)
    r <- d9_run(path, function(tb) tb |> arrange(desc(x)), fits)
    expect_equal(r$got, oracle_normalize(dplyr::arrange(tibble::as_tibble(df), desc(x))), info = nm)
    r <- d9_run(path, summ, fits)
    expect_equal(r$got, oracle_normalize(summ(tibble::as_tibble(df))), info = nm)
    withr::with_options(list(cuplyr.stream_budget = fits), {
      expect_equal(nrow(collect(read_parquet_gpu(path, lazy = FALSE))), n, info = nm)
      a <- read_parquet_gpu(path, lazy = TRUE)
      expect_equal(nrow(collect(a |> select(id, s) |> inner_join(a |> select(id, x), by = "id"))), n,
                   info = nm)
    })

    # under 512 KB it doesn't fit: whole-table plans are refused, the summary
    # streams
    small <- 512 * 1024
    withr::with_options(list(cuplyr.stream_budget = small), {
      stream_last_run(reset = TRUE)
      cnd <- expect_error(collect(read_parquet_gpu(path, lazy = TRUE)), class = "cuplyr_error_stream_too_large")
      expect_identical(cnd$verb, "collect() or compute()")
      expect_null(stream_last_run())
      expect_error(read_parquet_gpu(path, lazy = FALSE), class = "cuplyr_error_stream_too_large")
    })
    r <- d9_run(path, summ, small)
    expect_false(is.null(r$run), label = paste(nm, "the summary streamed"))
    expect_equal(r$got, oracle_normalize(summ(tibble::as_tibble(df))), info = nm)
  }
})

test_that("a filter the reader applies doesn't hide a scan over the budget", {
  skip_if_no_gpu()
  i <- seq_len(20000L)
  df <- data.frame(id = i, k = i %% 1000L, x = i / 3)
  path <- d9_write(df)
  # 320 KB of id, k, x, against 256 KB; the reader's filter keeps ~45% of the
  # rows of every row group (no row group can be skipped by its statistics)
  budget <- 256 * 1024
  withr::local_options(cuplyr.stream_budget = budget)
  q <- function() read_parquet_gpu(path, lazy = TRUE)
  stream_last_run(reset = TRUE)
  cnd <- expect_error(collect(q() |> filter(k < 450L)), class = "cuplyr_error_stream_too_large")
  expect_identical(cnd$verb, "collect() or compute()")
  cnd <- expect_error(collect(q() |> filter(k < 400L) |> arrange(desc(x))), class = "cuplyr_error_stream_too_large")
  expect_identical(cnd$verb, "arrange()")
  expect_null(stream_last_run())
  pipeline <- function(tb) tb |> filter(k < 450L) |> group_by(k) |> summarise(n = n(), s = sum(x))
  r <- d9_run(path, pipeline, budget)
  expect_gt(r$run$chunks, 1L)
  expect_identical(r$run$runs, 1L)
  expect_equal(r$got, oracle_normalize(pipeline(tibble::as_tibble(df))))
  # with a filter whose statistics keep few row groups, it fits
  r <- d9_run(path, function(tb) tb |> filter(id <= 3000L, k < 450L) |> arrange(desc(x)), budget)
  expect_null(r$run)
  expect_equal(r$got, oracle_normalize(tibble::as_tibble(df) |> filter(id <= 3000L, k < 450L) |> arrange(desc(x))))
})

test_that("plans that need the whole table are refused by the verb, before anything streams", {
  skip_if_no_gpu()
  i <- seq_len(20000L)
  df <- data.frame(id = i, g = i %% 13L, x = i / 7, b = i %% 3L == 0L)
  path <- d9_write(df)
  withr::local_options(cuplyr.stream_budget = 64 * 1024)
  q <- function() read_parquet_gpu(path, lazy = TRUE)
  lk <- tbl_gpu(data.frame(g = 0:12, w = 13:1), lazy = TRUE)
  cases <- list(
    "collect() or compute()" = function() q() |> select(id, x) |> mutate(y = x * 2),
    "arrange()" = function() q() |> filter(b) |> arrange(x),
    "summarise()" = function() q() |> group_by(g) |> summarise(md = median(x)),
    "left_join()" = function() q() |> filter(b) |> left_join(lk, by = "g"),
    "distinct()" = function() q() |> distinct(g, b)
  )
  for (verb in names(cases)) {
    stream_last_run(reset = TRUE)
    cnd <- expect_error(collect(cases[[verb]]()), class = "cuplyr_error_stream_too_large")
    expect_identical(cnd$verb, verb)
    expect_null(stream_last_run(), label = verb)
    # the message says what does stream
    expect_match(cli::ansi_strip(conditionMessage(cnd)), "summarise()", fixed = TRUE, info = verb)
  }
  # the same steps above a summary run on its result
  got <- collect(q() |> filter(b) |> count(g) |> arrange(desc(n), g) |> left_join(lk, by = "g"))
  want <- tibble::as_tibble(df) |> filter(b) |> count(g) |> arrange(desc(n), g) |>
    left_join(data.frame(g = 0:12, w = 13:1), by = "g")
  expect_equal(oracle_normalize(got), oracle_normalize(want))
})

test_that("explain() agrees with the run when the footer's guess and the file disagree", {
  skip_if_no_gpu()
  n <- 20000L
  s <- rep("a", n)
  s[n] <- strrep("z", 300L)
  df <- data.frame(id = seq_len(n), x = seq_len(n) / 3, s = s, stringsAsFactors = FALSE)
  path <- d9_write(df)
  plans <- list(
    whole = function() read_parquet_gpu(path, lazy = TRUE),
    summary = function() read_parquet_gpu(path, lazy = TRUE) |> group_by(s) |> summarise(n = n()),
    head = function() read_parquet_gpu(path, lazy = TRUE) |> filter(x > 6000) |> head(3)
  )
  for (budget in c(128 * 1024, 512 * 1024, 4 * 1024^2)) {
    withr::local_options(cuplyr.stream_budget = budget)
    for (nm in names(plans)) {
      says <- grepl("stream", paste(capture.output(explain(plans[[nm]]())), collapse = "\n"),
                    ignore.case = TRUE)
      stream_last_run(reset = TRUE)
      tryCatch(collect(plans[[nm]]()), cuplyr_error_stream_too_large = function(e) NULL)
      expect_identical(says, !is.null(stream_last_run()), info = paste(nm, budget))
    }
  }
})

test_that("an out-of-memory error inside a streamed scan is raised once, without streaming it again", {
  skip_if_no_gpu()
  i <- seq_len(20000L)
  df <- data.frame(id = i, g = (i * 7L) %% 13L, x = (i %% 101L) / 4, y = i %% 1000L)
  path <- d9_write(df)
  withr::defer(gpu_oom_inject(0))
  pipeline <- function(tb) tb |> group_by(g) |> summarise(n = n(), s = sum(x), m = max(y))
  # ~400 KB of columns: over the budget, and within it but over half of it (a
  # summary streams in both)
  for (budget in c(128 * 1024, 600 * 1024)) {
    withr::local_options(cuplyr.stream_budget = budget)
    gpu_oom_inject(1000)
    stream_last_run(reset = TRUE)
    cnd <- expect_error(collect(pipeline(read_parquet_gpu(path, lazy = TRUE))))
    gpu_oom_inject(0)
    expect_true(inherits(cnd, "cuplyr_error_stream_too_large") || inherits(cnd, "cuplyr_error_gpu_oom"),
                info = paste(budget))
    expect_identical(stream_last_run()$runs, 1L, info = paste(budget))
    # the session still works
    r <- d9_run(path, pipeline, budget)
    expect_equal(r$got, oracle_normalize(pipeline(tibble::as_tibble(df))), info = paste(budget))
  }
})

# --- added after the first review ------------------------------------------------

test_that("a pushed == is sized by the row groups the read keeps after its bloom filters", {
  skip_if_no_gpu()
  skip_if_not_installed("duckdb")
  skip_if_not_installed("DBI")
  n <- 20480L
  i <- seq_len(n)
  # 10 row groups of 2048 rows. Every row group's statistics range of `k` holds
  # 1007, but only the 8th row group has it (its bloom filter says so); `m`
  # holds 7 in every row group.
  df <- data.frame(id = i, k = (i %% 100L) * 20L + (i - 1L) %/% 2048L, m = i %% 50L, x = i / 3)
  path <- withr::local_tempfile(fileext = ".parquet")
  con <- DBI::dbConnect(duckdb::duckdb())
  DBI::dbExecute(con, "SET preserve_insertion_order = true")
  duckdb::duckdb_register(con, "d9b", df)
  DBI::dbExecute(con, sprintf("COPY d9b TO '%s' (FORMAT PARQUET, ROW_GROUP_SIZE 2048)", path))
  duckdb::duckdb_unregister(con, "d9b")
  DBI::dbDisconnect(con, shutdown = TRUE)
  tb <- tibble::as_tibble(df)
  # 410 KB of columns against 128 KB; one row group is 41 KB
  budget <- 128 * 1024

  r <- d9_run(path, function(t) t |> filter(k == 1007L), budget)
  expect_null(r$run)
  expect_equal(r$got, oracle_normalize(filter(tb, k == 1007L)))
  # a value no row group holds: the empty answer
  r <- d9_run(path, function(t) t |> filter(k == 1010L), budget)
  expect_equal(r$got, oracle_normalize(filter(tb, k == 1010L)))
  r <- d9_run(path, function(t) t |> filter(k == 1007L) |> arrange(desc(x)), budget)
  expect_equal(r$got, oracle_normalize(filter(tb, k == 1007L) |> arrange(desc(x))))
  # the same scan read in one piece for a self-join
  withr::with_options(list(cuplyr.stream_budget = budget), {
    a <- read_parquet_gpu(path, lazy = TRUE) |> filter(k == 1007L)
    got <- collect(a |> select(id, k) |> inner_join(a |> select(id, x), by = "id"))
  })
  wa <- filter(tb, k == 1007L)
  expect_equal(oracle_normalize(got, arrange_by = "id"),
               oracle_normalize(inner_join(select(wa, id, k), select(wa, id, x), by = "id"), arrange_by = "id"))

  # an == the bloom filters keep every row group for is still over the budget
  withr::with_options(list(cuplyr.stream_budget = budget), {
    stream_last_run(reset = TRUE)
    cnd <- expect_error(collect(read_parquet_gpu(path, lazy = TRUE) |> filter(m == 7L)),
                        class = "cuplyr_error_stream_too_large")
    expect_identical(cnd$verb, "collect() or compute()")
    expect_null(stream_last_run())
    a <- read_parquet_gpu(path, lazy = TRUE) |> filter(m == 7L)
    expect_error(collect(a |> select(id, k) |> inner_join(a |> select(id, x), by = "id")),
                 class = "cuplyr_error_stream_too_large")
  })
  r <- d9_run(path, function(t) t |> filter(m == 7L) |> count(k), budget)
  expect_equal(r$got, oracle_normalize(count(filter(tb, m == 7L), k)))
})

test_that("a head() of more rows than the budget holds is refused naming head(), not the row groups", {
  skip_if_no_gpu()
  i <- seq_len(20000L)
  df <- data.frame(id = i, k = i %% 1000L, x = i / 3)
  path <- d9_write(df)
  # 320 KB of columns against 64 KB
  budget <- 64 * 1024
  withr::local_options(cuplyr.stream_budget = budget)
  stream_last_run(reset = TRUE)
  cnd <- expect_error(collect(read_parquet_gpu(path, lazy = TRUE) |> filter(k < 999L) |> head(1e6)),
                      class = "cuplyr_error_stream_too_large")
  msg <- cli::ansi_strip(conditionMessage(cnd))
  expect_match(msg, "head()", fixed = TRUE)
  expect_no_match(msg, "row group")
  expect_identical(stream_last_run()$runs, 1L)
  # a head() that fits
  r <- d9_run(path, function(t) t |> filter(k < 999L) |> head(50), budget)
  expect_equal(r$got, oracle_normalize(head(filter(tibble::as_tibble(df), k < 999L), 50)))
})

# --- added after the second review -----------------------------------------------

test_that("two scans of one file whose filters print alike keep their own row groups", {
  skip_if_no_gpu()
  # the hour repeated at the end of daylight saving time: two instants an hour
  # apart that print the same in their zone
  d1 <- .POSIXct(as.numeric(as.POSIXct("2021-11-07 05:30:00", tz = "UTC")), tz = "America/New_York")
  d2 <- d1 + 3600
  expect_identical(format(d1), format(d2))
  n <- 20000L
  i <- seq_len(n)
  # row groups 1-10 hold d1 +- 1 s, row group 11 holds d2 +- 1 s, 12-20 a day later
  base <- ifelse(i <= 10000L, as.numeric(d1), ifelse(i <= 11000L, as.numeric(d2), as.numeric(d1) + 86400))
  df <- data.frame(id = i, ts = .POSIXct(base + (i %% 3L) - 1, tz = "America/New_York"), x = i / 3)
  path <- d9_write(df)
  tb <- tibble::as_tibble(df)
  # 320 KB of ts, x against 96 KB: the first scan streams over ten row groups,
  # the second keeps one
  withr::local_options(cuplyr.stream_budget = 96 * 1024)
  q <- function() read_parquet_gpu(path, lazy = TRUE)
  a <- q() |> filter(ts == d1) |> summarise(na = n(), sa = sum(x))
  b <- q() |> filter(ts == d2) |> summarise(nb = n(), sb = sum(x))
  want_a <- tb |> filter(ts == d1) |> summarise(na = n(), sa = sum(x))
  want_b <- tb |> filter(ts == d2) |> summarise(nb = n(), sb = sum(x))
  expect_equal(oracle_normalize(collect(cross_join(a, b))), oracle_normalize(cross_join(want_a, want_b)))
  expect_equal(oracle_normalize(collect(cross_join(b, a))), oracle_normalize(cross_join(want_b, want_a)))
  # a second scan that fits is read, whatever the first one needed
  rows_b <- q() |> filter(ts == d2) |> select(id, x)
  want_rows <- tb |> filter(ts == d2) |> select(id, x)
  expect_equal(oracle_normalize(collect(cross_join(a, rows_b)), arrange_by = "id"),
               oracle_normalize(cross_join(want_a, want_rows), arrange_by = "id"))
})
