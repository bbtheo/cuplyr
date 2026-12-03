# #9: streaming execution of lazy parquet plans, on small files.
#
# Streaming is forced with the option `cuplyr.stream_budget` (bytes of GPU
# memory one parquet plan may use): the files here are a few hundred KB in
# 1000-row row groups and the budget is 64 KB, so every plan over them that ends
# in a mergeable summary or a head() streams in several chunks. Any other plan
# over the budget (a filter-only collect(), an arrange(), a join, a window, a
# summary that can't be merged) is refused with `cuplyr_error_stream_too_large`
# before a chunk is read: nothing is streamed and then held whole. The real
# memory bound is tested under a device-memory cap in
# test-parity-9-larger-than-memory.R.
#
# Internal hooks these tests rely on:
#   stream_last_run(reset = FALSE): NULL when no plan streamed since the last
#     reset, else list(chunks = <integer>, rows_read = <number>) for the last
#     streamed scan.
#   cuplyr.stream_budget: Inf = never stream; unset = the memory cuplyr can
#     allocate when the plan runs.

st9_budget <- 64 * 1024

# 20,000 rows: NA in every column but `id`, NaN (and no NA) in `z`.
st9_df <- function(n = 20000L) {
  i <- seq_len(n)
  g <- (i * 7L) %% 13L
  g[i %% 17L == 0L] <- NA
  k <- c("a", "b", "c", "d", "e")[(i %% 5L) + 1L]
  k[i %% 23L == 0L] <- NA
  x <- (i %% 101L) / 4
  x[i %% 29L == 0L] <- NA
  z <- (i %% 53L) / 8
  z[i %% 31L == 0L] <- NaN
  y <- i %% 1000L
  y[i %% 37L == 0L] <- NA
  b <- i %% 3L == 0L
  b[i %% 41L == 0L] <- NA
  d <- as.Date("2020-01-01") + (i %% 400L)
  data.frame(id = i, g = g, k = k, x = x, z = z, y = y, b = b, d = d,
             stringsAsFactors = FALSE)
}

# Parquet copies of `df` in 1000-row row groups: one file, or `files` files
# holding consecutive slices of the rows. Deleted with the calling frame.
st9_write <- function(df, files = 1L, envir = parent.frame()) {
  n <- nrow(df)
  cuts <- split(seq_len(n), ceiling(seq_len(n) * files / n))
  vapply(cuts, function(rows) {
    pq_write(df[rows, , drop = FALSE], row_group_size = 1000L, envir = envir)
  }, character(1), USE.NAMES = FALSE)
}

# Every warning of `expr`, muffled, with the value.
st9_capture <- function(expr) {
  ws <- list()
  val <- withCallingHandlers(expr, warning = function(w) {
    ws[[length(ws) + 1L]] <<- w
    invokeRestart("muffleWarning")
  })
  list(value = val, msgs = vapply(ws, function(w) cli::ansi_strip(conditionMessage(w)),
                                  character(1)))
}

# `pipeline` over a lazy parquet read of `df` under the forced budget, against
# dplyr on the tibble: values, exact types and NaN positions, group vars and
# the warnings. `stream = TRUE` also requires that the plan streamed in more
# than one chunk.
expect_stream_same_as_dplyr <- function(df, pipeline, ..., files = 1L, stream = TRUE,
                                        budget = st9_budget, arrange_by = NULL,
                                        info = NULL) {
  rlang::check_dots_empty()
  paths <- st9_write(df, files)
  want <- st9_capture(pipeline(tibble::as_tibble(df)))
  want_groups <- oracle_group_vars(want$value)
  want_tbl <- oracle_normalize(want$value, arrange_by)

  withr::local_options(cuplyr.stream_budget = budget)
  stream_last_run(reset = TRUE)
  got <- st9_capture({
    res <- pipeline(read_parquet_gpu(paths, lazy = TRUE))
    list(groups = oracle_group_vars(res), data = collect(res))
  })
  run <- stream_last_run()

  lbl <- paste(c(info, "streamed lazy parquet"), collapse = " / ")
  if (stream) {
    expect_false(is.null(run), info = paste(lbl, "/ the plan streamed"))
    expect_gt(run$chunks %||% 0L, 1L)
  }
  expect_equal(got$value$groups, want_groups, info = lbl)
  got_tbl <- oracle_normalize(got$value$data, arrange_by)
  expect_equal(names(got_tbl), names(want_tbl), info = lbl)
  expect_equal(got_tbl, want_tbl, info = lbl)
  oracle_expect_exact(got_tbl, want_tbl, info = lbl)
  expect_identical(got$msgs, want$msgs, info = paste(lbl, "/ warnings"))
  invisible(run)
}

# --- mergeable summaries -------------------------------------------------------

test_that("a filter plus grouped summary streams and equals dplyr (na.rm = FALSE)", {
  skip_if_no_gpu()
  expect_stream_same_as_dplyr(st9_df(), function(tb) {
    tb |>
      filter(id > 100L) |>
      group_by(g) |>
      summarise(n = n(), s = sum(x), m = mean(x), mn = min(x), mx = max(x),
                a = any(b), al = all(b))
  })
})

test_that("every mergeable aggregate with na.rm = TRUE", {
  skip_if_no_gpu()
  expect_stream_same_as_dplyr(st9_df(), function(tb) {
    tb |>
      filter(id > 100L) |>
      group_by(g) |>
      summarise(n = n(), s = sum(x, na.rm = TRUE), m = mean(x, na.rm = TRUE),
                mn = min(x, na.rm = TRUE), mx = max(x, na.rm = TRUE),
                a = any(b, na.rm = TRUE), al = all(b, na.rm = TRUE))
  })
})

# (min()/max() of a group holding NaN are NA on the GPU where dplyr has NaN,
# streamed or not: a separate, older divergence, left out here)
test_that("NaN propagates through the merge as it does in dplyr", {
  skip_if_no_gpu()
  expect_stream_same_as_dplyr(st9_df(), function(tb) {
    tb |>
      group_by(g) |>
      summarise(s = sum(z), m = mean(z), n = n())
  })
})

test_that("integer sum(), min() and max() (typed by the data) stream", {
  skip_if_no_gpu()
  expect_stream_same_as_dplyr(st9_df(), function(tb) {
    tb |>
      filter(id > 100L) |>
      group_by(g) |>
      summarise(s = sum(y, na.rm = TRUE), mn = min(y, na.rm = TRUE),
                mx = max(y, na.rm = TRUE), s_na = sum(y), mn_na = min(y))
  })
})

test_that("an integer sum() that overflows only across chunks is a double", {
  skip_if_no_gpu()
  n <- 20000L
  i <- seq_len(n)
  # one large value per row group: no chunk of one row group overflows, the
  # group's total does
  df <- data.frame(id = i, g = (i %% 2L) + 1L,
                   y = ifelse(i %% 1000L == 1L | i %% 1000L == 2L, 1500000000L, 1L))
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |> group_by(g) |> summarise(s = sum(y), n = n())
  })
})

test_that("min()/max() of a group empty in some chunks only: no identity, no warning", {
  skip_if_no_gpu()
  df <- st9_df()
  # group 1 has no y before row 6000
  df$y[df$g %in% 1L & df$id < 6000L] <- NA
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |>
      group_by(g) |>
      summarise(mn = min(y, na.rm = TRUE), mx = max(y, na.rm = TRUE),
                mnx = min(x, na.rm = TRUE))
  })
})

test_that("min()/max() of a group empty in every chunk: Inf and dplyr's warnings, once", {
  skip_if_no_gpu()
  df <- st9_df()
  df$y[df$g %in% 3L] <- NA
  df$x[df$g %in% 3L] <- NA
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |>
      group_by(g) |>
      summarise(mn = min(y, na.rm = TRUE), mx = max(x, na.rm = TRUE), n = n())
  })
})

test_that("Date min() and max() stream", {
  skip_if_no_gpu()
  expect_stream_same_as_dplyr(st9_df(), function(tb) {
    tb |> filter(id > 50L) |> group_by(g) |> summarise(first_d = min(d), last_d = max(d))
  })
})

test_that("an ungrouped summary streams", {
  skip_if_no_gpu()
  expect_stream_same_as_dplyr(st9_df(), function(tb) {
    tb |>
      filter(id %% 3L != 0L) |>
      summarise(n = n(), s = sum(x, na.rm = TRUE), m = mean(x, na.rm = TRUE),
                mn = min(x, na.rm = TRUE), mx = max(y, na.rm = TRUE),
                a = any(b, na.rm = TRUE), al = all(b), nb = sum(b, na.rm = TRUE))
  })
})

# --- empty chunks --------------------------------------------------------------

test_that("chunks the filter empties contribute nothing", {
  skip_if_no_gpu()
  df <- st9_df()
  # every chunk before row 15500 is empty after the filter
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |>
      filter(id > 15500L) |>
      group_by(g) |>
      summarise(n = n(), s = sum(x, na.rm = TRUE), mn = min(y, na.rm = TRUE),
                a = any(b, na.rm = TRUE))
  })
  # every chunk after row 4500
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |>
      filter(id <= 4500L) |>
      group_by(k) |>
      summarise(n = n(), m = mean(z), al = all(b, na.rm = TRUE))
  })
})

# (`id * 2L < 0L` can't be pushed to the reader, so every row group is read
# and every chunk comes back empty; `id < 0L` would let the reader skip them all
# by their statistics, and then nothing streams)
test_that("a filter that removes every row: ungrouped and grouped", {
  skip_if_no_gpu()
  df <- st9_df()
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |>
      filter(id * 2L < 0L) |>
      summarise(n = n(), s = sum(x), m = mean(x), a = any(b), al = all(b),
                nb = sum(b))
  })
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |>
      filter(id * 2L < 0L) |>
      group_by(g) |>
      summarise(n = n(), s = sum(x), m = mean(x), mn = min(z), a = any(b))
  })
  # dplyr's Inf and warning for min() of nothing
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |> filter(id * 2L < 0L) |> summarise(mn = min(x), n = n())
  })
})

# --- keys and grouping ---------------------------------------------------------

test_that("string keys with NA, two keys and the result's grouping", {
  skip_if_no_gpu()
  df <- st9_df()
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |> group_by(k) |> summarise(n = n(), s = sum(x, na.rm = TRUE))
  })
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |> group_by(g, k) |> summarise(n = n(), m = mean(x, na.rm = TRUE))
  })
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |> group_by(g, k) |> summarise(n = n(), .groups = "keep")
  })
})

test_that(".by keeps first-appearance order across chunks", {
  skip_if_no_gpu()
  df <- st9_df()
  # "late" first appears in the 16th row group
  df$k2 <- ifelse(df$id > 15000L & df$id %% 2L == 0L, "late", ifelse(df$id %% 3L == 0L, "m", "a"))
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |> summarise(n = n(), s = sum(x, na.rm = TRUE), .by = k2)
  })
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |> filter(id > 2000L) |> summarise(n = n(), mx = max(y, na.rm = TRUE), .by = c(k2, g))
  })
})

test_that("double keys with NA and NaN, factor keys", {
  skip_if_no_gpu()
  df <- st9_df()
  df$w <- c(1, NA, NaN, 2)[(df$id %% 4L) + 1L]
  df$f <- factor(c("lo", "mid", "hi")[(df$id %% 3L) + 1L], levels = c("hi", "mid", "lo", "unused"))
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |> group_by(w) |> summarise(n = n(), s = sum(y, na.rm = TRUE))
  })
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |> summarise(n = n(), .by = w)
  })
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |> group_by(f) |> summarise(n = n(), m = mean(x, na.rm = TRUE))
  })
})

test_that("count() and tally() stream", {
  skip_if_no_gpu()
  df <- st9_df()
  expect_stream_same_as_dplyr(df, function(tb) tb |> count(g))
  expect_stream_same_as_dplyr(df, function(tb) tb |> filter(b) |> count(g, k))
  expect_stream_same_as_dplyr(df, function(tb) tb |> group_by(k) |> tally())
})

# --- row-local steps -----------------------------------------------------------

test_that("mutate(), select() and rename() below the summary, expressions inside it", {
  skip_if_no_gpu()
  df <- st9_df()
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |>
      mutate(x2 = x * 3 + y) |>
      filter(x2 > 10) |>
      group_by(g) |>
      summarise(s = sum(x2, na.rm = TRUE), m = mean(x2, na.rm = TRUE))
  })
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |>
      select(g, val = x, y) |>
      group_by(g) |>
      summarise(s2 = sum(val * 2, na.rm = TRUE), m1 = mean(val, na.rm = TRUE) + 1,
                half = n() / 2)
  })
})

test_that("a filter-only plan over the budget is refused before any chunk is read", {
  skip_if_no_gpu()
  path <- st9_write(st9_df())
  withr::local_options(cuplyr.stream_budget = st9_budget)
  q <- function() {
    read_parquet_gpu(path, lazy = TRUE) |> filter(id %% 200L == 0L) |> select(id, g, x, d) |>
      mutate(x1 = x + 1)
  }
  stream_last_run(reset = TRUE)
  cnd <- expect_error(collect(q()), class = "cuplyr_error_stream_too_large")
  expect_identical(cnd$verb, "collect() or compute()")
  expect_null(stream_last_run())
  expect_error(compute(q()), class = "cuplyr_error_stream_too_large")
  expect_null(stream_last_run())
  # the message points at what does stream
  msg <- cli::ansi_strip(conditionMessage(cnd))
  expect_match(msg, "summarise()", fixed = TRUE)
  expect_match(msg, "head()", fixed = TRUE)
})

test_that("several files stream as one table", {
  skip_if_no_gpu()
  df <- st9_df()
  expect_stream_same_as_dplyr(df, files = 3L, function(tb) {
    tb |> filter(id > 10L) |> group_by(g) |> summarise(n = n(), s = sum(x, na.rm = TRUE))
  })
  expect_stream_same_as_dplyr(df, files = 3L, function(tb) {
    tb |> summarise(n = n(), .by = k)
  })
})

test_that("compute() of a streamed plan gives a table that collects to dplyr's answer", {
  skip_if_no_gpu()
  expect_stream_same_as_dplyr(st9_df(), function(tb) {
    out <- tb |> filter(id > 5L) |> group_by(g) |> summarise(n = n(), m = mean(x, na.rm = TRUE))
    if (inherits(out, "tbl_gpu")) compute(out) else out
  })
})

# --- steps that need the whole table -------------------------------------------

st9_lookup <- data.frame(g = 0:12, label = sprintf("g%02d", 0:12))

st9_join_lookup <- function(tb) {
  y <- if (inherits(tb, "tbl_gpu")) tbl_gpu(st9_lookup, lazy = TRUE) else st9_lookup
  tb |> left_join(y, by = "g")
}

test_that("verbs that need the whole table run on the result of a streamed summary", {
  skip_if_no_gpu()
  df <- st9_df()
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |> filter(id > 100L) |> count(g) |> arrange(desc(n), g)
  })
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |>
      group_by(g, k) |>
      summarise(s = sum(x, na.rm = TRUE), .groups = "drop_last") |>
      summarise(md = median(s), nd = n_distinct(k))
  })
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |> group_by(g, k) |> summarise(n = n()) |> mutate(cs = cumsum(n), r = row_number())
  })
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |> group_by(g) |> summarise(m = mean(x, na.rm = TRUE)) |> st9_join_lookup()
  })
  expect_stream_same_as_dplyr(df, function(tb) {
    tb |> group_by(g, k) |> summarise(n = n(), .groups = "drop_last") |> filter(n > mean(n))
  })
})

test_that("a verb that needs the whole table over too much data is a classed error naming it", {
  skip_if_no_gpu()
  path <- st9_write(st9_df())
  withr::local_options(cuplyr.stream_budget = st9_budget)
  q <- function() read_parquet_gpu(path, lazy = TRUE)

  expect_error(collect(q() |> arrange(x)),
               class = "cuplyr_error_stream_too_large", regexp = "arrange")
  expect_error(collect(q() |> group_by(g) |> summarise(md = median(x, na.rm = TRUE))),
               class = "cuplyr_error_stream_too_large", regexp = "summarise")
  expect_error(collect(q() |> group_by(g) |> mutate(cs = cumsum(id))),
               class = "cuplyr_error_stream_too_large", regexp = "mutate")
  expect_error(collect(q() |> st9_join_lookup()),
               class = "cuplyr_error_stream_too_large", regexp = "join")
  # a row-local plan whose own result is too large
  expect_error(collect(q() |> mutate(x1 = x + 1)), class = "cuplyr_error_stream_too_large")
  # the message suggests filtering or selecting first
  expect_error(collect(q() |> arrange(x)),
               class = "cuplyr_error_stream_too_large", regexp = "filter\\(\\)|select\\(\\)")
})

test_that("an eager read larger than the budget is a classed error pointing at lazy = TRUE", {
  skip_if_no_gpu()
  path <- st9_write(st9_df())
  withr::local_options(cuplyr.stream_budget = st9_budget)
  expect_error(read_parquet_gpu(path, lazy = FALSE),
               class = "cuplyr_error_stream_too_large", regexp = "lazy = TRUE")
})

# --- when streaming applies, and the option ------------------------------------

test_that("small files don't stream by default, and the eager path is unchanged", {
  skip_if_no_gpu()
  df <- st9_df()
  path <- st9_write(df)
  withr::local_options(cuplyr.stream_budget = NULL)
  withr::local_envvar(CUPLYR_STREAM_BUDGET = NA)
  pipeline <- function(tb) {
    tb |> filter(id > 100L) |> group_by(g) |> summarise(n = n(), s = sum(x, na.rm = TRUE))
  }
  want <- oracle_normalize(pipeline(tibble::as_tibble(df)))
  for (lazy in c(TRUE, FALSE)) {
    stream_last_run(reset = TRUE)
    got <- oracle_normalize(collect(pipeline(read_parquet_gpu(path, lazy = lazy))))
    expect_null(stream_last_run(), label = paste("stream_last_run(), lazy =", lazy))
    expect_equal(got, want)
    oracle_expect_exact(got, want)
  }
})

test_that("explain() says when a scan streams", {
  skip_if_no_gpu()
  path <- st9_write(st9_df())
  q <- function() {
    read_parquet_gpu(path, lazy = TRUE) |> filter(id > 100L) |> group_by(g) |> summarise(n = n())
  }
  withr::with_options(list(cuplyr.stream_budget = st9_budget), {
    out <- paste(capture.output(explain(q())), collapse = "\n")
  })
  expect_match(out, "stream", ignore.case = TRUE)
  withr::with_options(list(cuplyr.stream_budget = Inf), {
    out <- paste(capture.output(explain(q())), collapse = "\n")
  })
  expect_no_match(out, "stream", ignore.case = TRUE)
})

test_that("cuplyr.stream_budget: Inf never streams, the environment variable works, bad values warn", {
  skip_if_no_gpu()
  df <- st9_df()
  path <- st9_write(df)
  q <- function() {
    read_parquet_gpu(path, lazy = TRUE) |> group_by(g) |> summarise(n = n())
  }
  want <- oracle_normalize(tibble::as_tibble(df) |> group_by(g) |> summarise(n = n()))

  withr::with_options(list(cuplyr.stream_budget = Inf), {
    stream_last_run(reset = TRUE)
    expect_equal(oracle_normalize(collect(q())), want)
    expect_null(stream_last_run())
  })

  withr::with_options(list(cuplyr.stream_budget = NULL), {
    withr::with_envvar(c(CUPLYR_STREAM_BUDGET = as.character(st9_budget)), {
      stream_last_run(reset = TRUE)
      expect_equal(oracle_normalize(collect(q())), want)
      expect_gt(stream_last_run()$chunks %||% 0L, 1L)
    })
  })

  withr::with_options(list(cuplyr.stream_budget = "not-a-size-9"), {
    expect_warning(res <- collect(q()), class = "cuplyr_warning_invalid_option")
    expect_equal(oracle_normalize(res), want)
  })
  withr::with_options(list(cuplyr.stream_budget = -9), {
    expect_warning(collect(q()), class = "cuplyr_warning_invalid_option")
  })

  opts <- cuplyr_options()
  expect_true("cuplyr.stream_budget" %in% opts$option)
})

# --- added after the first review ------------------------------------------------

test_that("a plan whose scan fits the budget is never refused, whatever its shape", {
  skip_if_no_gpu()
  i <- seq_len(20000L)
  df <- data.frame(id = i, g = (i * 7L) %% 13L, x = (i %% 101L) / 4)
  # ~320 KB on the device: between half and all of a 400 KB budget
  budget <- 400 * 1024
  for (pipeline in list(
    function(tb) tb,
    function(tb) tb |> filter(id %% 2L == 0L),
    function(tb) tb |> arrange(desc(x), id),
    function(tb) tb |> mutate(x2 = x * 2) |> head(7),
    function(tb) tb |> group_by(g) |> summarise(n = n(), s = sum(x))
  )) {
    expect_stream_same_as_dplyr(df, pipeline, stream = FALSE, budget = budget)
  }
  # and an eager read of it is accepted
  path <- st9_write(df)
  withr::local_options(cuplyr.stream_budget = budget)
  expect_equal(oracle_normalize(collect(read_parquet_gpu(path, lazy = FALSE))),
               oracle_normalize(df))
})

test_that("dictionary-encoded strings are sized by what they decode to", {
  skip_if_no_gpu()
  i <- seq_len(20000L)
  labels <- paste0(strrep("x", 95L), "-", letters[1:8])
  df <- data.frame(k = labels[(i %% 8L) + 1L], v = i %% 1000L, stringsAsFactors = FALSE)
  # ~2 MB decoded; the footer's sizes are a few KB
  run <- expect_stream_same_as_dplyr(df, budget = 512 * 1024, function(tb) {
    tb |> group_by(k) |> summarise(n = n(), m = mean(v))
  })
  expect_gt(run$chunks %||% 0L, 2L)
})

test_that("head() and slice_head() of a streamed row-local chain", {
  skip_if_no_gpu()
  df <- st9_df()
  # the rows are in the first row group: the run streams and stops reading early
  # (one chunk may be all it reads)
  run <- expect_stream_same_as_dplyr(df, stream = FALSE,
                                     function(tb) tb |> filter(id %% 2L == 0L) |> head(5))
  expect_false(is.null(run))
  expect_lt(run$rows_read %||% Inf, nrow(df))
  run <- expect_stream_same_as_dplyr(df, stream = FALSE,
                                     function(tb) tb |> mutate(x2 = x + 1) |> slice_head(n = 3))
  expect_false(is.null(run))
  expect_lt(run$rows_read %||% Inf, nrow(df))
  # the rows are in the last row group (a filter the reader can't push, so it
  # reads every row group to find them)
  expect_stream_same_as_dplyr(df, function(tb) tb |> filter(id * 2L > 39980L) |> head(20))
})

test_that("a filter on a grouped table that reads no group streams", {
  skip_if_no_gpu()
  expect_stream_same_as_dplyr(st9_df(), function(tb) {
    tb |> group_by(g) |> filter(x > 1, !is.na(y)) |> summarise(n = n(), s = sum(x))
  })
})

test_that("summaries that run at the verb name summarise() when the data is too large", {
  skip_if_no_gpu()
  df <- st9_df()
  df$f <- factor(c("lo", "mid", "hi")[(df$id %% 3L) + 1L], levels = c("hi", "mid", "lo", "unused"))
  path <- st9_write(df)
  withr::local_options(cuplyr.stream_budget = st9_budget)
  q <- function() read_parquet_gpu(path, lazy = TRUE)
  # (the condition's `verb` field names the verb that needs the whole table)
  # an integer sum() runs at the verb; median() can't be merged
  cnd <- expect_error(collect(q() |> group_by(g) |> summarise(s = sum(y), md = median(x))),
                      class = "cuplyr_error_stream_too_large")
  expect_identical(cnd$verb, "summarise()")
  # .drop = FALSE with a factor key computes its input at the verb
  cnd <- expect_error(collect(q() |> group_by(f, .drop = FALSE) |> summarise(n = n())),
                      class = "cuplyr_error_stream_too_large")
  expect_identical(cnd$verb, "summarise()")
  # the same summary as a lazy node
  cnd <- expect_error(collect(q() |> group_by(g) |> summarise(md = median(x))),
                      class = "cuplyr_error_stream_too_large")
  expect_identical(cnd$verb, "summarise()")
})

test_that("explain() says stream exactly when the plan streams", {
  skip_if_no_gpu()
  df <- st9_df()
  path <- st9_write(df)
  withr::local_options(cuplyr.stream_budget = 128 * 1024)
  plans <- list(
    small_projection = function() read_parquet_gpu(path, lazy = TRUE) |> select(b) |> filter(b),
    summary = function() read_parquet_gpu(path, lazy = TRUE) |> group_by(g) |> summarise(n = n()),
    head = function() read_parquet_gpu(path, lazy = TRUE) |> filter(id %% 500L == 0L) |> head(3)
  )
  for (nm in names(plans)) {
    says <- grepl("stream", paste(capture.output(explain(plans[[nm]]())), collapse = "\n"),
                  ignore.case = TRUE)
    stream_last_run(reset = TRUE)
    collect(plans[[nm]]())
    expect_identical(says, !is.null(stream_last_run()), info = nm)
  }
  # a plan over the budget that can't stream: explain() says nothing of
  # streaming, and the run is refused without streaming
  filter_only <- function() read_parquet_gpu(path, lazy = TRUE) |> filter(id %% 500L == 0L)
  expect_no_match(paste(capture.output(explain(filter_only())), collapse = "\n"), "stream",
                  ignore.case = TRUE)
  stream_last_run(reset = TRUE)
  expect_error(collect(filter_only()), class = "cuplyr_error_stream_too_large")
  expect_null(stream_last_run())
})

# --- added after the second review -----------------------------------------------

test_that("a file over the budget whose filter skips row groups by their statistics is read like one that fits", {
  skip_if_no_gpu()
  # `id` is sorted, so `id <= 1000` keeps the first of 20 row groups
  df <- st9_df()
  path <- st9_write(df)
  withr::local_options(cuplyr.stream_budget = st9_budget)
  q <- function() read_parquet_gpu(path, lazy = TRUE) |> filter(id <= 1000L)
  want <- tibble::as_tibble(df) |> filter(id <= 1000L)

  got <- collect(q() |> select(id, x) |> arrange(desc(x), id))
  expect_equal(oracle_normalize(got), oracle_normalize(want |> select(id, x) |> arrange(desc(x), id)))
  got <- collect(q() |> select(id, x) |> slice_tail(n = 3))
  expect_equal(oracle_normalize(got), oracle_normalize(want |> select(id, x) |> slice_tail(n = 3)))
  s <- q() |> select(id, g)
  got <- collect(inner_join(s, s |> count(g), by = "g"))
  ws <- want |> select(id, g)
  expect_equal(oracle_normalize(got, arrange_by = "id"),
               oracle_normalize(inner_join(ws, ws |> count(g), by = "g"), arrange_by = "id"))
})

test_that("a warning of a streamed step is given once, as dplyr gives it", {
  skip_if_no_gpu()
  i <- seq_len(20000L)
  labels <- paste0(strrep("x", 95L), "-", letters[1:8])
  df <- data.frame(id = i, k = labels[(i %% 8L) + 1L], v = i %% 1000L, stringsAsFactors = FALSE)
  path <- st9_write(df)
  # (the integer overflow of `v * 3000000L` warns in every chunk)
  pipelines <- list(
    summary = function(tb) {
      tb |> mutate(w = v * 3000000L) |> filter(id %% 200L == 0L) |> group_by(k) |>
        summarise(n = n(), m = mean(w, na.rm = TRUE), mx = max(w, na.rm = TRUE))
    },
    head = function(tb) tb |> mutate(w = v * 3000000L) |> filter(id * 2L > 39000L) |> head(7)
  )
  for (nm in names(pipelines)) {
    want <- st9_capture(pipelines[[nm]](tibble::as_tibble(df)))
    for (budget in c(64 * 1024, 512 * 1024)) {
      withr::with_options(list(cuplyr.stream_budget = budget), {
        stream_last_run(reset = TRUE)
        got <- st9_capture(collect(pipelines[[nm]](read_parquet_gpu(path, lazy = TRUE))))
      })
      expect_false(is.null(stream_last_run()), info = paste(nm, budget))
      expect_equal(oracle_normalize(got$value), oracle_normalize(want$value), info = paste(nm, budget))
      expect_length(got$msgs, length(want$msgs))
    }
  }
})

# --- added after the third review ------------------------------------------------

test_that("a long outlier in a dictionary string column doesn't refuse a file that fits", {
  skip_if_no_gpu()
  n <- 20000L
  s <- rep("a", n)
  s[seq(1L, n, by = 5000L)] <- strrep("z", 300L)
  df <- data.frame(id = seq_len(n), x = (seq_len(n) %% 977L) / 3, s = s, stringsAsFactors = FALSE)
  # ~340 KB on the device; counting every value of `s` at 300 bytes gives ~6 MB
  budget <- 1024 * 1024
  expect_stream_same_as_dplyr(df, function(tb) tb, stream = FALSE, budget = budget)
  expect_stream_same_as_dplyr(df, function(tb) tb |> arrange(desc(x), id), stream = FALSE,
                              budget = budget)
  expect_stream_same_as_dplyr(df, function(tb) tb |> group_by(s) |> summarise(n = n(), m = mean(x)),
                              stream = FALSE, budget = budget)
})

test_that("a filter whose statistics skip every row group gives dplyr's empty summary", {
  skip_if_no_gpu()
  df <- st9_df()
  expect_stream_same_as_dplyr(df, stream = FALSE, function(tb) {
    tb |> filter(id < 0L) |> summarise(mn = min(x), n = n(), s = sum(y))
  })
  expect_stream_same_as_dplyr(df, stream = FALSE, function(tb) {
    tb |> filter(id < 0L) |> group_by(g) |> summarise(n = n(), m = mean(x))
  })
})
