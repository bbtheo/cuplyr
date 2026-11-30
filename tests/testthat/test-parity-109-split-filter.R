# #109: a filter() on a lazy parquet scan whose conditions are only partly
# pushed into the reader keeps above the scan only the conditions that weren't
# pushed. The whole filter stays (as before) when a remaining condition could
# take its type from a sibling (a missing literal such as a bare `NA` or
# `if_else(l, NA, NA)`) or when the filter holds a checked-integer predicate.
# The rows never change: they are dplyr's, with pushdown on or off.

p109_df <- function(n = 2000L) {
  withr::with_seed(109, {
    out <- tibble::tibble(
      id = seq_len(n),
      carrier = sample(c("AA", "DL", "UA", "B6"), n, TRUE),
      distance = sample(100:3000, n, TRUE),
      air_time = runif(n, 30, 400),
      arr_delay = ifelse(runif(n) < 0.05, NA, rnorm(n, 5, 35)),
      late = sample(c(TRUE, FALSE, NA), n, TRUE),
      day = as.Date("2024-01-01") + sample(0:365, n, TRUE)
    )
  })
  out$distance[seq(7L, n, by = 97L)] <- NA
  out$arr_delay[seq(11L, n, by = 131L)] <- NaN
  out$day[seq(5L, n, by = 89L)] <- NA
  out$carrier[seq(3L, n, by = 101L)] <- NA
  out
}

# The text of the optimized plan, and the parts the tests read from it.
p109_plan <- function(q) capture.output(explain(q))
p109_reader <- function(lines) {
  hit <- grep("^\\s*reader filter: ", lines, value = TRUE)
  sub("^\\s*reader filter: ", "", hit)
}
# Each filter() of the plan on one line (a long one is printed over several),
# without the plan's trailing comment (`# grouped`).
p109_filters <- function(lines) {
  lines <- trimws(lines)
  out <- character()
  i <- 1L
  while (i <= length(lines)) {
    if (startsWith(lines[[i]], "filter(")) {
      block <- lines[[i]]
      depth <- function(x) sum(utf8ToInt(x) == 40L) - sum(utf8ToInt(x) == 41L)
      while (depth(sub("\\s+#[^\"]*$", "", block)) > 0L && i < length(lines)) {
        i <- i + 1L
        block <- paste(block, lines[[i]])
      }
      block <- sub("\\s+#[^\"]*$", "", block)
      block <- gsub("\\(\\s+", "(", block)
      block <- gsub("\\s+\\)", ")", block)
      out <- c(out, block)
    }
    i <- i + 1L
  }
  out
}
p109_count <- function(lines, text) {
  sum(vapply(lines, function(l) sum(gregexpr(text, l, fixed = TRUE)[[1L]] > 0L), integer(1)))
}

# `pipe` over a parquet copy of `df`: lazy with pushdown on and off, the eager
# read and tbl_gpu(df), each equal to dplyr on the tibble.
p109_same <- function(df, pipe, info, row_group_size = 500L) {
  expect_parquet_same_as_dplyr(df, pipe, row_group_size = row_group_size, info = info)
}

test_that("the issue's filter shows each condition once and gives dplyr's rows", {
  skip_if_no_gpu()
  df <- p109_df()
  path <- pq_write(df, row_group_size = 500L)
  q <- filter(read_parquet_gpu(path, lazy = TRUE), distance > 1000L, !is.na(arr_delay))
  lines <- p109_plan(q)
  expect_identical(p109_reader(lines), "distance > 1000L")
  expect_identical(p109_filters(lines), "filter(!is.na(arr_delay))")
  expect_identical(p109_count(lines, "distance > 1000L"), 1L)
  expect_identical(p109_count(lines, "!is.na(arr_delay)"), 1L)

  r <- pq_run(q)
  expect_identical(r$read$predicates, "distance > 1000")
  expect_identical(tibble::as_tibble(r$result), filter(df, distance > 1000L, !is.na(arr_delay)))

  p109_same(df, function(x) filter(x, distance > 1000L, !is.na(arr_delay)), "issue reprex")
})

test_that("a conjunction keeps only its unpushed part above the scan", {
  skip_if_no_gpu()
  df <- p109_df()
  path <- pq_write(df, row_group_size = 500L)
  scan <- function() read_parquet_gpu(path, lazy = TRUE)

  lines <- p109_plan(filter(scan(), distance > 1000L & !is.na(arr_delay)))
  expect_identical(p109_reader(lines), "distance > 1000L")
  expect_identical(p109_filters(lines), "filter(!is.na(arr_delay))")

  # a pushed part in the middle: the other two stay, in their order
  lines <- p109_plan(filter(scan(), air_time > 100 & distance > 1000L & late))
  expect_identical(p109_reader(lines), "distance > 1000L")
  expect_identical(p109_count(lines, "distance > 1000L"), 1L)
  f <- p109_filters(lines)
  expect_length(f, 1L)
  expect_match(f, "air_time > 100", fixed = TRUE)
  expect_match(f, "late", fixed = TRUE)
  expect_true(regexpr("air_time", f, fixed = TRUE) < regexpr("late", f, fixed = TRUE))

  for (pipe in list(
    function(x) filter(x, distance > 1000L & !is.na(arr_delay)),
    function(x) filter(x, air_time > 100 & distance > 1000L & late),
    function(x) filter(x, distance > 1000L & late, arr_delay < 0),
    function(x) filter(x, id <= 1500L & carrier == "AA" & day >= as.Date("2024-03-01"))
  )) {
    p109_same(df, pipe, "conjunction")
  }
})

test_that("several dots split: pushed ones go to the reader, the rest stay in order", {
  skip_if_no_gpu()
  df <- p109_df()
  path <- pq_write(df, row_group_size = 500L)
  scan <- function() read_parquet_gpu(path, lazy = TRUE)

  q <- filter(scan(), air_time > 100, distance > 1000L, carrier == "AA",
              day >= as.Date("2024-03-01"), late)
  lines <- p109_plan(q)
  reader <- p109_reader(lines)
  expect_length(reader, 1L)
  expect_match(reader, "distance > 1000L", fixed = TRUE)
  expect_match(reader, "day >= ", fixed = TRUE)
  expect_identical(p109_filters(lines), "filter(air_time > 100, carrier == \"AA\", late)")
  expect_identical(p109_count(lines, "distance > 1000L"), 1L)
  expect_identical(p109_count(lines, "day >= "), 1L)

  pipes <- list(
    mixed = function(x) filter(x, air_time > 100, distance > 1000L, carrier == "AA",
                               day >= as.Date("2024-03-01"), late),
    # `<` on an integer column also drops R's NA value in the reader
    int_less = function(x) filter(x, distance < 500L, arr_delay > 0),
    not_na = function(x) filter(x, !is.na(distance), is.na(arr_delay)),
    ne = function(x) filter(x, distance != 1500L, !late),
    literal_first = function(x) filter(x, 1000L < distance, air_time <= 200),
    date = function(x) filter(x, day < as.Date("2024-06-01"), is.na(late)),
    # nothing passes the pushed condition
    none_left = function(x) filter(x, distance > 99999L, !is.na(arr_delay)),
    # nothing passes the condition that stays
    none_above = function(x) filter(x, distance > 1000L, air_time > 1e6),
    # a condition that stays and reads the pushed column again
    same_col = function(x) filter(x, distance > 1000L, distance %% 2L == 0L),
    with_select = function(x) filter(x, distance > 1000L, !is.na(arr_delay)) |> select(id, arr_delay),
    after_select = function(x) select(x, id, distance, arr_delay) |> filter(distance > 1000L, arr_delay > 0),
    then_more = function(x) filter(x, distance > 1000L, arr_delay > 0) |>
      mutate(speed = distance / air_time) |> arrange(id),
    filter_out = function(x) filter_out(x, distance > 1000L, is.na(arr_delay))
  )
  for (nm in names(pipes)) p109_same(df, pipes[[nm]], nm)
})

test_that("two filter() calls on a scan show each condition once", {
  skip_if_no_gpu()
  df <- p109_df()
  path <- pq_write(df, row_group_size = 500L)
  pipe <- function(x) x |> filter(distance > 1000L) |> filter(!is.na(arr_delay))
  lines <- p109_plan(pipe(read_parquet_gpu(path, lazy = TRUE)))
  expect_identical(p109_count(lines, "distance > 1000L"), 1L)
  expect_identical(p109_count(lines, "!is.na(arr_delay)"), 1L)
  p109_same(df, pipe, "two filters")
})

test_that("a filter fully pushed or not pushed at all is as before", {
  skip_if_no_gpu()
  df <- p109_df()
  path <- pq_write(df, row_group_size = 500L)
  scan <- function() read_parquet_gpu(path, lazy = TRUE)

  lines <- p109_plan(filter(scan(), distance > 1000L, id < 900L))
  expect_identical(p109_reader(lines), "distance > 1000L, id < 900L")
  expect_length(p109_filters(lines), 0L)

  lines <- p109_plan(filter(scan(), arr_delay > 0, carrier == "AA"))
  expect_length(p109_reader(lines), 0L)
  expect_identical(p109_filters(lines), "filter(arr_delay > 0, carrier == \"AA\")")
})

test_that("with pushdown off the plan keeps every condition above the scan", {
  skip_if_no_gpu()
  df <- p109_df()
  path <- pq_write(df, row_group_size = 500L)
  withr::local_options(cuplyr.parquet_pushdown = FALSE)
  q <- filter(read_parquet_gpu(path, lazy = TRUE), distance > 1000L, !is.na(arr_delay))
  lines <- p109_plan(q)
  expect_length(p109_reader(lines), 0L)
  expect_identical(p109_filters(lines), "filter(distance > 1000L, !is.na(arr_delay))")
  r <- pq_run(q)
  expect_length(r$read$predicates, 0L)
  expect_identical(tibble::as_tibble(r$result), filter(df, distance > 1000L, !is.na(arr_delay)))
})

test_that("a condition typed by its sibling keeps the whole filter above the scan", {
  skip_if_no_gpu()
  flag_na <- NA
  df <- tibble::tibble(
    id = 1:8,
    i = c(1L, NA, 3L, 4L, -5L, 6L, 0L, 2L),
    d = c(1.5, NA, NaN, -2.5, 0, 1.5, Inf, 3.25),
    s = c("x", "y", NA, "x", "z", "", "y", "x"),
    l = c(TRUE, NA, FALSE, TRUE, NA, FALSE, TRUE, FALSE)
  )
  path <- pq_write(df)
  # these keep the filter the user wrote above the scan: the plan above the
  # scan is the pushdown-off plan's
  whole <- list(
    and_na = function(x) filter(x, i > 1L & NA),
    na_and = function(x) filter(x, NA & i > 1L),
    and_variable_na = function(x) filter(x, i > 1L & flag_na),
    and_if_else_na = function(x) filter(x, i > 1L & dplyr::if_else(l, NA, NA)),
    and_case_when_na = function(x) filter(x, i > 1L & dplyr::case_when(l ~ NA)),
    dots_if_else_na = function(x) filter(x, i > 1L, dplyr::if_else(l, NA, NA)),
    dots_case_when_na = function(x) filter(x, i > 1L, dplyr::case_when(l ~ NA)),
    dots_and_na = function(x) filter(x, i > 1L, d > 0 & NA),
    mixed = function(x) filter(x, i > 1L & l & NA),
    nothing_left = function(x) filter(x, i > 99L, dplyr::if_else(l, NA, NA))
  )
  # rows only: how much of these stays above is not part of the contract
  rows_only <- list(
    dots_na = function(x) filter(x, i > 1L, NA),
    dots_false = function(x) filter(x, i > 1L, FALSE),
    and_true = function(x) filter(x, i > 1L & TRUE),
    and_constant = function(x) filter(x, i > 1L & (1 > 0)),
    and_typed_na = function(x) filter(x, i > 1L & (NA_real_ < 1)),
    na_or_false = function(x) filter(x, s == "x" & (NA | FALSE), i > 0L)
  )
  for (nm in names(whole)) {
    pushed_on <- p109_plan(whole[[nm]](read_parquet_gpu(path, lazy = TRUE)))
    pushed_off <- withr::with_options(list(cuplyr.parquet_pushdown = FALSE),
                                      p109_plan(whole[[nm]](read_parquet_gpu(path, lazy = TRUE))))
    expect_identical(p109_filters(pushed_on), p109_filters(pushed_off), info = nm)
    expect_length(p109_filters(pushed_on), 1L)
  }
  for (nm in names(c(whole, rows_only))) {
    pipe <- c(whole, rows_only)[[nm]]
    want <- pipe(df)
    for (push in c(TRUE, FALSE)) {
      got <- withr::with_options(list(cuplyr.parquet_pushdown = push),
                                 collect(pipe(read_parquet_gpu(path, lazy = TRUE))))
      expect_equal(tibble::as_tibble(got), want, info = paste(nm, "pushdown", push))
    }
  }
})

test_that("a checked-integer predicate keeps the whole filter and its overflow warning", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    id = 1:8,
    big = c(.Machine$integer.max, 1L, 2L, NA, 5L, .Machine$integer.max, 7L, 8L),
    d = c(0.5, -1, 2, NA, 3, 4, NaN, 1)
  )
  path <- pq_write(df)
  pipes <- list(
    # the overflow is on row 1, which id > 3L drops: dplyr still warns
    dots = function(x) filter(x, id > 3L, big + 1L > 0L),
    conjunction = function(x) filter(x, id > 3L & big + 1L > 0L),
    with_double = function(x) filter(x, id > 3L, d > 0, big + 1L > 0L)
  )
  for (nm in names(pipes)) {
    expect_warning(want <- pipes[[nm]](df), "integer overflow")
    for (push in c(TRUE, FALSE)) {
      withr::with_options(list(cuplyr.parquet_pushdown = push), {
        q <- pipes[[nm]](read_parquet_gpu(path, lazy = TRUE))
        lines <- p109_plan(q)
        expect_length(p109_reader(lines), 0L)
        expect_length(p109_filters(lines), 1L)
        expect_warning(got <- collect(q), "integer overflow", info = paste(nm, push))
      })
      expect_equal(tibble::as_tibble(got), want, info = paste(nm, "pushdown", push))
    }
  }
})

test_that("grouped, .by and rowwise filters push nothing, as before", {
  skip_if_no_gpu()
  df <- p109_df(400L)
  path <- pq_write(df, row_group_size = 100L)
  scan <- function() read_parquet_gpu(path, lazy = TRUE)
  lines <- p109_plan(scan() |> group_by(carrier) |> filter(distance > 1000L, !is.na(arr_delay)))
  expect_length(p109_reader(lines), 0L)
  expect_identical(p109_filters(lines), "filter(distance > 1000L, !is.na(arr_delay))")

  pipes <- list(
    grouped = function(x) x |> group_by(carrier) |> filter(distance > 1000L, arr_delay > mean(arr_delay, na.rm = TRUE)),
    by = function(x) filter(x, distance > 1000L, arr_delay > mean(arr_delay, na.rm = TRUE), .by = carrier),
    grouped_plain = function(x) x |> group_by(carrier) |> filter(distance > 1000L, !is.na(arr_delay))
  )
  for (nm in names(pipes)) p109_same(df, pipes[[nm]], nm, row_group_size = 100L)
})

test_that("a split filter on each side of a join gives dplyr's rows", {
  skip_if_no_gpu()
  df <- p109_df(600L)
  other <- tibble::tibble(id = 1:600, w = seq(0.5, 300, by = 0.5), k = rep(1:6, 100L))
  path <- pq_write(df, row_group_size = 150L)
  path2 <- pq_write(other, row_group_size = 150L)
  pipe <- function(a, b) {
    inner_join(filter(a, distance > 1000L, !is.na(arr_delay)),
               filter(b, k > 2L, w < 200), by = "id") |>
      arrange(id)
  }
  want <- pipe(df, other)
  lines <- p109_plan(pipe(read_parquet_gpu(path, lazy = TRUE), read_parquet_gpu(path2, lazy = TRUE)))
  expect_identical(p109_count(lines, "distance > 1000L"), 1L)
  expect_identical(p109_count(lines, "k > 2L"), 1L)
  for (push in c(TRUE, FALSE)) {
    got <- withr::with_options(list(cuplyr.parquet_pushdown = push),
                               collect(pipe(read_parquet_gpu(path, lazy = TRUE),
                                            read_parquet_gpu(path2, lazy = TRUE))))
    expect_equal(tibble::as_tibble(got), want, info = paste("pushdown", push))
  }
})

test_that("an empty file and a one-row file give dplyr's rows through a split filter", {
  skip_if_no_gpu()
  df <- p109_df(50L)
  for (d in list(df[0L, ], df[1L, ], df[7L, ])) {
    p109_same(d, function(x) filter(x, distance > 1000L, !is.na(arr_delay)), paste(nrow(d), "rows"),
              row_group_size = NULL)
  }
})

test_that("a file whose statistics went bad after it was opened still fails with a split filter", {
  skip_if_no_gpu()
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = TRUE)
  good <- normalizePath(pq_fixture("deprecated_fixed_stats.parquet"), mustWork = TRUE)
  bad <- normalizePath(pq_fixture("malformed_empty_stats.parquet"), mustWork = TRUE)
  res <- tryCatch(
    gpu_child_r(
      function(root, load, good, bad) {
        load(root)
        tmp <- tempfile(fileext = ".parquet")
        file.copy(good, tmp)
        q <- dplyr::filter(read_parquet_gpu(tmp, lazy = TRUE), i > 5L, id > 6L | is.na(i))
        plan <- utils::capture.output(explain(q))
        file.copy(bad, tmp, overwrite = TRUE)
        err <- tryCatch({
          collect(q)
          NULL
        }, error = function(e) class(e))
        list(err = err, plan = plan)
      },
      args = list(root = root, load = cuplyr_child_loader(), good = good, bad = bad)
    ),
    error = function(e) e
  )
  if (inherits(res, "error")) {
    fail(paste("the child R process died:", conditionMessage(res)))
    return(invisible())
  }
  expect_identical(p109_reader(res$plan), "i > 5L")
  expect_identical(p109_filters(res$plan), "filter(id > 6L | is.na(i))")
  expect_true("cuplyr_error_parquet_schema_changed" %in% res$err)
})

test_that("a split filter over stored NA values, integer64 and POSIXct gives the file's rows", {
  skip_if_no_gpu()
  # R's NA value stored as a plain number (written by arrow): the reader sees it
  # as a value, the read makes it missing
  p <- pq_fixture("arrow_r_na_sentinels.parquet")
  eager <- tibble::as_tibble(collect(read_parquet_gpu(p, lazy = FALSE)))
  pipes <- list(
    i_lt = function(x) filter(x, i < 0L, id %in% 1:4),
    i_le_and = function(x) filter(x, i <= 1L & id %in% 1:4),
    i_ne = function(x) filter(x, i != 1L, id %in% 1:4),
    i_notna = function(x) filter(x, !is.na(i), id %in% 1:4),
    i_flip = function(x) filter(x, 0L > i, id %in% 1:4)
  )
  if (requireNamespace("bit64", quietly = TRUE)) {
    pipes <- c(pipes, list(
      b_lt = function(x) filter(x, b < 0L, id %in% 1:4),
      b_ne = function(x) filter(x, b != bit64::as.integer64(1L), id %in% 1:4),
      b_notna = function(x) filter(x, !is.na(b), id %in% 1:4)
    ))
  }
  for (nm in names(pipes)) {
    q <- pipes[[nm]](read_parquet_gpu(p, lazy = TRUE))
    lines <- p109_plan(q)
    expect_length(p109_reader(lines), 1L)
    expect_length(p109_filters(lines), 1L)
    expect_match(p109_filters(lines), "^filter\\(id %in% .*\\)$", info = nm)
    off <- withr::with_options(list(cuplyr.parquet_pushdown = FALSE),
                               collect(pipes[[nm]](read_parquet_gpu(p, lazy = TRUE))))
    expect_identical(collect(q)$id, pipes[[nm]](eager)$id, info = nm)
    expect_identical(off$id, pipes[[nm]](eager)$id, info = nm)
  }

  skip_if_not_installed("bit64")
  t0 <- as.POSIXct("2024-05-06 07:08:09", tz = "UTC")
  df <- tibble::tibble(
    id = 1:40,
    k = bit64::as.integer64(c(1:39, NA)) * bit64::as.integer64(1e10),
    ts = t0 + c(seq(0, 3800, by = 100), NA),
    d = c(seq(-2, 1.8, by = 0.1), NaN)
  )
  for (pipe in list(
    function(x) filter(x, k >= bit64::as.integer64(2e11), d > 0),
    function(x) filter(x, k != bit64::as.integer64(3e10) & d < 1),
    function(x) filter(x, ts < as.POSIXct("2024-05-06 07:30:00", tz = "UTC"), !is.na(d)),
    function(x) filter(x, !is.na(ts), !is.na(k), d >= 0.5)
  )) {
    p109_same(df, pipe, "integer64 / POSIXct", row_group_size = 10L)
  }
})
