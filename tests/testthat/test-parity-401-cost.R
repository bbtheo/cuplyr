# #401: what a read_csv_gpu() read costs. Times are bounded against the read of the same file
# as text (all columns `character`), on the same GPU in the same process, so the bounds
# hold on a slow and a fast card alike; GPU memory is read from the allocator's counters.
# Before #401 the conversions took 4 to 11 times the text read on an RTX 5070 (main at 79ea4886:
# mixed 2e5 text 6.0 ms, declared 29.2, guessed 50.3; dbl4 5e5 about 15 against 2) and the peak of
# a double or date-time column 9 to 13 times that of the text. On tools/test-serial.txt.

p401c_dir <- withr::local_tempdir(.local_envir = testthat::teardown_env())

p401c_file <- function(kind, n) {
  f <- file.path(p401c_dir, sprintf("%s_%d.csv", kind, as.integer(n)))
  if (file.exists(f)) {
    return(f)
  }
  withr::local_seed(1)
  d <- switch(kind,
    dbl4 = data.frame(x = round(runif(n, 0, 1e4), 4)),
    dbl15 = data.frame(x = rnorm(n)),
    int = data.frame(k = sample.int(1e6, n, TRUE)),
    dttm = data.frame(t = format(as.POSIXct("2020-01-01", tz = "UTC") + sample.int(1e8, n, TRUE),
                                 "%Y-%m-%dT%H:%M:%SZ")),
    mixed = data.frame(id = seq_len(n), g = sample(sprintf("grp%03d", 1:500), n, TRUE),
                       x = round(runif(n, 0, 1e4), 4), y = rnorm(n), k = sample.int(1e6, n, TRUE),
                       flag = sample(c(TRUE, FALSE), n, TRUE),
                       day = as.Date("2020-01-01") + sample.int(1500, n, TRUE))
  )
  data.table::fwrite(d, f)
  f
}

p401c_types <- list(
  dbl4 = c(x = "double"), dbl15 = c(x = "double"), int = c(k = "integer"), dttm = c(t = "POSIXct"),
  mixed = c(id = "integer", g = "character", x = "double", y = "double", k = "integer", flag = "logical",
            day = "Date")
)

p401c_text <- function(kind) {
  ty <- p401c_types[[kind]]
  stats::setNames(rep("character", length(ty)), names(ty))
}

p401c_reader <- function(f, col_types) {
  force(f)
  force(col_types)
  function() invisible(read_csv_gpu(f, col_types = col_types, lazy = FALSE))
}

# Medians (seconds) of `fns`, re-measured on a near miss of `ok`.
p401c_medians <- function(fns, ok, label) {
  runs <- timing_retry(
    function() timing_medians(fns, samples = 7L, warmup = 2L, label = label),
    ok = ok, retry_if = function(m) TRUE, attempts = 3L
  )
  m <- runs[[length(runs)]]
  attr(m, "seen") <- paste(vapply(runs, function(r) paste(sprintf("%s %.2f ms", names(r), 1e3 * r), collapse = ", "),
                                  ""), collapse = " / ")
  m
}

test_that("a read of the mixed file costs at most 2.5 times its read as text and 3 ms, declared or guessed", {
  skip_if_no_gpu()
  skip_timing_under_check()
  skip_if_not_installed("data.table")
  f <- p401c_file("mixed", 2e5)
  fns <- list(text = p401c_reader(f, p401c_text("mixed")), declared = p401c_reader(f, p401c_types$mixed),
              guessed = p401c_reader(f, NULL))
  # (the 3 ms are what a call costs apart from the rows: the guess's sample, its collect and the
  # guess in R; on an RTX 5070 a guessed read costs 2.2 ms more than a declared one at 1e3 rows)
  bound <- function(m) 2.5 * m[["text"]] + 3e-3
  ok <- function(m) m[["declared"]] < bound(m) && m[["guessed"]] < bound(m) &&
    m[["declared"]] < 1.1 * m[["guessed"]] + 1e-3
  m <- p401c_medians(fns, ok, "401 mixed 2e5")
  # (main at 79ea4886 on an RTX 5070: text 6.0 ms, declared 29.2, guessed 50.3)
  expect_lt(m[["declared"]], bound(m), label = paste("declared, mixed:", attr(m, "seen")))
  expect_lt(m[["guessed"]], bound(m), label = paste("guessed, mixed:", attr(m, "seen")))
  # declaring the types is not slower than guessing them
  expect_lt(m[["declared"]], 1.1 * m[["guessed"]] + 1e-3, label = paste("declared vs guessed:", attr(m, "seen")))
})

test_that("a double or date-time column costs at most twice its read as text and 1.5 ms", {
  skip_if_no_gpu()
  skip_timing_under_check()
  skip_if_not_installed("data.table")
  for (kind in c("dbl4", "dbl15", "dttm")) {
    f <- p401c_file(kind, 5e5)
    fns <- list(text = p401c_reader(f, p401c_text(kind)), declared = p401c_reader(f, p401c_types[[kind]]))
    # (the 1.5 ms: a slice with any row off the fast path, here the 15-digit doubles below 1e-3,
    # costs about 1 to 2 ms of small kernels whatever the number of those rows)
    bound <- function(m) 2 * m[["text"]] + 1.5e-3
    m <- p401c_medians(fns, function(m) m[["declared"]] < bound(m), paste("401", kind, "5e5"))
    expect_lt(m[["declared"]], bound(m), label = paste0(kind, ": ", attr(m, "seen")))
  }
})

test_that("an integer column declared as integer is not slower than the same column read as double", {
  skip_if_no_gpu()
  skip_timing_under_check()
  skip_if_not_installed("data.table")
  f <- p401c_file("int", 5e5)
  fns <- list(integer = p401c_reader(f, c(k = "integer")), integer64 = p401c_reader(f, c(k = "integer64")),
              double = p401c_reader(f, c(k = "double")))
  ok <- function(m) max(m[["integer"]], m[["integer64"]]) < 1.1 * m[["double"]] + 5e-4
  m <- p401c_medians(fns, ok, "401 int 5e5")
  expect_lt(m[["integer"]], 1.1 * m[["double"]] + 5e-4, label = paste("integer:", attr(m, "seen")))
  expect_lt(m[["integer64"]], 1.1 * m[["double"]] + 5e-4, label = paste("integer64:", attr(m, "seen")))
})

p401c_peak <- function(f, col_types, lazy = FALSE) {
  gc()
  tr <- gpu_alloc_tracking({
    x <- suppressWarnings(read_csv_gpu(f, col_types = col_types, lazy = lazy))
    gpu_sync()
    NULL
  })
  rm(x)
  tr
}

test_that("a double or date-time column needs at most twice the GPU memory of its read as text", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  for (kind in c("dbl4", "dbl15", "dttm")) {
    f <- p401c_file(kind, 2e5)
    text <- p401c_peak(f, p401c_text(kind))$peak_bytes
    typed <- p401c_peak(f, p401c_types[[kind]])$peak_bytes
    # (before #401: 656 bytes a row for dbl4 and 1,311 for dttm, against about 72 as text)
    expect_lt(typed, 2 * text, label = sprintf("%s: peak %.0f bytes a row, as text %.0f", kind, typed / 2e5,
                                               text / 2e5))
  }
})

test_that("an eager guessed read needs no more GPU memory than a declared one, and a lazy table holds none", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  f <- p401c_file("mixed", 2e5)
  declared <- p401c_peak(f, p401c_types$mixed)
  guessed <- p401c_peak(f, NULL)
  expect_lt(guessed$peak_bytes, 1.1 * declared$peak_bytes,
            label = sprintf("guessed peak %.1f MB, declared %.1f MB", guessed$peak_bytes / 2^20,
                            declared$peak_bytes / 2^20))
  # a lazy table keeps no text of its guess: it holds no GPU memory until the plan runs
  tr <- gpu_alloc_tracking({
    g <- read_csv_gpu(f, lazy = TRUE)
    NULL
  })
  expect_lt(tr$held_bytes, 2^16, label = sprintf("lazy table holds %.0f bytes", tr$held_bytes))
  rm(g)
})

test_that("an out-of-memory error in the conversion leaves nothing allocated", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  withr::defer(gpu_oom_inject(0L))
  f <- p401c_file("mixed", 2e5)
  plain <- p401c_peak(f, NULL)
  convert <- gpu_csv_convert
  calls <- 0L
  testthat::local_mocked_bindings(gpu_csv_convert = function(...) {
    calls <<- calls + 1L
    if (calls == 1L) gpu_oom_inject(1L)
    convert(...)
  })
  gc()
  before <- gpu_alloc_used_bytes()
  tr <- gpu_alloc_tracking({
    x <- read_csv_gpu(f, lazy = FALSE)
    NULL
  })
  expect_identical(calls, 2L)
  # what the read holds is its table, the same as without the error
  expect_lt(abs(tr$held_bytes - plain$held_bytes), 2^16,
            label = sprintf("held %.0f bytes after the retry, %.0f without the error", tr$held_bytes,
                            plain$held_bytes))
  rm(x)
  gc()
  expect_lt(gpu_alloc_used_bytes() - before, 2^16)
})
