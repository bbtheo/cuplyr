# Helpers shared by several test files.

# Bind dplyr functions that a file's pipelines call unqualified: dplyr is
# imported, not attached, in the test environment under R CMD check.
use_dplyr <- function(..., .env = parent.frame()) {
  for (fn in c(...)) assign(fn, getExportedValue("dplyr", fn), envir = .env)
}

# The code of a function, for the `info` of a check in a loop over functions.
pipeline_text <- function(f) {
  substr(paste(trimws(deparse(body(f))), collapse = " "), 1L, 200L)
}

# `pipeline` eager and lazy against dplyr. Returns the eager pair of tables.
expect_dplyr_both <- function(df, pipeline, ..., info = pipeline_text(pipeline)) {
  res <- expect_same_as_dplyr(df, pipeline, ..., info = info)
  expect_same_as_dplyr_lazy(df, pipeline, ..., info = info)
  invisible(res)
}

# The same, and a CPU fallback is an error.
expect_dplyr_native <- function(df, pipeline, ...) {
  withr::local_options(cuplyr.fallback = "error")
  expect_dplyr_both(df, pipeline, ...)
}

# A test named `desc` that is one expect_dplyr_both() call.
test_dplyr_both <- function(desc, df, pipeline, ...) {
  test_that(desc, {
    skip_if_no_gpu()
    expect_dplyr_both(df, pipeline, ...)
  })
}

# A test named `desc` that is one expect_dplyr_native() call.
test_dplyr_native <- function(desc, df, pipeline, ...) {
  test_that(desc, {
    skip_if_no_gpu()
    expect_dplyr_native(df, pipeline, ...)
  })
}

# `other` as a table of the same kind as `d`, for the second table of a pipeline:
# as it is next to a data frame, a tbl_gpu of the same mode next to a tbl_gpu.
upload_like <- function(d, other) {
  if (is_tbl_gpu(d)) tbl_gpu(other, lazy = identical(d$exec_mode, "lazy")) else other
}

# `pipeline` falls back to the CPU, with the notice, and gives dplyr's result,
# eager and lazy.
expect_dplyr_on_cpu <- function(df, pipeline) {
  withr::local_options(cuplyr.fallback = "warn")
  want <- oracle_normalize(suppressWarnings(pipeline(df)))
  for (lazy in c(FALSE, TRUE)) {
    # (a warning of dplyr's own is not under test)
    suppressWarnings(expect_warning(
      got <- collect(pipeline(tbl_gpu(df, lazy = lazy))),
      "fell back to CPU evaluation"
    ))
    expect_equal(oracle_normalize(got), want, info = sprintf("lazy = %s: %s", lazy, pipeline_text(pipeline)))
  }
}

# `pipeline` raises dplyr's error, eager and lazy: the same classes, and a root
# cause (the last `parent`) of the same class and message. `full` compares the
# error's own message too.
expect_dplyr_error <- function(df, pipeline, full = FALSE) {
  root <- function(e) {
    while (!is.null(e$parent)) e <- e$parent
    e
  }
  want <- tryCatch(pipeline(df), error = identity)
  expect_true(inherits(want, "error"), info = paste("dplyr errors:", pipeline_text(pipeline)))
  for (lazy in c(FALSE, TRUE)) {
    label <- sprintf("lazy = %s: %s", lazy, pipeline_text(pipeline))
    got <- tryCatch(collect(pipeline(tbl_gpu(df, lazy = lazy))), error = identity)
    expect_true(inherits(got, "error"), info = label)
    if (!inherits(got, "error")) next
    label <- paste(label, "/", conditionMessage(got))
    expect_identical(class(got), class(want), info = label)
    expect_identical(class(root(got)), class(root(want)), info = label)
    expect_identical(conditionMessage(root(got)), conditionMessage(root(want)), info = label)
    if (full) expect_identical(conditionMessage(got), conditionMessage(want), info = label)
  }
}

# Two factors with their label text, a group and a number. The levels of `f` are
# numeric-looking and out of label order, so a code taken for a label (or for a
# label's number) gives visibly different rows.
f50_df <- tibble::tibble(
  f = factor(c("1", "2", "10", NA, "2", "1", "10", "2"),
             levels = c("10", "1", "2", "unused")),
  o = factor(c("lo", "mid", "hi", "mid", NA, "lo", "hi", "mid"),
             levels = c("lo", "mid", "hi"), ordered = TRUE),
  s = c("1", "x", "10", "2", NA, "1", "2", "2"),
  g = c(1L, 1L, 2L, 2L, 1L, 2L, 1L, 2L),
  x = c(1.5, 2, 3, 4, 5, NA, 7, 8)
)

# --- how often an expression's column-free calls run -------------------------

# Runs `verb` on dplyr and on the GPU, eager and lazy, and checks the values and
# the number of calls. `verb(d, ...)` gets the functions `fns(tick)` returns;
# each of them calls tick(), which counts the call and returns the count so far.
# The pipeline collects, so a call evaluated only at collect() is counted too.
expect_same_call_count <- function(df, verb, fns = function(tick) list(tick)) {
  counts <- integer()
  pipeline <- function(d) {
    k <- 0L
    tick <- function() {
      k <<- k + 1L
      k
    }
    out <- collect(do.call(verb, c(list(d), fns(tick))))
    counts <<- c(counts, k)
    out
  }
  for (expect_same in list(expect_same_as_dplyr, expect_same_as_dplyr_lazy)) {
    counts <- integer()
    expect_same(df, pipeline, info = pipeline_text(verb))
    expect_length(counts, 2L)
    expect_identical(counts[[2]], counts[[1]], info = paste("calls:", pipeline_text(verb)))
  }
}

# Same with the RNG: the seed is set right before the call, and the next draw
# after the call shows how many draws the call consumed.
expect_same_rng_use <- function(df, verb, seeds = 75) {
  for (seed in seeds) {
    pipeline <- function(d) {
      set.seed(seed)
      out <- collect(verb(d))
      after <<- c(after, stats::runif(1))
      out
    }
    for (expect_same in list(expect_same_as_dplyr, expect_same_as_dplyr_lazy)) {
      after <- numeric()
      label <- sprintf("seed %d: %s", seed, pipeline_text(verb))
      expect_same(df, pipeline, info = label)
      expect_identical(after[[2]], after[[1]], info = label)
    }
  }
}

# --- F88: the notices of CPU fallbacks and plan breaks, and their reasons -----

f88_small <- tibble::tibble(
  x = c(1, 2, 3, 4, 5, 6),
  y = c(2, 3, 4, 5, 6, 7),
  i = c(1L, 2L, 3L, 4L, 5L, 6L),
  g = c("a", "a", "b", "b", "c", "c")
)
f88_xyg <- f88_small[c("x", "y", "g")]

# Run `expr` under the two options (NULL: the silent default); return its value,
# the conditions signalled by class, and every warning and message (muffled).
capture_notices <- function(expr, fallback = NULL, plan_break = NULL) {
  withr::local_options(cuplyr.fallback = fallback, cuplyr.plan_break = plan_break)
  got <- list(cpu = list(), pb = list(), warns = list(), msgs = list())
  keep <- function(kind, cond) got[[kind]][[length(got[[kind]]) + 1L]] <<- cond
  value <- withCallingHandlers(
    expr,
    cuplyr_cpu_fallback = function(c) keep("cpu", c),
    cuplyr_plan_break = function(c) keep("pb", c),
    warning = function(w) {
      keep("warns", w)
      invokeRestart("muffleWarning")
    },
    message = function(m) {
      keep("msgs", m)
      invokeRestart("muffleMessage")
    }
  )
  c(list(value = value), got)
}

# capture_notices() of `f` on a GPU table of `df`, collected
run_notices <- function(f, df = f88_xyg, lazy = FALSE, ...) {
  capture_notices(collect(f(tbl_gpu(df, lazy = lazy))), ...)
}

# An ungrouped tibble without element names (quantile() names its result)
f88_flat <- function(x) {
  x <- tibble::as_tibble(dplyr::ungroup(x))
  x[] <- lapply(x, unname)
  x
}

# A valid CPU-fallback condition (signal, warning or error)
f88_expect_cpu_fields <- function(c) {
  expect_true(rlang::is_string(c$verb) && nzchar(c$verb))
  expect_true(rlang::is_string(c$reason) && nzchar(c$reason))
  expect_false(identical(c$reason, paste0(c$verb, "()")))
  for (f in c("rows", "cols", "bytes")) {
    expect_true(is.numeric(c[[f]]) && length(c[[f]]) == 1L && is.finite(c[[f]]) && c[[f]] >= 0,
                info = f)
  }
  expect_true(is.character(c$expr) && length(c$expr) == 1L)
}

# `f` gives dplyr's value and signals one CPU fallback with valid fields, for the
# dot `expr` (one of several strings, or NULL for any), whose reason holds every
# string of `reason` and none of `not`. Returns the notice.
f88_expect_blamed <- function(f, expr, reason, not = NULL, df = f88_xyg, verb = NULL,
                              modes = c(FALSE, TRUE)) {
  want <- withr::with_seed(1, suppressWarnings(f(df)))
  for (lazy in modes) {
    info <- paste(pipeline_text(f), if (lazy) "(lazy)" else "(eager)")
    got <- withr::with_seed(1, run_notices(f, df, lazy))
    expect_equal(f88_flat(got$value), f88_flat(want), info = info)
    expect_identical(length(got$cpu), 1L, info = info)
    if (length(got$cpu) == 0L) next
    cpu <- got$cpu[[1L]]
    f88_expect_cpu_fields(cpu)
    if (!is.null(expr)) expect_true(cpu$expr %in% expr, info = paste(info, "blames", cpu$expr))
    if (!is.null(verb)) expect_identical(cpu$verb, verb, info = info)
    for (text in reason) expect_match(cpu$reason, text, fixed = TRUE, info = info)
    for (text in not) expect_no_match(cpu$reason, text, fixed = TRUE, info = info)
  }
  invisible(cpu)
}

f88_no_qnorm <- "`qnorm()` has no GPU implementation."

# `f` gives dplyr's value with no CPU fallback
f88_expect_native <- function(f, df = f88_xyg, modes = c(FALSE, TRUE)) {
  for (lazy in modes) {
    info <- paste(pipeline_text(f), if (lazy) "(lazy)" else "(eager)")
    got <- run_notices(f, df, lazy)
    expect_identical(length(got$cpu), 0L, info = info)
    expect_equal(f88_flat(got$value), f88_flat(f(df)), info = info)
  }
}

# --- #265: where a regular expression runs -----------------------------------

# `pipeline` gives dplyr's result, eager and lazy, and runs on `where`: "gpu"
# without a CPU fallback, "cpu" with one whose reason names the regex rule, not
# the generic shape text (NULL: not checked).
p265_check <- function(df, pipeline, where = NULL, info = NULL) {
  modes <- list(eager = expect_same_as_dplyr, lazy = expect_same_as_dplyr_lazy)
  for (mode in names(modes)) {
    reasons <- character()
    withCallingHandlers(
      modes[[mode]](df, pipeline, info = info),
      cuplyr_cpu_fallback = function(c) reasons <<- c(reasons, c$reason %||% NA_character_)
    )
    if (is.null(where)) next
    label <- paste(c(info, mode, reasons), collapse = " / ")
    expect_identical(if (length(reasons) > 0L) "cpu" else "gpu", where, info = label)
    expect_false(any(grepl("not in this form here", reasons, fixed = TRUE)), info = label)
  }
}

# regex_gpu_plan() for every pattern in every function (`fns`): R's result on
# the GPU, or the CPU with a one-sentence reason (that matches `reason`).
p265_expect_plan <- function(patterns, ok, fns = "grepl", replacement = "-", reason = NULL) {
  for (fn in fns) {
    for (p in patterns) {
      plan <- regex_gpu_plan(p, fn, if (fn != "grepl") replacement)
      label <- sprintf("%s(%s): %s", fn, substr(encodeString(p, quote = '"'), 1L, 60L), plan$reason %||% "ok")
      expect_identical(isTRUE(plan$ok), ok, info = label)
      if (ok) next
      expect_true(rlang::is_string(plan$reason) && nzchar(plan$reason), info = label)
      if (!is.null(reason)) expect_match(plan$reason, reason, fixed = TRUE, info = label)
    }
  }
}

# --- parquet footer statistics: the frame of the audit files -----------------

# The frame behind the fixed-width audit fixtures: three row groups of three,
# with nulls in the first and a third group that is all null but for `id`.
pq33_k <- function(v) bit64::as.integer64("1099511627776") + bit64::as.integer64(v)
pq33_dt <- function(v) as.Date("2020-01-01") + v
pq33_ts <- function(v) as.POSIXct("2021-03-04 05:06:00", tz = "UTC") + v
pq33_df <- function() {
  offset <- c(0, NA, 2, 9, 10, 11, NA, NA, NA)
  tibble::tibble(
    id = 1:9,
    i = as.integer(offset + 1),
    k = pq33_k(offset + 1),
    dt = pq33_dt(offset),
    ts = pq33_ts(offset)
  )
}
