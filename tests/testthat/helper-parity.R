# Parity tests against dplyr stated once for both exec modes (built on helper-oracle.R),
# and what they share: capturing conditions, fixtures, notices.

# Bind dplyr's exports named in `...` in the calling file: tests run where only
# cuplyr's imports are visible, so a bare `lag` would be stats::lag().
use_dplyr <- function(..., env = parent.frame()) {
  for (name in c(...)) assign(name, getExportedValue("dplyr", name), envir = env)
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

# `df` as the kind of table `d` is, for the second table of a pipeline: a tibble
# for the oracle, a tbl_gpu in `d`'s exec mode on the GPU.
table_like <- function(d, df) {
  if (!is_tbl_gpu(d)) {
    return(tibble::as_tibble(df))
  }
  tbl_gpu(df, lazy = identical(d$exec_mode, "lazy"))
}

# The value of `expr` and the messages of its warnings, which are muffled.
value_and_warnings <- function(expr) {
  messages <- character()
  value <- withCallingHandlers(expr, warning = function(w) {
    messages <<- c(messages, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  list(value = value, warnings = messages)
}

# `pipeline` falls back to the CPU, with the notice at the verb (on a lazy table
# too), and gives dplyr's result, eager and lazy.
expect_dplyr_on_cpu <- function(df, pipeline) {
  withr::local_options(cuplyr.fallback = "warn")
  notice <- "fell back to CPU evaluation"
  info <- pipeline_text(pipeline)
  # (suppressWarnings(): a warning of dplyr's own is not under test)
  suppressWarnings({
    expect_warning(expect_same_as_dplyr(df, pipeline, info = info), notice)
    expect_same_as_dplyr_lazy(df, pipeline, info = info)
    expect_warning(pipeline(tbl_gpu(df, lazy = TRUE)), notice)
  })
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

# expect_dplyr_both() for a pipeline that warns, where the warning is not under test.
expect_dplyr_muffled <- function(...) {
  suppressWarnings(expect_dplyr_both(...))
}

# expect_dplyr_muffled(), where an integer overflow warns as in dplyr too (which wraps
# the warning, so only its text is compared).
expect_dplyr_overflow <- function(df, pipeline, lazy = c(FALSE, TRUE)) {
  overflow_warned <- function(expr) any(grepl("integer overflow", value_and_warnings(expr)$warnings))
  want <- overflow_warned(pipeline(tibble::as_tibble(df)))
  for (mode in lazy) {
    same <- if (mode) expect_same_as_dplyr_lazy else expect_same_as_dplyr
    suppressWarnings(same(df, pipeline))
    got <- overflow_warned(collect(pipeline(tbl_gpu(df, lazy = mode))))
    expect_identical(got, want, info = paste("overflow warning, lazy =", mode))
  }
}

# A test named `desc` that is one f35_expect_parity() call (helper-parity-F35.R).
test_f35_parity <- function(desc, tables, fn) {
  test_that(desc, {
    skip_if_no_gpu()
    f35_expect_parity(tables, fn)
  })
}

# Clear every exec-mode switch so the package default decides.
local_default_exec_mode <- function(env = parent.frame()) {
  withr::local_options(cuplyr.exec_mode = NULL, .local_envir = env)
  withr::local_envvar(CUPLYR_EXEC_MODE = NA, .local_envir = env)
}

# The conditions of `class` signalled while `expr` runs, as a list.
conditions_of <- function(expr, class) {
  got <- list()
  withCallingHandlers(expr, condition = function(cnd) {
    if (inherits(cnd, class)) got[[length(got) + 1L]] <<- cnd
  })
  got
}

# The error `expr` raises, or NULL.
error_of <- function(expr) {
  tryCatch({
    force(expr)
    NULL
  }, error = function(e) e)
}

# Two errors of the same class with the same message (NULL: no error raised).
expect_same_error <- function(got, want, info = NULL) {
  expect_false(is.null(got), info = info)
  expect_identical(class(got), class(want), info = info)
  if (!is.null(got) && !is.null(want)) {
    expect_identical(conditionMessage(got), conditionMessage(want), info = info)
  }
}

# `pipeline` fails in dplyr, and fails alike (class and message) on a tbl_gpu, eager
# and lazy, at the verb or at collect().
expect_error_both <- function(df, pipeline, info = NULL) {
  want <- error_of(pipeline(tibble::as_tibble(df)))
  for (lazy in c(FALSE, TRUE)) {
    got <- error_of(collect(pipeline(tbl_gpu(df, lazy = lazy))))
    expect_same_error(got, want, info = paste(c(info, if (lazy) "lazy" else "eager"), collapse = ": "))
  }
  invisible(want)
}

# dplyr warns (`pattern`) and returns a result: so does the tbl_gpu, with the same
# result, eager and lazy.
expect_dplyr_warns <- function(df, pipeline, pattern, arrange_by = NULL) {
  expect_warning(expected <- pipeline(df), pattern)
  for (lazy in c(FALSE, TRUE)) {
    expect_warning(out <- collect(pipeline(tbl_gpu(df, lazy = lazy))), pattern)
    expect_equal(oracle_normalize(out, arrange_by), oracle_normalize(expected, arrange_by),
                 info = paste("lazy =", lazy))
  }
}

# dplyr fails (`pattern`): so does the tbl_gpu, eager and lazy.
expect_dplyr_errors <- function(df, pipeline, pattern) {
  expect_error(pipeline(df), pattern)
  for (lazy in c(FALSE, TRUE)) {
    expect_error(collect(pipeline(tbl_gpu(df, lazy = lazy))), pattern)
  }
}

# Count the calls of the package function `name`, which still runs, until `env`
# ends: `n` of the returned environment.
count_calls <- function(name, env = parent.frame()) {
  original <- get(name, envir = asNamespace("cuplyr"))
  calls <- new.env()
  calls$n <- 0L
  counted <- function(...) {
    calls$n <- calls$n + 1L
    original(...)
  }
  do.call(local_mocked_bindings, c(setNames(list(counted), name), .package = "cuplyr", .env = env))
  calls
}

rowwise_df <- function() {
  tibble::tibble(
    id = 1:6,
    g = c("a", "a", "b", "b", "c", "c"),
    i1 = c(1L, NA, 3L, -4L, 5L, 7L),
    i2 = c(2L, 5L, NA, 4L, 0L, 1L),
    d1 = c(1.5, NA, 2.25, -0.5, 1e10, 3),
    d2 = c(0.5, 1, NA, 3, -2, 0.25),
    l1 = c(TRUE, NA, FALSE, TRUE, FALSE, TRUE),
    l2 = c(TRUE, FALSE, NA, NA, TRUE, FALSE),
    s = c("p", "q", "r", "s", "t", "u"),
    f = factor(c("x", "y", "x", "z", "y", "x")),
    dt = as.Date("2020-01-01") + 0:5
  )
}

# The same class, group (or rowwise) variables, column types, NaN positions and data.
expect_same_table <- function(got, want, info = NULL, ...) {
  col_types <- function(x) {
    vapply(x, function(col) paste(c(class(col), typeof(col)), collapse = "/"), character(1))
  }
  expect_identical(class(got), class(want), info = info)
  expect_equal(got, want, info = info, ...)
  if (!is.data.frame(want)) {
    return(invisible(got))
  }
  expect_identical(dplyr::group_vars(got), dplyr::group_vars(want), info = info)
  expect_identical(col_types(got), col_types(want), info = info)
  for (nm in names(want)[vapply(want, is.double, logical(1))]) {
    expect_identical(is.nan(got[[nm]]), is.nan(want[[nm]]), info = paste(info, "is.nan of", nm))
  }
  invisible(got)
}

# `pipeline` on a tbl_gpu in each mode of `lazy` against the tibble. `native`
# forbids a CPU fallback, in the verbs and in collect(); `tbl` requires a tbl_gpu
# result (FALSE for verbs that return a plain object, such as as_tibble()).
expect_rowwise <- function(df, pipeline, lazy = c(FALSE, TRUE), native = TRUE, tbl = native) {
  withr::local_options(
    dplyr.summarise.inform = FALSE,
    cuplyr.fallback = if (native) "error" else getOption("cuplyr.fallback", "silent")
  )
  want <- pipeline(tibble::as_tibble(df))
  for (is_lazy in lazy) {
    got <- pipeline(tbl_gpu(df, lazy = is_lazy))
    if (tbl) {
      expect_true(is_tbl_gpu(got))
      expect_identical(got$exec_mode, if (is_lazy) "lazy" else "eager")
    }
    if (is_tbl_gpu(got)) got <- collect(got)
    expect_same_table(got, want, info = paste("lazy =", is_lazy))
  }
  invisible(got)
}

# `pipeline` raises an error of dplyr's class in both exec modes; its message has
# `message`, if given.
expect_rowwise_error <- function(df, pipeline, message = NULL) {
  want <- error_of(pipeline(df))
  expect_s3_class(want, "error")
  for (lazy in c(FALSE, TRUE)) {
    got <- error_of({
      out <- pipeline(tbl_gpu(df, lazy = lazy))
      if (is_tbl_gpu(out)) collect(out)
    })
    expect_identical(class(got), class(want))
    if (!is.null(message)) {
      expect_match(conditionMessage(got), message, fixed = TRUE)
    }
  }
}

# `join_fn(x, y, ...)` on two eager and on two lazy GPU tables gives dplyr's
# result on the plain data frames: names, values and row order. `arrange_by`
# sorts both sides first, where the row order is not under test.
expect_join_same <- function(left_df, right_df, join_fn, ..., arrange_by = NULL,
                             info = NULL) {
  normalize <- function(df) {
    df <- as.data.frame(df)
    if (!is.null(arrange_by)) {
      ord <- do.call(order, c(as.list(df[arrange_by]), list(na.last = TRUE)))
      df <- df[ord, , drop = FALSE]
      rownames(df) <- NULL
    }
    df
  }
  expected <- normalize(join_fn(left_df, right_df, ...))
  for (lazy in c(FALSE, TRUE)) {
    got <- join_fn(tbl_gpu(left_df, lazy = lazy), tbl_gpu(right_df, lazy = lazy), ...)
    expect_equal(
      normalize(collect(got)), expected,
      info = paste(c(info, if (lazy) "lazy" else "eager"), collapse = ", ")
    )
  }
  invisible(expected)
}

# A pipeline of the five common verbs, and its input, for the lazy-plan and
# timing tests.
pipeline5 <- function(d) {
  d |>
    filter(x > 0.1) |>
    mutate(z = x * y + w) |>
    group_by(g) |>
    summarise(m = mean(z), n = n()) |>
    arrange(desc(m))
}

pipeline5_df <- function(n) {
  set.seed(1)
  data.frame(g = sample.int(100L, n, TRUE), x = runif(n), y = runif(n), w = rnorm(n))
}

# Each of `pipelines` on a lazy tbl_gpu against dplyr.
oracle_lazy_each <- function(df, pipelines) {
  for (i in seq_along(pipelines)) {
    expect_same_as_dplyr_lazy(df, pipelines[[i]], info = paste("pipeline", i))
  }
}

# One pipeline, or a list of them, on each route `cuplyr.topk_path` can force.
oracle_topk <- function(df, pipelines, paths = c("auto", "topk", "sort")) {
  for (path in paths) {
    withr::local_options(cuplyr.topk_path = path)
    for (pipeline in c(pipelines)) expect_dplyr_both(df, pipeline)
  }
}

# expect_dplyr_both(), a tbl_gpu result, and the same grouping structure: .drop and what each group
# metadata function gives, on the tbl_gpu and on its collected copy.
oracle_grouping <- function(df, pipeline, ...) {
  expect_dplyr_both(df, pipeline, ...)
  # from here on a tibble, so that the keys of an ungrouped result are one on every side
  df <- tibble::as_tibble(df)
  want <- pipeline(df)
  metadata <- list(
    .drop = dplyr::group_by_drop_default, keys = dplyr::group_keys, size = dplyr::group_size,
    count = dplyr::n_groups, indices = dplyr::group_indices,
    rows = function(x) lapply(dplyr::group_rows(x), as.integer)
  )
  for (lazy in c(FALSE, TRUE)) {
    gpu <- pipeline(tbl_gpu(df, lazy = lazy))
    expect_true(is_tbl_gpu(gpu), info = paste0("lazy = ", lazy, ": ", deparse1(body(pipeline))))
    tables <- list(tbl_gpu = gpu, collected = collect(gpu))
    for (side in names(tables)) {
      for (part in names(metadata)) {
        expect_equal(metadata[[part]](tables[[side]]), metadata[[part]](want),
                     info = paste0("lazy = ", lazy, ", ", side, ", ", part, ": ", deparse1(body(pipeline))))
      }
    }
  }
}

# `pipeline` fails on both sides with an error that matches `regexp` and `class`,
# on a tbl_gpu (eager and lazy) at the verb or when it is collected; with `at_verb`
# at the verb.
oracle_both_error <- function(df, pipeline, regexp = NULL, class = NULL, at_verb = FALSE) {
  label <- deparse1(body(pipeline))
  finish <- if (at_verb) identity else collect
  expect_error(suppressWarnings(pipeline(tibble::as_tibble(df))), regexp, class = class,
               info = paste("dplyr:", label))
  for (lazy in c(FALSE, TRUE)) {
    expect_error(suppressWarnings(finish(pipeline(tbl_gpu(df, lazy = lazy)))), regexp, class = class,
                 info = paste0("lazy = ", lazy, ": ", label))
  }
}

# The same, with dplyr's own message.
oracle_same_error <- function(df, pipeline, class = NULL) {
  oracle_both_error(df, pipeline, class = class)
  message_of <- function(expr) conditionMessage(rlang::catch_cnd(suppressWarnings(expr), "error"))
  want <- message_of(pipeline(tibble::as_tibble(df)))
  for (lazy in c(FALSE, TRUE)) {
    expect_identical(message_of(collect(pipeline(tbl_gpu(df, lazy = lazy)))), want,
                     info = paste0("lazy = ", lazy, ": ", deparse1(body(pipeline))))
  }
}

# Run `code` with every CPU fallback an error.
no_fallback <- function(code) {
  withr::with_options(list(cuplyr.fallback = "error"), code)
}

# `fn` on the tables in `...` as tbl_gpus, eager and lazy, against `fn` on the
# tables as given (a plain data.frame stays one). `fn` returns a table or a
# column. Column attributes are compared, exact column types are not.
oracle_tables <- function(fn, ...) {
  tables <- list(...)
  expected <- fn(...)
  for (lazy in c(FALSE, TRUE)) {
    got <- do.call(fn, lapply(tables, tbl_gpu, lazy = lazy))
    if (is_tbl_gpu(got)) got <- collect(got)
    expect_equal(got, expected, info = paste0("lazy = ", lazy, ": ", deparse1(body(fn))))
  }
}

# A new temporary directory that lasts for the session (withr::local_tempdir() is
# removed when its caller returns, so a helper can't hand one back).
new_tempdir <- function() {
  dir <- tempfile("cuplyr-test-")
  dir.create(dir)
  dir
}

# Every sorted route's row threshold at 0 until the caller returns.
p16_sorted_on <- function(env = parent.frame()) {
  old <- gpu_sorted_min_rows(0L)
  withr::defer(gpu_sorted_min_rows(old), envir = env)
  invisible(old)
}

# How often `code` took the route `site`.
p16_hits <- function(site, code) {
  before <- gpu_sorted_hits()[[site]]
  force(code)
  gpu_sorted_hits()[[site]] - before
}

# Parity on both schedules, with each schedule's hits of `site`.
p16_both <- function(df, pipeline, site, ...) {
  c(
    eager = p16_hits(site, expect_same_as_dplyr(df, pipeline, ...)),
    lazy = p16_hits(site, expect_same_as_dplyr_lazy(df, pipeline, ...))
  )
}

p16_sorted_df <- function(n = 40L) {
  set.seed(16)
  data.frame(
    k = rep(1:8, each = n / 8L),
    v = round(runif(n) * 100, 2),
    w = sample.int(1000L, n),
    s = sprintf("s%03d", sample.int(999L, n)),
    stringsAsFactors = FALSE
  )
}

# The tbl_gpu `x` collects to the rows of the data frame `want`, groups aside.
expect_collects <- function(x, want, ...) {
  expect_equal(tibble::as_tibble(collect(x)), tibble::as_tibble(want), ...)
}

# expect_dplyr_native() for each pipeline of `...`; a failure names it.
expect_native_each <- function(df, ...) {
  pipelines <- list(...)
  for (name in names(pipelines)) {
    expect_dplyr_native(df, pipelines[[name]], info = name)
  }
}

# `pipeline` on a tbl_gpu falls back to the CPU with a warning matching
# `warning`, and gives dplyr's result.
expect_dplyr_fallback <- function(df, pipeline, warning) {
  withr::local_options(cuplyr.fallback = "warn")
  expect_warning(result <- collect(pipeline(tbl_gpu(df))), warning)
  expect_equal(tibble::as_tibble(dplyr::ungroup(result)),
               tibble::as_tibble(dplyr::ungroup(pipeline(df))))
}

# `pipeline` run from one seed draws alike on dplyr and on a tbl_gpu, eager and
# lazy: the same rows, groups (empty ones too) and .drop, and the same random
# number after it.
expect_same_draws <- function(df, pipeline, seed = 42, native = TRUE) {
  if (native) withr::local_options(cuplyr.fallback = "error")
  run <- function(x) {
    set.seed(seed)
    out <- pipeline(x)
    next_draw <- stats::runif(1)
    if (is_tbl_gpu(out)) out <- collect(out)
    list(
      rows = dplyr::ungroup(tibble::as_tibble(out)),
      groups = tibble::as_tibble(dplyr::group_data(out)),
      drop = dplyr::group_by_drop_default(out),
      next_draw = next_draw
    )
  }
  want <- run(tibble::as_tibble(df))
  for (mode in c("eager", "lazy")) {
    expect_equal(run(tbl_gpu(df, lazy = mode == "lazy")), want,
                 info = paste(mode, pipeline_text(pipeline)))
  }
}

# A table of parity tests on one `df`: `...` is `"test name" = pipeline`, one
# test_that() per entry. An entry list(pipeline, names = <chr>) also pins the
# result's column names. `.native`: a CPU fallback is an error.
test_dplyr_cases <- function(df, ..., .arrange_by = NULL, .native = FALSE) {
  check <- if (.native) expect_dplyr_native else expect_dplyr_both
  cases <- list(...)
  for (name in names(cases)) {
    case <- cases[[name]]
    if (is.function(case)) case <- list(case)
    test_that(name, {
      skip_if_no_gpu()
      result <- check(df, case[[1]], arrange_by = .arrange_by)
      if (!is.null(case$names)) expect_identical(names(result$gpu), case$names)
    })
  }
}

# `pipeline(x)`, a tbl_gpu result collected: its value or error, whether the
# error came from the "verb" or from "collect", and every warning in order.
outcome_of <- function(x, pipeline) {
  warnings <- list()
  stage <- "verb"
  value <- tryCatch(
    withCallingHandlers(
      {
        out <- pipeline(x)
        if (is_tbl_gpu(out)) {
          stage <- "collect"
          out <- collect(out)
        }
        out
      },
      warning = function(w) {
        warnings[[length(warnings) + 1L]] <<- list(class = class(w), message = conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    ),
    error = identity
  )
  list(value = value, stage = stage, warnings = warnings)
}

describe_error <- function(e) {
  if (is.null(e)) return(NULL)
  list(class = class(e), message = conditionMessage(e),
       call = if (!is.null(e$call)) rlang::format_error_call(e$call))
}

# dplyr on a tibble and cuplyr, eager and lazy, give the same value (types and
# groups included) or the same error (class, message, call, and those of its
# parent), raised at the verb, and the same warnings. `error` and `warns` say
# whether dplyr itself fails and warns, so a test can't compare two errors by
# accident. `native`: a CPU fallback is an error. Returns dplyr's outcome.
expect_same_outcome <- function(df, pipeline, error = NA, warns = NA, native = FALSE,
                                lifecycle = "quiet") {
  withr::local_options(lifecycle_verbosity = lifecycle)
  want <- outcome_of(tibble::as_tibble(df), pipeline)
  failed <- inherits(want$value, "error")
  if (!is.na(error)) {
    expect_identical(failed, error,
                     info = if (failed) conditionMessage(want$value) else "dplyr gave a value")
  }
  if (!is.na(warns)) {
    expect_identical(length(want$warnings) > 0L, warns, info = "dplyr itself warns")
  }
  withr::local_options(cuplyr.fallback = if (native) "error" else "silent")
  for (mode in c("eager", "lazy")) {
    got <- outcome_of(tbl_gpu(df, lazy = mode == "lazy"), pipeline)
    if (inherits(got$value, "error") != failed) {
      fail(paste0(mode, ": ", if (failed) "no error" else conditionMessage(got$value)))
    } else if (failed) {
      expect_identical(got$stage, "verb", info = mode)
      expect_identical(describe_error(got$value), describe_error(want$value), info = mode)
      expect_identical(describe_error(got$value$parent), describe_error(want$value$parent), info = mode)
    } else {
      expect_identical(dplyr::group_vars(got$value), dplyr::group_vars(want$value), info = mode)
      expect_equal(dplyr::ungroup(tibble::as_tibble(got$value)),
                   dplyr::ungroup(tibble::as_tibble(want$value)), info = mode)
      # expect_equal() takes an integer for a double
      expect_identical(lapply(got$value, class), lapply(want$value, class), info = mode)
    }
    expect_identical(got$warnings, want$warnings, info = mode)
  }
  invisible(want)
}

# dplyr's error; its value, wherever it is computed; its value, on the GPU.
same_error <- function(df, pipeline) expect_same_outcome(df, pipeline, error = TRUE)

same_value <- function(df, pipeline) expect_same_outcome(df, pipeline, error = FALSE)

same_native <- function(df, pipeline) expect_same_outcome(df, pipeline, error = FALSE, native = TRUE)

# `pipeline` fails in dplyr, and fails alike on a tbl_gpu, eager and lazy, at the
# verb or at collect() (warnings are not compared). Returns dplyr's error.
expect_same_error_as_dplyr <- function(df, pipeline) {
  want <- suppressMessages(outcome_of(tibble::as_tibble(df), pipeline))$value
  expect_s3_class(want, "error")
  for (mode in c("eager", "lazy")) {
    got <- suppressMessages(outcome_of(tbl_gpu(df, lazy = mode == "lazy"), pipeline))$value
    expect_s3_class(got, "error")
    if (!inherits(got, "error")) next
    expect_identical(describe_error(got), describe_error(want), info = mode)
    expect_identical(class(got$parent), class(want$parent), info = mode)
  }
  invisible(want)
}

# A CSV file of the bytes of `txt` (in UTF-8), deleted when `env` exits.
csv_file <- function(txt, env = parent.frame()) {
  f <- withr::local_tempfile(fileext = ".csv", .local_envir = env)
  writeBin(charToRaw(enc2utf8(txt)), f)
  f
}
