# The notices of CPU fallbacks and plan breaks, their reasons, and where a regular
# expression runs.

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
