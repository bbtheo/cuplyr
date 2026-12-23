# Acceptance tests for #13: a column that doesn't exist raises dplyr's error.
#
# Contract (dplyr 1.2.1 on a tibble is the oracle, compared live):
# - Every verb that names or evaluates a column raises, for a column the table
#   doesn't have, the condition dplyr raises for the same call: the same class
#   vector, the same call (`Error in `filter()`:`, never an internal
#   `dplyr::summarise(.data = tbl, ...)` or NULL), the same message bullets, the
#   same parent class and the same full message (parent chain included).
#   Eager and lazy tables alike.
#   * filter(): dplyr's "In argument: `<dot>`." wrapper (with the group bullet
#     for grouped and `.by` calls), the original error as parent.
#   * arrange(): dplyr's `dplyr:::mutate_error` "In argument: `..<i> = <expr>`."
#   * summarise()/reframe()/slice_min()/slice_max()/count(wt =)/tally(wt =)/
#     add_count(wt =)/add_tally(wt =)/nest_join(): the user's verb call.
#   * joins: "Join columns in `x`/`y` must be present in the data." with
#     "Problem with `a` and `b`.".
#   * group_by(): no extra bullets beyond dplyr's; every missing column named.
#   * relocate(): tidyselect's "Can't select columns that don't exist.".
#   * `.data$col` of a missing column: rlang's pronoun error as the parent.
# - dplyr gives no "did you mean" hint for any of these, so neither does cuplyr.
# - A missing column is reported as dplyr reports it, not turned into a CPU
#   fallback first: no `cuplyr_cpu_fallback` is signalled, and with
#   `options(cuplyr.fallback = "error")` the error is still dplyr's.
# - A name that is not a column but is bound in the caller's environment is
#   not a missing column: arrange() sorts by it (or ignores a NULL) as dplyr
#   does (dplyr conformance: test-arrange.R "arrange ignores NULLs (#6193)").

p13_df <- tibble::tibble(x = c(2L, 1L, 3L), y = c(1.5, NA, 3), g = c("a", "a", "b"))
p13_df2 <- tibble::tibble(x = c(1L, 2L, 4L), z = c(4L, 5L, 6L))
p13_strict <- list(cuplyr.fallback = "error")

# What `pipeline(x)` signals (collecting a tbl_gpu result): the error or NULL,
# the number of CPU fallbacks and the warning messages.
p13_signals <- function(x, pipeline) {
  fallbacks <- 0L
  warnings <- character()
  error <- withCallingHandlers(
    tryCatch({
      out <- pipeline(x)
      if (inherits(out, "tbl_gpu")) dplyr::collect(out)
      NULL
    }, error = function(e) e),
    cuplyr_cpu_fallback = function(c) fallbacks <<- fallbacks + 1L,
    warning = function(w) {
      warnings[[length(warnings) + 1L]] <<- conditionMessage(w)
      invokeRestart("muffleWarning")
    }
  )
  list(error = error, fallbacks = fallbacks, warnings = warnings)
}

# The bullets of an rlang error's own message (no parent), as plain strings.
p13_bullets <- function(e) {
  m <- c(e$message, if (is.character(e$body)) e$body)
  stats::setNames(as.character(m), names(m))
}

p13_call <- function(e) {
  call <- e$call
  if (is.null(call)) NA_character_ else rlang::format_error_call(call)
}

# dplyr and cuplyr (eager and lazy) raise the same condition: same class, same
# call, same bullets, same parent class and the same full message. `gpu_opts`
# are options set for the cuplyr side only. "could not find function" from both
# sides means the test run can't see it, unless that is the case (`no_fn`).
p13_same_error <- function(pipeline, df = p13_df, gpu_opts = list(), no_fn = FALSE) {
  cpu <- p13_signals(tibble::as_tibble(df), pipeline)$error
  expect_true(inherits(cpu, "error"), info = "dplyr itself errors")
  if (!inherits(cpu, "error")) {
    return(invisible())
  }
  if (!no_fn) {
    expect_no_match(conditionMessage(cpu), "could not find function", info = "dplyr's own error")
  }
  for (lazy in c(FALSE, TRUE)) {
    mode <- paste(if (lazy) "lazy" else "eager", pipeline_text(pipeline))
    gpu <- withr::with_options(gpu_opts, p13_signals(tbl_gpu(df, lazy = lazy), pipeline)$error)
    expect_true(inherits(gpu, "error"), info = sprintf("GPU side errors (%s)", mode))
    if (!inherits(gpu, "error")) next
    expect_identical(class(gpu), class(cpu),
                     info = sprintf("error class (%s): %s", mode, conditionMessage(gpu)))
    expect_identical(p13_call(gpu), p13_call(cpu), info = sprintf("error call (%s)", mode))
    expect_identical(p13_bullets(gpu), p13_bullets(cpu), info = sprintf("bullets (%s)", mode))
    expect_identical(class(gpu$parent), class(cpu$parent),
                     info = sprintf("parent class (%s)", mode))
    expect_identical(conditionMessage(gpu), conditionMessage(cpu),
                     info = sprintf("full message (%s)", mode))
  }
  invisible(cpu)
}

# The same error as dplyr's with and without CPU fallbacks allowed, and none signalled.
p13_same_native_error <- function(pipeline, ...) {
  p13_same_error(pipeline, ...)
  p13_same_error(pipeline, gpu_opts = p13_strict, ...)
  for (lazy in c(FALSE, TRUE)) {
    expect_identical(p13_signals(tbl_gpu(p13_df, lazy = lazy), pipeline)$fallbacks, 0L,
                     info = paste(if (lazy) "lazy" else "eager", pipeline_text(pipeline)))
  }
}

test_that("filter() reports a missing column as dplyr does", {
  skip_if_no_gpu()
  cpu <- p13_same_error(function(d) filter(d, xx > 1))
  expect_identical(p13_call(cpu), "`filter()`")
  p13_same_error(function(d) filter(group_by(d, g), xx > 1))
  p13_same_error(function(d) filter(d, xx > 1, .by = g))
  p13_same_error(function(d) filter(d, x > 1, xx > 1))
  p13_same_error(function(d) filter(d, xx))
  p13_same_error(function(d) filter(d, .data$xx > 1))
  p13_same_error(function(d) filter(d, dplyr::if_else(xx > 1, TRUE, FALSE)))
  p13_same_error(function(d) filter(d, is.na(xx)))
  p13_same_error(function(d) filter(d, if_any(c(x, xx), ~ .x > 1)))
  p13_same_error(function(d) filter(rowwise(d), xx > 1))
})

test_that("filter() on a grouped table with no rows reports a missing column as dplyr does", {
  skip_if_no_gpu()
  empty <- p13_df[0, ]
  p13_same_error(function(d) filter(d, xx > 1), df = empty)
  p13_same_error(function(d) filter(group_by(d, g), xx > 1), df = empty)
})

test_that("arrange() reports a missing column as dplyr does", {
  skip_if_no_gpu()
  cpu <- p13_same_error(function(d) arrange(d, xx))
  expect_true(inherits(cpu, "dplyr:::mutate_error"))
  p13_same_error(function(d) arrange(d, desc(xx)))
  p13_same_error(function(d) arrange(d, x, xx))
  p13_same_error(function(d) arrange(d, x, desc(xx)))
  p13_same_error(function(d) arrange(group_by(d, g), xx))
  p13_same_error(function(d) arrange(group_by(d, g), xx, .by_group = TRUE))
  p13_same_error(function(d) arrange(d, .data$xx))
})

test_that("arrange() sorts by (or ignores) a name bound outside the table, as dplyr does", {
  skip_if_no_gpu()
  nul <- NULL
  v <- c(3, 1, 2)
  k <- 5
  expect_same_as_dplyr(p13_df, function(d) arrange(d, nul, desc(x)))
  expect_same_as_dplyr(p13_df, function(d) arrange(d, nul, desc(x), nul))
  expect_same_as_dplyr(p13_df, function(d) arrange(d, v))
  expect_same_as_dplyr(p13_df, function(d) arrange(d, desc(v)))
  expect_same_as_dplyr(p13_df, function(d) arrange(d, k, x))
  expect_same_as_dplyr_lazy(p13_df, function(d) arrange(d, nul, desc(x)))
  expect_same_as_dplyr_lazy(p13_df, function(d) arrange(d, v))
  # the exact shape of dplyr's own test (a table with no column named `y`)
  one <- tibble::tibble(x = 1:2)
  y <- NULL
  expect_same_as_dplyr(one, function(d) arrange(d, y, desc(x)))
  expect_same_as_dplyr(one, function(d) arrange(d, y, desc(x), y))
})

test_that("summarise() and the verbs built on it report a missing column with the user's call", {
  skip_if_no_gpu()
  cpu <- p13_same_error(function(d) summarise(d, m = mean(xx)))
  expect_identical(p13_call(cpu), "`summarise()`")
  p13_same_error(function(d) summarise(group_by(d, g), m = mean(xx)))
  p13_same_error(function(d) summarise(d, m = mean(xx), .by = g))
  p13_same_error(function(d) summarise(d, m = xx))
  p13_same_error(function(d) summarise(d, m = n_distinct(xx)))
  p13_same_error(function(d) summarise(d, m = sum(.data$xx)))
  p13_same_error(function(d) summarise(d, a = mean(x), b = a + xx))
  p13_same_error(function(d) summarise(d, across(xx, mean)))
  p13_same_error(function(d) summarise(group_by(d, g), across(c(x, xx), mean)))
  p13_same_error(function(d) reframe(d, m = range(xx)))
  p13_same_error(function(d) count(d, g, wt = xx))
  p13_same_error(function(d) tally(d, wt = xx))
})

test_that("summarise() on a grouped table with no rows reports a missing column as dplyr does", {
  skip_if_no_gpu()
  empty <- p13_df[0, ]
  p13_same_error(function(d) summarise(d, m = mean(xx)), df = empty)
  p13_same_error(function(d) summarise(group_by(d, g), m = mean(xx)), df = empty)
})

test_that("slice_min()/slice_max() report a missing column with the user's call", {
  skip_if_no_gpu()
  cpu <- p13_same_error(function(d) slice_max(d, xx))
  expect_identical(p13_call(cpu), "`slice_max()`")
  p13_same_error(function(d) slice_min(d, xx, n = 1))
  p13_same_error(function(d) slice_max(group_by(d, g), xx))
})

test_that("mutate() reports a missing column as dplyr does, also from add_count()/add_tally()", {
  skip_if_no_gpu()
  p13_same_error(function(d) mutate(d, z = xx + 1))
  p13_same_error(function(d) mutate(group_by(d, g), z = xx + 1))
  p13_same_error(function(d) mutate(d, xx))
  p13_same_error(function(d) transmute(d, z = xx))
  p13_same_error(function(d) mutate(d, z = .data$xx))
  p13_same_error(function(d) mutate(group_by(d, g), z = .data$xx))
  p13_same_error(function(d) mutate(d, across(c(x, xx), ~ .x + 1)))
  p13_same_error(function(d) mutate(rowwise(d), z = xx))
  cpu <- p13_same_error(function(d) add_count(d, g, wt = xx))
  expect_identical(p13_call(cpu), "`add_count()`")
  cpu <- p13_same_error(function(d) add_tally(d, wt = xx))
  expect_identical(p13_call(cpu), "`add_tally()`")
})

test_that("group_by(), count() and distinct() report missing columns as dplyr does", {
  skip_if_no_gpu()
  p13_same_error(function(d) group_by(d, xx))
  p13_same_error(function(d) group_by(d, xx, yy))
  p13_same_error(function(d) group_by(d, x, xx))
  p13_same_error(function(d) group_by(d, xx, .add = TRUE))
  p13_same_error(function(d) group_by(group_by(d, g), xx, .add = TRUE))
  p13_same_error(function(d) count(d, xx))
  p13_same_error(function(d) add_count(d, xx))
  p13_same_error(function(d) distinct(d, xx))
  p13_same_error(function(d) distinct(d, .data$xx))
})

test_that("tidyselect verbs report a missing column as dplyr does", {
  skip_if_no_gpu()
  p13_same_error(function(d) select(d, xx))
  p13_same_error(function(d) select(d, "xx"))
  p13_same_error(function(d) select(d, -xx))
  p13_same_error(function(d) select(d, x, xx, yy))
  p13_same_error(function(d) rename(d, a = xx))
  p13_same_error(function(d) rename_with(d, toupper, xx))
  p13_same_error(function(d) relocate(d, xx))
  p13_same_error(function(d) relocate(d, x, xx))
  p13_same_error(function(d) relocate(d, x, .after = xx))
  p13_same_error(function(d) pull(d, xx))
  p13_same_error(function(d) pull(d, "xx"))
  p13_same_error(function(d) d[, "xx"])
  p13_same_error(function(d) summarise(d, n = n(), .by = xx))
  p13_same_error(function(d) mutate(d, n = 1, .by = xx))
})

test_that("joins report a missing join column as dplyr does", {
  skip_if_no_gpu()
  cpu <- p13_same_error(function(d) left_join(d, upload_like(d, p13_df2), by = "xx"))
  expect_identical(p13_call(cpu), "`left_join()`")
  p13_same_error(function(d) left_join(d, upload_like(d, p13_df2), by = c(x = "zz")))
  p13_same_error(function(d) left_join(d, upload_like(d, p13_df2), by = c("xx", "yy")))
  p13_same_error(function(d) inner_join(d, upload_like(d, p13_df2), by = dplyr::join_by(xx == x)))
  p13_same_error(function(d) right_join(d, upload_like(d, p13_df2), by = "xx"))
  p13_same_error(function(d) full_join(d, upload_like(d, p13_df2), by = dplyr::join_by(x == zz)))
  p13_same_error(function(d) semi_join(d, upload_like(d, p13_df2), by = "xx"))
  p13_same_error(function(d) anti_join(d, upload_like(d, p13_df2), by = c(x = "zz")))
  p13_same_error(function(d) inner_join(d, upload_like(d, p13_df2), by = dplyr::join_by(x >= zz)))
  p13_same_error(function(d) inner_join(d, upload_like(d, p13_df2), by = dplyr::join_by(xx >= z)))
  p13_same_error(function(d) nest_join(d, upload_like(d, p13_df2), by = "xx"))
})

test_that("a missing column is dplyr's error even when CPU fallbacks are errors", {
  skip_if_no_gpu()
  p13_same_error(function(d) filter(d, xx > 1), gpu_opts = p13_strict)
  p13_same_error(function(d) filter(group_by(d, g), xx > 1), gpu_opts = p13_strict)
  p13_same_error(function(d) arrange(d, xx), gpu_opts = p13_strict)
  p13_same_error(function(d) summarise(d, m = mean(xx)), gpu_opts = p13_strict)
  p13_same_error(function(d) summarise(group_by(d, g), m = mean(xx)), gpu_opts = p13_strict)
  p13_same_error(function(d) summarise(d, m = sum(.data$xx)), gpu_opts = p13_strict)
  p13_same_error(function(d) count(d, g, wt = xx), gpu_opts = p13_strict)
  p13_same_error(function(d) mutate(d, z = xx + 1), gpu_opts = p13_strict)
  p13_same_error(function(d) group_by(d, xx), gpu_opts = p13_strict)
  p13_same_error(function(d) left_join(d, upload_like(d, p13_df2), by = "xx"), gpu_opts = p13_strict)
})

test_that("a missing column signals no CPU fallback and no warning dplyr doesn't give", {
  skip_if_no_gpu()
  cases <- list(
    filter = function(d) filter(d, xx > 1),
    arrange = function(d) arrange(d, xx),
    summarise = function(d) summarise(d, m = mean(xx)),
    summarise_unnamed = function(d) summarise(d, mean(xx)),
    summarise_grouped = function(d) summarise(group_by(d, g), m = mean(xx)),
    mutate_bare = function(d) mutate(d, xx),
    mutate_unnamed = function(d) mutate(d, xx + 1),
    transmute_unnamed = function(d) transmute(d, xx + 1)
  )
  for (nm in names(cases)) {
    cpu_warnings <- p13_signals(p13_df, cases[[nm]])$warnings
    for (lazy in c(FALSE, TRUE)) {
      gpu <- p13_signals(tbl_gpu(p13_df, lazy = lazy), cases[[nm]])
      info <- sprintf("%s (%s)", nm, if (lazy) "lazy" else "eager")
      expect_true(inherits(gpu$error, "error"), info = info)
      expect_identical(gpu$fallbacks, 0L, info = info)
      expect_identical(gpu$warnings, cpu_warnings, info = info)
    }
  }
})

test_that("summarise() keeps working on dots whose unknown names dplyr never evaluates", {
  skip_if_no_gpu()
  has_wt <- FALSE
  kind <- "a"
  k <- 10
  v <- 3
  pipelines <- list(
    function(d) summarise(d, m = if (has_wt) weighted.mean(x, wt) else mean(x)),
    function(d) summarise(d, m = tryCatch(mean(xx), error = function(e) NA_real_)),
    function(d) summarise(d, v = switch(kind, a = mean(x), b = mean(zz))),
    function(d) summarise(d, mean(x), b = `mean(x)` * 2),
    function(d) summarise(group_by(d, g), m = mean(x) + k, n = .env$v, s = sum(y, na.rm = TRUE)),
    function(d) summarise(d, across(c(x, y), ~ mean(.x, na.rm = TRUE) + k)),
    function(d) summarise(d, m = base::mean(x), q = stats::median(x)),
    function(d) summarise(d, x = mean(x), m = x * 2)
  )
  for (p in pipelines) {
    expect_dplyr_both(p13_df, p)
  }
})

test_that("summarise() reports a missing column after dots that create or reuse names", {
  skip_if_no_gpu()
  p13_same_error(function(d) summarise(d, x = mean(x), m = sum(.data$xx)))
  p13_same_error(function(d) summarise(d, x = mean(x), m = mean(xx)))
  p13_same_error(function(d) summarise(d, mean(x), b = `mean(x)` + xx))
  p13_same_error(function(d) summarise(d, across(c(x, y), ~ mean(.x) + xx)))
})

test_that("group_by() with a computed dot reports a missing column as dplyr's mutate step does", {
  skip_if_no_gpu()
  cpu <- p13_same_error(function(d) group_by(d, a = x + 1, xx))
  expect_true(inherits(cpu, "dplyr:::mutate_error"))
  p13_same_error(function(d) group_by(d, xx, a = x + 1))
  p13_same_error(function(d) group_by(d, x, a = xx + 1))
})

test_that("more filter()/arrange() shapes report a missing column as dplyr does", {
  skip_if_no_gpu()
  p13_same_error(function(d) filter(d, if_any(c(x, y), ~ .x > xx)))
  p13_same_error(function(d) filter_out(d, xx > 1))
  p13_same_error(function(d) arrange(d, -xx))
  p13_same_error(function(d) filter(d, if_any(c(x, xx), ~ .x > 1)), gpu_opts = p13_strict)
  p13_same_error(function(d) filter(d, .data$xx > 1), gpu_opts = p13_strict)
  p13_same_error(function(d) arrange(d, desc(xx)), gpu_opts = p13_strict)
  p13_same_error(function(d) arrange(d, .data$xx), gpu_opts = p13_strict)
  p13_same_error(function(d) summarise(d, across(xx, mean)), gpu_opts = p13_strict)
  p13_same_error(function(d) summarise(d, x = mean(x), m = sum(.data$xx)), gpu_opts = p13_strict)
  p13_same_error(function(d) group_by(d, a = x + 1, xx), gpu_opts = p13_strict)
})

test_that("group_by() with an unnamed computed or pick() dot reports a missing column as dplyr does", {
  skip_if_no_gpu()
  p13_same_error(function(d) group_by(d, x + 1, xx))
  p13_same_error(function(d) group_by(d, pick(x), xx))
})

test_that("count(), add_count() and distinct() report a missing column in a computed key as dplyr does", {
  skip_if_no_gpu()
  cpu <- p13_same_error(function(d) count(d, a = x + xx))
  expect_true(inherits(cpu, "dplyr:::mutate_error"))
  p13_same_error(function(d) count(d, x + xx))
  p13_same_error(function(d) count(d, a = x + 1, xx))
  p13_same_error(function(d) count(group_by(d, g), a = x + xx))
  p13_same_error(function(d) add_count(d, a = x + xx))
  p13_same_error(function(d) distinct(d, a = x + xx))
  p13_same_error(function(d) distinct(d, a = x + 1, xx))
})

test_that("summarise() reports a missing column inside other calls and on rowwise or empty input", {
  skip_if_no_gpu()
  p13_same_error(function(d) summarise(d, m = round(mean(xx), 1)))
  p13_same_error(function(d) summarise(d, m = quantile(xx, 0.5)))
  p13_same_error(function(d) summarise(d, m = n() + xx))
  p13_same_error(function(d) summarise(d, m = round(mean(xx), 1)), gpu_opts = p13_strict)
  p13_same_error(function(d) summarise(d, m = quantile(xx, 0.5)), gpu_opts = p13_strict)
  p13_same_error(function(d) summarise(d, m = n() + xx), gpu_opts = p13_strict)
  p13_same_error(function(d) summarise(rowwise(d), m = mean(xx)))
  p13_same_error(function(d) summarise(d, m = mean(xx), .by = g), df = p13_df[0, ])
})

test_that("a missing function argument in a dot is reported as dplyr does", {
  skip_if_no_gpu()
  f_sum <- function(d, w) summarise(d, m = sum(x * w))
  f_arr <- function(d, w) arrange(d, x + w)
  f_flt <- function(d, w) filter(d, x > w)
  f_mut <- function(d, w) mutate(d, z = x + w)
  p13_same_error(function(d) f_sum(d))
  p13_same_error(function(d) f_arr(d))
  p13_same_error(function(d) f_flt(d))
  p13_same_error(function(d) f_mut(d))
  # (summarise and arrange decide natively, so strict mode gives the same error)
  p13_same_error(function(d) f_sum(d), gpu_opts = p13_strict)
})

test_that("a missing column after dots that cannot fail is dplyr's error, with no CPU fallback", {
  skip_if_no_gpu()
  pipelines <- list(
    function(d) summarise(d, a = mean(y, na.rm = TRUE), b = mean(xx)),
    function(d) summarise(group_by(d, g), n = n_distinct(x), s = sum(xx)),
    function(d) summarise(d, a = sd(y, na.rm = TRUE), b = median(y, na.rm = TRUE), c = dplyr::first(x), d = sum(xx))
  )
  for (p in pipelines) {
    p13_same_native_error(p)
  }
})

test_that("count() and distinct() keys that read a vector from the environment give dplyr's result", {
  skip_if_no_gpu()
  v <- c(1, 2, 3)
  expect_same_as_dplyr(p13_df, function(d) count(d, a = x + v))
  expect_same_as_dplyr(p13_df, function(d) distinct(d, a = x + v))
  expect_same_as_dplyr_lazy(p13_df, function(d) count(d, a = x + v))
  expect_same_as_dplyr_lazy(p13_df, function(d) distinct(d, a = x + v))
})

test_that("summarise() keeps working where the unknown name is behind a call that may not run it", {
  skip_if_no_gpu()
  v <- 3
  pipelines <- list(
    function(d) summarise(d, m = mean(x) + if (FALSE) zz else 0),
    function(d) summarise(d, m = TRUE || sum(zz)),
    function(d) summarise(d, m = mean(x), k = (function(z) 1)(zz)),
    function(d) summarise(d, m = mean(x) + .env$v),
    function(d) summarise(d, m = local({ w <- 2; mean(x) * w })),
    function(d) summarise(d, m = with(list(w = 2), mean(x) * w))
  )
  for (p in pipelines) {
    expect_dplyr_both(p13_df, p)
  }
})

test_that("summarise() names a missing column read through operators and reducers", {
  skip_if_no_gpu()
  p13_same_error(function(d) summarise(d, m = (mean(xx) + 1) * 2))
  p13_same_error(function(d) summarise(d, m = sum(x, na.rm = TRUE) > mean(xx)))
  p13_same_error(function(d) summarise(d, a = mean(x), b = -sum(.data$xx)))
  p13_same_error(function(d) summarise(d, a = mean(x), a = sum(x), b = mean(xx)))
})

test_that("arrange() raises dplyr's error for a missing column inside an expression or a pronoun", {
  skip_if_no_gpu()
  p13_same_error(function(d) arrange(d, xx + 1), gpu_opts = p13_strict)
  p13_same_error(function(d) arrange(d, x, desc(.data$xx)), gpu_opts = p13_strict)
  p13_same_error(function(d) arrange(d, -.data$xx), gpu_opts = p13_strict)
})

test_that("arrange() still sorts by an expression of columns on the CPU route", {
  skip_if_no_gpu()
  p <- function(d) arrange(d, x + y, desc(.data$x))
  expect_same_as_dplyr(p13_df, p)
})

test_that("group_by() with a computed dot raises dplyr's error for a missing .data pronoun or bare name", {
  skip_if_no_gpu()
  p13_same_error(function(d) group_by(d, a = x + 1, .data$xx))
  p13_same_error(function(d) group_by(d, xx, yy, a = x + 1))
  k <- 1
  p <- function(d) group_by(d, a = x + 1, k)
  expect_same_as_dplyr(p13_df, p, arrange_by = c("x"))
})

test_that("group_by() names an unnamed computed dot that reads a missing column as dplyr does", {
  skip_if_no_gpu()
  p13_same_error(function(d) group_by(d, x + yy))
  p13_same_error(function(d) group_by(d, x, .data$yy + 1))
  p13_same_error(function(d) group_by(d, a = x + 1, yy * 2))
})

test_that("summarise() keeps working on arguments R doesn't force and on data-frame dots", {
  skip_if_no_gpu()
  f <- function(d, ...) summarise(d, m = sum(x) + ..1)
  pipelines <- list(
    function(d) f(d, 5),
    function(d) summarise(d, m = mean(x, foo = zz)),
    function(d) summarise(d, dplyr::first(tibble::tibble(a = x)), b = mean(a)),
    function(d) summarise(d, (tibble::tibble(a = sum(x))), b = mean(a)),
    function(d) suppressWarnings(summarise(d, m = mean(g, na.rm = zz)))
  )
  for (p in pipelines) {
    expect_dplyr_both(p13_df, p)
  }
})

test_that("summarise() names a missing column read first by a reducer, also in strict mode", {
  skip_if_no_gpu()
  k <- 2
  for (opts in list(list(), p13_strict)) {
    p13_same_error(function(d) summarise(d, m = sd(xx)), gpu_opts = opts)
    p13_same_error(function(d) summarise(d, m = var(xx, na.rm = TRUE)), gpu_opts = opts)
    p13_same_error(function(d) summarise(d, m = mad(xx)), gpu_opts = opts)
    p13_same_error(function(d) summarise(d, m = IQR(xx)), gpu_opts = opts)
    p13_same_error(function(d) summarise(d, m = dplyr::first(xx)), gpu_opts = opts)
    p13_same_error(function(d) summarise(d, m = n_distinct(x, xx)), gpu_opts = opts)
    p13_same_error(function(d) summarise(d, m = mean(x) * k + xx), gpu_opts = opts)
    p13_same_error(function(d) summarise(group_by(d, g), m = mean(x) + xx), gpu_opts = opts)
  }
})

test_that("summarise() reports the first dot that fails, as dplyr does", {
  skip_if_no_gpu()
  # (dplyr reports `a`: it fails before `b` is evaluated)
  p13_same_error(function(d) summarise(d, a = log(g), b = mean(xx)))
  p13_same_error(function(d) summarise(d, a = sum(g), b = mean(xx)))
  # (`na.rm` is read before `x`)
  p13_same_error(function(d) summarise(d, m = var(x, na.rm = zz)))
  # (the promise fails first)
  f <- function(d, kk) summarise(d, m = kk + xx)
  p13_same_error(function(d) f(d, stop("boom")))
})

test_that("count(), add_count() and distinct() report a missing column in more computed keys as dplyr does", {
  skip_if_no_gpu()
  p13_same_error(function(d) count(d, a = x + 1, b = xx + 1))
  p13_same_error(function(d) count(d, a = x + .data$xx))
  p13_same_error(function(d) count(d, a = x + xx), gpu_opts = p13_strict)
  p13_same_error(function(d) distinct(d, x + xx))
  p13_same_error(function(d) distinct(d, a = mean(xx)))
  p13_same_error(function(d) add_count(d, x + xx))
  p13_same_error(function(d) add_count(group_by(d, g), a = x + xx))
})

test_that("count() and distinct() leave a `&&` key to dplyr", {
  skip_if_no_gpu()
  p13_same_error(function(d) count(d, a = x > 1 && y > 1))
  p13_same_error(function(d) distinct(d, a = x > 1 && y > 1))
  # (one row: `&&` of two length-1 columns is fine)
  p <- function(d) count(d, a = x > 1 && y > 1)
  expect_same_as_dplyr(p13_df[1, ], p)
  p <- function(d) distinct(d, a = x > 1 && y > 1)
  expect_same_as_dplyr(p13_df[1, ], p)
})

test_that("a dot whose value is no vector stops the summarise() check (dplyr rejects it first)", {
  skip_if_no_gpu()
  f <- function(v) v
  p13_same_error(function(d) summarise(d, a = f, b = sum(xx)))
  p13_same_error(function(d) summarise(d, a = mean, b = sum(xx)))
})

test_that("a NULL dot creates no column the summarise() check could see", {
  skip_if_no_gpu()
  v <- NULL
  p13_same_error(function(d) summarise(d, a = v, b = dplyr::first(a), c = sum(xx)))
  p13_same_error(function(d) summarise(d, a = v, b = n_distinct(a), c = sum(xx)))
  # (dplyr skips it, so the missing column after it is still the first error)
  p13_same_error(function(d) summarise(d, a = NULL, c = sum(xx)))
  p13_same_error(function(d) summarise(d, a = NULL, c = sum(xx)), gpu_opts = p13_strict)
})

test_that("arrange() by a bare missing function argument is dplyr's error", {
  skip_if_no_gpu()
  f <- function(d, w) arrange(d, w)
  g <- function(d, w) arrange(d, desc(w))
  p13_same_error(function(d) f(d))
  p13_same_error(function(d) g(d))
  p13_same_error(function(d) f(d), gpu_opts = p13_strict)
})

test_that("a call of a function that is not there is dplyr's error, with no CPU fallback", {
  skip_if_no_gpu()
  # (a dot that reads only columns is not checked, so a typo in a function name
  # there goes the CPU route: dplyr's error, but not natively)
  p13_same_error(function(d) summarise(d, a = mean(y, na.rm = TRUE), m = sum(no_such_fn(x))), no_fn = TRUE)
  pipelines <- list(
    function(d) summarise(d, m = no_such_fn(xx)),
    function(d) summarise(d, a = mean(y, na.rm = TRUE), m = sum(no_such_fn(x) + k)),
    function(d) arrange(d, no_such_fn(x))
  )
  k <- 1
  for (p in pipelines) {
    p13_same_native_error(p, no_fn = TRUE)
  }
})

test_that("a missing column after first() is reported for the first() dplyr resolves", {
  skip_if_no_gpu()
  # (dplyr attached or not: dplyr::first() resolves either way)
  p13_same_error(function(d) summarise(d, c = dplyr::first(x), l = dplyr::last(g), d = sum(xx)),
                gpu_opts = p13_strict)
})

test_that("summarise() dots that cannot fail still compute dplyr's result", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(2L, 1L, 3L), y = c(1.5, NA, 3), b = c(TRUE, FALSE, NA), g = c("a", "a", "b"))
  k <- 2
  expect_same_as_dplyr(df, function(d) {
    summarise(d, a = mean(y, na.rm = TRUE), n = n_distinct(g), f = dplyr::first(g), l = dplyr::last(y),
              v = var(b, na.rm = TRUE), m = median(y, na.rm = TRUE), s = sd(x, na.rm = TRUE) + k)
  })
  expect_same_as_dplyr_lazy(df, function(d) {
    summarise(group_by(d, g), a = mean(y, na.rm = TRUE), n = n_distinct(x, na.rm = TRUE), f = dplyr::first(x),
              s = sum(a))
  })
})
