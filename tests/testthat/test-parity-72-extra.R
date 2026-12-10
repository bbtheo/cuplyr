# #72, beyond the acceptance file: the corners of the fold-warning collector
# (R/fold-warn.R), the plan dedup (R/compute.R) and the regroup rerun.
# Every comparison is with the conditions dplyr raises on a tibble.

x72_run <- function(f) {
  ws <- list()
  ms <- list()
  val <- withCallingHandlers(
    {
      r <- f()
      if (is_tbl_gpu(r)) collect(r) else r
    },
    warning = function(w) {
      ws[[length(ws) + 1L]] <<- list(class = class(w), msg = cli::ansi_strip(conditionMessage(w)))
      invokeRestart("muffleWarning")
    },
    message = function(m) {
      if (!any(startsWith(class(m), "cuplyr_"))) {
        ms[[length(ms) + 1L]] <<- list(class = class(m), msg = cli::ansi_strip(conditionMessage(m)))
      }
      invokeRestart("muffleMessage")
    }
  )
  list(value = val, warnings = ws, messages = ms)
}

x72_same <- function(df, pipeline, n_warnings) {
  want <- x72_run(function() pipeline(tibble::as_tibble(df)))
  expect_length(want$warnings, n_warnings)
  for (lazy in c(FALSE, TRUE)) {
    got <- x72_run(function() pipeline(tbl_gpu(df, lazy = lazy)))
    expect_identical(got$warnings, want$warnings, label = paste("warnings, lazy =", lazy))
    expect_identical(got$messages, want$messages, label = paste("messages, lazy =", lazy))
    expect_equal(dplyr::ungroup(tibble::as_tibble(got$value)),
                 dplyr::ungroup(tibble::as_tibble(want$value)))
  }
  invisible(want)
}

test_that("a whole-dot constant that warns keeps its warning when the call runs on the CPU", {
  skip_if_no_gpu()
  plus_one <- function(v) v + 1
  df <- tibble::tibble(x = c(-1, 4, 2))
  # the CPU rerun gets the value of `y` inlined, so only the fold warned
  x72_same(df, function(s) mutate(s, y = qnorm(2), z = plus_one(x)), 1L)
  x72_same(df, function(s) transmute(s, y = qnorm(2), z = plus_one(x)), 1L)
})

test_that("an unnamed computed key is shown without a name", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(-1, 4, 2))
  x72_same(df, function(s) group_by(s, x * qnorm(2)), 1L)
  x72_same(df, function(s) count(s, x * qnorm(2)), 1L)
  x72_same(df, function(s) add_count(s, kk = x * qnorm(2)), 1L)
})

test_that("an across() over two columns counts one warning per column", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(-1, 4, 2), y = c(1, 2, 3))
  x72_same(df, function(s) mutate(s, across(c(x, y), ~ .x * qnorm(2))), 1L)
})

test_that("a call that folds nothing that warns stays silent when a sibling dot is a literal", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(-1, 4, 2))
  x72_same(df, function(s) mutate(s, y = x * sqrt(-qnorm(0.1)), z = abs(-3L), w = -x), 0L)
})

test_that("a folded literal keeps R's value: negation and absolute value", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(-1, 4, 2), k = 1:3)
  x72_same(df, function(s) mutate(s, a = abs(-3L) + k, b = x * exp(-1), c = x + (-2) * 3, d = +4 - x), 0L)
})

test_that("a plan built again from the same table warns each time", {
  skip_if_no_gpu()
  big <- .Machine$integer.max
  base <- tbl_gpu(tibble::tibble(a = c(big, 1L)), lazy = TRUE)
  for (k in 1:6) {
    got <- x72_run(function() mutate(base, b = a + 1L))
    expect_length(got$warnings, 1L)
  }
  # and each plan is told once however often it runs
  p <- mutate(base, b = a + 1L)
  got <- x72_run(function() {
    collect(p)
    collect(p)
    compute(p)
    collect(p)
  })
  expect_length(got$warnings, 1L)
})

test_that("a plan with several steps that overflow warns on its first run only", {
  skip_if_no_gpu()
  big <- .Machine$integer.max
  p <- tbl_gpu(tibble::tibble(a = c(big, 1L)), lazy = TRUE) |>
    mutate(b = a + 1L) |>
    collapse() |>
    mutate(c = a + 2L)
  want <- x72_run(function() {
    mutate(tibble::tibble(a = c(big, 1L)), b = a + 1L) |> mutate(c = a + 2L)
  })
  got <- x72_run(function() collect(p))
  expect_gte(length(got$warnings), 1L)
  expect_lte(length(got$warnings), length(want$warnings))
  again <- x72_run(function() collect(p))
  expect_length(again$warnings, 0L)
})

test_that("an integer sum that overflows reruns in dplyr without saying the regroup message twice", {
  skip_if_no_gpu()
  withr::local_options(dplyr.summarise.inform = TRUE)
  big <- .Machine$integer.max
  df <- tibble::tibble(g1 = c(1L, 1L, 2L), g2 = c(1L, 1L, 2L), i = c(big, 1L, 1L))
  pipeline <- function(s) group_by(s, g1, g2) |> summarise(a = mean(i * sum(i)))
  want <- x72_run(function() suppressWarnings(pipeline(df)))
  expect_length(want$messages, 1L)
  for (lazy in c(FALSE, TRUE)) {
    got <- x72_run(function() suppressWarnings(pipeline(tbl_gpu(df, lazy = lazy))))
    expect_identical(got$messages, want$messages)
    expect_equal(as.numeric(got$value$a), as.numeric(want$value$a))
  }
})

test_that("summarise()'s regrouping message has dplyr's class and a single line per bullet", {
  skip_if_no_gpu()
  withr::local_options(dplyr.summarise.inform = TRUE)
  df <- tibble::tibble(g1 = c(1, 1, 2), g2 = c(1, 1, 2), x = c(1, 2, 3))
  got <- x72_run(function() group_by(tbl_gpu(df, lazy = FALSE), g1, g2) |> summarise(n = n()))
  expect_identical(got$messages[[1L]]$class, c("rlang_message", "message", "condition"))
  expect_match(got$messages[[1L]]$msg, "^`summarise\\(\\)` has regrouped the output\\.")
})

# -----------------------------------------------------------------------------
# Round 2: count cells, the rollback journal, keys of count()/distinct(), the
# regroup message on every CPU route, and its cache
# -----------------------------------------------------------------------------

test_that("a plan's warning count lives in a cell its root node carries, shared by copies", {
  skip_if_no_gpu()
  src <- ast_source(list(names = "a", types = "INT32"), source_ptr = NULL)
  expect_null(src$warned)
  node <- ast_filter(src, list())
  expect_true(is.environment(node$warned))
  # two plans built the same way are two plans
  expect_false(identical(node$warned, ast_filter(src, list())$warned))
  # a copy that rewrites the input (the optimizer, a marked plan) is the same plan
  copy <- node
  copy$input <- ast_source(list(names = "b", types = "INT32"), source_ptr = NULL)
  expect_identical(copy$warned, node$warned)
  # so is a scan preview of a plan over a scan
  scan <- ast_source(list(names = "a", types = "INT32"), scan = list(format = "parquet"))
  expect_true(is.environment(scan$warned))
  expect_identical(with_scan_limit(scan, 5L)$warned, scan$warned)
  sel <- ast_select(scan, "a")
  expect_identical(with_scan_limit(sel, 5L)$warned, sel$warned)
  # the plan built on a plan has a cell of its own
  expect_false(identical(ast_select(sel, "a")$warned, sel$warned))
})

test_that("the journal gives a cell back the counts a dropped attempt wrote", {
  skip_if_no_gpu()
  cell <- new.env(parent = emptyenv())
  cell$count <- c(a = 1L)
  mark <- plan_journal_open()
  withr::defer(plan_journal_close())
  plan_warned_store(cell, c(a = 2L, b = 1L))
  expect_identical(cell$count, c(a = 2L, b = 1L))
  inner <- plan_journal_open()
  plan_warned_store(cell, c(a = 3L))
  plan_journal_undo(inner)
  plan_journal_close()
  expect_identical(cell$count, c(a = 2L, b = 1L))
  plan_journal_undo(mark)
  expect_identical(cell$count, c(a = 1L))
  # a cell that had no count goes back to none
  fresh <- new.env(parent = emptyenv())
  plan_warned_store(fresh, c(a = 1L))
  plan_journal_undo(mark)
  expect_null(fresh$count)
})

test_that("a plan that is printed before a summarise() that reruns still warns at the verb", {
  skip_if_no_gpu()
  big <- .Machine$integer.max
  df <- tibble::tibble(g = c(1L, 1L, 2L), a = c(big, 1L, 1L), i = c(big, 1L, 1L))
  base <- mutate(tbl_gpu(df, lazy = TRUE), b = a + 1L)
  invisible(utils::capture.output(suppressWarnings(print(base))))
  # (the plan told its warning when it was printed: a later run of it is silent)
  got <- x72_run(function() collect(base))
  expect_length(got$warnings, 0L)
  got <- x72_run(function() group_by(base, g) |> summarise(m = mean(i * sum(i))))
  expect_length(got$warnings, 0L)
  # a table built on it runs its steps again and warns again
  fresh <- mutate(tbl_gpu(df, lazy = TRUE), b = a + 1L)
  got <- x72_run(function() group_by(fresh, g) |> summarise(m = mean(i * sum(i))))
  expect_length(got$warnings, 1L)
  expect_identical(got$warnings[[1L]]$msg, "NAs produced by integer overflow")
})

test_that("an integer overflow between R values is dplyr's one condition and a NA", {
  skip_if_no_gpu()
  big <- .Machine$integer.max
  df <- tibble::tibble(k = 1:3)
  x72_same(df, function(s) mutate(s, y = k + (big + 1L), z = k * (big * 2L)), 1L)
  x72_same(df, function(s) filter(s, k + (big + 1L) > 0L | k > 1L), 1L)
  x72_same(df, function(s) mutate(s, y = k + (-big - 2L)), 1L)
})

test_that("keys of count(), add_count() and distinct() are named by their own verb", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(-1, 4, 2), g = c(1, 2, 2))
  x72_same(df, function(s) count(s, g, kk = x * qnorm(2)), 1L)
  x72_same(df, function(s) count(s, kk = cumsum(x) * qnorm(2), g), 1L)
  x72_same(df, function(s) add_count(s, kk = cumsum(x) * qnorm(2)), 1L)
  x72_same(df, function(s) add_count(s, g, kk = x * qnorm(2)), 1L)
  x72_same(df, function(s) distinct(s, x * qnorm(2)), 1L)
  x72_same(df, function(s) distinct(s, cumsum(x) * qnorm(2)), 1L)
  x72_same(df, function(s) distinct(group_by(s, g), kk = x * qnorm(2)), 1L)
  x72_same(df, function(s) distinct(s, g, kk = x * qnorm(2), .keep_all = TRUE), 1L)
  # a call that folds nothing that warns stays silent
  x72_same(df, function(s) distinct(s, kk = cumsum(x) * qnorm(0.3)), 0L)
})

test_that("the regrouping message is said once on every CPU route of summarise()", {
  skip_if_no_gpu()
  withr::local_options(dplyr.summarise.inform = TRUE)
  df <- tibble::tibble(f1 = factor(c("a", "a", "b")), f2 = factor(c("x", "y", "x"), levels = c("x", "y", "z")),
                       s = c("p", "q", "r"), x = c(1, 2, 3))
  # an empty group with a string min() (the empty-group fallback), an output
  # column named like a group column, and the plain empty-group route
  x72_same(df, function(s) group_by(s, f1, f2, .drop = FALSE) |> summarise(m = min(s)), 1L)
  x72_same(df, function(s) group_by(s, f1, f2, .drop = FALSE) |> summarise(f2 = n()), 0L)
  x72_same(df, function(s) group_by(s, f1, f2, .drop = FALSE) |> summarise(m = sum(x)), 0L)
})

test_that("the regrouping message follows the console width, colours and a second grouping", {
  skip_if_no_gpu()
  withr::local_options(dplyr.summarise.inform = TRUE)
  df <- tibble::tibble(g1 = c(1, 1, 2), g2 = c(1, 1, 2), g3 = c(1, 2, 2), x = c(1, 2, 3))
  say <- function(s, ...) {
    msgs <- character()
    withCallingHandlers(
      {
        group_by(s, ...) |> summarise(m = mean(x))
        invisible()
      },
      message = function(m) {
        msgs <<- c(msgs, conditionMessage(m))
        invokeRestart("muffleMessage")
      }
    )
    msgs
  }
  gpu <- tbl_gpu(df, lazy = FALSE)
  for (state in list(list(width = 80L, colors = 1L), list(width = 40L, colors = 1L),
                     list(width = 80L, colors = 256L), list(width = 120L, colors = 1L))) {
    withr::local_options(width = state$width, cli.width = state$width, cli.num_colors = state$colors)
    # (a colour console gets dplyr's words unstyled: documented, M1)
    plain <- function(x) if (state$colors > 1L) cli::ansi_strip(x) else x
    for (rep in 1:2) {
      expect_identical(say(gpu, g1, g2), plain(say(df, g1, g2)), info = paste(state, collapse = "/"))
      expect_identical(say(gpu, g1, g2, g3), plain(say(df, g1, g2, g3)), info = paste(state, collapse = "/"))
    }
  }
})

test_that("the regrouping message follows rlang's condition width and bullet options", {
  skip_if_no_gpu()
  withr::local_options(dplyr.summarise.inform = TRUE)
  df <- tibble::tibble(g1 = c(1, 1, 2), g2 = c(1, 1, 2), x = c(1, 2, 3))
  say <- function(s) {
    msgs <- character()
    withCallingHandlers(
      {
        group_by(s, g1, g2) |> summarise(m = mean(x))
        invisible()
      },
      message = function(m) {
        msgs <<- c(msgs, conditionMessage(m))
        invokeRestart("muffleMessage")
      }
    )
    msgs
  }
  gpu <- tbl_gpu(df, lazy = FALSE)
  for (state in list(list(width = 40L, bullets = FALSE), list(width = 40L, bullets = TRUE),
                     list(width = 120L, bullets = FALSE))) {
    withr::local_options(cli.condition_width = state$width,
                         cli.condition_unicode_bullets = state$bullets)
    for (rep in 1:2) {
      expect_identical(say(gpu), say(df), info = paste(state, collapse = "/"))
    }
  }
})

test_that("a summarise() that runs in dplyr before the GPU route says the message as dplyr would", {
  skip_if_no_gpu()
  withr::local_options(dplyr.summarise.inform = NULL)
  df <- tibble::tibble(g1 = c(1, 1, 2), g2 = c(1, 2, 2), x = c(1, 2, 3))
  # (a function of the global environment: dplyr's rule for the message reads
  # the environment that calls summarise())
  at_console <- function(f) {
    environment(f) <- globalenv()
    f
  }
  routes <- list(
    at_console(function(s) dplyr::summarise(dplyr::group_by(s, g1, g2), m = sum(1L))),
    at_console(function(s) dplyr::summarise(dplyr::group_by(s, g1, g2), m = stats::weighted.mean(x, x))),
    at_console(function(s) dplyr::summarise(dplyr::group_by(s, g1, g2), m = mean(x)))
  )
  for (f in routes) {
    want <- x72_same(df, f, 0L)
    expect_length(want$messages, 1L)
  }
  # called from elsewhere (the tests' environment): as dplyr decides
  x72_same(df, function(s) dplyr::summarise(dplyr::group_by(s, g1, g2), m = sum(1L)), 0L)
})

test_that("slice_min() with a fold that warns and a CPU route warns once", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(-1, 4, 2), g = c(1, 2, 2))
  x72_same(df, function(s) slice_min(s, lag(x) * sqrt(-1), n = 1), 1L)
  x72_same(df, function(s) slice_max(s, lag(x) * qnorm(2), n = 1), 1L)
  # grouped: dplyr evaluates `order_by` per group, one bare warning each
  x72_same(df, function(s) slice_min(s, x * sqrt(-1), n = 1, by = g), 2L)
  x72_same(df, function(s) group_by(s, g) |> slice_max(x * qnorm(2), n = 1), 2L)
  # an overflow folded to NA: one warning, not one more from the GPU
  big <- .Machine$integer.max
  x72_same(tibble::tibble(k = 1:3), function(s) slice_min(s, k + is.na(big + 1L), n = 1), 1L)
})

test_that("a summarise() whose held warning is made an error counts nothing for the plan", {
  skip_if_no_gpu()
  big <- .Machine$integer.max
  df <- tibble::tibble(g = c(1L, 1L, 2L), a = c(big, 1L, 1L), i = c(1L, 1L, 1L))
  base <- mutate(tbl_gpu(df, lazy = TRUE), b = a + 1L)
  withr::with_options(list(warn = 2), {
    expect_error(group_by(base, g) |> summarise(m = mean(i * sum(i))), "integer overflow")
    expect_error(group_by(base, g) |> summarise(m = mean(i * sum(i))), "integer overflow")
    expect_error(collect(base), "integer overflow")
  })
})

test_that("slice_min()'s fold warning stops the call under warn = 2", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(-1, 4, 2))
  withr::with_options(list(warn = 2), {
    expect_error(slice_min(tbl_gpu(df), x * sqrt(-1), n = 1), "NaNs produced")
    expect_error(slice_min(tbl_gpu(df, lazy = TRUE), x * sqrt(-1), n = 1), "NaNs produced")
  })
})

test_that("a summarise() that runs in dplyr names summarise() in its warning", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(-1, 4, 2), g = c(1, 2, 2))
  x72_same(df, function(s) summarise(s, y = sum(x * sqrt(-1))), 1L)
  x72_same(df, function(s) summarise(rowwise(s), y = x * sqrt(-1)), 1L)
  x72_same(df, function(s) summarise(group_by(s, g), y = stats::weighted.mean(x, x) * qnorm(2)), 1L)
})

test_that("a grouped slice_min()/slice_max() with a call not known to be pure runs in dplyr", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = NULL, cuplyr.plan_break = NULL)
  f2 <- function() 2
  df <- tibble::tibble(x = c(-1, 4, 2), g = c(1, 2, 2))
  for (lazy in c(FALSE, TRUE)) {
    got <- list()
    withCallingHandlers(
      collect(slice_min(group_by(tbl_gpu(df, lazy = lazy), g), x * f2(), n = 1)),
      cuplyr_cpu_fallback = function(c) got[[length(got) + 1L]] <<- c
    )
    expect_length(got, 1L)
    expect_identical(got[[1L]]$reason,
                     "`f2()` is not known to be pure, and dplyr evaluates it once per group.")
  }
  # (it is evaluated per group, as dplyr does)
  calls <- 0L
  f3 <- function() {
    calls <<- calls + 1L
    2
  }
  out <- collect(slice_max(tbl_gpu(df), x * f3(), n = 1, by = g))
  expect_identical(calls, 2L)
  expect_equal(out, slice_max(df, x * 2, n = 1, by = g))
  # ungrouped: one evaluation, on the GPU, and dplyr's one bare warning
  x72_same(df, function(s) slice_max(s, x * sqrt(-1) + 0 * f2(), n = 1), 1L)
})

test_that("a pure-op fold warns once: bare outside a verb, through the verb's call inside one", {
  skip_if_no_gpu()
  schema <- list(names = "k", types = "INT32")
  expect_warning(ir_parse_quo(rlang::quo(k + (2147483647L + 1L)), schema), "integer overflow")
  df <- tibble::tibble(x = c(-1, 4, 2), g = c(1, 2, 2))
  f2 <- function() 2
  # (top_n()'s rewrite and reframe()'s type probes parse before the dot's own parse)
  x72_same(df, function(s) dplyr::top_n(s, f2(), x * sqrt(-1)), 1L)
  x72_same(df, function(s) dplyr::top_n(s, f2(), x + (2147483647L + 1L)), 1L)
  x72_same(tibble::tibble(k = 1:3), function(s) reframe(s, s = sum(k + (2147483647L + 1L))), 1L)
  x72_same(tibble::tibble(k = 1:3), function(s) reframe(s, s = range(k) * sqrt(-1)), 1L)
})

# Round 1 of attempt 2: rule R1 in ir_fold_eval(), the two direct evaluations,
# and the hand-built regrouping message.

test_that("R1: inside a verb call a plain warning no armed collector takes declines the fold", {
  skip_if_no_gpu()
  prev <- cuplyr:::fallback_reasons_open()
  on.exit(cuplyr:::fallback_reasons_close(prev), add = TRUE)
  warns <- function() {
    warning("w")
    1
  }
  # (a verb call with no collector of folds, or one not armed: a probe)
  expect_identical(cuplyr:::ir_fold_eval(warns()), list(declined = TRUE))
  cuplyr:::fold_warn_begin()
  expect_identical(cuplyr:::ir_fold_eval(warns()), list(declined = TRUE))
  # armed: taken, and the value is the fold's
  frame <- environment()
  i <- 1L
  cuplyr:::fold_warn_arm(frame)
  got <- cuplyr:::ir_fold_eval(warns())
  expect_identical(got$value, 1)
  expect_true(got$warned)
  expect_length(fallback_reasons_sink_items <- cuplyr:::fallback_reasons$cur$fold$items, 1L)
  # a read of a value (`collect = FALSE`) reports nothing: it declines
  expect_identical(cuplyr:::ir_fold_eval(warns(), collect = FALSE), list(declined = TRUE))
  # the pure-op fold keeps its own rule: swallowed, the op is not folded
  cuplyr:::fold_warn_disarm()
  expect_identical(cuplyr:::ir_eval_pure_op("sqrt", list(-1), collect = TRUE), list(ok = FALSE))
  cuplyr:::fallback_reasons_close(prev)
  # outside a verb call the warning goes on, bare
  expect_warning(got <- cuplyr:::ir_fold_eval(warns()), "^w$")
  expect_identical(got$value, 1)
})

test_that("R1: a value that warns in a probe is never folded as a default", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 2, 3, 4), g = c(1, 1, 2, 2))
  # quantile()'s `type`, `probs`, `names` and `digits`, and nth()'s `n`, that warn
  x72_same(df, function(s) summarise(s, q = quantile(x, 0.5, type = as.integer(c("7", "x"))[1L])), 1L)
  x72_same(df, function(s) summarise(s, q = quantile(x, probs = as.numeric(c("0.5", "x"))[1L])), 1L)
  x72_same(df, function(s) summarise(s, q = quantile(x, 0.5, digits = as.integer(c("7", "x"))[1L])), 1L)
  x72_same(df, function(s) summarise(s, q = dplyr::nth(x, as.integer(c("2", "x"))[1L])), 1L)
})

test_that("E1 and E2: a constant that warns in reframe() and in an if_any() piece is evaluated again", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(-1, 4, 2), g = c(1, 2, 2), k = 1:3)
  x72_same(df, function(s) reframe(s, r = sqrt(-1)), 1L)
  x72_same(df, function(s) reframe(s, r = 2147483647L + 1L, m = max(x)), 1L)
  x72_same(df, function(s) reframe(group_by(s, g), r = 2147483647L + 1L), 1L)
  x72_same(df, function(s) filter(s, dplyr::if_any(c(x, k), ~ sqrt(-1) > 0)), 1L)
  x72_same(df, function(s) mutate(s, y = dplyr::if_all(c(x, k), ~ is.na(as.integer("a")))), 1L)
  # a promise in the expression is forced once, by the probe: its warning is
  # raised as R does (bare, the documented difference E4), not lost
  f <- function(s, v) reframe(s, r = v)
  want <- x72_run(function() f(df, as.integer("a")))
  expect_length(want$warnings, 1L)
  for (lazy in c(FALSE, TRUE)) {
    got <- x72_run(function() f(tbl_gpu(df, lazy = lazy), as.integer("a")))
    expect_identical(vapply(got$warnings, `[[`, "", "msg"), "NAs introduced by coercion")
    expect_equal(tibble::as_tibble(got$value), tibble::as_tibble(want$value))
  }
})

# the regrouping message, as the hand-built text and as a condition
say_regroup <- function(...) {
  msgs <- list()
  withCallingHandlers(
    {
      cuplyr:::inform_regrouped_output(...)
      invisible()
    },
    message = function(m) {
      msgs[[length(msgs) + 1L]] <<- m
      invokeRestart("muffleMessage")
    }
  )
  msgs
}

test_that("regroup_text() is cli's layout for any width and for names that are long or odd", {
  skip_if_no_gpu()
  sets <- list(
    c("g1", "g2"), c("g1", "g2", "g3"), c("my group", "x"),
    c(strrep("a_name_longer_than_the_width_", 4L), "b"),
    c("a.b", "c-d", "e f g", "h,i"), paste0("col", 1:20), c("A'b", "c\"d", "e%f", "1st")
  )
  for (u in c(TRUE, FALSE)) {
    for (w in c(1L, 7L, 20L, 29L, 30L, 31L, 45L, 60L, 80L, 99L, 100L, 140L, 300L)) {
      withr::local_options(cli.width = w, cli.unicode = u, cli.condition_width = NULL)
      for (old in sets) {
        new <- old[-length(old)]
        got <- cuplyr:::regroup_text(old, new, w, if (u) "ℹ" else "i")
        if (!is.null(got)) {
          expect_identical(got, cuplyr:::regroup_message_text(old, new),
                           info = paste(w, u, paste(old, collapse = "|")))
        }
      }
    }
  }
  # (what the hand layout does not take, cli builds: 21 names, a backtick, a
  # brace, a double space, a non-ASCII name)
  expect_null(cuplyr:::regroup_text(paste0("c", 1:21), paste0("c", 1:20), 80, "i"))
  for (odd in list("a`b", "a{b}", "a  b", " a", "éè")) {
    expect_null(cuplyr:::regroup_text(c("g", odd), "g", 80, "i"))
  }
})

test_that("the regrouping message is a rlang_message, said as rlang says it, and cached", {
  skip_if_no_gpu()
  withr::local_options(cli.width = 80L, cli.unicode = FALSE, cli.condition_width = NULL)
  old <- c("g1", "g2")
  got <- say_regroup(old, "g1")
  expect_length(got, 1L)
  expect_identical(class(got[[1L]]), c("rlang_message", "message", "condition"))
  expect_identical(conditionMessage(got[[1L]]), cuplyr:::regroup_message_text(old, "g1"))
  # a repeat gives the same condition, a second grouping its own
  expect_identical(say_regroup(old, "g1")[[1L]], got[[1L]])
  expect_false(identical(conditionMessage(say_regroup(c("h1", "h2"), "h1")[[1L]]), conditionMessage(got[[1L]])))
  # a width that changes gives text for that width
  withr::local_options(cli.width = 30L)
  narrow <- conditionMessage(say_regroup(old, "g1")[[1L]])
  expect_identical(narrow, cuplyr:::regroup_message_text(old, "g1"))
  expect_false(identical(narrow, conditionMessage(got[[1L]])))
  # 21 groups: cli builds the text (it shortens the list)
  many <- paste0("c", 1:21)
  expect_identical(conditionMessage(say_regroup(many, many[-21L])[[1L]]),
                   cuplyr:::regroup_message_text(many, many[-21L]))
  # suppressMessages() and rlang's verbosity option silence it; the text goes to
  # rlang's message file otherwise
  expect_silent(suppressMessages(cuplyr:::inform_regrouped_output(old, "g1")))
  withr::local_options(rlib_message_verbosity = "quiet")
  expect_silent(cuplyr:::inform_regrouped_output(old, "g1"))
  withr::local_options(rlib_message_verbosity = NULL)
  # (not interactive here: rlang's message file is stderr())
  out <- utils::capture.output(cuplyr:::inform_regrouped_output(old, "g1"), type = "message")
  expect_identical(paste0(out, collapse = "\n"), narrow)
})

test_that("the regrouping condition has the fields of the one rlang::inform() makes", {
  skip_if_no_gpu()
  withr::local_options(cli.width = 80L, cli.unicode = FALSE, cli.condition_width = NULL)
  old <- c("g1", "g2")
  got <- say_regroup(old, "g1")[[1L]]
  want <- tryCatch(rlang::inform(conditionMessage(got), use_cli_format = FALSE), message = function(m) m)
  expect_identical(got, want)
})

test_that("the text cli builds for the regrouping message has no colour or hyperlink", {
  skip_if_no_gpu()
  withr::local_options(cli.num_colors = 256L, cli.hyperlink = TRUE, cli.hyperlink_help = TRUE)
  many <- paste0("c", 1:21)
  text <- cuplyr:::regroup_message_text(many, many[-21L])
  expect_identical(text, cli::ansi_strip(text))
  expect_false(grepl("\033", text, fixed = TRUE))
  # (a name the hand layout does not take goes to cli, and says the same words)
  got <- say_regroup(c("g1", "a`b"), "g1")
  expect_identical(conditionMessage(got[[1L]]), cli::ansi_strip(conditionMessage(got[[1L]])))
})

test_that("a summarise() that says nothing builds nothing", {
  skip_if_no_gpu()
  withr::local_options(dplyr.summarise.inform = FALSE)
  rm(list = ls(cuplyr:::.regroup_cnd, all.names = TRUE), envir = cuplyr:::.regroup_cnd)
  df <- tibble::tibble(g1 = c(1, 1, 2), g2 = c(1, 2, 2), x = c(1, 2, 3))
  out <- group_by(tbl_gpu(df), g1, g2) |> summarise(m = mean(x))
  expect_length(ls(cuplyr:::.regroup_cnd, all.names = TRUE), 0L)
  out <- group_by(tbl_gpu(df), g1, g2) |> summarise(m = mean(x), .groups = "drop")
  expect_length(ls(cuplyr:::.regroup_cnd, all.names = TRUE), 0L)
})

# -----------------------------------------------------------------------------
# Rule P (a promise forced while the call is planned), beyond the acceptance file
# -----------------------------------------------------------------------------

test_that("a pure fold that warns twice is evaluated once more, an impure one never", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(-1, 4, 2))
  runs <- 0L
  bump <- function() {
    runs <<- runs + 1L
    warning("bumped")
    1
  }
  # (dplyr evaluates the dot once; so does the GPU route, whose fold is recorded)
  want <- x72_run(function() mutate(df, y = x * bump()))
  expect_identical(runs, 1L)
  expect_length(want$warnings, 1L)
  for (lazy in c(FALSE, TRUE)) {
    runs <- 0L
    got <- x72_run(function() mutate(tbl_gpu(df, lazy = lazy), y = x * bump()))
    expect_identical(runs, 1L, label = paste("runs, lazy =", lazy))
    expect_identical(got$warnings, want$warnings)
  }
})

test_that("a promise's warning in a call that stays on the GPU, in a count() key, and in a type probe is raised once", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(-1, 4, 2), g = c(1, 2, 2), k = 1:3)
  msgs <- function(ws) vapply(ws, `[[`, "", "msg")
  cases <- list(
    function(d, v) mutate(d, y = x * log1p(v)),
    function(d, v) count(d, y = x + log1p(v)),
    function(d, v) distinct(d, y = x * log1p(v)),
    function(d, v) filter(d, dplyr::if_all(c(x, k), ~ .x > log1p(v))),
    function(d, v) mutate(d, dplyr::across(c(x, k), ~ .x * log1p(v)))
  )
  for (f in cases) {
    want <- x72_run(function() f(df, as.integer("a")))
    expect_length(want$warnings, 1L)
    for (lazy in c(FALSE, TRUE)) {
      got <- x72_run(function() f(tbl_gpu(df, lazy = lazy), as.integer("a")))
      expect_length(got$warnings, 1L)
      expect_true(endsWith(msgs(got$warnings), "NAs introduced by coercion"))
      expect_equal(tibble::as_tibble(got$value), tibble::as_tibble(want$value))
    }
  }
})

test_that("documented: a promise's warning is lost when a function not known to be pure forces it on a CPU route", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(-1, 4, 2))
  f <- function(d, v) {
    my_f <- function(a) log1p(a)
    mutate(d, y = my_f(v) + x, z = sapply(x, identity))
  }
  want <- x72_run(function() f(df, as.integer("a")))
  expect_length(want$warnings, 1L)
  for (lazy in c(FALSE, TRUE)) {
    got <- x72_run(function() f(tbl_gpu(df, lazy = lazy), as.integer("a")))
    # (the call is not run twice, so the warning is not told from the call's own)
    expect_length(got$warnings, 0L)
    expect_equal(tibble::as_tibble(got$value), tibble::as_tibble(want$value))
  }
})

test_that("a queued warning is raised after the verb call, outside its handlers", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(-1, 4, 2), g = c(1, 2, 2))
  f <- function(d, v) mutate(group_by(d, g), y = x * log1p(v))
  # a warning that becomes an error stops the call (once), as in dplyr
  for (lazy in c(FALSE, TRUE)) {
    got <- tryCatch(
      withr::with_options(list(warn = 2), f(tbl_gpu(df, lazy = lazy), as.integer("a"))),
      error = function(e) conditionMessage(e)
    )
    expect_match(got, "NAs introduced by coercion")
  }
  # no collector left open afterwards
  expect_null(cuplyr:::fallback_reasons$cur)
})
