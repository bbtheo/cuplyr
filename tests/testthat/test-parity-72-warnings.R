# #72: warnings that are missing or worded differently from dplyr's.
#
# dplyr 1.2.1 collects every warning raised while a verb evaluates its
# arguments and signals ONE condition at the end of the call ("There was 1
# warning in `mutate()`." / "There were N warnings in ...", "In argument:",
# "In group ...", "Caused by warning in `f()`:", and a pointer to
# `last_dplyr_warnings()` for N > 1; R/conditions.R, signal_warnings()).
# Every check here runs the pipeline on a tibble (dplyr, the oracle) and on a
# tbl_gpu, eager and lazy, and compares every warning and message (ANSI-stripped
# conditionMessage(), class, count, order) and the values.
#
# Known differences pinned here as documented (the maintainers' speed rule: no
# pass over the data for a warning):
# - GPU math (`sqrt()`, `log()`, ...) gives NaN without base R's "NaNs
#   produced" warning;
# - an integer overflow found on the GPU is base R's plain warning, once per
#   call, without dplyr's argument/group lines.

w72_run <- function(f) {
  ws <- list()
  ms <- list()
  fb <- 0L
  phase <- "verb"
  rec <- function(c) {
    list(phase = phase, class = class(c), msg = cli::ansi_strip(conditionMessage(c)))
  }
  val <- withCallingHandlers(
    {
      r <- f()
      phase <- "collect"
      if (is_tbl_gpu(r)) r <- collect(r)
      r
    },
    warning = function(w) {
      ws[[length(ws) + 1L]] <<- rec(w)
      invokeRestart("muffleWarning")
    },
    message = function(m) {
      if (!any(startsWith(class(m), "cuplyr_"))) ms[[length(ms) + 1L]] <<- rec(m)
      invokeRestart("muffleMessage")
    },
    cuplyr_cpu_fallback = function(c) fb <<- fb + 1L
  )
  list(value = val, warnings = ws, messages = ms, fallbacks = fb)
}

w72_msgs <- function(conds) vapply(conds, function(c) c$msg, character(1))
w72_classes <- function(conds) lapply(conds, function(c) c$class)
w72_phases <- function(conds) vapply(conds, function(c) c$phase, character(1))
w72_values <- function(v) dplyr::ungroup(tibble::as_tibble(v))

# `n_warnings`: how many conditions dplyr raises (test premise).
# `native`: no CPU fallback in either mode.
# `at_verb`: every warning comes at the verb call (lazy too), as in dplyr.
# `warnings = FALSE` compares the messages and values only.
w72_check <- function(df, pipeline, n_warnings = NULL, native = FALSE,
                      at_verb = FALSE, warnings = TRUE) {
  want <- w72_run(function() pipeline(tibble::as_tibble(df)))
  if (!is.null(n_warnings)) {
    expect_length(want$warnings, n_warnings)
  }
  for (mode in c("eager", "lazy")) {
    got <- w72_run(function() pipeline(tbl_gpu(df, lazy = identical(mode, "lazy"))))
    lab <- function(what) sprintf("%s cuplyr %s", mode, what)
    if (warnings) {
      expect_identical(w72_msgs(got$warnings), w72_msgs(want$warnings), label = lab("warning messages"))
      expect_identical(w72_classes(got$warnings), w72_classes(want$warnings), label = lab("warning classes"))
      if (at_verb) {
        expect_identical(w72_phases(got$warnings), rep("verb", length(got$warnings)),
                         label = lab("warning phases"))
      }
    }
    expect_identical(w72_msgs(got$messages), w72_msgs(want$messages), label = lab("messages"))
    expect_identical(w72_classes(got$messages), w72_classes(want$messages), label = lab("message classes"))
    expect_equal(w72_values(got$value), w72_values(want$value), label = lab("values"))
    if (native) {
      expect_identical(got$fallbacks, 0L, label = lab("CPU fallbacks"))
    }
  }
  invisible(want)
}

w72_df <- function() tibble::tibble(x = c(-1, 4, 2), g = c(1, 2, 2), k = 1:3)

# -----------------------------------------------------------------------------
# 1. NaN-producing math: documented, no scan
# -----------------------------------------------------------------------------

test_that("GPU math gives dplyr's NaN values without the 'NaNs produced' warning", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(-1, 4, NA))
  want <- w72_run(function() mutate(df, y = sqrt(x), z = log(x)))
  expect_length(want$warnings, 1L)
  for (lazy in c(FALSE, TRUE)) {
    got <- w72_run(function() mutate(tbl_gpu(df, lazy = lazy), y = sqrt(x), z = log(x)))
    expect_length(got$warnings, 0L)
    expect_identical(got$fallbacks, 0L)
    expect_equal(w72_values(got$value), w72_values(want$value))
    expect_identical(is.nan(got$value$y), is.nan(want$value$y))
  }
})

test_that("the documented NaN check finds the NaN rows (eager and lazy)", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(-1, 4, NA, -9))
  count_nan <- function(s) mutate(s, y = sqrt(x)) |> summarise(n_nan = sum(is.nan(y)))
  rows_nan <- function(s) mutate(s, y = sqrt(x)) |> filter(is.nan(y))
  want_n <- suppressWarnings(count_nan(df))
  want_rows <- suppressWarnings(rows_nan(df))
  expect_identical(want_n$n_nan, 2L)
  for (lazy in c(FALSE, TRUE)) {
    got_n <- w72_run(function() count_nan(tbl_gpu(df, lazy = lazy)))
    expect_length(got_n$warnings, 0L)
    expect_equal(w72_values(got_n$value), w72_values(want_n))
    got_rows <- w72_run(function() rows_nan(tbl_gpu(df, lazy = lazy)))
    expect_length(got_rows$warnings, 0L)
    expect_equal(w72_values(got_rows$value), w72_values(want_rows))
  }
})

test_that("?mutate.tbl_gpu says GPU math does not warn about NaN and shows the check", {
  rd <- testthat::test_path("..", "..", "man", "mutate.tbl_gpu.Rd")
  skip_if_not(file.exists(rd))
  txt <- paste(readLines(rd, warn = FALSE), collapse = " ")
  expect_match(txt, "NaNs\\s+produced")
  expect_match(txt, "is.nan(", fixed = TRUE)
})

# -----------------------------------------------------------------------------
# 2. A constant folded in R keeps its warning (a unary minus included)
# -----------------------------------------------------------------------------

test_that("an ungrouped literal fold that warns gives dplyr's warning, on the GPU", {
  skip_if_no_gpu()
  df <- w72_df()
  w72_check(df, function(s) mutate(s, y = x * sqrt(-qnorm(0.9))), 1L, native = TRUE, at_verb = TRUE)
  w72_check(df, function(s) mutate(s, y = x * log(-gamma(3))), 1L, native = TRUE, at_verb = TRUE)
  w72_check(df, function(s) mutate(s, y = x * sqrt(-1)), 1L, native = TRUE, at_verb = TRUE)
  w72_check(df, function(s) mutate(s, y = x * sqrt(qnorm(0.1))), 1L, native = TRUE, at_verb = TRUE)
  w72_check(df, function(s) filter(s, x > sqrt(-sign(1))), 1L, native = TRUE, at_verb = TRUE)
  # an integer overflow between R values: one condition, naming the call as written
  big <- .Machine$integer.max
  w72_check(df, function(s) mutate(s, y = k + (big + 1L)), 1L, native = TRUE, at_verb = TRUE)
  w72_check(df, function(s) filter(s, k + (big + 1L) > 0L | k > 1L), 1L, native = TRUE, at_verb = TRUE)
  w72_check(df, function(s) mutate(s, y = k + (-big - 2L)), 1L, native = TRUE, at_verb = TRUE)
})

test_that("a literal fold that does not warn stays silent and native", {
  skip_if_no_gpu()
  w72_check(w72_df(), function(s) mutate(s, y = x * sqrt(-qnorm(0.1)), z = abs(-3L) + k, w = -2 * x),
            0L, native = TRUE)
})

test_that("a grouped, .by or rowwise literal fold that warns gives dplyr's per-group warning", {
  skip_if_no_gpu()
  df <- w72_df()
  w72_check(df, function(s) group_by(s, g) |> mutate(y = x * sqrt(-qnorm(0.9))), 1L)
  w72_check(df, function(s) group_by(s, g) |> mutate(y = x * sqrt(-1)), 1L)
  w72_check(df, function(s) mutate(s, y = x * sqrt(-1), .by = g), 1L)
  w72_check(df, function(s) group_by(s, g) |> filter(x > sqrt(-1)), 1L)
  w72_check(df, function(s) rowwise(s) |> mutate(y = x * sqrt(-1)), 1L)
  # a pure call the rowwise rewrite folds while it parses the dots
  w72_check(df, function(s) rowwise(s) |> mutate(y = x + as.integer("a")), 1L)
  w72_check(df, function(s) rowwise(s) |> transmute(y = x + as.integer("a")), 1L)
  w72_check(df, function(s) rowwise(s) |> summarise(y = x + as.integer("a")), 1L)
})

test_that("slice_min() and slice_max() keep the warning of a literal fold (dplyr's is bare)", {
  skip_if_no_gpu()
  df <- w72_df()
  w72_check(df, function(s) slice_max(s, x * sqrt(-qnorm(0.9)), n = 1), 1L)
  w72_check(df, function(s) slice_min(s, x * sqrt(-1), n = 1), 1L)
  w72_check(df, function(s) slice_min(s, x * qnorm(2), n = 1), 1L)
})

test_that("a grouped slice_min()/slice_max() evaluates order_by per group, like dplyr", {
  skip_if_no_gpu()
  df <- w72_df()
  f2 <- function() 2
  w72_check(df, function(s) group_by(s, g) |> slice_min(x * sqrt(-1), n = 1), 2L)
  w72_check(df, function(s) group_by(s, g) |> slice_min(x * sqrt(-1) + 0 * f2(), n = 1), 2L)
  w72_check(df, function(s) slice_max(s, x * sqrt(-1) + 0 * f2(), n = 1, by = g), 2L)
})

test_that("a fold that warns is raised once in top_n() and reframe()", {
  skip_if_no_gpu()
  df <- w72_df()
  f2 <- function() 2
  big <- .Machine$integer.max
  w72_check(df, function(s) dplyr::top_n(s, f2(), x * sqrt(-1)), 1L)
  w72_check(df, function(s) dplyr::top_n(s, 2, x * sqrt(-1)), 1L)
  w72_check(tibble::tibble(k = 1:3), function(s) reframe(s, s = sum(k + (big + 1L))), 1L)
  w72_check(tibble::tibble(k = 1:3), function(s) reframe(s, s = sum(k + (2147483647L + 1L))), 1L)
  w72_check(df, function(s) reframe(s, r = range(x) * sqrt(-1)), 1L)
})

test_that("a summarise() literal fold that warns gives dplyr's warning", {
  skip_if_no_gpu()
  df <- w72_df()
  w72_check(df, function(s) summarise(s, y = sum(x) * sqrt(-1)), 1L)
  w72_check(df, function(s) group_by(s, g) |> summarise(y = sum(x) * sqrt(-qnorm(0.9))), 1L)
})

# -----------------------------------------------------------------------------
# 3a. Warnings of values folded in R carry dplyr's header, one per verb call
# -----------------------------------------------------------------------------

test_that("ungrouped mutate()/transmute() fold warnings are dplyr's one condition", {
  skip_if_no_gpu()
  df <- w72_df()
  w72_check(df, function(s) mutate(s, y = x * qnorm(2)), 1L, native = TRUE, at_verb = TRUE)
  w72_check(df, function(s) transmute(s, y = x * qnorm(2)), 1L, native = TRUE, at_verb = TRUE)
  w72_check(df, function(s) mutate(s, y = qnorm(2)), 1L, native = TRUE, at_verb = TRUE)
  w72_check(df, function(s) mutate(s, y = x + as.integer("a")), 1L, native = TRUE, at_verb = TRUE)
  w72_check(df, function(s) mutate(s, across(x, ~ .x * qnorm(2))), 1L, native = TRUE, at_verb = TRUE)
})

test_that("several fold warnings in one call are counted in one condition", {
  skip_if_no_gpu()
  df <- w72_df()
  w72_check(df, function(s) mutate(s, y = x * qnorm(2), z = x * qnorm(3)), 1L,
            native = TRUE, at_verb = TRUE)
  # more than five: dplyr's footer counts the remaining ones
  w72_check(df, function(s) {
    mutate(s, a1 = x * qnorm(2), a2 = x * qnorm(3), a3 = x * qnorm(4),
           a4 = x * qnorm(5), a5 = x * qnorm(6), a6 = x * qnorm(7))
  }, 1L, native = TRUE, at_verb = TRUE)
  # one condition per verb call
  w72_check(df, function(s) mutate(s, y = x * qnorm(2)) |> mutate(z = x * qnorm(3)), 2L,
            native = TRUE, at_verb = TRUE)
})

test_that("an impure sibling dot keeps the call on the GPU with dplyr's warning", {
  skip_if_no_gpu()
  calls <- 0L
  bump <- function() {
    calls <<- calls + 1L
    0
  }
  w72_check(w72_df(), function(s) mutate(s, y = x * qnorm(2), z = bump()), 1L, native = TRUE)
  # dplyr once, eager once, lazy once
  expect_identical(calls, 3L)
})

test_that("a fold warning is not repeated when the call then runs on the CPU", {
  skip_if_no_gpu()
  plus_one <- function(v) v + 1
  w72_check(w72_df(), function(s) mutate(s, y = x * qnorm(2), z = plus_one(x)), 1L, at_verb = TRUE)
})

test_that("ungrouped filter()/filter_out() fold warnings are dplyr's one condition", {
  skip_if_no_gpu()
  df <- w72_df()
  w72_check(df, function(s) filter(s, x > qnorm(2) | k > 1L), 1L, native = TRUE, at_verb = TRUE)
  w72_check(df, function(s) filter_out(s, x > qnorm(2)), 1L, native = TRUE, at_verb = TRUE)
  w72_check(df, function(s) filter(s, is.nan(qnorm(2))), 1L, at_verb = TRUE)
})

test_that("group_by() and count() computed keys name their own verb", {
  skip_if_no_gpu()
  df <- w72_df()
  w72_check(df, function(s) group_by(s, kk = x * qnorm(2)), 1L, at_verb = TRUE)
  w72_check(df, function(s) count(s, kk = x * qnorm(2)), 1L, at_verb = TRUE)
})

test_that("count(), add_count() and distinct() keys and weights name their own verb", {
  skip_if_no_gpu()
  df <- w72_df()
  w72_check(df, function(s) count(s, kk = cumsum(x) * qnorm(2)), 1L, at_verb = TRUE)
  w72_check(df, function(s) count(s, cumsum(x) * qnorm(2)), 1L, at_verb = TRUE)
  w72_check(df, function(s) add_count(s, wt = x * qnorm(2)), 1L, at_verb = TRUE)
  w72_check(df, function(s) distinct(s, kk = cumsum(x) * qnorm(2)), 1L, at_verb = TRUE)
  w72_check(df, function(s) distinct(s, kk = x * qnorm(2)), 1L, at_verb = TRUE)
})

# -----------------------------------------------------------------------------
# 3b, 3e. summarise() and reframe() warnings (re-checked: pinned)
# -----------------------------------------------------------------------------

test_that("summarise() warnings are wrapped like dplyr's", {
  skip_if_no_gpu()
  df <- w72_df()
  w72_check(df, function(s) summarise(s, y = sum(x) * qnorm(2)), 1L)
  w72_check(df, function(s) summarise(s, y = sum(x + as.integer("a"))), 1L)
  w72_check(df, function(s) group_by(s, g) |> summarise(y = sum(x) * qnorm(2)), 1L)
})

test_that("reframe() warnings name reframe()", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1, 2), x = c(NA, 1))
  w72_check(df, function(s) reframe(s, y = range(x) * qnorm(2)), 1L)
  w72_check(df, function(s) group_by(s, g) |> reframe(m = max(x, na.rm = TRUE)), 1L)
  w72_check(df, function(s) group_by(s, g) |> reframe(m = range(x, na.rm = TRUE)), 1L)
})

# -----------------------------------------------------------------------------
# 3c. summarise()'s regrouping message
# -----------------------------------------------------------------------------

test_that("summarise()'s regrouping message is dplyr's", {
  skip_if_no_gpu()
  withr::local_options(dplyr.summarise.inform = TRUE)
  df <- tibble::tibble(g1 = c(1, 1, 2), g2 = c(1, 1, 2), g3 = c(1, 2, 3), x = c(1, 2, 3))
  want <- w72_check(df, function(s) group_by(s, g1, g2) |> summarise(n = n(), m = mean(x)), 0L)
  expect_length(want$messages, 1L)
  want <- w72_check(df, function(s) group_by(s, g1, g2, g3) |> summarise(m = max(x)), 0L)
  expect_length(want$messages, 1L)
})

test_that("the regrouping message is said once when a lazy plan is printed and collected", {
  skip_if_no_gpu()
  withr::local_options(dplyr.summarise.inform = TRUE)
  df <- tibble::tibble(g1 = c(1, 1, 2), g2 = c(1, 1, 2), x = c(1, 2, 3))
  pipeline <- function(s) group_by(s, g1, g2) |> summarise(m = max(x))
  want <- w72_run(function() pipeline(df))
  expect_length(want$messages, 1L)
  stray <- utils::capture.output({
    got <- w72_run(function() {
      p <- pipeline(tbl_gpu(df, lazy = TRUE))
      utils::capture.output(print(p))
      collect(p)
      collect(p)
    })
  }, type = "message")
  expect_identical(stray, character())
  expect_identical(w72_msgs(got$messages), w72_msgs(want$messages))
})

test_that("the regrouping message is said once when summarise() reruns on the CPU", {
  skip_if_no_gpu()
  withr::local_options(dplyr.summarise.inform = TRUE)
  big <- .Machine$integer.max
  # sum(i) leaves the integer range in group (1, 1): R gives a double there,
  # which the GPU attempt can't, so dplyr reruns the call (F42)
  df <- tibble::tibble(g1 = c(1L, 1L, 2L), g2 = c(1L, 1L, 2L), i = c(big, 1L, 1L))
  stray <- utils::capture.output(
    want <- w72_check(df, function(s) group_by(s, g1, g2) |> summarise(a = mean(i * sum(i))), 0L),
    type = "message"
  )
  expect_identical(stray, character())
  expect_length(want$messages, 1L)
})

# -----------------------------------------------------------------------------
# 3d. A lazy plan that runs more than once warns once
# -----------------------------------------------------------------------------

test_that("printing, computing and collecting one lazy table warns once", {
  skip_if_no_gpu()
  big <- .Machine$integer.max
  df <- tibble::tibble(a = c(big, 1L), x = c(NA, 1), f = factor(c("a", "b")), y = 1:2)

  lz <- tbl_gpu(df, lazy = TRUE) |> mutate(b = a + 1L)
  got <- w72_run(function() {
    utils::capture.output(print(lz))
    collect(lz)
    compute(lz)
    collect(lz)
  })
  expect_identical(w72_msgs(got$warnings), "NAs produced by integer overflow")

  pipeline <- function(s) group_by(s, f) |> summarise(m = max(x, na.rm = TRUE))
  want <- w72_run(function() pipeline(df))
  expect_length(want$warnings, 1L)
  lz2 <- pipeline(tbl_gpu(df, lazy = TRUE))
  got2 <- w72_run(function() {
    utils::capture.output(print(lz2))
    collect(lz2)
    collect(lz2)
  })
  expect_identical(w72_msgs(got2$warnings), w72_msgs(want$warnings))
  expect_identical(w72_classes(got2$warnings), w72_classes(want$warnings))
})

test_that("a lazy run whose warning did not return counts nothing", {
  skip_if_no_gpu()
  big <- .Machine$integer.max
  df <- tibble::tibble(a = c(big, 1L))
  # warnings are errors: every run raises it
  lz <- tbl_gpu(df, lazy = TRUE) |> mutate(b = a + 1L)
  withr::with_options(list(warn = 2), {
    expect_error(collect(lz), "integer overflow")
    expect_error(collect(lz), "integer overflow")
    utils::capture.output(print(lz))
    expect_error(collect(lz), "integer overflow")
  })
  # an exiting handler cut the run short: the next run warns
  lz2 <- tbl_gpu(df, lazy = TRUE) |> mutate(b = a + 1L)
  expect_null(tryCatch(collect(lz2), warning = function(w) NULL))
  got <- w72_run(function() collect(lz2))
  expect_identical(w72_msgs(got$warnings), "NAs produced by integer overflow")
  # a muffled warning was given: the next run is silent
  lz3 <- tbl_gpu(df, lazy = TRUE) |> mutate(b = a + 1L)
  suppressWarnings(collect(lz3))
  got3 <- w72_run(function() collect(lz3))
  expect_length(got3$warnings, 0L)
})

test_that("a lazy plan built again is a new plan and warns again", {
  skip_if_no_gpu()
  big <- .Machine$integer.max
  df <- tibble::tibble(a = c(big, 1L))
  got <- w72_run(function() {
    collect(tbl_gpu(df, lazy = TRUE) |> mutate(b = a + 1L))
    collect(tbl_gpu(df, lazy = TRUE) |> mutate(b = a + 1L))
  })
  expect_identical(w72_msgs(got$warnings), rep("NAs produced by integer overflow", 2L))
})

test_that("a lazy step's warning survives a summarise() that reruns on the CPU", {
  skip_if_no_gpu()
  big <- .Machine$integer.max
  df <- tibble::tibble(g = c(1L, 1L, 2L), a = c(big, 1L, 1L), i = c(big, 1L, 1L))
  pipeline <- function(s) mutate(s, b = a + 1L) |> group_by(g) |> summarise(m = mean(i * sum(i)), s = sum(b))
  # (sum(i) leaves the integer range in group 1: R gives a double, which the
  # GPU attempt can't, so the summarise() reruns in dplyr, F42)
  want <- w72_run(function() pipeline(df))
  expect_length(want$warnings, 1L)
  for (lazy in c(FALSE, TRUE)) {
    got <- w72_run(function() pipeline(tbl_gpu(df, lazy = lazy)))
    # the overflow of the mutate() step: base R's plain warning (documented),
    # once
    expect_identical(w72_msgs(got$warnings), "NAs produced by integer overflow")
    expect_equal(w72_values(got$value), w72_values(want$value))
  }
})

test_that("a lazy join that warned does not keep its GPU tables alive", {
  skip_if_no_gpu()
  big <- .Machine$integer.max
  run <- function() {
    x <- tbl_gpu(tibble::tibble(k = 1:3, a = c(big, 1L, 1L)), lazy = TRUE)
    y <- tbl_gpu(tibble::tibble(k = 1:3, b = 4:6), lazy = TRUE)
    refs <- list(rlang::new_weakref(x$ptr), rlang::new_weakref(y$ptr))
    out <- suppressWarnings(collect(mutate(left_join(x, y, by = "k"), c = a + 1L)))
    expect_identical(out$c, c(NA, 2L, 2L))
    refs
  }
  refs <- run()
  invisible(gc())
  expect_null(rlang::wref_key(refs[[1L]]))
  expect_null(rlang::wref_key(refs[[2L]]))
})

test_that("integer overflow on the GPU: base R's warning once per call (documented)", {
  skip_if_no_gpu()
  big <- .Machine$integer.max
  df <- tibble::tibble(a = c(big, 1L), b = 1:2)
  want <- w72_run(function() mutate(df, y = a + 1L, z = a + 2L))
  expect_length(want$warnings, 1L)
  for (lazy in c(FALSE, TRUE)) {
    got <- w72_run(function() mutate(tbl_gpu(df, lazy = lazy), y = a + 1L, z = a + 2L))
    expect_identical(w72_msgs(got$warnings), "NAs produced by integer overflow")
    expect_identical(got$fallbacks, 0L)
    expect_equal(w72_values(got$value), w72_values(want$value))
  }
})

# -----------------------------------------------------------------------------
# 4. Lazy min()/max() warnings name a factor group by its level and a POSIXct
#    group in its own time zone (the unread column `y` makes column pruning put
#    a select() under the summarise())
# -----------------------------------------------------------------------------

test_that("a factor group is named by its level (group_by() and .by)", {
  skip_if_no_gpu()
  df <- tibble::tibble(f = factor(c("a", "b")), x = c(NA, 1), y = 1:2)
  w72_check(df, function(s) group_by(s, f) |> summarise(m = max(x, na.rm = TRUE)), 1L, native = TRUE)
  w72_check(df, function(s) summarise(s, m = max(x, na.rm = TRUE), .by = f), 1L, native = TRUE)
  w72_check(df, function(s) group_by(s, f) |> summarise(m = min(x, na.rm = TRUE)), 1L, native = TRUE)
})

test_that("a factor group with .drop = FALSE is named by its level", {
  skip_if_no_gpu()
  df <- tibble::tibble(f = factor(c("a", "b"), levels = c("a", "b", "c")), x = c(NA, 1), y = 1:2)
  w72_check(df, function(s) group_by(s, f, .drop = FALSE) |> summarise(m = max(x, na.rm = TRUE)), 1L)
})

test_that("a POSIXct group is named in its own time zone", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    t = as.POSIXct(c("2024-01-01 12:00:00", "2024-06-01 08:30:00"), tz = "America/New_York"),
    x = c(NA, 1), y = 1:2
  )
  w72_check(df, function(s) group_by(s, t) |> summarise(m = min(x, na.rm = TRUE)), 1L, native = TRUE)
  w72_check(df, function(s) summarise(s, m = min(x, na.rm = TRUE), .by = t), 1L, native = TRUE)
})

test_that("NA, Date and two-key groups are named like dplyr", {
  skip_if_no_gpu()
  na_key <- tibble::tibble(k = c(NA, "b"), x = c(NA, 1), y = 1:2)
  w72_check(na_key, function(s) group_by(s, k) |> summarise(m = max(x, na.rm = TRUE)), 1L, native = TRUE)
  date_key <- tibble::tibble(k = as.Date(c("2024-01-01", "2024-02-01")), x = c(NA, 1), y = 1:2)
  w72_check(date_key, function(s) group_by(s, k) |> summarise(m = max(x, na.rm = TRUE)), 1L, native = TRUE)
  two <- tibble::tibble(
    f = factor(c("b", "a"), levels = c("b", "a")),
    t = as.POSIXct(c("2024-01-01 12:00:00", "2024-01-01 12:00:00"), tz = "Asia/Tokyo"),
    x = c(NA, 1), y = 1:2
  )
  w72_check(two, function(s) group_by(s, f, t) |> summarise(m = max(x, na.rm = TRUE), .groups = "drop"),
            1L, native = TRUE)
})

# -----------------------------------------------------------------------------
# Attempt 2: every place that evaluates R code while a verb is prepared
# -----------------------------------------------------------------------------

test_that("top_n() and top_frac() raise a fold's warning once (non-registry functions)", {
  skip_if_no_gpu()
  df <- w72_df()
  f2 <- function() 2
  w72_check(df, function(s) dplyr::top_n(s, f2(), x * log1p(-2)), 1L)
  w72_check(df, function(s) dplyr::top_n(s, f2(), x + as.integer("a")), 1L)
  w72_check(df, function(s) dplyr::top_n(s, 2, x * log1p(-2)), 1L)
  w72_check(df, function(s) dplyr::top_frac(s, 0.5, x * log1p(-2)), 1L)
  w72_check(df, function(s) dplyr::top_n(s, -1, x + as.integer("a")), 1L)
})

test_that("reframe() constant outputs that warn give dplyr's one condition", {
  skip_if_no_gpu()
  df <- w72_df()
  w72_check(df, function(s) reframe(s, r = 2147483647L + 1L, m = max(x)), 1L)
  w72_check(df, function(s) reframe(s, r = 2147483647L + 1L), 1L)
  w72_check(df, function(s) reframe(group_by(s, g), r = as.integer("a"), m = max(x)), 1L)
  w72_check(df, function(s) reframe(s, r = as.integer(c("1", "a")), .by = g), 1L)
  w72_check(df, function(s) reframe(s, q = quantile(x, probs = as.numeric(c("0.5", "a"))[1])), 1L)
})

test_that("a column-free if_any()/if_all() piece that warns gives dplyr's one condition", {
  skip_if_no_gpu()
  df <- w72_df()
  # (dplyr's own functions: the runner does not attach dplyr)
  if_any <- dplyr::if_any
  if_all <- dplyr::if_all
  w72_check(df, function(s) filter(s, if_any(c(x, g), ~ sqrt(-1) > 0)), 1L)
  w72_check(df, function(s) filter(s, if_all(c(x, g), ~ is.na(as.integer("a")))), 1L)
  w72_check(df, function(s) mutate(s, y = if_any(c(x, g), ~ sqrt(-1) > 0)), 1L)
  w72_check(df, function(s) filter(group_by(s, g), if_any(c(x, k), ~ sqrt(-1) > 0)), 1L)
})

test_that("summarise()'s regrouping message has dplyr's text at any width and for any names", {
  skip_if_no_gpu()
  withr::local_options(dplyr.summarise.inform = TRUE)
  df <- tibble::tibble(
    g1 = c(1, 1, 2), g2 = c(1, 1, 2), g3 = c(1, 2, 3),
    a_rather_long_grouping_column_name = c(1, 1, 2),
    another_quite_long_grouping_column = c(1, 2, 2),
    `my group` = c(1, 1, 2), x = c(1, 2, 3)
  )
  pipes <- list(
    function(s) group_by(s, g1, g2) |> summarise(m = max(x)),
    function(s) group_by(s, g1, g2, g3) |> summarise(m = max(x)),
    function(s) group_by(s, g1, g2, g3, `my group`) |> summarise(m = max(x)),
    function(s) {
      group_by(s, a_rather_long_grouping_column_name, another_quite_long_grouping_column, g1) |>
        summarise(m = max(x))
    }
  )
  for (w in c(30L, 50L, 80L, 120L, 200L)) {
    for (u in c(TRUE, FALSE)) {
      withr::local_options(width = w, cli.width = w, cli.unicode = u)
      for (p in pipes) {
        want <- w72_check(df, p, 0L)
        expect_length(want$messages, 1L)
      }
    }
  }
})

# Documented differences: pinned so that a change is noticed (and the text the
# documentation gives is checked below).

test_that("documented: a grouped slice() index that warns warns once", {
  skip_if_no_gpu()
  df <- w72_df()
  pipe <- function(s) slice(group_by(s, g), as.integer(c("1", "x"))[1])
  want <- w72_run(function() pipe(df))
  expect_length(want$warnings, 2L)
  for (lazy in c(FALSE, TRUE)) {
    got <- w72_run(function() pipe(tbl_gpu(df, lazy = lazy)))
    expect_identical(w72_msgs(got$warnings), "NAs introduced by coercion")
    expect_equal(w72_values(got$value), w72_values(want$value))
  }
})

test_that("documented: a value computed while the call is planned warns bare", {
  skip_if_no_gpu()
  df <- w72_df()
  times <- function(s, v) mutate(s, y = x * v)
  mk_names <- function() {
    warning("names made")
    "{.col}_n"
  }
  cases <- list(
    list(pipe = function(s) times(s, as.integer("a")), msg = "NAs introduced by coercion"),
    list(pipe = function(s) mutate(s, across(c(x, k), ~ .x + 1, .names = mk_names())), msg = "names made")
  )
  for (cs in cases) {
    want <- w72_run(function() cs$pipe(df))
    expect_length(want$warnings, 1L)
    expect_identical(want$warnings[[1L]]$class[[1L]], "rlang_warning")
    for (lazy in c(FALSE, TRUE)) {
      got <- w72_run(function() cs$pipe(tbl_gpu(df, lazy = lazy)))
      expect_identical(w72_msgs(got$warnings), cs$msg)
      expect_identical(w72_classes(got$warnings), list(c("simpleWarning", "warning", "condition")))
      expect_equal(w72_values(got$value), w72_values(want$value))
    }
  }
})

test_that("documented: the cause line of a folded argument can name another call", {
  skip_if_no_gpu()
  df <- w72_df()
  pipe <- function(s) mutate(s, y = dplyr::lag(x, n = as.integer(c("1", "a"))[1]))
  want <- w72_run(function() pipe(df))
  expect_length(want$warnings, 1L)
  drop_cause <- function(m) sub("\nCaused by warning[^\n]*:\n", "\n", m)
  for (lazy in c(FALSE, TRUE)) {
    got <- w72_run(function() pipe(tbl_gpu(df, lazy = lazy)))
    expect_identical(w72_classes(got$warnings), w72_classes(want$warnings))
    expect_identical(drop_cause(w72_msgs(got$warnings)), drop_cause(w72_msgs(want$warnings)))
    expect_equal(w72_values(got$value), w72_values(want$value))
  }
})

test_that("the known differences of warnings are documented", {
  contrib <- testthat::test_path("..", "..", ".github", "CONTRIBUTING.md")
  rd <- testthat::test_path("..", "..", "man", "mutate.tbl_gpu.Rd")
  skip_if_not(file.exists(contrib) && file.exists(rd))
  txt <- paste(readLines(contrib, warn = FALSE), collapse = " ")
  for (k in c("Caused by warning", "`.fns`", "`.names`", "`slice()`", "regrouping message")) {
    expect_true(grepl(k, txt, fixed = TRUE), label = sprintf("CONTRIBUTING.md mentions %s", k))
  }
  man <- paste(readLines(rd, warn = FALSE), collapse = " ")
  for (k in c("Caused by warning", ".fns", ".names")) {
    expect_true(grepl(k, man, fixed = TRUE), label = sprintf("?mutate.tbl_gpu mentions %s", k))
  }
})

# -----------------------------------------------------------------------------
# A variable bound to a promise (an argument of the user's function that nothing
# has evaluated yet) whose evaluation warns, forced while the call is planned.
# R forces a promise once: its warning must be raised once (documented as base
# R's bare warning), never lost, never preceded by R's "restarting interrupted
# promise evaluation".
# -----------------------------------------------------------------------------

w72_promise_check <- function(pipe) {
  df <- w72_df()
  want <- w72_run(function() pipe(df))
  expect_length(want$warnings, 1L)
  for (lazy in c(FALSE, TRUE)) {
    got <- w72_run(function() pipe(tbl_gpu(df, lazy = lazy)))
    msgs <- w72_msgs(got$warnings)
    lab <- if (lazy) "lazy" else "eager"
    expect_length(msgs, 1L)
    expect_true(all(endsWith(msgs, "NAs introduced by coercion")), label = paste(lab, "warning text"))
    expect_false(any(grepl("restarting interrupted promise", msgs, fixed = TRUE)), label = paste(lab, "no restart"))
    expect_equal(w72_values(got$value), w72_values(want$value), label = paste(lab, "values"))
  }
}

test_that("a promise forced inside a fold warns once (GPU and CPU routes, probes)", {
  skip_if_no_gpu()
  if_any <- dplyr::if_any
  # a fold on the GPU route, then a sibling dot that sends the call to dplyr
  f_cpu <- function(d, v) mutate(d, y = log1p(v) + x, z = sapply(x, identity))
  w72_promise_check(function(s) f_cpu(s, as.integer("a")))
  # a screened (grouped) call, whose fold declines to dplyr
  f_grp <- function(d, v) mutate(group_by(d, g), y = x * log1p(v))
  w72_promise_check(function(s) f_grp(s, as.integer("a")))
  # top_n()'s rewrite probe
  f_top <- function(d, v) dplyr::top_n(d, 2, x * log1p(v))
  w72_promise_check(function(s) f_top(s, as.integer("a")))
  # the type probe of an if_any() lambda
  f_any <- function(d, v) filter(d, if_any(c(x, k), ~ .x > v))
  w72_promise_check(function(s) f_any(s, as.integer("a")))
  f_any_fold <- function(d, v) filter(d, if_any(c(x, k), ~ is.na(log1p(v))))
  w72_promise_check(function(s) f_any_fold(s, as.integer("a")))
  # reframe()'s constant probe
  f_ref <- function(d, v) reframe(d, r = v)
  w72_promise_check(function(s) f_ref(s, as.integer("a")))
})

test_that("options(warn = 2) turns a promise's or a probe's warning into an error, as in dplyr", {
  skip_if_no_gpu()
  if_any <- dplyr::if_any
  df <- w72_df()
  pipes <- list(
    function(d, v) reframe(d, r = v),
    function(d, v) mutate(d, y = log1p(v) + x, z = sapply(x, identity)),
    function(d, v) mutate(group_by(d, g), y = x * log1p(v)),
    function(d, v) filter(d, if_any(c(x, k), ~ .x > v)),
    function(s, v) reframe(s, r = 2147483647L + 1L, m = max(x))
  )
  run <- function(f, d) {
    withr::with_options(list(warn = 2), {
      r <- f(d, as.integer("a"))
      if (is_tbl_gpu(r)) r <- collect(r)
      r
    })
  }
  for (f in pipes) {
    expect_error(run(f, df), "NAs")
    expect_error(run(f, tbl_gpu(df, lazy = FALSE)), "NAs")
    expect_error(run(f, tbl_gpu(df, lazy = TRUE)), "NAs")
  }
})

test_that("options(warn = 2): a warning while reading a variable errors with its own message", {
  skip_if_no_gpu()
  df <- w72_df()
  bad_names <- function() {
    warning("nm warned")
    "{.col}_n"
  }
  pipes <- list(
    function(d) (function(s, v) mutate(s, y = x * v))(d, as.integer("a")),
    function(d) (function(s, v) filter(s, x > v))(d, as.integer("a")),
    function(d) (function(s, v) mutate(s, y = x * .env$v))(d, as.integer("a")),
    function(d) (function(s, v) slice(s, v))(d, as.integer(c("1", "a"))[1]),
    function(d) (function(s, nm) mutate(s, across(c(x, k), ~ .x + 1, .names = nm)))(d, bad_names())
  )
  run <- function(f, d) {
    withr::with_options(list(warn = 2), {
      r <- f(d)
      if (is_tbl_gpu(r)) r <- collect(r)
      r
    })
  }
  msg_of <- function(f, d) tryCatch({
    run(f, d)
    "no error"
  }, error = function(e) cli::ansi_strip(conditionMessage(e)))
  for (f in pipes) {
    want <- msg_of(f, df)
    expect_match(want, "NAs introduced by coercion|nm warned")
    for (lazy in c(FALSE, TRUE)) {
      got <- msg_of(f, tbl_gpu(df, lazy = lazy))
      expect_match(got, "NAs introduced by coercion|nm warned")
      expect_false(grepl("restarting interrupted promise", got, fixed = TRUE))
    }
  }
})

test_that("a classed warning raised while a probe reads a variable is not lost", {
  skip_if_no_gpu()
  if_any <- dplyr::if_any
  df <- w72_df()
  thr_value <- function() {
    rlang::warn("thr warned")
    1
  }
  pipes <- list(
    function(d) (function(s, thr) filter(s, if_any(c(x, k), ~ .x > thr)))(d, thr_value()),
    function(d) (function(s, thr) mutate(s, y = x * thr, across(c(x, k), ~ .x + 1)))(d, thr_value())
  )
  for (f in pipes) {
    want <- w72_run(function() f(df))
    expect_length(want$warnings, 1L)
    for (lazy in c(FALSE, TRUE)) {
      got <- w72_run(function() f(tbl_gpu(df, lazy = lazy)))
      msgs <- w72_msgs(got$warnings)
      expect_length(msgs, 1L)
      expect_true(all(endsWith(msgs, "thr warned")))
      expect_equal(w72_values(got$value), w72_values(want$value))
    }
  }
})
