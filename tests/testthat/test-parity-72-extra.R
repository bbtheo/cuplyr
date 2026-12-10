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
