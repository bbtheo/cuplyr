# F88: CPU fallbacks and plan breaks are two kinds of notice.
#
# - `cuplyr_cpu_fallback`: data went to the host and (part of) the verb ran in
#   R. Governed by `options(cuplyr.fallback = "silent" | "warn" | "error")`
#   ("warning" is an alias of "warn"). Fields: verb, expr, reason, rows, cols,
#   bytes. The warning is `cuplyr_warning_cpu_fallback`, the error
#   `cuplyr_error_fallback`.
# - `cuplyr_plan_break`: a lazy plan computed early, on the GPU. Governed by
#   `options(cuplyr.plan_break = "silent" | "warn")` ("warning" alias), never
#   an error. Fields: verb, expr, reason, steps. Warning class
#   `cuplyr_warning_plan_break`.
# - An invalid option value warns once per session and value
#   (`cuplyr_warning_invalid_option`) and the default is used.
# - The default stays silent for both.

f88_df <- function(n) {
  i <- seq_len(n)
  tibble::tibble(x = i / n, y = rev(i) / n, z = (i %% 7) * 1.5)
}

f88_of_class <- function(conds, class) {
  Filter(function(c) inherits(c, class), conds)
}

# Two pending lazy steps (filter + mutate) on the small table
f88_lazy2 <- function() {
  tbl_gpu(f88_small, lazy = TRUE) |> filter(x > 1) |> mutate(w = x + 1)
}

f88_break <- function(...) capture_notices(f88_lazy2() |> summarise(s = sum(i + 1L)) |> collect(), ...)
f88_fall_back <- function(...) run_notices(function(t) mutate(t, w = qnorm(x / 10)), f88_small, ...)

# ---------------------------------------------------------------------------
# (1) a plan break is not a CPU fallback

test_that("F88: cuplyr.fallback = 'error' never fires for a lazy summarise that stays on the GPU", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error", cuplyr.plan_break = NULL)
  expect_same_as_dplyr_lazy(f88_small, function(d) d |> filter(x > 1) |> summarise(m = mean(x * y)))
  expect_same_as_dplyr_lazy(f88_small, function(d) {
    d |> filter(x > 1) |> group_by(g) |> summarise(m = mean(x * y), s = sum(cumsum(x)))
  })

  got <- f88_break(fallback = "error")
  expect_length(got$cpu, 0L)
  expect_length(got$pb, 1L)
  expect_length(got$warns, 0L)
  pb <- got$pb[[1L]]
  expect_identical(pb$verb, "summarise")
  expect_equal(pb$steps, 2)
  expect_true(is.character(pb$reason) && nzchar(pb$reason))
  expect_match(conditionMessage(pb), "integer sum()", fixed = TRUE)
  expect_match(conditionMessage(pb), "summarise()", fixed = TRUE)
  expect_match(conditionMessage(pb), "2 pending step")
  expect_no_match(conditionMessage(pb), "fell back|CPU evaluation")
})

# Calls that compute the pending plan, with the verb and a text of the notice
f88_plan_breaks <- list(
  list(f = function(t) t |> summarise(s = sum(i + 1L)), verb = "summarise", text = "integer sum()"),
  list(f = function(t) t |> summarise(s = mean(i * sum(i))), verb = "summarise", text = "mean(i * sum(i))"),
  list(f = function(t) t |> summarise(m = max(i)), verb = "summarise", text = "max"),
  list(f = function(t) t |> group_by(g) |> summarise(s = sum(i + 1L)), verb = "summarise", text = NULL),
  list(f = function(t) t |> summarise(), verb = "summarise", text = NULL),
  list(f = function(t) t |> select(-everything()), verb = "select", text = NULL),
  list(f = function(t) t |> transmute(), verb = "transmute", text = NULL),
  list(f = function(t) t |> reframe(s = sum(i), q = quantile(x, c(0.25, 0.75))),
       verb = "reframe", text = "sum")
)

test_that("F88: cuplyr.fallback = 'warn' reports no plan break as a CPU fallback", {
  skip_if_no_gpu()
  for (k in seq_along(f88_plan_breaks)) {
    got <- capture_notices(f88_plan_breaks[[k]]$f(f88_lazy2()) |> collect(), fallback = "warn")
    expect_length(got$warns, 0L)
    expect_length(got$cpu, 0L)
    expect_gte(length(got$pb), 1L)
    for (pb in got$pb) {
      expect_equal(pb$steps, 2, info = k)
      expect_true(is.character(pb$verb) && nzchar(pb$verb), info = k)
      expect_true(is.character(pb$reason) && nzchar(pb$reason), info = k)
    }
  }
})

test_that("F88: every plan-break site warns under cuplyr.plan_break = 'warn', with the verb", {
  skip_if_no_gpu()
  for (k in seq_along(f88_plan_breaks)) {
    cs <- f88_plan_breaks[[k]]
    got <- capture_notices(cs$f(f88_lazy2()) |> collect(), fallback = "error", plan_break = "warn")
    expect_length(got$warns, 1L)
    w <- got$warns[[1L]]
    expect_s3_class(w, "cuplyr_warning_plan_break")
    expect_false(inherits(w, "cuplyr_cpu_fallback"))
    expect_identical(w$verb, cs$verb, info = k)
    expect_equal(w$steps, 2, info = k)
    expect_match(conditionMessage(w), paste0(cs$verb, "()"), fixed = TRUE, info = k)
    expect_match(conditionMessage(w), "2 pending step", info = k)
    if (!is.null(cs$text)) {
      expect_match(conditionMessage(w), cs$text, fixed = TRUE, info = k)
    }
    expect_no_match(conditionMessage(w), "fell back|CPU evaluation", info = k)
  }
})

test_that("F88: an eager table has no plan break and no fallback on those calls", {
  skip_if_no_gpu()
  got <- capture_notices({
    t <- tbl_gpu(f88_small)
    list(
      summarise(t, m = mean(x * y)) |> collect(),
      summarise(t, s = sum(cumsum(x))) |> collect(),
      summarise(t, m = max(i)) |> collect(),
      select(t, -everything()) |> collect()
    )
  }, fallback = "error", plan_break = "warn")
  expect_length(got$pb, 0L)
  expect_length(got$cpu, 0L)
  expect_length(got$warns, 0L)
})

test_that("F88: a plan break inside summarise(cur_group_id()) keeps the call on the GPU", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error", cuplyr.plan_break = NULL)
  pipeline <- function(d) {
    d |> filter(x > 1) |> group_by(g) |> summarise(id = dplyr::cur_group_id(), m = mean(x * y))
  }
  expect_dplyr_both(f88_small, pipeline)
  expect_length(run_notices(pipeline, f88_small, lazy = TRUE, fallback = "error")$cpu, 0L)
})

# ---------------------------------------------------------------------------
# (2) CPU-fallback content: verb, expression, reason, size

test_that("F88: an eager CPU fallback names the expression, the reason and the size", {
  skip_if_no_gpu()
  df <- f88_df(1000L)
  f <- function(t) mutate(t, a = x + 1, w = qnorm(x / 10))
  got <- run_notices(f, df, fallback = "warn")
  expect_equal(got$value, f(df))

  expect_length(got$cpu, 1L)
  expect_length(got$warns, 1L)
  w <- got$warns[[1L]]
  expect_s3_class(w, "cuplyr_warning_cpu_fallback")
  expect_false(inherits(w, "cuplyr_cpu_fallback"))
  for (cpu in list(got$cpu[[1L]], w)) {
    f88_expect_cpu_fields(cpu)
    expect_identical(cpu$verb, "mutate")
    expect_identical(cpu$expr, "qnorm(x / 10)")
    expect_match(cpu$reason, "qnorm()", fixed = TRUE)
    expect_equal(cpu$rows, 1000)
    expect_equal(cpu$cols, 3)
    expect_gte(cpu$bytes, 24000)
    expect_lte(cpu$bytes, 30000)
  }
  msg <- conditionMessage(w)
  expect_match(msg, "cuplyr: mutate() fell back to CPU evaluation for: qnorm(x / 10)", fixed = TRUE)
  expect_match(msg, "qnorm()", fixed = TRUE)
  expect_match(msg, "1,000 rows x 3 cols (about ", fixed = TRUE)
  expect_match(msg, "\\(about [0-9.]+ [kMG]?B\\) to run on the CPU")
})

test_that("F88: a lazy CPU fallback reports the size of the computed table", {
  skip_if_no_gpu()
  df <- f88_df(1000L)
  f <- function(t) t |> filter(x > 0.5) |> mutate(w = qnorm(x / 10))
  got <- run_notices(f, df, lazy = TRUE, fallback = "warn", plan_break = "warn")
  expect_equal(got$value, f(df))
  expect_length(got$cpu, 1L)
  cpu <- got$cpu[[1L]]
  f88_expect_cpu_fields(cpu)
  expect_identical(cpu$verb, "mutate")
  expect_equal(cpu$rows, 500)
  expect_equal(cpu$cols, 3)
  expect_gte(cpu$bytes, 12000)
  expect_lte(cpu$bytes, 15000)
  w <- f88_of_class(got$warns, "cuplyr_warning_cpu_fallback")
  expect_length(w, 1L)
  expect_match(conditionMessage(w[[1L]]), "500 rows x 3 cols", fixed = TRUE)
})

test_that("F88: filter(), summarise() and arrange() name the unsupported function", {
  skip_if_no_gpu()
  df <- f88_df(200L)
  cases <- list(
    list(f = function(t) filter(t, qnorm(x / 10) < -1.5), verb = "filter",
         expr = "qnorm(x / 10) < -1.5"),
    list(f = function(t) summarise(t, s = sum(qnorm(x / 10))), verb = "summarise",
         expr = "sum(qnorm(x / 10))"),
    list(f = function(t) arrange(t, qnorm(z / 20)), verb = "arrange",
         expr = "qnorm(z / 20)")
  )
  for (cs in cases) {
    cpu <- f88_expect_blamed(cs$f, cs$expr, "qnorm()", df = df, verb = cs$verb)
    expect_equal(cpu$rows, 200)
    expect_equal(cpu$cols, 3)
    for (lazy in c(FALSE, TRUE)) {
      got <- run_notices(cs$f, df, lazy, fallback = "warn")
      w <- f88_of_class(got$warns, "cuplyr_warning_cpu_fallback")
      expect_length(w, 1L)
      expect_match(conditionMessage(w[[1L]]),
                   paste0(cs$verb, "() fell back to CPU evaluation for: ", cs$expr), fixed = TRUE)
    }
  }
})

test_that("F88: the reason names rowwise, a user's shadowing function and an unsupported type", {
  skip_if_no_gpu()
  f88_expect_blamed(function(t) mutate(rowwise(t), m = qnorm(x / 10)), NULL, "rowwise")

  mean <- function(x) 42
  f88_expect_blamed(function(t) summarise(t, m = mean(x)), "mean(x)", "`mean`")

  dd <- tibble::tibble(d = as.Date("2020-01-01") + 0:5, v = 1:6)
  cpu <- f88_expect_blamed(function(t) filter(t, d < 18265), "d < 18265", NULL,
                           not = "no GPU implementation", df = dd)
  expect_match(cpu$reason, "(?i)type|date", perl = TRUE)
})

test_that("F88: a selection that reads values is a CPU fallback with the table's size", {
  skip_if_no_gpu()
  df <- f88_df(1000L)
  f <- function(t) t |> filter(x > 0.5) |> select(where(~ mean(.x) > 0.7))
  got <- run_notices(f, df, lazy = TRUE, fallback = "warn", plan_break = "warn")
  expect_equal(got$value, f(df))
  expect_length(got$cpu, 1L)
  expect_length(got$pb, 0L)
  cpu <- got$cpu[[1L]]
  f88_expect_cpu_fields(cpu)
  expect_identical(cpu$verb, "select")
  expect_match(cpu$reason, "selection")
  expect_equal(cpu$rows, 500)
  expect_equal(cpu$cols, 3)

  # .by = <value predicate> names the user's verb
  got <- run_notices(function(t) mutate(t, n = dplyr::n(), .by = where(~ is.numeric(.x) && max(.x) > 9)), df)
  expect_length(got$cpu, 1L)
  expect_identical(got$cpu[[1L]]$verb, "mutate")
})

test_that("F88: a two-table fallback reports both tables' sizes", {
  skip_if_no_gpu()
  a <- tibble::tibble(x = c(1, 2, 3, 4), y = c(2, 3, 4, 5))
  b <- tibble::tibble(x = c(1, 3, 5), y = c(1, 4, 6), v = c(10, 20, 30))
  got <- capture_notices(
    left_join(tbl_gpu(a), tbl_gpu(b), by = dplyr::join_by(closest(x >= x), closest(y >= y))) |> collect()
  )
  expect_length(got$cpu, 1L)
  cpu <- got$cpu[[1L]]
  f88_expect_cpu_fields(cpu)
  expect_identical(cpu$verb, "left_join")
  expect_match(cpu$reason, "closest")
  expect_equal(cpu$rows, 7)
  expect_equal(cpu$cols, 5)
  expect_gte(cpu$bytes, 8 * (4 * 2 + 3 * 3))
})

test_that("F88: a rowwise two-table fallback reports both tables' sizes", {
  skip_if_no_gpu()
  a <- tibble::tibble(x = c(1, 2, 3, 4), y = c(2, 3, 4, 5))
  b <- tibble::tibble(x = c(1, 3, 5), y = c(1, 4, 6))
  expect_size <- function(expr, rows) {
    got <- capture_notices(collect(expr))
    expect_length(got$cpu, 1L)
    cpu <- got$cpu[[length(got$cpu)]]
    f88_expect_cpu_fields(cpu)
    expect_equal(cpu$rows, rows)
    expect_equal(cpu$cols, 4)
  }
  expect_size(union(rowwise(tbl_gpu(a)), tbl_gpu(b)), 7)
  expect_size(rows_update(rowwise(tbl_gpu(a)), tbl_gpu(b[1:2, ]), by = "x"), 6)
  # a lazy y counts after its pending steps
  expect_size(union(rowwise(tbl_gpu(a)), filter(tbl_gpu(b, lazy = TRUE), x > 1)), 6)
})

test_that("F88: every CPU fallback carries a real reason and a size", {
  skip_if_no_gpu()
  shadow_abs <- function(t) {
    abs <- function(x) x
    t |> mutate(a = abs(x))
  }
  pipelines <- list(
    function(t) t |> mutate(m = qnorm(x / 10)),
    function(t) t |> transmute(m = qnorm(x / 10)),
    function(t) t |> group_by(g) |> mutate(m = qnorm(x / 10)),
    function(t) t |> filter(qnorm(x / 10) > -2),
    function(t) t |> summarise(m = sum(qnorm(x / 10))),
    function(t) t |> group_by(g) |> summarise(m = sum(qnorm(x / 10))),
    function(t) t |> arrange(qnorm(x / 10)),
    function(t) t |> count(q = qnorm(x / 10)),
    function(t) t |> distinct(q = qnorm(x / 10)),
    function(t) t |> slice_min(qnorm(x / 10), n = 2),
    function(t) t |> reframe(q = range(qnorm(x / 10))),
    function(t) t |> rowwise() |> summarise(m = median(c(x, y))),
    shadow_abs
  )
  for (k in seq_along(pipelines)) {
    for (lazy in c(FALSE, TRUE)) {
      got <- run_notices(pipelines[[k]], f88_small, lazy)
      expect_gte(length(got$cpu), 1L)
      for (cpu in got$cpu) {
        f88_expect_cpu_fields(cpu)
        expect_equal(cpu$rows, 6, info = paste(k, lazy))
        expect_equal(cpu$cols, 4, info = paste(k, lazy))
      }
      expect_length(got$warns, 0L)
      expect_length(got$msgs, 0L)
    }
  }
})

test_that("F88: cuplyr.fallback = 'error' raises a classed error with the fields", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error", cuplyr.plan_break = NULL)
  err <- tryCatch(tbl_gpu(f88_df(100L)) |> mutate(w = qnorm(x / 10)), error = function(e) e)
  expect_s3_class(err, "cuplyr_error_fallback")
  f88_expect_cpu_fields(err)
  expect_identical(err$verb, "mutate")
  expect_identical(err$expr, "qnorm(x / 10)")
  expect_match(err$reason, "qnorm()", fixed = TRUE)
  expect_equal(err$rows, 100)
  expect_match(conditionMessage(err), "fell back to CPU evaluation for: qnorm(x / 10)", fixed = TRUE)
  expect_match(conditionMessage(err), "qnorm()", fixed = TRUE)
  expect_match(conditionMessage(err), "100 rows x 3 cols", fixed = TRUE)
})

# ---------------------------------------------------------------------------
# (3) option values

test_that("F88: cuplyr.fallback = 'warning' is an alias of 'warn'", {
  skip_if_no_gpu()
  got <- f88_fall_back(fallback = "warning")
  expect_length(got$warns, 1L)
  expect_s3_class(got$warns[[1L]], "cuplyr_warning_cpu_fallback")
})

test_that("F88: cuplyr.plan_break = 'warning' is an alias of 'warn'", {
  skip_if_no_gpu()
  got <- f88_break(plan_break = "warning")
  expect_length(got$warns, 1L)
  expect_s3_class(got$warns[[1L]], "cuplyr_warning_plan_break")
})

test_that("F88: an invalid cuplyr.fallback value warns once and is treated as silent", {
  skip_if_no_gpu()
  got <- f88_fall_back(fallback = "bogus-f88-a")
  expect_length(got$warns, 1L)
  invalid <- got$warns[[1L]]
  expect_s3_class(invalid, "cuplyr_warning_invalid_option")
  expect_identical(invalid$option, "cuplyr.fallback")
  for (text in c("cuplyr.fallback", "bogus-f88-a", "\"silent\"", "\"warn\"", "\"error\"")) {
    expect_match(conditionMessage(invalid), text, fixed = TRUE)
  }
  expect_length(got$cpu, 1L)

  # the same value again: no second warning
  got <- run_notices(function(t) filter(t, qnorm(x / 10) > -2), f88_small, fallback = "bogus-f88-a")
  expect_length(got$warns, 0L)
  expect_length(got$cpu, 1L)

  # another invalid value warns again
  got <- f88_fall_back(fallback = "bogus-f88-b")
  expect_length(got$warns, 1L)
  expect_s3_class(got$warns[[1L]], "cuplyr_warning_invalid_option")
})

test_that("F88: an invalid cuplyr.plan_break value ('error' included) warns once, never errors", {
  skip_if_no_gpu()
  got <- f88_break(plan_break = "error")
  expect_length(got$warns, 1L)
  invalid <- got$warns[[1L]]
  expect_s3_class(invalid, "cuplyr_warning_invalid_option")
  expect_identical(invalid$option, "cuplyr.plan_break")
  expect_match(conditionMessage(invalid), "cuplyr.plan_break", fixed = TRUE)
  expect_length(got$pb, 1L)
  expect_equal(nrow(got$value), 1L)

  expect_length(f88_break(plan_break = "error")$warns, 0L)

  got <- f88_break(plan_break = TRUE)
  expect_length(got$warns, 1L)
  expect_s3_class(got$warns[[1L]], "cuplyr_warning_invalid_option")
})

test_that("F88: the default stays silent for fallbacks and plan breaks, but both are signalled", {
  skip_if_no_gpu()
  notices <- list(f88_break(), f88_fall_back())
  for (got in notices) {
    expect_length(got$warns, 0L)
    expect_length(got$msgs, 0L)
  }
  expect_identical(lengths(notices[[1L]][c("cpu", "pb")]), c(cpu = 0L, pb = 1L))
  expect_identical(lengths(notices[[2L]][c("cpu", "pb")]), c(cpu = 1L, pb = 0L))
})

test_that("F88: an invalid-option warning survives an integer sum() overflow rerun", {
  held <- structure(class = c("cuplyr_warning_invalid_option", "warning", "condition"),
                    list(message = "invalid option", call = NULL))
  overflow_after <- function(w) {
    retry_on_sum_overflow(
      function() {
        warning(w)
        rlang::abort("overflow", class = "cuplyr_error_sum_overflow")
      },
      function() "rerun"
    )
  }
  expect_warning(res <- overflow_after(held), class = "cuplyr_warning_invalid_option")
  expect_identical(res, "rerun")
  # any other warning of the overflowing attempt is dropped
  expect_no_warning(overflow_after("noise"))
})

test_that("F88: the fallback options have a user-facing help page, vignette text and NEWS", {
  root <- testthat::test_path("..", "..")
  skip_if_not(file.exists(file.path(root, "DESCRIPTION")))
  text_of <- function(...) paste(readLines(file.path(root, ...)), collapse = "\n")
  rd <- text_of("man", "cuplyr-fallback.Rd")
  expect_no_match(rd, "\\keyword{internal}", fixed = TRUE)
  for (s in c("cuplyr.fallback", "cuplyr.plan_break", "cuplyr_cpu_fallback",
              "cuplyr_plan_break", "\"warning\"")) {
    expect_match(rd, s, fixed = TRUE, info = s)
  }
  expect_match(text_of("vignettes", "performance.Rmd"), "cuplyr.plan_break", fixed = TRUE)
  expect_match(text_of("NEWS.md"), "cuplyr.plan_break", fixed = TRUE)
})

# ---------------------------------------------------------------------------
# (4) the reason and expr name the cause: the dot that fell back, never a dot
# or function the GPU runs, never something from an earlier call

test_that("F88: summarise()/reframe() blame the dot that fell back, not a native reducer", {
  skip_if_no_gpu()
  native <- paste0("`", c("range", "quantile", "any", "sum", "sd"), "()`")
  f88_expect_blamed(function(t) reframe(t, q = range(qnorm(x / 10))), "range(qnorm(x / 10))",
                    "qnorm()", not = native)
  f88_expect_blamed(function(t) summarise(t, q = quantile(x, 0.9), s = sum(qnorm(x / 10))),
                    "sum(qnorm(x / 10))", "qnorm()", not = native)
  f88_expect_blamed(function(t) summarise(t, a = any(x > 3), s = sd(qnorm(x / 10))),
                    "sd(qnorm(x / 10))", "qnorm()", not = native)
})

test_that("F88: a native dot before the failing one, or a native reducer around it, is not blamed", {
  skip_if_no_gpu()
  cases <- list(
    list(f = function(t) mutate(t, a = x + 1, b = qnorm(x / 10)), expr = "qnorm(x / 10)"),
    list(f = function(t) mutate(t, a = abs(x), b = abs(qnorm(x / 10))), expr = "abs(qnorm(x / 10))"),
    list(f = function(t) transmute(t, a = x + 1, b = qnorm(x / 10)), expr = "qnorm(x / 10)"),
    list(f = function(t) filter(t, x > 1, qnorm(x / 10) > -2), expr = "qnorm(x / 10) > -2"),
    list(f = function(t) summarise(t, a = mean(x), s = sum(qnorm(x / 10)), b = max(y)),
         expr = "sum(qnorm(x / 10))"),
    list(f = function(t) group_by(t, g) |> summarise(a = mean(x), s = sd(qnorm(x / 10))),
         expr = "sd(qnorm(x / 10))"),
    list(f = function(t) reframe(t, a = range(x), b = quantile(qnorm(x / 10), c(0.25, 0.5))),
         expr = "quantile(qnorm(x / 10), c(0.25, 0.5))"),
    list(f = function(t) arrange(t, y, qnorm(x / 10)), expr = "qnorm(x / 10)"),
    list(f = function(t) mutate(t, z = cumsum(qnorm(x / 10))), expr = "cumsum(qnorm(x / 10))"),
    # a column an earlier dot made
    list(f = function(t) mutate(t, a = x + 1, b = qnorm(a / 10)), expr = "qnorm(a / 10)")
  )
  for (cs in cases) {
    f88_expect_blamed(cs$f, cs$expr, f88_no_qnorm)
  }
})

test_that("F88: a native reducer in a form the GPU does not take is not called unimplemented", {
  skip_if_no_gpu()
  f88_expect_blamed(function(t) summarise(t, q = quantile(x, 0.5, type = 3)),
                    "quantile(x, 0.5, type = 3)", NULL, not = "no GPU implementation")
  f88_expect_blamed(function(t) reframe(t, q = quantile(x, c(0.25, 0.5), type = 3)),
                    "quantile(x, c(0.25, 0.5), type = 3)", NULL, not = "no GPU implementation")
  f88_expect_blamed(function(t) mutate(t, a = sum(x, y)), "sum(x, y)",
                    "`sum()` runs on the GPU, but not in this form")
  # a reducer that is not native is named, and only its own dot is blamed
  f88_expect_blamed(function(t) summarise(t, a = mean(x), r = cor(x, y), m = max(y)), "cor(x, y)",
                    "`cor()` has no GPU implementation.")
})

test_that("F88: summarise() names the type of a computed argument, and of a bare one next to it", {
  skip_if_no_gpu()
  dd <- tibble::tibble(a = c(1, 2, 3), i = 1:3, d = as.Date("2020-01-01") + 0:2)
  f88_expect_blamed(function(t) summarise(t, n = sum(d < 18265)), "sum(d < 18265)", "TIMESTAMP_DAYS", df = dd)
  f88_expect_blamed(function(t) summarise(t, m = mean(i), s = sd(d)), "sd(d)", "TIMESTAMP_DAYS", df = dd)
  # a computed dot first does not hide the bare dot's own reason
  f88_expect_blamed(function(t) summarise(t, m = mean(a + 1), s = sd(d)), "sd(d)",
                    "`sd()` of a TIMESTAMP_DAYS column", df = dd)
})

test_that("F88: across() names the function in .fns that has no GPU form", {
  skip_if_no_gpu()
  for (f in list(
    function(t) mutate(t, across(c(x, y), qnorm)),
    function(t) mutate(t, across(c(x, y), ~ qnorm(.x / 10))),
    function(t) mutate(t, across(c(x, y), list(a = abs, b = \(v) qnorm(v / 10)))),
    function(t) summarise(t, across(c(x, y), ~ sum(qnorm(.x / 10))))
  )) {
    f88_expect_blamed(f, NULL, f88_no_qnorm)
  }
})

test_that("F88: the decision that sends a dot to the CPU names it, for every verb and shape", {
  skip_if_no_gpu()
  cases <- list(
    list(f = function(t) filter(t, x > 0, if_any(c(x, y), ~ qnorm(.x / 10) > -2)),
         expr = "if_any(c(x, y), ~ qnorm(.x / 10) > -2)", reason = f88_no_qnorm),
    list(f = function(t) transmute(t, across(c(x, y), qnorm)),
         expr = "across(c(x, y), qnorm)", reason = f88_no_qnorm),
    list(f = function(t) mutate(t, a = x + 1:6), expr = "x + 1:6", reason = "vector constant"),
    # (dplyr:: as dplyr is not attached under tools/test-file, and dplyr's rerun
    # evaluates these by name)
    list(f = function(t) mutate(t, z = dplyr::across(c(x, y), abs)), expr = "dplyr::across(c(x, y), abs)",
         reason = "named `across()`"),
    list(f = function(t) mutate(t, n = nrow(dplyr::pick(x, y))), expr = "nrow(dplyr::pick(x, y))",
         reason = "`pick()`"),
    list(f = function(t) reframe(t, c = cor(x, y)), expr = "cor(x, y)", reason = "`cor()`"),
    list(f = function(t) reframe(t, t = range(x), range(y)), expr = "range(y)", reason = "unnamed"),
    list(f = function(t) summarise(t, n = n_distinct(x, y)), expr = "n_distinct(x, y)",
         reason = "`n_distinct()` is not on the GPU with these arguments."),
    list(f = function(t) mutate(rowwise(t), a = x + runif(1)), expr = "x + runif(1)",
         reason = "rowwise table: a call that reads no column"),
    list(f = function(t) count(t, q = qnorm(x / 10)), expr = "qnorm(x / 10)", reason = f88_no_qnorm),
    list(f = function(t) slice_max(t, qnorm(x / 10), n = 2), expr = "qnorm(x / 10)", reason = f88_no_qnorm)
  )
  for (cs in cases) {
    f88_expect_blamed(cs$f, cs$expr, cs$reason)
  }
  # a whole-call fallback names no dot
  f88_expect_blamed(function(t) summarise(t, x = max(x), m = mean(x)), NA_character_, "in sequence")
})

test_that("F88: an eager mutate() rerun after an integer sum() overflow says so", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.exec_mode = "eager")  # about the eager path
  d <- tibble::tibble(i = c(.Machine$integer.max, 1L))
  f88_expect_blamed(function(t) mutate(t, s = sum(i)), NULL, "overflow", df = d, modes = FALSE)
})

test_that("F88: a reason never comes from an earlier call, even when an environment value changed", {
  skip_if_no_gpu()
  nd <- tibble::tibble(d = c(18000, 18300), s = c("a", "b"))
  dd <- tibble::tibble(d = as.Date("2020-01-01") + 0:5)
  # (every call is written in this one environment, as at top level, so the
  # quosures share it)
  one <- function(x) {
    got <- capture_notices(collect(x))
    expect_length(got$cpu, 1L)
    got$cpu[[1L]]
  }
  v <- 18265
  a <- one(tbl_gpu(nd) |> filter(d < v, s < 5))
  b <- one(tbl_gpu(nd) |> mutate(a = d < v, b = s < 5))
  expect_identical(one(tbl_gpu(dd) |> filter(d < 18265))$expr, "d < 18265")
  v <- as.Date("2020-01-01")
  c <- one(tbl_gpu(nd) |> filter(d < v))
  expect_identical(c$expr, "d < v")
  expect_match(c$reason, "TIMESTAMP_DAYS")
  m <- one(tbl_gpu(nd) |> mutate(p = d < v))
  expect_identical(m$expr, "d < v")
  expect_match(m$reason, "TIMESTAMP_DAYS")
  v <- 18265
  d <- one(tbl_gpu(nd) |> filter(d < v, s < 5))
  e <- one(tbl_gpu(nd) |> mutate(a = d < v, b = s < 5))
  expect_identical(a$expr, "s < 5")
  expect_identical(b$expr, "s < 5")
  expect_identical(d$expr, a$expr)
  expect_identical(d$reason, a$reason)
  expect_identical(e$expr, b$expr)
  expect_identical(e$reason, b$reason)
  expect_no_match(d$reason, "TIMESTAMP|Date")
  expect_no_match(e$reason, "TIMESTAMP|Date")
  for (f in list(
    function(t) mutate(t, p = d < v, q = qnorm(d / 1e5)),
    function(t) filter(t, d < v, qnorm(d / 1e5) > -10),
    function(t) summarise(t, p = sum(d < v), q = sum(qnorm(d / 1e5)))
  )) {
    cpu <- f88_expect_blamed(f, NULL, f88_no_qnorm, df = nd)
    expect_match(cpu$expr, "qnorm(d / 1e+05)", fixed = TRUE)
  }
  # nothing is left once the verb returns
  expect_null(fallback_reasons$cur)
})

test_that("F88: a notice keeps nothing of the caller's environment alive", {
  skip_if_no_gpu()
  freed <- new.env()
  freed$done <- FALSE
  f <- function() {
    marker <- new.env()
    reg.finalizer(marker, function(e) freed$done <- TRUE)
    g <- tbl_gpu(tibble::tibble(d = as.Date("2020-01-01") + 0:9, s = letters[1:10]))
    a <- nrow(collect(filter(g, d < 18265)))
    b <- nrow(collect(filter(g, s < 5)))
    c <- nrow(collect(summarise(g, m = sum(qnorm(as.numeric(d) / 1e5)))))
    a + b + c
  }
  capture_notices(f())
  gc()
  gc()
  expect_true(freed$done)
})

test_that("F88: a rowwise fallback names the function with no GPU form, not a head the rewrite runs natively", {
  skip_if_no_gpu()
  for (f in list(
    function(t) rowwise(t) |> mutate(m = qnorm(x / 10)),
    function(t) rowwise(t) |> transmute(m = qnorm(x / 10)),
    function(t) rowwise(t) |> filter(qnorm(x / 10) > -2),
    function(t) rowwise(t) |> summarise(m = qnorm(x / 10))
  )) {
    f88_expect_blamed(f, NULL, f88_no_qnorm, not = "CPU fallback was requested")
  }
  cases <- list(
    list(f = function(t) mutate(rowwise(t), p = prod(c(x, y)), z = qnorm(x / 10)), expr = "qnorm(x / 10)"),
    list(f = function(t) mutate(rowwise(t), l = length(c(x, y)), z = qnorm(x / 10)), expr = "qnorm(x / 10)"),
    list(f = function(t) filter(rowwise(t), prod(c(x, y)) > 10, qnorm(x / 10) > -2),
         expr = "qnorm(x / 10) > -2"),
    list(f = function(t) summarise(rowwise(t), p = prod(c(x, y)), z = qnorm(x / 10)), expr = "qnorm(x / 10)")
  )
  for (cs in cases) {
    f88_expect_blamed(cs$f, cs$expr, c("rowwise", "qnorm()"), not = c("`prod()`", "`length()`"))
  }
  f88_expect_native(function(t) mutate(rowwise(t), p = prod(c(x, y))))
  f88_expect_native(function(t) mutate(rowwise(t), l = length(c(x, y))))
  f88_expect_native(function(t) filter(rowwise(t), prod(c(x, y)) > 10))
})

test_that("F88: an error inside the native rowwise attempt stays visible in the notice", {
  skip_if_no_gpu()
  local_mocked_bindings(mutate_run = function(...) stop("native rowwise boom"))
  f88_expect_blamed(function(t) mutate(rowwise(t), z = x + y), NULL,
                    "rowwise table: the native rowwise attempt failed: native rowwise boom")
})

test_that("F88: a column-free call folded inside a formula is not blamed", {
  skip_if_no_gpu()
  k <- 1
  f88_expect_blamed(
    function(t) mutate(t, a = dplyr::case_when(x > 2 ~ log1p(k), .default = 0), b = qnorm(x / 10)),
    "qnorm(x / 10)", "qnorm()", not = "log1p"
  )
  f88_expect_blamed(function(t) mutate(t, across(c(x, y), ~ .x * log1p(k)), b = qnorm(x / 10)),
                    "qnorm(x / 10)", "qnorm()", not = "log1p")
  f88_expect_blamed(
    function(t) filter(t, dplyr::case_when(x > 2 ~ log1p(k) > 0, .default = FALSE), qnorm(x / 10) > -2),
    "qnorm(x / 10) > -2", "qnorm()", not = "log1p"
  )
  f88_expect_native(function(t) mutate(t, a = dplyr::case_when(x > 2 ~ log1p(k), .default = 0)))
  f88_expect_native(function(t) mutate(t, across(c(x, y), ~ .x * log1p(k))))
  f88_expect_native(function(t) filter(t, dplyr::case_when(x > 2 ~ log1p(k) > 0, .default = FALSE)))
})

test_that("F88: one dot with no cause found keeps the caller's own reason", {
  skip_if_no_gpu()
  f88_expect_blamed(function(t) arrange(t, x + y), "x + y", NULL, not = "cannot translate")
})

test_that("F88: the reason of a notice has no attributes left over", {
  skip_if_no_gpu()
  for (f in list(
    function(t) mutate(t, b = qnorm(x / 10)),
    function(t) summarise(t, s = sum(qnorm(x / 10)))
  )) {
    expect_null(attributes(run_notices(f)$cpu[[1L]]$reason))
  }
})

test_that("F88: a vctrs notice puts its description in the reason, with no expression", {
  skip_if_no_gpu()
  got <- capture_notices(vctrs::vec_proxy_equal(tbl_gpu(f88_xyg)))
  expect_length(got$cpu, 1L)
  expect_identical(got$cpu[[1L]]$expr, NA_character_)
  expect_match(got$cpu[[1L]]$reason, "vec_proxy_equal() of a tbl_gpu: ", fixed = TRUE)
})

test_that("F88: a probe leaves the pending cause alone, and a new dot drops it", {
  prev <- fallback_reasons_open()
  on.exit(fallback_reasons_close(prev), add = TRUE)
  fallback_cause("cause of dot 1")
  fallback_probe(fallback_cause_take())
  fallback_probe(ir_parse_quo(rlang::quo(qnorm(x)), list(names = "x", types = "FLOAT64")))
  expect_identical(fallback_cause_take(), "cause of dot 1")
  fallback_probe(ir_parse_quo(rlang::quo(qnorm(x)), list(names = "x", types = "FLOAT64")))
  expect_null(fallback_cause_take())
  fallback_cause("stale")
  fallback_dot_begin()
  expect_null(fallback_cause_take())
})

test_that("F88: a dot's own cause survives an across()/if_all() probe of a later dot", {
  skip_if_no_gpu()
  pipelines <- list(
    # the if_all() piece is test-parsed to type it (check_across_predicate_piece())
    function(t) {
      transmute(t, p = as.difftime(2, units = "hours"),
                a = dplyr::if_all(c(x, y), ~ qnorm(.x / 10) > -2), p = NULL)
    },
    function(t) {
      mutate(t, p = as.difftime(2, units = "hours"),
             a = dplyr::if_any(c(x, y), ~ qnorm(.x / 10) > -2), p = NULL)
    },
    # the across() output before a later if_any() is test-parsed to type it
    # (across_infer_output()), then the if_any() piece too
    function(t) {
      mutate(t, p = as.difftime(2, units = "hours"),
             dplyr::across(c(x, y), ~ qnorm(.x / 10), .names = "q_{.col}"),
             a = dplyr::if_any(c(x, y), ~ .x > 2), p = NULL)
    }
  )
  for (f in pipelines) {
    f88_expect_blamed(f, 'as.difftime(2, units = "hours")', "unsupported type", not = "qnorm")
  }
})

# ---------------------------------------------------------------------------
# (5) "`f()` has no GPU implementation" is said only of a head with no GPU handler

# Function names a "`f()` has no GPU implementation" reason names
f88_no_gpu_names <- function(reason) {
  m <- regmatches(reason, gregexpr("`[^`]+\\(\\)` has no GPU implementation", reason))[[1L]]
  sub("^`([^`]+)\\(\\)`.*$", "\\1", m)
}

# Heads cuplyr runs on the GPU somewhere (IR registry, summarise reducers,
# syntax and sort helpers): never "no GPU implementation"
f88_gpu_heads <- function() {
  c(names(ir_call_registry), agg_functions, "range", "desc", "$", "[[", "(", "~",
    "c", "cur_group_id", "if_any", "if_all", "across", "pick")
}

test_that("F88: `f()` has no GPU implementation is said only of a head with no GPU handler", {
  heads <- c(setdiff(names(ir_call_registry), ir_internal_ops), ir_pre_registry_fns,
             agg_functions, "range", "desc", "$", "[[", "(", "~", "-", "c",
             "cur_group_id", "if_any", "if_all", "across", "pick", "ceiling")
  for (h in heads) {
    expect_no_match(fallback_no_gpu_text(h), "has no GPU implementation", fixed = TRUE, info = h)
  }
  expect_identical(fallback_no_gpu_text("sqrt", "my shape."), "my shape.")
  for (h in c("qnorm", "cor", "weighted.mean", "pmin", "rw_agg_f64")) {
    expect_identical(fallback_no_gpu_text(h, "my shape."), sprintf("`%s()` has no GPU implementation.", h))
  }
})

test_that("F88: no reason says a function with a GPU handler has no GPU implementation", {
  skip_if_no_gpu()
  pipelines <- list(
    function(t) summarise(t, r = max(x) / sum(y)),
    function(t) summarise(t, r = abs(mean(x) - median(y))),
    function(t) group_by(t, g) |> summarise(r = log(sum(x)), q = qnorm(mean(x) / 10)),
    function(t) mutate(t, a = round(x / 3, 1), b = qnorm(x / 10)),
    function(t) mutate(t, a = dplyr::if_else(x > 2, sqrt(x), 0), b = pnorm(x)),
    function(t) filter(t, abs(x - y) < 2, qnorm(x / 10) > -2),
    function(t) arrange(t, abs(x - 3)),
    function(t) arrange(t, desc(round(x / 2))),
    function(t) arrange(t, desc(x + y)),
    function(t) arrange(t, .data$x + 1),
    function(t) arrange(t, desc(-x)),
    function(t) arrange(t, .data[["x"]] * 2),
    function(t) transmute(t, a = cumsum(x), b = qnorm(x / 10)),
    function(t) reframe(t, r = range(x) * 2),
    function(t) rowwise(t) |> mutate(m = max(c(x, y)) + qnorm(x / 10)),
    function(t) group_by(t, g) |> mutate(m = mean(x), z = qnorm(m / 10))
  )
  for (f in pipelines) {
    for (lazy in c(FALSE, TRUE)) {
      got <- run_notices(f, lazy = lazy)
      expect_equal(f88_flat(got$value), f88_flat(f(f88_xyg)))
      for (cpu in got$cpu) {
        f88_expect_cpu_fields(cpu)
        expect_length(intersect(f88_no_gpu_names(cpu$reason), f88_gpu_heads()), 0L)
      }
    }
  }
  f88_expect_native(function(t) arrange(t, desc(x), y))
})

test_that("F88: a window around a reducer, a column beside one and an unknown reducer get their reasons", {
  skip_if_no_gpu()
  # (arithmetic around reducers runs on the GPU since #22: what stays with dplyr is a
  # function of the group's rows around one, such as lag())
  around <- list(
    list(f = function(t) summarise(t, r = dplyr::lag(max(x))), expr = "dplyr::lag(max(x))"),
    list(f = function(t) summarise(t, m = cumsum(mean(x))), expr = "cumsum(mean(x))"),
    list(f = function(t) summarise(t, m = dplyr::lead(mean(x), 1)), expr = "dplyr::lead(mean(x), 1)"),
    list(f = function(t) summarise(t, r = cumsum(sum(x > 2))), expr = "cumsum(sum(x > 2))"),
    list(f = function(t) summarise(t, r = dplyr::lead(dplyr::first(x), 2)),
         expr = "dplyr::lead(dplyr::first(x), 2)"),
    list(f = function(t) group_by(t, g) |> summarise(id = dplyr::cur_group_id(), r = dplyr::lag(mean(x))),
         expr = "dplyr::lag(mean(x))")
  )
  for (cs in around) {
    f88_expect_blamed(cs$f, cs$expr, "a function of the group's rows around a reducer")
  }
  f88_expect_native(function(t) mutate(t, r = x - y, s = sqrt(x), u = round(x, 1)))
  f88_expect_native(function(t) summarise(t, a = max(x), b = min(x), m = mean(x)))
  # a column beside a reducer is no arithmetic around it (dplyr's "must be size 1"):
  # summarise()'s own rule (summarise_shape_reason())
  for (lazy in c(FALSE, TRUE)) {
    got <- capture_notices(tryCatch(
      collect(summarise(group_by(tbl_gpu(f88_xyg, lazy = lazy), g), r = mean(x) + x)),
      error = function(e) NULL
    ))
    expect_length(got$cpu, 1L)
    expect_identical(got$cpu[[1L]]$expr, "mean(x) + x")
    expect_match(got$cpu[[1L]]$reason, "not a `+()` call around reducers in this form", fixed = TRUE)
  }
  expect_identical(run_notices(function(t) summarise(t, r = cor(x, y)))$cpu[[1L]]$reason,
                   "`cor()` has no GPU implementation.")
  # cur_group_id() inside a larger expression is summarise()'s rule, not "per-group data"
  f88_expect_blamed(function(t) group_by(t, g) |> summarise(id = dplyr::cur_group_id() * 2, m = mean(x)),
                    "dplyr::cur_group_id() * 2", "only as a whole expression")
})

test_that("F88: a grouped summarise() with cur_group_id() blames the dot that fell back", {
  skip_if_no_gpu()
  for (f in list(
    function(t) group_by(t, g) |> summarise(id = dplyr::cur_group_id(), m = mean(qnorm(x / 10))),
    function(t) summarise(t, id = dplyr::cur_group_id(), m = mean(qnorm(x / 10)), .by = g)
  )) {
    cpu <- f88_expect_blamed(f, "mean(qnorm(x / 10))", f88_no_qnorm, not = "cur_group_id")
    expect_identical(cpu$reason, f88_no_qnorm)
  }
  f88_expect_native(function(t) group_by(t, g) |> summarise(id = dplyr::cur_group_id(), m = mean(x / 10)))
})

test_that("F88: count(), tally() and add_count() report a `wt` fallback as theirs", {
  skip_if_no_gpu()
  cases <- list(
    count = function(t) count(t, g, wt = qnorm(x / 10)),
    tally = function(t) tally(t, wt = qnorm(x / 10)),
    add_count = function(t) add_count(t, g, wt = qnorm(x / 10))
  )
  for (verb in names(cases)) {
    cpu <- f88_expect_blamed(cases[[verb]], "qnorm(x / 10)", f88_no_qnorm, verb = verb)
    expect_identical(cpu$reason, f88_no_qnorm)
  }
  # the relabel is scoped to the call
  f88_expect_blamed(function(t) summarise(count(t, g, wt = x), m = mean(qnorm(n / 20))), NULL, "qnorm()",
                    verb = "summarise")
  expect_null(fallback_reasons$as)
})

test_that("F88: reframe() and pick() reasons are true where they are said", {
  skip_if_no_gpu()
  k <- 2
  f88_expect_blamed(function(t) reframe(t, r = sum(log1p(k))), NULL, "reads no column",
                    not = "no GPU implementation")
  f88_expect_blamed(function(t) summarise(t, k = nrow(dplyr::pick(x))), NULL,
                    "the whole table when ungrouped")
})

test_that("F88: an impure-call reason names the call once, as a sentence", {
  skip_if_no_gpu()
  cpu <- f88_expect_blamed(function(t) group_by(t, g) |> mutate(m = mean(x), z = besselI(m / 10, 1)),
                           "besselI(m / 10, 1)", NULL)
  expect_identical(cpu$reason,
                   "`besselI(m/10, 1)` is not known to be pure, and dplyr evaluates it once per group.")
})

test_that("the reason names the call that decides, not the shape around it", {
  skip_if_no_gpu()
  col <- "x"
  add_one <- function(v) v + 1
  flag <- TRUE
  f88_expect_blamed(function(t) dplyr::reframe(t, q = quantile(.data[[col]], c(0.25, 0.75))), NULL,
                    "`[[()` is not among the functions a reframe() argument calls on the GPU.")
  f88_expect_blamed(
    function(t) dplyr::distinct(t, dplyr::across(c(x, y), \(v) add_one(v)), m = max(y, na.rm = TRUE)), NULL,
    "`add_one(v)` is not known to be pure, and dplyr evaluates it exactly once."
  )
  f88_expect_blamed(function(t) dplyr::mutate(t, h = grepl("a", g, fixed = get("flag") & flag)), NULL,
                    "a call that reaches the data mask by name")
})
