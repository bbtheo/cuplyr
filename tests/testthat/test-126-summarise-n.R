# #126: summarise_simple_plan() takes a bare `n()` dot next to the `fn(<column>)`
# dots, so `summarise(m = mean(x), n = n())` skips the general steps. It must
# build what those steps build, and fall to them for any other `n` call.

plan_schema <- list(names = c("g", "x", "s"), types = c(g = "INT32", x = "FLOAT64", s = "STRING"))

test_that("a plan with n() has the aggregations parse_aggregations() makes", {
  for (dots in list(
    rlang::quos(n = n()),
    rlang::quos(m = mean(x), n = n()),
    rlang::quos(n = n(), m = mean(x), k = n()),
    rlang::quos(total = sum(x), cnt = n(), hi = max(g))
  )) {
    plan <- summarise_simple_plan(dots, plan_schema)
    expect_false(is.null(plan))
    expect_true(plan$parseable)
    expect_identical(plan$aggregations, parse_aggregations(plan_schema, dots))
  }
})

test_that("any other n call is not plain: the general steps keep it", {
  not_plain <- list(
    rlang::quos(n = dplyr::n()),
    rlang::quos(n = n(na.rm = TRUE)),
    rlang::quos(n = n(x)),
    rlang::quos(n = n(), m = mean(x * 2)),
    rlang::quos(n = n() + 1L),
    rlang::quos(n = N())
  )
  for (dots in not_plain) {
    expect_null(summarise_simple_plan(dots, plan_schema))
  }
  # a cpu verdict of a neighbouring dot still wins
  plan <- summarise_simple_plan(rlang::quos(n = n(), m = sum(s)), plan_schema)
  expect_false(plan$parseable)
})

test_that("summarise() with n() matches dplyr, eager and lazy", {
  skip_if_no_gpu()
  set.seed(126)
  df <- data.frame(
    g = sample(c(1L, 2L, 3L, NA), 60, TRUE), h = sample(letters[1:3], 60, TRUE),
    x = c(runif(55), NA, NA, 1, 2, 3), y = rnorm(60)
  )
  pipelines <- list(
    function(d) d |> group_by(g) |> summarise(m = mean(x), n = n()),
    function(d) d |> group_by(g, h) |> summarise(n = n(), s = sum(y)),
    function(d) d |> summarise(n = n()),
    function(d) d |> summarise(n = n(), m = max(y), k = n()),
    function(d) d |> group_by(h) |> summarise(a = n(), .groups = "drop"),
    function(d) d |> group_by(h) |> summarise(n = n(), m = mean(x, na.rm = TRUE)),
    function(d) d |> filter(y > 0) |> mutate(z = x + y) |> group_by(h) |>
      summarise(m = mean(z), n = n()) |> arrange(desc(m)),
    function(d) d |> group_by(h) |> summarise(n = dplyr::n(), m = mean(x))
  )
  for (i in seq_along(pipelines)) {
    expect_same_as_dplyr(df, pipelines[[i]], arrange_by = NULL)
    expect_same_as_dplyr_lazy(df, pipelines[[i]])
  }
})

# ---- fn(<column>) dots: the shortcuts of #126 ---------------------------------

test_that("summarise_simple_cpu() answers a double column without the gate, and as before otherwise", {
  # the function as it was before the FLOAT64 shortcut
  ref_cpu <- function(simple, schema) {
    type <- .subset2(schema, "types")[.subset2(simple, "idx")]
    fn <- .subset2(simple, "fn")
    (match(fn, summarise_ts_ok_fns, 0L) == 0L && match(unname(type), cuplyr_timestamp_types, 0L) > 0L) ||
      identical(unname(type), "DICTIONARY32") || !ir_type_gate(fn, type)
  }
  types <- c("BOOL8", "INT32", "INT64", "FLOAT64", "STRING", "DICTIONARY32", cuplyr_timestamp_types)
  for (fn in summarise_simple_fns) {
    for (type in types) {
      schema <- list(names = "x", types = c(x = type))
      simple <- list(fn = fn, col = "x", idx = 1L)
      expect_identical(summarise_simple_cpu(simple, schema), ref_cpu(simple, schema), info = paste(fn, type))
    }
  }
})

test_that("summarise_dots_all_simple() names exactly the dots the screens it skips have nothing to find in", {
  schema <- list(names = c("g", "x", "y"), types = c(g = "INT32", x = "FLOAT64", y = "FLOAT64"))
  expect_true(summarise_dots_all_simple(rlang::quos(m = mean(x), s = sum(y)), schema))
  expect_true(summarise_dots_all_simple(rlang::quos(mean(x)), schema))
  for (dots in list(
    rlang::quos(), rlang::quos(n = n()), rlang::quos(m = mean(x), n = n()), rlang::quos(m = mean(zz)),
    rlang::quos(m = mean(x * 2)), rlang::quos(m = mean(x, na.rm = TRUE)), rlang::quos(m = base::mean(x)),
    rlang::quos(m = mean(.data$x)), rlang::quos(m = mean(x) + 1), rlang::quos(m = cor(x))
  )) {
    expect_false(summarise_dots_all_simple(dots, schema))
  }
})

test_that("the screens summarise() skips for fn(<column>) dots find nothing in them", {
  schema <- list(names = c("g", "x", "y"), types = c(g = "INT32", x = "FLOAT64", y = "FLOAT64"))
  for (dots in list(
    rlang::quos(m = mean(x), s = sum(y)),
    rlang::quos(a = min(y), b = max(g), c = median(x)),
    rlang::quos(m = mean(x))
  )) {
    expect_true(summarise_dots_all_simple(dots, schema))
    for (grouped in c(TRUE, FALSE)) {
      expect_null(impure_const_call_text(dots, schema, grouped = grouped))
    }
    expect_identical(colwise_rewrite_dots(dots, schema), dots)
    expect_no_error(summarise_missing_column_check(dots, schema))
  }
})

test_that("summarise() of fn(<column>) dots matches dplyr, and its errors are dplyr's", {
  skip_if_no_gpu()
  set.seed(7)
  df <- data.frame(g = sample(1:3, 40, TRUE), h = sample(letters[1:2], 40, TRUE),
                   x = c(runif(38), NA, 2), y = rnorm(40), k = sample(1:5, 40, TRUE))
  pipelines <- list(
    function(d) d |> group_by(g) |> summarise(m = mean(x), s = sum(y)),
    function(d) d |> group_by(g, h) |> summarise(a = min(y), b = max(k), c = median(y), .groups = "drop"),
    function(d) d |> summarise(m = mean(y), v = var(y), s = sd(y)),
    function(d) d |> summarise(mean(y), sum(k))
  )
  for (i in seq_along(pipelines)) {
    expect_same_as_dplyr(df, pipelines[[i]])
    expect_same_as_dplyr_lazy(df, pipelines[[i]])
  }
  # a dot that reads a column the table lacks is dplyr's error, as before
  gpu <- tbl_gpu(df, lazy = FALSE)
  cpu_err <- tryCatch(dplyr::summarise(df, m = mean(nope)), error = function(e) e)
  gpu_err <- tryCatch(dplyr::summarise(gpu, m = mean(nope)), error = function(e) e)
  expect_identical(class(gpu_err), class(cpu_err))
  expect_identical(conditionMessage(gpu_err), conditionMessage(cpu_err))
})
