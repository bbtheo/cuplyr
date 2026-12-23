# Base generics whose default method would run on a tbl_gpu's internal field list
# (ptr, schema, lazy_ops, ...): duplicated(), anyDuplicated(), unlist() and str()
# raise cuplyr_error_unsupported_base with a hint; summary() collects once and
# returns summary() of the collected table.

p305b_df <- function() {
  tibble::tibble(
    a = c(1, 1, 2, NA, 2.5),
    i = c(1L, 1L, 3L, 4L, NA),
    s = c("x", "x", "y", NA, "z"),
    f = factor(c("u", "u", "v", "w", NA), levels = c("u", "v", "w")),
    l = c(TRUE, TRUE, FALSE, NA, TRUE),
    d = as.Date(c("2024-01-01", "2024-01-01", "2024-03-05", NA, "2025-12-31")),
    k = c("p", "p", "q", "q", "p")
  )
}

# Every shape: eager and lazy, plain, grouped and rowwise, and a lazy table with
# pending steps. `oracle` is the same pipeline on the tibble.
p305b_cases <- function() {
  shapes <- list(
    plain = identity,
    pending = function(d) dplyr::mutate(dplyr::filter(d, k == "p"), a2 = a * 2),
    grouped = function(d) dplyr::group_by(d, k),
    rowwise = function(d) dplyr::rowwise(d, k)
  )
  df <- p305b_df()
  cases <- list()
  for (shape in names(shapes)) {
    for (lazy in c(FALSE, TRUE)) {
      cases[[paste(shape, "lazy =", lazy)]] <- list(gt = shapes[[shape]](tbl_gpu(df, lazy = lazy)),
                                                    oracle = shapes[[shape]](df))
    }
  }
  cases
}

p305b_expect_guard <- function(expr, fn, hints, label) {
  err <- expect_error(expr, class = "cuplyr_error_unsupported_base", label = label)
  # the parent class the tidyr errors share, so one handler catches both
  expect_s3_class(err, "cuplyr_error_unsupported_generic")
  msg <- conditionMessage(err)
  for (text in c(paste0("`", fn, "()`"), "tbl_gpu", "collect()", hints)) {
    expect_match(msg, text, fixed = TRUE, label = label)
  }
  invisible(err)
}

# ---------------------------------------------------------------------------
# duplicated(), anyDuplicated()
# ---------------------------------------------------------------------------

test_that("duplicated() on a tbl_gpu raises a classed error pointing at distinct()", {
  skip_if_no_gpu()
  cases <- p305b_cases()
  for (nm in names(cases)) {
    gt <- cases[[nm]]$gt
    p305b_expect_guard(duplicated(gt), "duplicated", "distinct()", nm)
    p305b_expect_guard(duplicated(gt, fromLast = TRUE), "duplicated", "distinct()", nm)
  }
})

test_that("anyDuplicated() on a tbl_gpu raises a classed error pointing at distinct()", {
  skip_if_no_gpu()
  cases <- p305b_cases()
  for (nm in names(cases)) {
    gt <- cases[[nm]]$gt
    p305b_expect_guard(anyDuplicated(gt), "anyDuplicated", "distinct()", nm)
  }
})

test_that("x[!duplicated(x), ] on a tbl_gpu is an error, not the wrong rows", {
  skip_if_no_gpu()
  d7 <- data.frame(a = c(1, 1, 2, 3, 4, 5, 6))
  for (lazy in c(FALSE, TRUE)) {
    g7 <- tbl_gpu(d7, lazy = lazy)
    expect_error(g7[!duplicated(g7), ], class = "cuplyr_error_unsupported_base")
    # what the hint offers gives the data frame's answer
    expect_identical(collect(dplyr::distinct(g7))$a, d7[!duplicated(d7), ])
  }
})

# ---------------------------------------------------------------------------
# unlist()
# ---------------------------------------------------------------------------

test_that("unlist() on a tbl_gpu raises a classed error instead of flattening the fields", {
  skip_if_no_gpu()
  cases <- p305b_cases()
  for (nm in names(cases)) {
    gt <- cases[[nm]]$gt
    p305b_expect_guard(unlist(gt), "unlist", "pull()", nm)
    p305b_expect_guard(unlist(gt, use.names = FALSE), "unlist", "pull()", nm)
  }
})

# ---------------------------------------------------------------------------
# str()
# ---------------------------------------------------------------------------

test_that("str() on a tbl_gpu raises a classed error pointing at glimpse()", {
  skip_if_no_gpu()
  cases <- p305b_cases()
  for (nm in names(cases)) {
    gt <- cases[[nm]]$gt
    err <- p305b_expect_guard(utils::str(gt), "str", "glimpse()", nm)
    # the message shows no internals
    expect_no_match(conditionMessage(err), "pointer", fixed = TRUE)
  }
})

# ---------------------------------------------------------------------------
# summary()
# ---------------------------------------------------------------------------

test_that("summary() of a tbl_gpu is summary() of the collected table", {
  skip_if_no_gpu()
  cases <- p305b_cases()
  for (nm in names(cases)) {
    case <- cases[[nm]]
    got <- summary(case$gt)
    expect_identical(got, summary(collect(case$gt)), label = nm)
    expect_identical(got, summary(case$oracle), label = nm)
    expect_s3_class(got, "table")
  }
})

test_that("summary() of a tbl_gpu passes its arguments on", {
  skip_if_no_gpu()
  df <- p305b_df()
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(df, lazy = lazy)
    expect_identical(summary(gt, digits = 2), summary(df, digits = 2))
    expect_identical(summary(gt, maxsum = 2), summary(df, maxsum = 2))
  }
})

test_that("summary() of a tbl_gpu with no rows, one column or a plain data.frame matches", {
  skip_if_no_gpu()
  df <- p305b_df()
  for (lazy in c(FALSE, TRUE)) {
    expect_identical(summary(dplyr::filter(tbl_gpu(df, lazy = lazy), a > 100)),
                     summary(dplyr::filter(df, a > 100)))
    expect_identical(summary(dplyr::select(tbl_gpu(df, lazy = lazy), a)),
                     summary(dplyr::select(df, a)))
    plain <- as.data.frame(df)
    expect_identical(summary(tbl_gpu(plain, lazy = lazy)), summary(plain))
  }
})

test_that("summary() of a lazy tbl_gpu runs the plan once, not once per column", {
  skip_if_no_gpu()
  df <- p305b_df()
  gt <- dplyr::filter(tbl_gpu(df, lazy = TRUE), k == "p")
  runs <- 0L
  orig <- compute_plan
  local_mocked_bindings(compute_plan = function(...) {
    runs <<- runs + 1L
    orig(...)
  })
  summary(gt)
  expect_identical(runs, 1L)
})

test_that("summary() of a tbl_gpu is not reported as a CPU fallback", {
  skip_if_no_gpu()
  # Like as.data.frame() and print(), summary() returns a host object; it is
  # not a verb that ran on the CPU and came back to the GPU.
  gt <- tbl_gpu(p305b_df())
  withr::local_options(cuplyr.fallback = "error")
  expect_no_condition(summary(gt), class = "cuplyr_cpu_fallback")
  expect_identical(summary(gt), summary(p305b_df()))
})

# ---------------------------------------------------------------------------
# What must keep working
# ---------------------------------------------------------------------------

test_that("printing, glimpse() and comparing tbl_gpus still work", {
  skip_if_no_gpu()
  cases <- p305b_cases()
  for (nm in names(cases)) {
    gt <- cases[[nm]]$gt
    expect_no_error(utils::capture.output(print(gt)))
    expect_no_error(utils::capture.output(dplyr::glimpse(gt)))
    expect_equal(gt, gt)
    expect_no_error(waldo::compare(gt, gt))
    expect_no_error(dplyr::distinct(gt))
  }
})

test_that("the new methods leave base behaviour on data frames alone", {
  skip_if_no_gpu()
  df <- as.data.frame(p305b_df())
  expect_identical(duplicated(df), c(FALSE, TRUE, FALSE, FALSE, FALSE))
  expect_identical(anyDuplicated(df), 2L)
  expect_identical(unlist(data.frame(a = 1, b = 2)), c(a = 1, b = 2))
  expect_match(utils::capture.output(utils::str(df))[1], "data.frame")
})
