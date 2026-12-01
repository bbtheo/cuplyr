# #112: more shapes of the join check run on the unfiltered keys (the acceptance
# tests are in test-parity-112-join-pushdown.R). Helpers f35_inputs() is in
# helper-parity-F35.R.

# The error (class, message) and the warnings (class, message) an expression
# signals, and its value.
jc_conditions <- function(expr) {
  warnings <- list()
  error <- NULL
  value <- withCallingHandlers(
    tryCatch(expr, error = function(e) {
      error <<- e
      NULL
    }),
    warning = function(w) {
      warnings[[length(warnings) + 1L]] <<- w
      invokeRestart("muffleWarning")
    }
  )
  list(value = value, warnings = warnings, error = error)
}

# `fn` on tibbles (dplyr) and on lazy, mixed and eager GPU tables, collected:
# the same error, warnings and result.
jc_expect_same <- function(tables, fn) {
  want <- jc_conditions(do.call(fn, unname(f35_inputs(tables, "dplyr"))))
  for (m in c("lazy", "mixed", "eager")) {
    got <- jc_conditions(collect(do.call(fn, unname(f35_inputs(tables, m)))))
    expect_identical(class(got$error), class(want$error), info = m)
    expect_identical(conditionMessage(got$error %||% simpleError("")),
                     conditionMessage(want$error %||% simpleError("")), info = m)
    expect_identical(vapply(got$warnings, conditionMessage, ""),
                     vapply(want$warnings, conditionMessage, ""), info = m)
    if (is.null(want$error) && is.null(got$error)) {
      expect_equal(oracle_normalize(got$value), oracle_normalize(want$value), info = m)
    }
  }
}

# Where do filters sit relative to the topmost join after optimize_ast()?
jc_plan <- function(tbl) {
  node <- optimize_ast(.subset2(tbl, "lazy_ops"))
  above <- character()
  while (node$type != "join") {
    above <- c(above, node$type)
    node <- node$input
  }
  has_filter <- function(n) {
    while (!is.null(n)) {
      if (n$type == "filter") return(TRUE)
      if (n$type == "join") return(FALSE)
      n <- n$input
    }
    FALSE
  }
  list(above = "filter" %in% above, left = has_filter(node$left), right = has_filter(node$right))
}

jc_x <- tibble::tibble(k1 = c(1L, 1L, 2L, 3L), k2 = c("a", "b", "a", "a"), a = c(1, 2, 30, 40))
jc_y <- tibble::tibble(k1 = c(1L, 1L, 2L, 4L), k2 = c("a", "a", "a", "b"), b = c(10, 20, 30, 40))

test_that("two filters in a row keep the first push's check", {
  skip_if_no_gpu()
  for (rel in list(NULL, "many-to-one", "one-to-one")) {
    jc_expect_same(list(jc_x, jc_y), function(x, y) {
      inner_join(x, y, by = c("k1", "k2"), relationship = rel) |>
        filter(a > 5) |> filter(b < 100, a < 50)
    })
  }
  lx <- tbl_gpu(jc_x, lazy = TRUE)
  ly <- tbl_gpu(jc_y, lazy = TRUE)
  node <- optimize_ast(.subset2(
    inner_join(lx, ly, by = c("k1", "k2"), relationship = "many-to-one") |>
      filter(a > 5) |> filter(b < 100), "lazy_ops"))
  expect_identical(node$type, "join")
  expect_identical(node$check$relationship, "many-to-one")
  expect_identical(node$relationship, "many-to-many")
})

test_that("a multi-column and a character key check from the unfiltered inputs", {
  skip_if_no_gpu()
  for (rel in list(NULL, "one-to-many", "many-to-one", "one-to-one")) {
    for (fn in list(
      function(x, y) inner_join(x, y, by = c("k1", "k2"), relationship = rel) |> filter(a > 5, b > 15),
      function(x, y) left_join(x, y, by = c("k1", "k2"), relationship = rel) |> filter(a > 5),
      function(x, y) right_join(x, y, by = c("k1", "k2"), relationship = rel) |> filter(b > 15)
    )) {
      jc_expect_same(list(jc_x, jc_y), fn)
    }
  }
  jc_expect_same(list(jc_x, jc_y), function(x, y) {
    inner_join(x, y, by = "k2") |> filter(a > 5, b > 15)
  })
})

test_that("factor keys are checked through the exact path", {
  skip_if_no_gpu()
  x <- tibble::tibble(k = factor(c("u", "u", "v")), a = c(1, 2, 3))
  y <- tibble::tibble(k = factor(c("u", "u", "v")), b = c(1, 2, 3))
  for (rel in list(NULL, "many-to-one")) {
    jc_expect_same(list(x, y), function(x, y) {
      inner_join(x, y, by = "k", relationship = rel) |> filter(a > 1, b > 1)
    })
  }
})

test_that("a join whose conditions all run on a distinct side checks nothing more", {
  skip_if_no_gpu()
  x <- tibble::tibble(k = c(1L, 1L, 2L, NA, NA), a = c(1, 2, 30, 40, 50))
  y <- tibble::tibble(k = c(1L, 2L, 3L, NA), b = c("p", "q", "r", "s"))
  # y's keys are distinct (one NA): no warning, no many-to-one error
  jc_expect_same(list(x, y), function(x, y) {
    inner_join(x, y, by = "k", relationship = "many-to-one") |> filter(a > 1)
  })
  jc_expect_same(list(x, y), function(x, y) {
    inner_join(x, y, by = "k") |> filter(a > 1)
  })
  # ... and a one-to-many one fails on x's duplicates
  jc_expect_same(list(y, x), function(x, y) {
    inner_join(x, y, by = "k", relationship = "many-to-one") |> filter(b != "q")
  })
})

test_that("by = character() pushes under many-to-many and keeps dplyr's check otherwise", {
  skip_if_no_gpu()
  lx <- tbl_gpu(tibble::tibble(a = 1:2), lazy = TRUE)
  ly <- tbl_gpu(tibble::tibble(b = 1:2), lazy = TRUE)
  j <- suppressWarnings(inner_join(lx, ly, by = character(), relationship = "many-to-many"))
  p <- jc_plan(filter(j, a > 1, b > 1))
  expect_equal(p, list(above = FALSE, left = TRUE, right = TRUE))
  jc_expect_same(list(tibble::tibble(a = 1:2), tibble::tibble(b = 1:2)), function(x, y) {
    suppressWarnings(inner_join(x, y, by = character(), relationship = "many-to-one")) |>
      filter(a > 1, b > 1)
  })
})
