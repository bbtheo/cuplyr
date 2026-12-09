# #263: test-parity-112-join-pushdown.R passed alone and failed after
# test-parity-138-no-gpu.R. Two causes:
#
# - The leak: cuplyr_knit_vignette() (tools/vignettes-lib.R) knits a vignette
#   in the calling process and put back options, the working directory and
#   knitr's settings, but not the search path, so a vignette's library(dplyr)
#   stayed attached for every later test file in that process.
# - The receiving side: a test run sees cuplyr's exports and imports only, and
#   join_by() is not among them. A bare join_by() then failed on the dplyr
#   side and on the GPU side alike, and a helper comparing the two errors
#   passed without running a join. Attached, it ran, and showed that GPU joins
#   named another row than dplyr in relationship errors.
#
# dplyr's rule is vctrs' (expand_compact_indices() in vctrs' src/match.c):
# x rows are visited in increasing order; at x row i, more than one match is
# the `x` error (row i); then i's matches are visited in the order of y's keys
# (ties by row), and the first y row already matched by an earlier x row is
# the `y` error and the y row of the many-to-many warning.

p263_conditions <- function(expr) {
  warnings <- list()
  error <- NULL
  value <- tryCatch(
    withCallingHandlers(expr, warning = function(w) {
      warnings[[length(warnings) + 1L]] <<- w
      invokeRestart("muffleWarning")
    }),
    error = function(e) {
      error <<- e
      NULL
    }
  )
  list(value = value, warnings = warnings, error = error)
}

p263_join_class <- function(cnd) {
  cls <- class(cnd)
  cls[startsWith(cls, "dplyr_")][1L]
}

# `fn(x, y)` on tibbles and on GPU tables (eager and lazy): the same dplyr
# join error (class and message) or the same join warnings. dplyr's side must
# raise a dplyr join condition: a test whose join never ran proves nothing.
p263_expect_same_join_condition <- function(x, y, fn, info = NULL) {
  want <- p263_conditions(fn(x, y))
  want_cnds <- c(if (!is.null(want$error)) list(want$error), want$warnings)
  expect_true(
    length(want_cnds) > 0L &&
      all(vapply(want_cnds, function(c) !is.na(p263_join_class(c)), logical(1))),
    info = paste(info, "dplyr raises a join condition")
  )
  for (lazy in c(FALSE, TRUE)) {
    label <- paste(info, if (lazy) "lazy" else "eager")
    got <- p263_conditions(collect(fn(tbl_gpu(x, lazy = lazy), tbl_gpu(y, lazy = lazy))))
    if (is.null(want$error)) {
      expect_null(got$error, info = label)
    } else {
      expect_false(is.null(got$error), info = label)
    }
    if (!is.null(want$error) && !is.null(got$error)) {
      expect_identical(p263_join_class(got$error), p263_join_class(want$error), info = label)
      expect_identical(conditionMessage(got$error), conditionMessage(want$error), info = label)
    }
    expect_identical(length(got$warnings), length(want$warnings), info = label)
    if (length(got$warnings) == length(want$warnings)) {
      for (i in seq_along(want$warnings)) {
        expect_identical(p263_join_class(got$warnings[[i]]), p263_join_class(want$warnings[[i]]),
                         info = label)
        expect_identical(conditionMessage(got$warnings[[i]]),
                         conditionMessage(want$warnings[[i]]), info = label)
      }
    }
  }
  invisible(NULL)
}

p263_T <- tibble::tibble

test_that("a one-to-one error names x when an x row has several matches before y repeats", {
  skip_if_no_gpu()
  # x row 2 matches y rows 1-3; y row 1 is first matched twice at x row 2 too:
  # the x check comes first (the issue's case from test-parity-112)
  x <- p263_T(k = c(1L, 5L, 9L), a = c(1, 2, 3))
  y <- p263_T(lo = c(0L, 4L, 4L), b = c("p", "q", "r"))
  p263_expect_same_join_condition(x, y, function(x, y) {
    inner_join(x, y, by = dplyr::join_by(k >= lo), relationship = "one-to-one")
  }, info = "non-equi")
  # y row 1 repeats at x row 2, x row 3 has several matches later: y
  x2 <- p263_T(k = c(1L, 2L, 9L))
  y2 <- p263_T(lo = c(0L, 5L, 5L))
  p263_expect_same_join_condition(x2, y2, function(x, y) {
    inner_join(x, y, by = dplyr::join_by(k >= lo), relationship = "one-to-one")
  }, info = "non-equi, y first")
  # equi: y row 3 repeats at x row 2, y row 1 only at x row 4
  x3 <- p263_T(k = c(3L, 3L, 1L, 1L))
  y3 <- p263_T(k = c(1L, 2L, 3L))
  p263_expect_same_join_condition(x3, y3, function(x, y) {
    inner_join(x, y, by = "k", relationship = "one-to-one")
  }, info = "equi, y row 3")
  # equi: x row 1 has two matches and y row 1 repeats later: x
  x4 <- p263_T(k = c(1L, 2L, 2L))
  y4 <- p263_T(k = c(2L, 1L, 1L))
  p263_expect_same_join_condition(x4, y4, function(x, y) {
    inner_join(x, y, by = "k", relationship = "one-to-one")
  }, info = "equi, x row 1")
})

test_that("a one-to-many error names the first y row matched again, in x order", {
  skip_if_no_gpu()
  # y row 2 is matched again at x row 2, y row 1 only at x row 4
  x <- p263_T(k = c(1L, 1L, 2L, 2L))
  y <- p263_T(k = c(2L, 1L))
  for (verb in list(inner_join, left_join, right_join, full_join)) {
    p263_expect_same_join_condition(x, y, function(x, y) {
      verb(x, y, by = "k", relationship = "one-to-many")
    }, info = "equi")
  }
  # non-equi: x row 2's matches are visited in y's key order (lo 0 = y row 3
  # before lo 1 = y row 1)
  xn <- p263_T(k = c(5L, 5L))
  yn <- p263_T(lo = c(1L, 9L, 0L))
  p263_expect_same_join_condition(xn, yn, function(x, y) {
    inner_join(x, y, by = dplyr::join_by(k >= lo), relationship = "one-to-many")
  }, info = "non-equi")
  # equality plus inequality
  xm <- p263_T(g = c(1L, 1L, 2L), k = c(5L, 6L, 5L))
  ym <- p263_T(g = c(1L, 1L, 2L), lo = c(3L, 2L, 0L))
  p263_expect_same_join_condition(xm, ym, function(x, y) {
    inner_join(x, y, by = dplyr::join_by(g, k >= lo), relationship = "one-to-many")
  }, info = "mixed")
  # multiple = "first": the kept matches decide
  p263_expect_same_join_condition(x, y, function(x, y) {
    inner_join(x, y, by = "k", multiple = "first", relationship = "one-to-many")
  }, info = "multiple first")
})

test_that("a many-to-one error still names the first x row with several matches", {
  skip_if_no_gpu()
  x <- p263_T(k = c(2L, 3L, 1L))
  y <- p263_T(k = c(1L, 1L, 2L, 2L))
  for (verb in list(inner_join, left_join, right_join, full_join)) {
    p263_expect_same_join_condition(x, y, function(x, y) {
      verb(x, y, by = "k", relationship = "many-to-one")
    })
  }
})

test_that("the many-to-many warning names dplyr's x and y rows", {
  skip_if_no_gpu()
  x <- p263_T(k = c(1L, 1L, 2L, 2L))
  y <- p263_T(k = c(2L, 2L, 1L, 1L))
  for (verb in list(inner_join, left_join, right_join, full_join)) {
    p263_expect_same_join_condition(x, y, function(x, y) verb(x, y, by = "k"))
  }
  x2 <- p263_T(k = c(2L, 1L, 1L, 2L))
  y2 <- p263_T(k = c(2L, 1L, 2L, 1L))
  p263_expect_same_join_condition(x2, y2, function(x, y) inner_join(x, y, by = "k"))
})

test_that("checks on the full inputs of a join with filters pushed below it name dplyr's rows", {
  skip_if_no_gpu()
  # (#112: the check runs on the unfiltered keys)
  x <- p263_T(k = c(1L, 5L, 9L), a = c(1, 2, 3))
  y <- p263_T(lo = c(0L, 4L, 4L), b = c("p", "q", "r"))
  p263_expect_same_join_condition(x, y, function(x, y) {
    inner_join(x, y, by = dplyr::join_by(k >= lo), relationship = "one-to-one") |>
      filter(a < 2, b == "p")
  })
  x2 <- p263_T(k = c(1L, 1L, 2L, 2L), a = 1:4)
  y2 <- p263_T(k = c(2L, 1L), b = c("p", "q"))
  p263_expect_same_join_condition(x2, y2, function(x, y) {
    inner_join(x, y, by = "k", relationship = "one-to-many") |> filter(a > 3)
  })
})

test_that("packages a vignette attaches don't outlive its knit", {
  skip_if_no_gpu()
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = TRUE)
  lib_file <- file.path(root, "tools", "vignettes-lib.R")
  skip_if_not(file.exists(lib_file), "needs the source tree")
  skip_if("package:tools" %in% search(), "tools is attached already")
  withr::defer(if ("package:tools" %in% search()) detach("package:tools"))
  lib <- new.env(parent = globalenv())
  sys.source(lib_file, envir = lib)
  dir <- withr::local_tempdir("p263-")
  src <- file.path(dir, "p263.Rmd.orig")
  writeLines(c("---", "title: \"p263\"", "---", "", "```{r}", "library(tools)", "```"), src)
  before <- search()
  lib$cuplyr_knit_vignette(src, file.path(dir, "p263.Rmd"))
  expect_true(file.exists(file.path(dir, "p263.Rmd")))
  expect_identical(search(), before)
})

test_that("no test calls join_by() without dplyr::, which a test run can't see", {
  # join_by() is not one of cuplyr's imports, so a bare call fails unless an
  # earlier file left dplyr attached
  expect_false(exists("join_by", envir = asNamespace("cuplyr")))
  files <- list.files(testthat::test_path(), pattern = "^(test|helper).*[.]R$", full.names = TRUE)
  bare <- character()
  for (f in files) {
    pd <- utils::getParseData(parse(f, keep.source = TRUE))
    pd <- pd[pd$terminal, ]
    pd <- pd[order(pd$line1, pd$col1), ]
    i <- which(pd$token == "SYMBOL_FUNCTION_CALL" & pd$text == "join_by")
    prev <- c("", pd$token)[i]
    i <- i[!prev %in% c("NS_GET", "NS_GET_INT")]
    if (length(i)) bare <- c(bare, paste0(basename(f), ":", pd$line1[i]))
  }
  expect_identical(bare, character())
})

test_that("non-equi joins whose y keys vctrs splits into several containers name dplyr's row", {
  skip_if_no_gpu()
  # between(): two inequalities on y's lo and hi
  x <- p263_T(v = c(5, 2.5))
  y <- p263_T(lo = c(1, 2), hi = c(10, 3))
  p263_expect_same_join_condition(x, y, function(x, y) {
    inner_join(x, y, by = dplyr::join_by(between(v, lo, hi)), relationship = "one-to-one")
  }, info = "between")
  # an inequality written before an equality, and the same with the equality first
  x2 <- p263_T(k = c(1.5, 5), g = c(1L, 1L))
  y2 <- p263_T(lo = c(1, 2, 3), g2 = c(1L, 2L, 1L))
  p263_expect_same_join_condition(x2, y2, function(x, y) {
    inner_join(x, y, by = dplyr::join_by(k >= lo, g == g2), relationship = "one-to-one")
  }, info = "inequality first")
  p263_expect_same_join_condition(x2, y2, function(x, y) {
    inner_join(x, y, by = dplyr::join_by(g == g2, k >= lo), relationship = "one-to-one")
  }, info = "equality first")
  # overlaps()
  x3 <- p263_T(xl = c(10.5, 10.5), xh = c(10.6, 10.6))
  y3 <- p263_T(yl = c(5, 1, 6), yh = c(10, 11, 12))
  p263_expect_same_join_condition(x3, y3, function(x, y) {
    inner_join(x, y, by = dplyr::join_by(overlaps(xl, xh, yl, yh)), relationship = "one-to-many")
  }, info = "overlaps")
  for (verb in list(left_join, right_join, full_join)) {
    p263_expect_same_join_condition(x, y, function(x, y) {
      verb(x, y, by = dplyr::join_by(between(v, lo, hi)), relationship = "one-to-one")
    }, info = "between, other verbs")
  }
})
