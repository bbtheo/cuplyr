# Which rows a join's relationship error or many-to-many warning names.
#
# dplyr's rule is vctrs' (expand_compact_indices() in vctrs' src/match.c):
# x rows are visited in increasing order; at x row i, more than one match is
# the `x` error (row i); then i's matches are visited in the order of y's keys
# (ties by row), and the first y row already matched by an earlier x row is
# the `y` error and the y row of the many-to-many warning.
#
# vctrs may split the y keys of a non-equi join into several nesting containers
# (join_by_may_split(): between(), overlaps(), an inequality before an equality,
# closest() before an equality). There the GPU only finds the violation, and
# dplyr itself names the row.

# The error of `expr` and its warnings, each as its dplyr class and message.
p263_conditions <- function(expr) {
  describe <- function(cnd) {
    list(class = grep("^dplyr_", class(cnd), value = TRUE)[1L], message = conditionMessage(cnd))
  }
  out <- list(error = NULL, warnings = list())
  tryCatch(
    withCallingHandlers(expr, warning = function(w) {
      out$warnings[[length(out$warnings) + 1L]] <<- describe(w)
      invokeRestart("muffleWarning")
    }),
    error = function(e) out$error <<- describe(e)
  )
  out
}

# `fn(x, y)` on tibbles and on GPU tables (eager and lazy): the same dplyr
# join error or the same join warnings. dplyr's side must raise a dplyr join
# condition (a test whose join never ran proves nothing) unless the relationship
# `may_hold`. Returns whether it raised one.
p263_expect_same_join_condition <- function(x, y, fn, info = NULL, may_hold = FALSE) {
  want <- p263_conditions(fn(x, y))
  want_classes <- c(want$error$class, vapply(want$warnings, function(w) w$class, ""))
  raised <- length(want_classes) > 0L
  expect_true(raised || may_hold, info = paste(info, "dplyr raises a join condition"))
  expect_false(anyNA(want_classes), info = paste(info, "dplyr's condition is a join condition"))
  for (lazy in c(FALSE, TRUE)) {
    got <- p263_conditions(collect(fn(tbl_gpu(x, lazy = lazy), tbl_gpu(y, lazy = lazy))))
    expect_identical(got, want, info = paste(info, "lazy =", lazy))
  }
  invisible(raised)
}

test_that("a one-to-one error names x when an x row has several matches before y repeats", {
  skip_if_no_gpu()
  # x row 2 matches y rows 1-3; y row 1 is first matched twice at x row 2 too:
  # the x check comes first
  x <- tibble::tibble(k = c(1L, 5L, 9L), a = c(1, 2, 3))
  y <- tibble::tibble(lo = c(0L, 4L, 4L), b = c("p", "q", "r"))
  p263_expect_same_join_condition(x, y, function(x, y) {
    inner_join(x, y, by = dplyr::join_by(k >= lo), relationship = "one-to-one")
  }, info = "non-equi")
  # y row 1 repeats at x row 2, x row 3 has several matches later: y
  x2 <- tibble::tibble(k = c(1L, 2L, 9L))
  y2 <- tibble::tibble(lo = c(0L, 5L, 5L))
  p263_expect_same_join_condition(x2, y2, function(x, y) {
    inner_join(x, y, by = dplyr::join_by(k >= lo), relationship = "one-to-one")
  }, info = "non-equi, y first")
  # equi: y row 3 repeats at x row 2, y row 1 only at x row 4
  x3 <- tibble::tibble(k = c(3L, 3L, 1L, 1L))
  y3 <- tibble::tibble(k = c(1L, 2L, 3L))
  p263_expect_same_join_condition(x3, y3, function(x, y) {
    inner_join(x, y, by = "k", relationship = "one-to-one")
  }, info = "equi, y row 3")
  # equi: x row 1 has two matches and y row 1 repeats later: x
  x4 <- tibble::tibble(k = c(1L, 2L, 2L))
  y4 <- tibble::tibble(k = c(2L, 1L, 1L))
  p263_expect_same_join_condition(x4, y4, function(x, y) {
    inner_join(x, y, by = "k", relationship = "one-to-one")
  }, info = "equi, x row 1")
})

test_that("a one-to-many error names the first y row matched again, in x order", {
  skip_if_no_gpu()
  # y row 2 is matched again at x row 2, y row 1 only at x row 4
  x <- tibble::tibble(k = c(1L, 1L, 2L, 2L))
  y <- tibble::tibble(k = c(2L, 1L))
  for (verb in list(inner_join, left_join, right_join, full_join)) {
    p263_expect_same_join_condition(x, y, function(x, y) {
      verb(x, y, by = "k", relationship = "one-to-many")
    }, info = "equi")
  }
  # non-equi: x row 2's matches are visited in y's key order (lo 0 = y row 3
  # before lo 1 = y row 1)
  xn <- tibble::tibble(k = c(5L, 5L))
  yn <- tibble::tibble(lo = c(1L, 9L, 0L))
  p263_expect_same_join_condition(xn, yn, function(x, y) {
    inner_join(x, y, by = dplyr::join_by(k >= lo), relationship = "one-to-many")
  }, info = "non-equi")
  # equality plus inequality
  xm <- tibble::tibble(g = c(1L, 1L, 2L), k = c(5L, 6L, 5L))
  ym <- tibble::tibble(g = c(1L, 1L, 2L), lo = c(3L, 2L, 0L))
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
  x <- tibble::tibble(k = c(2L, 3L, 1L))
  y <- tibble::tibble(k = c(1L, 1L, 2L, 2L))
  for (verb in list(inner_join, left_join, right_join, full_join)) {
    p263_expect_same_join_condition(x, y, function(x, y) {
      verb(x, y, by = "k", relationship = "many-to-one")
    })
  }
})

test_that("the many-to-many warning names dplyr's x and y rows", {
  skip_if_no_gpu()
  x <- tibble::tibble(k = c(1L, 1L, 2L, 2L))
  y <- tibble::tibble(k = c(2L, 2L, 1L, 1L))
  for (verb in list(inner_join, left_join, right_join, full_join)) {
    p263_expect_same_join_condition(x, y, function(x, y) verb(x, y, by = "k"))
  }
  x2 <- tibble::tibble(k = c(2L, 1L, 1L, 2L))
  y2 <- tibble::tibble(k = c(2L, 1L, 2L, 1L))
  p263_expect_same_join_condition(x2, y2, function(x, y) inner_join(x, y, by = "k"))
})

test_that("checks on the full inputs of a join with filters pushed below it name dplyr's rows", {
  skip_if_no_gpu()
  # (the check runs on the unfiltered keys)
  x <- tibble::tibble(k = c(1L, 5L, 9L), a = c(1, 2, 3))
  y <- tibble::tibble(lo = c(0L, 4L, 4L), b = c("p", "q", "r"))
  p263_expect_same_join_condition(x, y, function(x, y) {
    inner_join(x, y, by = dplyr::join_by(k >= lo), relationship = "one-to-one") |>
      filter(a < 2, b == "p")
  })
  x2 <- tibble::tibble(k = c(1L, 1L, 2L, 2L), a = 1:4)
  y2 <- tibble::tibble(k = c(2L, 1L), b = c("p", "q"))
  p263_expect_same_join_condition(x2, y2, function(x, y) {
    inner_join(x, y, by = "k", relationship = "one-to-many") |> filter(a > 3)
  })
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
  x <- tibble::tibble(v = c(5, 2.5))
  y <- tibble::tibble(lo = c(1, 2), hi = c(10, 3))
  p263_expect_same_join_condition(x, y, function(x, y) {
    inner_join(x, y, by = dplyr::join_by(between(v, lo, hi)), relationship = "one-to-one")
  }, info = "between")
  # an inequality written before an equality, and the same with the equality first
  x2 <- tibble::tibble(k = c(1.5, 5), g = c(1L, 1L))
  y2 <- tibble::tibble(lo = c(1, 2, 3), g2 = c(1L, 2L, 1L))
  p263_expect_same_join_condition(x2, y2, function(x, y) {
    inner_join(x, y, by = dplyr::join_by(k >= lo, g == g2), relationship = "one-to-one")
  }, info = "inequality first")
  p263_expect_same_join_condition(x2, y2, function(x, y) {
    inner_join(x, y, by = dplyr::join_by(g == g2, k >= lo), relationship = "one-to-one")
  }, info = "equality first")
  # overlaps()
  x3 <- tibble::tibble(xl = c(10.5, 10.5), xh = c(10.6, 10.6))
  y3 <- tibble::tibble(yl = c(5, 1, 6), yh = c(10, 11, 12))
  p263_expect_same_join_condition(x3, y3, function(x, y) {
    inner_join(x, y, by = dplyr::join_by(overlaps(xl, xh, yl, yh)), relationship = "one-to-many")
  }, info = "overlaps")
  for (verb in list(left_join, right_join, full_join)) {
    p263_expect_same_join_condition(x, y, function(x, y) {
      verb(x, y, by = dplyr::join_by(between(v, lo, hi)), relationship = "one-to-one")
    }, info = "between, other verbs")
  }
})

test_that("join_by_may_split() follows vctrs' container rule", {
  by <- function(...) {
    b <- dplyr::join_by(...)
    list(op = b$condition, filter = b$filter)
  }
  expect_false(join_by_may_split(by(k >= lo)))
  expect_false(join_by_may_split(by(g == g2, k >= lo)))
  expect_false(join_by_may_split(by(g == g2, h == h2, k < lo)))
  expect_true(join_by_may_split(by(k >= lo, g == g2)))
  expect_true(join_by_may_split(by(between(v, lo, hi))))
  expect_true(join_by_may_split(by(overlaps(a, b, c, d))))
  expect_true(join_by_may_split(by(k > lo, k < hi)))
  expect_true(join_by_may_split(by(closest(k >= lo), g == g2)))
  expect_false(join_by_may_split(by(g == g2, closest(k >= lo))))
  expect_false(join_by_may_split(by(g == g2)))
})

test_that("join_by_from_spec() rebuilds the conditions dplyr sees", {
  b <- dplyr::join_by(between(v, lo, hi), g == g2, closest(a >= b))
  spec <- list(left = b$x, right = b$y, op = b$condition, filter = b$filter)
  again <- join_by_from_spec(spec)
  expect_identical(again$condition, b$condition)
  expect_identical(again$filter, b$filter)
  expect_identical(again$x, b$x)
  expect_identical(again$y, b$y)
})

test_that("random small joins of the split shapes raise dplyr's relationship error", {
  skip_if_no_gpu()
  withr::local_seed(263)
  shapes <- list(
    function(x, y, rel, ...) inner_join(x, y, dplyr::join_by(between(v, lo, hi)),
                                        relationship = rel, ...),
    function(x, y, rel, ...) inner_join(x, y, dplyr::join_by(v >= lo, g == g2),
                                        relationship = rel, ...),
    function(x, y, rel, ...) inner_join(x, y, dplyr::join_by(g == g2, v >= lo, v < hi),
                                        relationship = rel, ...),
    function(x, y, rel, ...) inner_join(x, y, dplyr::join_by(v > lo, v <= hi),
                                        relationship = rel, ...),
    function(x, y, rel, ...) left_join(x, y, dplyr::join_by(between(v, lo, hi)),
                                       relationship = rel, ...)
  )
  raised <- 0L
  for (i in 1:60) {
    nx <- sample(2:5, 1L)
    ny <- sample(2:5, 1L)
    x <- tibble::tibble(v = sample(0:8, nx, TRUE) + sample(c(0, 0.5), nx, TRUE),
                        g = sample(1:2, nx, TRUE))
    lo <- sample(0:6, ny, TRUE)
    y <- tibble::tibble(lo = lo, hi = lo + sample(0:5, ny, TRUE), g2 = sample(1:2, ny, TRUE))
    shape <- shapes[[(i %% length(shapes)) + 1L]]
    rel <- c("one-to-one", "one-to-many", "many-to-one")[[(i %% 3L) + 1L]]
    raised <- raised + p263_expect_same_join_condition(
      x, y, function(x, y) shape(x, y, rel), info = paste("case", i, rel), may_hold = TRUE
    )
  }
  expect_gt(raised, 10L)
})

test_that("split shapes: multiple, na_matches, integer keys against double keys", {
  skip_if_no_gpu()
  x <- tibble::tibble(v = c(5, 2.5, 7))
  y <- tibble::tibble(lo = c(1, 2, 6), hi = c(10, 3, 8))
  for (multiple in c("all", "first", "last", "any")) {
    p263_expect_same_join_condition(x, y, function(x, y) {
      inner_join(x, y, dplyr::join_by(between(v, lo, hi)), multiple = multiple,
                 relationship = "one-to-one")
    }, info = multiple, may_hold = TRUE)
  }
  # NA keys: matched with each other by default, never with na_matches = "never"
  xn <- tibble::tibble(v = c(NA, 5, NA))
  yn <- tibble::tibble(lo = c(NA, 1, 1), hi = c(NA, 9, 9))
  for (nm in c("na", "never")) {
    p263_expect_same_join_condition(xn, yn, function(x, y) {
      inner_join(x, y, dplyr::join_by(between(v, lo, hi)), na_matches = nm,
                 relationship = "one-to-many")
    }, info = nm, may_hold = TRUE)
  }
  # an integer x against double y keys
  xi <- tibble::tibble(v = c(5L, 3L))
  yi <- tibble::tibble(lo = c(1, 2), hi = c(10, 4))
  p263_expect_same_join_condition(xi, yi, function(x, y) {
    inner_join(x, y, dplyr::join_by(between(v, lo, hi)), relationship = "one-to-one")
  }, info = "cast", may_hold = TRUE)
  # a join that holds the relationship still returns dplyr's rows
  xo <- tibble::tibble(v = c(1, 5), a = 1:2)
  yo <- tibble::tibble(lo = c(0, 4), hi = c(2, 6), b = c("p", "q"))
  res <- inner_join(tbl_gpu(xo), tbl_gpu(yo), dplyr::join_by(between(v, lo, hi)),
                    relationship = "one-to-one") |> collect()
  expect_identical(res$b, c("p", "q"))
})

test_that("split shapes: the check on the unfiltered keys of a pushed-down filter", {
  skip_if_no_gpu()
  x <- tibble::tibble(v = c(5, 2.5), a = c(1, 2))
  y <- tibble::tibble(lo = c(1, 2), hi = c(10, 3), b = c("p", "q"))
  p263_expect_same_join_condition(x, y, function(x, y) {
    inner_join(x, y, dplyr::join_by(between(v, lo, hi)), relationship = "one-to-one") |>
      filter(a > 1)
  }, info = "filter after", may_hold = TRUE)
  p263_expect_same_join_condition(x, y, function(x, y) {
    filter(x, a > 1) |>
      inner_join(y, dplyr::join_by(between(v, lo, hi)), relationship = "one-to-one")
  }, info = "filter before", may_hold = TRUE)
})

test_that("split shapes: a rolling join with an equality after closest()", {
  skip_if_no_gpu()
  x <- tibble::tibble(k = c(5, 5, 3), g = c(1L, 1L, 2L))
  y <- tibble::tibble(lo = c(4, 4, 2), g2 = c(1L, 1L, 2L))
  for (rel in c("one-to-one", "one-to-many", "many-to-one")) {
    p263_expect_same_join_condition(x, y, function(x, y) {
      inner_join(x, y, dplyr::join_by(closest(k >= lo), g == g2), relationship = rel)
    }, info = rel, may_hold = TRUE)
  }
})

test_that("many-to-one on a split shape is the GPU's rule: the first x row with several matches", {
  skip_if_no_gpu()
  x <- tibble::tibble(v = c(1.5, 5, 2.5))
  y <- tibble::tibble(lo = c(1, 2, 3), hi = c(10, 3, 9))
  p263_expect_same_join_condition(x, y, function(x, y) {
    inner_join(x, y, dplyr::join_by(between(v, lo, hi)), relationship = "many-to-one")
  }, may_hold = TRUE)
})

test_that("the recheck re-raises only a relationship error; any other failure leaves the GPU's", {
  skip_if_no_gpu()
  x <- tibble::tibble(v = c(5, 2.5, 7))
  y <- tibble::tibble(lo = c(1, 2, 6), hi = c(10, 3, 8))
  join <- function(x, y) {
    inner_join(x, y, dplyr::join_by(between(v, lo, hi)), relationship = "one-to-one")
  }
  expect_error(join(x, y), class = "dplyr_error_join_relationship_one_to_one")
  # the recheck's y keys come back as strings: dplyr fails on the key types
  real <- collect_frame
  local_mocked_bindings(collect_frame = function(...) {
    out <- real(...)
    if ("lo" %in% names(out)) out[] <- lapply(out, as.character)
    out
  })
  got <- rlang::catch_cnd(collect(join(tbl_gpu(x), tbl_gpu(y))), "error")
  expect_s3_class(got, "dplyr_error_join_relationship_one_to_one")
  expect_false(inherits(got, "dplyr_error_join_incompatible_type"))
})
