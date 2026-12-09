# #263: a non-equi join whose y keys vctrs may split into several nesting
# containers (join_by_may_split(): between(), overlaps(), an inequality before
# an equality, closest() before an equality) has dplyr itself name the row of a
# relationship error, once the GPU has found the violation. Other shapes keep
# the GPU's first-offender rule. See test-parity-263-join-order.R for the rule.

r263_cnd <- function(expr) {
  tryCatch(
    withCallingHandlers(
      {
        expr
        NULL
      },
      warning = function(w) invokeRestart("muffleWarning")
    ),
    error = function(e) e
  )
}

# dplyr's error (class, message) or its absence, on tibbles and on GPU tables
r263_expect_same <- function(x, y, fn, info = NULL) {
  want <- r263_cnd(fn(x, y))
  for (lazy in c(FALSE, TRUE)) {
    got <- r263_cnd(collect(fn(tbl_gpu(x, lazy = lazy), tbl_gpu(y, lazy = lazy))))
    label <- paste(info, if (lazy) "lazy" else "eager")
    expect_identical(is.null(got), is.null(want), info = label)
    if (!is.null(got) && !is.null(want)) {
      expect_identical(class(got)[[1L]], class(want)[[1L]], info = label)
      expect_identical(conditionMessage(got), conditionMessage(want), info = label)
    }
  }
  invisible(!is.null(want))
}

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
    raised <- raised + r263_expect_same(x, y, function(x, y) shape(x, y, rel),
                                        info = paste("case", i, rel))
  }
  expect_gt(raised, 10L)
})

test_that("split shapes: multiple, na_matches, integer keys against double keys", {
  skip_if_no_gpu()
  x <- tibble::tibble(v = c(5, 2.5, 7))
  y <- tibble::tibble(lo = c(1, 2, 6), hi = c(10, 3, 8))
  for (multiple in c("all", "first", "last", "any")) {
    r263_expect_same(x, y, function(x, y) {
      inner_join(x, y, dplyr::join_by(between(v, lo, hi)), multiple = multiple,
                 relationship = "one-to-one")
    }, info = multiple)
  }
  # NA keys: matched with each other by default, never with na_matches = "never"
  xn <- tibble::tibble(v = c(NA, 5, NA))
  yn <- tibble::tibble(lo = c(NA, 1, 1), hi = c(NA, 9, 9))
  for (nm in c("na", "never")) {
    r263_expect_same(xn, yn, function(x, y) {
      inner_join(x, y, dplyr::join_by(between(v, lo, hi)), na_matches = nm,
                 relationship = "one-to-many")
    }, info = nm)
  }
  # an integer x against double y keys
  xi <- tibble::tibble(v = c(5L, 3L))
  yi <- tibble::tibble(lo = c(1, 2), hi = c(10, 4))
  r263_expect_same(xi, yi, function(x, y) {
    inner_join(x, y, dplyr::join_by(between(v, lo, hi)), relationship = "one-to-one")
  }, info = "cast")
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
  r263_expect_same(x, y, function(x, y) {
    inner_join(x, y, dplyr::join_by(between(v, lo, hi)), relationship = "one-to-one") |>
      filter(a > 1)
  }, info = "filter after")
  r263_expect_same(x, y, function(x, y) {
    filter(x, a > 1) |>
      inner_join(y, dplyr::join_by(between(v, lo, hi)), relationship = "one-to-one")
  }, info = "filter before")
})

test_that("split shapes: a rolling join with an equality after closest()", {
  skip_if_no_gpu()
  x <- tibble::tibble(k = c(5, 5, 3), g = c(1L, 1L, 2L))
  y <- tibble::tibble(lo = c(4, 4, 2), g2 = c(1L, 1L, 2L))
  for (rel in c("one-to-one", "one-to-many", "many-to-one")) {
    r263_expect_same(x, y, function(x, y) {
      inner_join(x, y, dplyr::join_by(closest(k >= lo), g == g2), relationship = rel)
    }, info = rel)
  }
})

test_that("many-to-one on a split shape is the GPU's rule: the first x row with several matches", {
  skip_if_no_gpu()
  x <- tibble::tibble(v = c(1.5, 5, 2.5))
  y <- tibble::tibble(lo = c(1, 2, 3), hi = c(10, 3, 9))
  r263_expect_same(x, y, function(x, y) {
    inner_join(x, y, dplyr::join_by(between(v, lo, hi)), relationship = "many-to-one")
  })
})

test_that("the recheck re-raises only a relationship error; any other failure leaves the GPU's", {
  skip_if_no_gpu()
  x <- tibble::tibble(v = c(5, 2.5, 7))
  y <- tibble::tibble(lo = c(1, 2, 6), hi = c(10, 3, 8))
  join <- function(x, y) {
    inner_join(x, y, dplyr::join_by(between(v, lo, hi)), relationship = "one-to-one")
  }
  want <- r263_cnd(join(x, y))
  expect_s3_class(want, "dplyr_error_join_relationship_one_to_one")
  # the recheck's y keys come back as strings: dplyr fails on the key types
  real <- collect_frame
  local_mocked_bindings(collect_frame = function(...) {
    out <- real(...)
    if ("lo" %in% names(out)) out[] <- lapply(out, as.character)
    out
  })
  got <- r263_cnd(collect(join(tbl_gpu(x), tbl_gpu(y))))
  expect_s3_class(got, "dplyr_error_join_relationship_one_to_one")
  expect_false(inherits(got, "dplyr_error_join_incompatible_type"))
})
