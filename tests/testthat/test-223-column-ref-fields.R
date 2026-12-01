# #223: what counts as a column read in an expression. The name after `$`/`@`
# is a field, not a column; `obj` before it is evaluated; `x[["n"]]` is a
# string, `x[[n]]` evaluates `n`.

test_that("expr_has_column_ref() skips the name after $ and @", {
  schema <- list(names = c("x", "n", "pattern"), types = rep("FLOAT64", 3))
  reads <- function(e) expr_has_column_ref(e, schema)
  expect_false(reads(quote(cfg$n)))
  expect_false(reads(quote(cfg$pattern)))
  expect_false(reads(quote(cfg@n)))
  expect_false(reads(quote(grepl(cfg$pattern, "a"))))
  expect_false(reads(quote(cfg$a$n)))
  expect_false(reads(quote(.env$n)))
  expect_true(reads(quote(.data$n)))
  expect_true(reads(quote(n$field)))
  expect_true(reads(quote(x$n)))
  expect_true(reads(quote(cfg$n + x)))
  expect_true(reads(quote(cfg[[n]])))
  expect_false(reads(quote(cfg[["n"]])))
  expect_true(reads(quote(f(cfg$n, n))))
  expect_true(reads(quote(cfg[[x]]$n)))
  quo <- function(e) rlang::new_quosure(e)
  expect_false(quo_reads_column_fast(quo(quote(cfg$n)), schema))
  expect_false(quo_reads_column_fast(quo(quote(f(cfg$n))), schema))
  expect_true(quo_reads_column_fast(quo(quote(f(n))), schema))
})

test_that("trimws(which = vector) is dplyr's error on the GPU path", {
  skip_if_no_gpu()
  d <- tibble::tibble(x = c(" a ", " b "), which = c("left", "left"))
  which <- c("left", "right")
  wh <- c("left", "right")
  one <- "r"
  for (lazy in c(FALSE, TRUE)) {
    expect_error(
      collect(dplyr::mutate(tbl_gpu(d, lazy = lazy), m = trimws(x, which = .env$which))),
      class = "dplyr:::mutate_error"
    )
    expect_error(
      collect(dplyr::mutate(tbl_gpu(d, lazy = lazy), m = trimws(x, which = wh))),
      class = "dplyr:::mutate_error"
    )
  }
  withr::local_options(cuplyr.fallback = "error")
  # a single string (partial match) and the whole choices vector stay native
  expect_same_as_dplyr(d, function(tbl) dplyr::mutate(tbl, m = trimws(x, which = one)))
  expect_same_as_dplyr_lazy(d, function(tbl) dplyr::mutate(tbl, m = trimws(x, which = .env$one)))
})

test_that("slice() with a $ field named like a column, or a grouped column variable", {
  skip_if_no_gpu()
  d <- tibble::tibble(x = c("a", "b", "c", "d"), n = c(2L, 1L, 2L, 1L), g = c(1L, 1L, 2L, 2L))
  cfg <- list(n = 1L)
  withr::local_options(cuplyr.fallback = "error")
  expect_same_as_dplyr(d, function(tbl) dplyr::slice(tbl, cfg$n))
  expect_same_as_dplyr_lazy(d, function(tbl) dplyr::slice(dplyr::group_by(tbl, g), cfg$n))
})

test_that("a $ field named like a column folds to a constant in mutate()", {
  skip_if_no_gpu()
  d <- tibble::tibble(x = c(1, 2, 3), n = c(10, 20, 30))
  cfg <- list(n = 5)
  withr::local_options(cuplyr.fallback = "error")
  expect_same_as_dplyr(d, function(tbl) dplyr::mutate(tbl, y = cfg$n, z = x + cfg$n))
  expect_same_as_dplyr_lazy(d, function(tbl) dplyr::mutate(tbl, y = cfg$n, z = x + cfg$n))
})
