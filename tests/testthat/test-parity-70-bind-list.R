# Binding a data frame that has a list (or
# data frame) column to a tbl_gpu works through the CPU, like dplyr: the result
# keeps the list column (as a plain tibble, since a list column has no GPU
# form). A matrix column raises a classed error naming the column.

p70b_gpu <- tibble::tibble(a = 3:4)
p70b_list <- tibble::tibble(a = 1:2, l = list(1, "x"))

test_that("bind_rows() of a tbl_gpu and a tibble with a list column, either order", {
  skip_if_no_gpu()
  expect_dplyr_both(p70b_gpu, function(d) bind_rows(d, p70b_list))
  expect_dplyr_both(p70b_gpu, function(d) bind_rows(p70b_list, d))
  expect_dplyr_both(p70b_gpu, function(d) bind_rows(d, p70b_list, d))
  out <- bind_rows(tbl_gpu(p70b_gpu, lazy = FALSE), p70b_list)
  expect_identical(tibble::as_tibble(collect(out)), dplyr::bind_rows(p70b_gpu, p70b_list))
})

test_that("dplyr::bind_rows() takes the same route", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(p70b_gpu, lazy = lazy)
    expect_identical(tibble::as_tibble(collect(dplyr::bind_rows(g, p70b_list))),
                     dplyr::bind_rows(p70b_gpu, p70b_list))
    expect_identical(tibble::as_tibble(collect(dplyr::bind_rows(p70b_list, g))),
                     dplyr::bind_rows(p70b_list, p70b_gpu))
  }
})

test_that("groups of the first input, .id and rbind()", {
  skip_if_no_gpu()
  expect_dplyr_both(p70b_gpu, function(d) bind_rows(group_by(d, a), p70b_list))
  expect_dplyr_both(p70b_gpu, function(d) bind_rows(d, p70b_list, .id = "src"))
  expect_dplyr_both(p70b_gpu, function(d) bind_rows(first = d, second = p70b_list, .id = "src"))
  for (lazy in c(FALSE, TRUE)) {
    out <- rbind(tbl_gpu(p70b_gpu, lazy = lazy), p70b_list)
    expect_identical(tibble::as_tibble(collect(out)), dplyr::bind_rows(p70b_gpu, p70b_list))
  }
})

test_that("data frame columns bind too", {
  skip_if_no_gpu()
  packed <- tibble::tibble(a = 1:2, p = tibble::tibble(x = 1:2))
  expect_dplyr_both(p70b_gpu, function(d) bind_rows(d, packed))
})

test_dplyr_both("bind_cols() with a list column",
  p70b_gpu, function(d) bind_cols(d, tibble::tibble(l = list(1, "x"))))

test_that("a matrix column raises a classed error naming it", {
  skip_if_no_gpu()
  mat <- tibble::tibble(a = 1:2, m = matrix(1:4, ncol = 2))
  for (lazy in c(FALSE, TRUE)) {
    expect_error(collect(bind_rows(tbl_gpu(p70b_gpu, lazy = lazy), mat)),
                 "`m`", fixed = TRUE, class = "cuplyr_error_unsupported_class")
  }
})

test_that("the class and groups of the result are dplyr's", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = 3:4)
  x <- list(a = 1, l = list(2))
  xs <- stats::setNames(list(tibble::tibble(a = 1:2), tibble::tibble(a = 3L, l = list(1))), c("p", NA))
  fd <- tibble::tibble(f = factor(c("a", "a"), levels = c("a", "b")), v = 1:2)
  fl <- tibble::tibble(f = factor("a", levels = c("a", "b")), l = list(1))
  bdf <- data.frame(a = 1:2)
  bl <- tibble::tibble(a = 3L, l = list(1))
  for (lazy in c(FALSE, TRUE)) {
    # a named list input
    g <- tbl_gpu(df, lazy = lazy)
    expect_identical(bind_rows(g, x), dplyr::bind_rows(df, x))
    expect_identical(dplyr::bind_rows(g, x), dplyr::bind_rows(df, x))
    expect_identical(bind_rows(group_by(g, a), x), dplyr::bind_rows(dplyr::group_by(df, a), x))
    # NA names with .id
    gs <- xs
    gs[[1]] <- tbl_gpu(xs[[1]], lazy = lazy)
    expect_identical(bind_rows(gs, .id = "id"), dplyr::bind_rows(xs, .id = "id"))
    # a grouped and a bare data.frame first input
    expect_identical(bind_rows(group_by(tbl_gpu(fd, lazy = lazy), f, .drop = FALSE), fl),
                     dplyr::bind_rows(dplyr::group_by(fd, f, .drop = FALSE), fl))
    expect_identical(bind_rows(tbl_gpu(bdf, lazy = lazy), bl), dplyr::bind_rows(bdf, bl))
  }
})

test_that("bind_cols() and cbind() keep a grouped first input's groups", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = c(1L, 1L, 2L))
  l <- tibble::tibble(l = list(1, "x", NULL))
  expected <- dplyr::bind_cols(dplyr::group_by(df, a), l)
  for (lazy in c(FALSE, TRUE)) {
    g <- group_by(tbl_gpu(df, lazy = lazy), a)
    expect_identical(bind_cols(g, l), expected)
    expect_identical(dplyr::bind_cols(g, l), expected)
    expect_identical(cbind(g, l), expected)
  }
})

test_that("only the first input's groups survive a list-column bind_rows()", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = 1:2, b = c("u", "v"))
  l <- tibble::tibble(a = 3L, l = list(1:3))
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(df, lazy = lazy)
    expect_identical(bind_rows(l, group_by(g, b)), dplyr::bind_rows(l, dplyr::group_by(df, b)))
    expect_identical(bind_rows(g, l, group_by(g, b)), dplyr::bind_rows(df, l, dplyr::group_by(df, b)))
  }
})

test_that("a column with no GPU form that is not a list keeps the upload error", {
  skip_if_no_gpu()
  dt <- tibble::tibble(a = 1L, d = as.difftime(1, units = "secs"))
  expect_error(bind_rows(tbl_gpu(tibble::tibble(a = 2L)), dt), class = "cuplyr_error_unsupported_class")
})
