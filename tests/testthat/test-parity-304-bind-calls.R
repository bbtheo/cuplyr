# #304: an error raised on the GPU route of a bind or a set operation names the
# user's call (`rbind()`, `cbind()`, `union_all()`, ...), never an internal
# helper such as gpu_bind_rows(). dplyr's own binders keep naming their call.

p304c_head <- function(expr) {
  err <- tryCatch({
    force(expr)
    NULL
  }, error = function(e) e)
  if (is.null(err)) testthat::fail("expected an error, none was raised")
  call <- conditionCall(err)
  list(err = err, head = if (is.null(call)) NA_character_ else deparse(call[[1L]], nlines = 1L))
}

p304c_expect_head <- function(expr, head, class = NULL) {
  got <- p304c_head(expr)
  testthat::expect_identical(got$head, head)
  if (!is.null(class)) testthat::expect_s3_class(got$err, class)
  invisible(got$err)
}

p304c_gone <- function(d, lazy) {
  unserialize(serialize(tbl_gpu(d, lazy = FALSE), NULL)) |>
    (\(g) if (lazy) dplyr::filter(g, TRUE) else g)()
}

test_that("rbind() of GPU tables names rbind() in its errors", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    a <- tbl_gpu(data.frame(x = 1), lazy = lazy)
    b <- tbl_gpu(data.frame(x = "a"), lazy = lazy)
    # no common type
    p304c_expect_head(rbind(a, b), "rbind", "vctrs_error_ptype2")
    # named inputs that are not all tables or named vectors
    p304c_expect_head(rbind(a = a, b = 1:2), "rbind", "cuplyr_error_bind_unsupported")
    # an input that is not a table or a named vector
    p304c_expect_head(rbind(a, 1:2), "rbind")
    # .id
    p304c_expect_head(rbind(a, a, .id = 1), "rbind")
    # a table whose data is gone
    gone <- unserialize(serialize(tbl_gpu(data.frame(x = 1), lazy = FALSE), NULL))
    p304c_expect_head(rbind(a, gone), "rbind", "cuplyr_error_table_invalid")
  }
})

test_that("cbind() of GPU tables names cbind() in its errors", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    a <- tbl_gpu(data.frame(x = 1:3), lazy = lazy)
    b <- tbl_gpu(data.frame(y = 1:2), lazy = lazy)
    # sizes that don't recycle
    p304c_expect_head(cbind(a, b), "cbind", "vctrs_error_incompatible_size")
    # a name repair that fails
    p304c_expect_head(cbind(a, a, .name_repair = "check_unique"), "cbind")
    # an input that is not a vector
    p304c_expect_head(cbind(a, quote(z)), "cbind")
    # a table whose data is gone
    gone <- unserialize(serialize(tbl_gpu(data.frame(z = 1:3), lazy = FALSE), NULL))
    p304c_expect_head(cbind(a, gone), "cbind", "cuplyr_error_table_invalid")
  }
})

test_that("a set operation's bind step names the set operation in its errors", {
  skip_if_no_gpu()
  d <- tibble::tibble(k = c(1L, 2L, 1L, 3L), x = c(1.5, NA, 3, 4))
  for (lazy in c(FALSE, TRUE)) {
    live <- tbl_gpu(d, lazy = lazy)
    gone <- p304c_gone(d, lazy)
    p304c_expect_head(union_all(live, gone), "union_all", "cuplyr_error_table_invalid")
    p304c_expect_head(union_all(gone, live), "union_all", "cuplyr_error_table_invalid")
    p304c_expect_head(union(live, gone), "union", "cuplyr_error_table_invalid")
    p304c_expect_head(union(gone, live), "union", "cuplyr_error_table_invalid")
    p304c_expect_head(symdiff(live, gone), "symdiff", "cuplyr_error_table_invalid")
    p304c_expect_head(symdiff(gone, live), "symdiff", "cuplyr_error_table_invalid")
  }
})

test_that("dplyr's own binders keep naming dplyr's call for a tbl_gpu", {
  skip_if_no_gpu()
  a <- tbl_gpu(data.frame(x = 1), lazy = FALSE)
  b <- tbl_gpu(data.frame(x = "a"), lazy = FALSE)
  err <- p304c_expect_head(dplyr::bind_rows(a, b), "dplyr::bind_rows", "vctrs_error_ptype2")
  expect_match(conditionMessage(err), "Can't combine `..1$x` <double> and `..2$x` <character>.",
               fixed = TRUE)
  p304c_expect_head(
    dplyr::bind_cols(tbl_gpu(data.frame(x = 1:3), lazy = FALSE),
                     tbl_gpu(data.frame(y = 1:2), lazy = FALSE)),
    "dplyr::bind_cols", "vctrs_error_incompatible_size"
  )
})
