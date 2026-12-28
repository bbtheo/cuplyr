# #304: an error raised on the GPU route of a bind or a set operation names the
# user's call (`rbind()`, `cbind()`, `union_all()`, ...), never an internal
# helper such as gpu_bind_rows(). dplyr's own binders keep naming their call.

p304c_head <- function(expr) {
  err <- tryCatch({
    force(expr)
    NULL
  }, error = function(e) e)
  if (is.null(err)) {
    testthat::fail("expected an error, none was raised")
    return(list(err = NULL, head = NA_character_))
  }
  call <- conditionCall(err)
  list(err = err, head = if (is.null(call)) NA_character_ else deparse(call[[1L]], nlines = 1L))
}

p304c_expect_head <- function(expr, head, class = NULL) {
  got <- p304c_head(expr)
  testthat::expect_identical(got$head, head)
  if (!is.null(class)) testthat::expect_s3_class(got$err, class)
  invisible(got$err)
}

# A table of `d` whose GPU data is gone. Lazy: a plan with a pending step on top,
# so the error comes from computing it (`d` has a numeric column `x`).
p304c_gone <- function(d, lazy) {
  g <- tbl_gpu(d, lazy = lazy)
  if (lazy) g <- dplyr::mutate(g, x = x + 1)
  out <- unserialize(serialize(g, NULL))
  stopifnot(identical(has_pending_ops(out), lazy))
  out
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
    # a table whose data is gone, either side
    gone <- p304c_gone(data.frame(x = 1), lazy)
    p304c_expect_head(rbind(a, gone), "rbind", "cuplyr_error_table_invalid")
    p304c_expect_head(rbind(gone, a), "rbind", "cuplyr_error_table_invalid")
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
    # a table whose data is gone, either side
    gone <- p304c_gone(data.frame(x = c(1, 2, 3)), lazy)
    y <- tbl_gpu(data.frame(y = 1:3), lazy = lazy)
    p304c_expect_head(cbind(y, gone), "cbind", "cuplyr_error_table_invalid")
    p304c_expect_head(cbind(gone, y), "cbind", "cuplyr_error_table_invalid")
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

test_that("rbind() and cbind() bind an input named `.call` as dplyr does", {
  skip_if_no_gpu()
  d <- data.frame(x = 1:3)
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(d, lazy = lazy)
    out <- cbind(g, .call = 4:6)
    expect_true(is_tbl_gpu(out))
    expect_identical(tibble::as_tibble(collect(out)),
                     tibble::as_tibble(dplyr::bind_cols(d, .call = 4:6)))
    out <- rbind(g, .call = c(x = 9L))
    expect_true(is_tbl_gpu(out))
    expect_identical(tibble::as_tibble(collect(out)),
                     tibble::as_tibble(dplyr::bind_rows(d, .call = c(x = 9L))))
    # .id and .name_repair still reach the bind
    expect_identical(tibble::as_tibble(collect(rbind(g, g, .id = "src"))),
                     tibble::as_tibble(dplyr::bind_rows(d, d, .id = "src")))
    expect_identical(names(collect(cbind(g, g, .name_repair = "minimal"))), c("x", "x"))
  }
})

test_that("dplyr's binders name their call when computing a restored plan fails", {
  skip_if_no_gpu()
  d <- tibble::tibble(k = c(1L, 2L, 1L, 3L), x = c(1.5, NA, 3, 4))
  for (lazy in c(FALSE, TRUE)) {
    live <- tbl_gpu(d, lazy = lazy)
    gone <- p304c_gone(d, TRUE)
    p304c_expect_head(dplyr::bind_rows(live, gone), "dplyr::bind_rows", "cuplyr_error_table_invalid")
    p304c_expect_head(dplyr::bind_rows(gone, live), "dplyr::bind_rows", "cuplyr_error_table_invalid")
    p304c_expect_head(bind_rows(list(live, gone)), "bind_rows", "cuplyr_error_table_invalid")
    p304c_expect_head(purrr::map_dfr(list(live, gone), identity), "dplyr::bind_rows",
                      "cuplyr_error_table_invalid")
    y <- tbl_gpu(tibble::tibble(y = 1:4), lazy = lazy)
    p304c_expect_head(dplyr::bind_cols(y, gone), "dplyr::bind_cols", "cuplyr_error_table_invalid")
    p304c_expect_head(dplyr::bind_cols(gone, y), "dplyr::bind_cols", "cuplyr_error_table_invalid")
    err <- p304c_head(dplyr::bind_rows(live, gone))$err
    expect_identical(rlang::format_error_call(err$call), "`dplyr::bind_rows()`")
  }
})

test_that("an out-of-memory bind names the user's call", {
  skip_if_no_gpu()
  a <- tbl_gpu(data.frame(x = c(1.5, 2.5)), lazy = FALSE)
  b <- tbl_gpu(data.frame(x = c(3.5, 4.5)), lazy = FALSE)
  y <- tbl_gpu(data.frame(y = c(1.5, 2.5)), lazy = FALSE)
  # (binding columns allocates nothing: the pending step of a lazy plan does)
  planned <- dplyr::mutate(tbl_gpu(data.frame(x = c(1.5, 2.5)), lazy = TRUE), x = x + 1)
  gpu_oom_inject(100000L)
  withr::defer(gpu_oom_inject(0L))
  p304c_expect_head(dplyr::bind_rows(a, b), "dplyr::bind_rows", "cuplyr_error_gpu_oom")
  p304c_expect_head(dplyr::bind_rows(a, planned), "dplyr::bind_rows", "cuplyr_error_gpu_oom")
  p304c_expect_head(dplyr::bind_cols(y, planned), "dplyr::bind_cols", "cuplyr_error_gpu_oom")
  p304c_expect_head(rbind(a, b), "rbind", "cuplyr_error_gpu_oom")
  p304c_expect_head(cbind(y, planned), "cbind", "cuplyr_error_gpu_oom")
})

test_that("rbind() and cbind() with a rowwise first input name rbind() and cbind()", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    a <- dplyr::rowwise(tbl_gpu(data.frame(x = c(1, 2, 3)), lazy = lazy))
    b <- tbl_gpu(data.frame(x = c("a", "b")), lazy = lazy)
    p304c_expect_head(rbind(a, b), "rbind", "vctrs_error_ptype2")
    p304c_expect_head(cbind(a, b), "cbind", "vctrs_error_incompatible_size")
    # dplyr's binder names its own call, as the user wrote it
    p304c_expect_head(dplyr::bind_rows(a, b), "dplyr::bind_rows", "vctrs_error_ptype2")
  }
})

# The heads of the calls on the stack when the error of `expr` reaches a calling
# handler around it, and the error. rlang raises its errors through signal_abort(),
# which prints them in rlang's format with a backtrace; base::stop() prints base R's.
p304c_signal_heads <- function(expr) {
  heads <- NULL
  err <- tryCatch(
    withCallingHandlers(expr, error = function(e) {
      heads <<- vapply(sys.calls(), function(cl) {
        paste(deparse(cl[[1L]], nlines = 1L), collapse = "")
      }, character(1))
    }),
    error = function(e) e
  )
  list(err = err, heads = heads)
}

p304c_expect_rlang_signal <- function(expr, head, class) {
  got <- p304c_signal_heads(expr)
  testthat::expect_s3_class(got$err, class)
  testthat::expect_s3_class(got$err, "rlang_error")
  testthat::expect_identical(deparse(conditionCall(got$err)[[1L]]), head)
  testthat::expect_false("stop" %in% got$heads)
  testthat::expect_true(any(grepl("signal_abort", got$heads, fixed = TRUE)))
  invisible(got$err)
}

test_that("dplyr's errors on the CPU route of a bind keep rlang's format", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    a <- dplyr::rowwise(tbl_gpu(data.frame(x = c(1, 2, 3)), lazy = lazy))
    b <- tbl_gpu(data.frame(x = c("a", "b")), lazy = lazy)
    p304c_expect_rlang_signal(dplyr::bind_rows(a, b), "dplyr::bind_rows", "vctrs_error_ptype2")
    p304c_expect_rlang_signal(purrr::map_dfr(list(a, b), identity), "dplyr::bind_rows",
                              "vctrs_error_ptype2")
    p304c_expect_rlang_signal(rbind(a, b), "rbind", "vctrs_error_ptype2")
    p304c_expect_rlang_signal(cbind(a, b), "cbind", "vctrs_error_incompatible_size")
    p304c_expect_rlang_signal(dplyr::bind_cols(a, b), "dplyr::bind_cols",
                              "vctrs_error_incompatible_size")
    # a vector first, a rowwise input later
    p304c_expect_rlang_signal(dplyr::bind_cols(z = 1:2, a), "dplyr::bind_cols",
                              "vctrs_error_incompatible_size")
    # a list column sends the bind to the CPU
    g <- tbl_gpu(data.frame(x = c(1, 2)), lazy = lazy)
    l <- tibble::tibble(x = "a", l = list(1))
    p304c_expect_rlang_signal(dplyr::bind_rows(g, l), "dplyr::bind_rows", "vctrs_error_ptype2")
    p304c_expect_rlang_signal(rbind(g, l), "rbind", "vctrs_error_ptype2")
  }
  # the delegation registry holds nothing once the failing binds are over
  expect_length(ls(vctrs_state$delegating, all.names = TRUE), 0L)
})

test_that("a GPU verb run during a delegated bind names its own call", {
  skip_if_no_gpu()
  r <- dplyr::rowwise(tbl_gpu(data.frame(x = c(1, 2)), lazy = FALSE))
  other <- tbl_gpu(data.frame(y = 1), lazy = FALSE)
  p304c_expect_head(
    withCallingHandlers(
      dplyr::bind_rows(r, r),
      cuplyr_cpu_fallback = function(cnd) dplyr::filter(other, nope > 0)
    ),
    "dplyr::filter"
  )
  expect_length(ls(vctrs_state$delegating, all.names = TRUE), 0L)
})
