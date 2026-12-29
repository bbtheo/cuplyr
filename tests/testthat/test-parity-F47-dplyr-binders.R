# dplyr::bind_rows() / dplyr::bind_cols() / purrr::map_dfr() over tbl_gpu inputs
# (e.g. group_split() pieces) bind on the GPU and give exactly what the direct
# route gives (gpu_bind_rows() / gpu_bind_cols(), the route of rbind() and
# cbind()). purrr::list_rbind() rejects a
# non-data.frame element before any cuplyr code runs (is.data.frame() does not
# dispatch), so it stays unsupported, as do direct vctrs::vec_rbind() /
# vec_cbind() calls.

use_dplyr("mutate", "filter", "select", "group_by", "group_split")

f47_df <- function() {
  tibble::tibble(
    g = c(1L, 1L, 2L, 3L, 3L, 3L),
    x = c(1.5, NA, 3, 4, -2, 0),
    s = c("a", NA, "c", "d", "e", "a"),
    f = factor(c("u", "v", NA, "u", "w", "v"), levels = c("w", "v", "u")),
    d = as.Date(c("2020-01-01", NA, "2021-06-30", "1999-12-31", "2000-02-29", "2024-01-01")),
    t = as.POSIXct(c(0, 3600, NA, 86400, 1e9, 1.5e9), origin = "1970-01-01", tz = "UTC"),
    b = c(TRUE, NA, FALSE, TRUE, FALSE, NA)
  )
}

f47_mode <- function(x) .subset2(x, "exec_mode") %||% "eager"

# `via` (a dplyr/purrr binder over tbl_gpu inputs) must give the same tbl_gpu
# as `ref` (the direct route, gpu_bind_rows() / gpu_bind_cols()): class, rows,
# column types, groups, mode.
f47_expect_same_as_cuplyr <- function(via, ref) {
  expect_true(is_tbl_gpu(via))
  expect_true(is_tbl_gpu(ref))
  expect_identical(class(via), class(ref))
  expect_identical(dplyr::group_vars(via), dplyr::group_vars(ref))
  expect_identical(f47_mode(via), f47_mode(ref))
  expect_identical(collect(via), collect(ref))
}

# dplyr::bind_rows(...) gives the tbl_gpu of gpu_bind_rows(...); returns it.
f47_same_rows <- function(...) {
  via <- dplyr::bind_rows(...)
  f47_expect_same_as_cuplyr(via, gpu_bind_rows(...))
  invisible(via)
}

# Both must fail with the same class and message (the call may differ).
f47_expect_same_error_as_cuplyr <- function(via, ref, class) {
  v <- rlang::catch_cnd(via, "error")
  r <- rlang::catch_cnd(ref, "error")
  expect_s3_class(r, class)
  expect_s3_class(v, class)
  if (!is.null(v) && !is.null(r)) {
    expect_identical(conditionMessage(v), conditionMessage(r))
  }
  invisible(v)
}

f47_same_rows_error <- function(..., class) {
  f47_expect_same_error_as_cuplyr(dplyr::bind_rows(...), gpu_bind_rows(...), class)
}

f47_call_text <- function(e) paste(deparse(e$call), collapse = " ")

# Run `expr` with every host download path disabled.
f47_no_download <- function(expr) {
  testthat::local_mocked_bindings(
    gpu_collect = function(...) stop("F47: a tbl_gpu was downloaded"),
    gpu_head = function(...) stop("F47: a tbl_gpu was downloaded"),
    .package = "cuplyr"
  )
  force(expr)
}

# --- group_split() -> bind round trip against real dplyr ------------------------

test_that("dplyr::bind_rows(group_split()) matches dplyr (eager and lazy)", {
  skip_if_no_gpu()
  expect_dplyr_both(f47_df(), function(d) dplyr::bind_rows(group_split(group_by(d, g))))
})

test_that("dplyr::bind_rows(group_split(), .id =) matches dplyr", {
  skip_if_no_gpu()
  expect_dplyr_both(f47_df(), function(d) dplyr::bind_rows(group_split(d, g), .id = "piece"))
  expect_same_as_dplyr(f47_df(), function(d) {
    pieces <- stats::setNames(as.list(group_split(d, g)), c("one", "two", "three"))
    dplyr::bind_rows(pieces, .id = "k")
  })
})

test_that("purrr::map_dfr() over group_split() pieces matches dplyr", {
  skip_if_no_gpu()
  skip_if_not_installed("purrr")
  expect_dplyr_both(f47_df(), function(d) {
    purrr::map_dfr(group_split(d, g), function(p) mutate(p, y = x * 2))
  })
  expect_dplyr_both(f47_df(), function(d) {
    pieces <- stats::setNames(as.list(group_split(d, g)), c("a", "b", "c"))
    purrr::map_dfr(pieces, function(p) select(p, g, x), .id = "src")
  })
})

test_that("dplyr::bind_rows(a, b) of two tables matches dplyr and keeps the first's groups", {
  skip_if_no_gpu()
  expect_dplyr_both(f47_df(), function(d) {
    dplyr::bind_rows(group_by(filter(d, g < 3), g), filter(d, g == 3))
  })
  # different column sets: union of columns, NA padding, first's column order
  expect_dplyr_both(f47_df(), function(d) dplyr::bind_rows(select(d, x, s), select(d, b, x)))
})

# --- Same result as the direct route: classes, types, groups, mode -----------

test_that("dplyr::bind_rows() gives the direct route's class, groups and mode (eager and lazy pieces)", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    pieces <- group_split(tbl_gpu(f47_df(), lazy = lazy), g)
    f47_same_rows(pieces)
    f47_same_rows(pieces, .id = "id")
    f47_same_rows(pieces[[3]], pieces[[1]])
    gb <- group_by(tbl_gpu(f47_df(), lazy = lazy), g, .drop = FALSE)
    f47_same_rows(gb, gb)
  }
})

test_that("dplyr::bind_rows() unifies types like the direct route and like dplyr", {
  skip_if_no_gpu()
  a <- tibble::tibble(
    f = factor(c("x", "y"), levels = c("y", "x")),
    n = c(1L, NA),
    z = c(NA, NA),
    d = as.Date(c("2020-01-01", NA))
  )
  b <- tibble::tibble(
    f = factor(c("q", NA, "x"), levels = c("x", "q")),
    n = c(2.5, NA, 4),
    z = c(1.5, NA, 2),
    t = as.POSIXct(c(0, NA, 60), origin = "1970-01-01", tz = "UTC")
  )
  ga <- tbl_gpu(a)
  gb <- tbl_gpu(b)
  expect_identical(collect(f47_same_rows(ga, gb)), dplyr::bind_rows(a, b))
  out <- f47_same_rows(list(gb, ga), .id = "src")
  expect_identical(collect(out), dplyr::bind_rows(list(b, a), .id = "src"))
})

test_that("zero-row pieces and a single piece bind like the direct route", {
  skip_if_no_gpu()
  g <- tbl_gpu(f47_df())
  empty <- filter(g, g > 100)
  out <- f47_same_rows(empty, g)
  expect_identical(collect(out), dplyr::bind_rows(f47_df()[0, ], f47_df()))
  f47_same_rows(empty, empty)
  f47_same_rows(g)
  f47_same_rows(list(g))
})

test_that("dplyr::bind_rows() flattens and drops NULLs like the direct route", {
  skip_if_no_gpu()
  g1 <- tbl_gpu(f47_df()[1:2, ])
  g2 <- tbl_gpu(f47_df()[3:6, ])
  f47_same_rows(list(g1, NULL), NULL, list(g2))
  # a nested unnamed list is flattened only one level by dplyr: still an error
  f47_same_rows_error(g1, list(list(g2)), class = "rlang_error")
  # a spliced argument is evaluated once
  n <- 0L
  mk <- function() { n <<- n + 1L; list(g1, g2) }
  out <- dplyr::bind_rows(!!!mk())
  expect_identical(n, 1L)
  f47_expect_same_as_cuplyr(out, gpu_bind_rows(g1, g2))
})

test_that("a vctrs call on a tbl_gpu inside dplyr::bind_rows()'s arguments still works", {
  skip_if_no_gpu()
  g <- tbl_gpu(f47_df())
  out <- f47_same_rows(vctrs::vec_slice(g, c(2L, 1L)), g)
  expect_identical(collect(out), dplyr::bind_rows(f47_df()[c(2, 1), ], f47_df()))
  # nested binders: the inner map_dfr() result feeds the outer bind
  skip_if_not_installed("purrr")
  pieces <- group_split(g, g)
  nested <- dplyr::bind_rows(purrr::map_dfr(pieces, identity), pieces[[1]])
  f47_expect_same_as_cuplyr(nested, gpu_bind_rows(gpu_bind_rows(pieces), pieces[[1]]))
})

# --- Mixed inputs: the tibble is uploaded, the tbl_gpu is never downloaded ------

test_that("dplyr::bind_rows() of a tbl_gpu and a tibble returns cuplyr's tbl_gpu without downloading", {
  skip_if_no_gpu()
  tb <- f47_df()[1:2, ]
  df <- as.data.frame(f47_df()[3:4, ])
  g <- tbl_gpu(f47_df()[5:6, ])
  out1 <- f47_no_download(dplyr::bind_rows(tb, g))
  out2 <- f47_no_download(dplyr::bind_rows(g, tb))
  out3 <- f47_no_download(dplyr::bind_rows(df, g, tb))
  f47_expect_same_as_cuplyr(out1, gpu_bind_rows(tb, g))
  f47_expect_same_as_cuplyr(out2, gpu_bind_rows(g, tb))
  f47_expect_same_as_cuplyr(out3, gpu_bind_rows(df, g, tb))
  expect_identical(collect(out1), dplyr::bind_rows(tb, f47_df()[5:6, ]))
})

test_that("binding 100 lazy and eager pieces through dplyr and purrr never downloads", {
  skip_if_no_gpu()
  n <- 20000L
  big <- tibble::tibble(k = rep_len(1:100, n), v = as.double(seq_len(n)), w = rep_len(c("p", "q", NA), n))
  for (lazy in c(FALSE, TRUE)) {
    pieces <- group_split(tbl_gpu(big, lazy = lazy), k)
    expect_length(pieces, 100L)
    out <- f47_no_download(dplyr::bind_rows(pieces))
    expect_true(is_tbl_gpu(out))
    f47_expect_same_as_cuplyr(out, gpu_bind_rows(pieces))
    if (requireNamespace("purrr", quietly = TRUE)) {
      out_p <- f47_no_download(purrr::map_dfr(pieces, identity, .id = "i"))
      f47_expect_same_as_cuplyr(out_p, gpu_bind_rows(pieces, .id = "i"))
    }
  }
})

# --- Errors: the same class and message as the direct route ------------------

test_that("dplyr::bind_rows() errors with the direct route's class and message", {
  skip_if_no_gpu()
  gx <- tbl_gpu(tibble::tibble(x = c(1, 2)))
  gs <- tbl_gpu(tibble::tibble(x = c("a", "b")))
  f47_same_rows_error(gx, gs, class = "vctrs_error_incompatible_type")
  f47_same_rows_error(gx, tibble::tibble(x = "a"), class = "vctrs_error_incompatible_type")
  f47_same_rows_error(gx, 1:3, class = "rlang_error")
  f47_same_rows_error(gx, gx, .id = 5, class = "rlang_error")
  skip_if_not_installed("purrr")
  f47_expect_same_error_as_cuplyr(
    purrr::map_dfr(list(gx, gs), identity), gpu_bind_rows(gx, gs),
    "vctrs_error_incompatible_type"
  )
})

test_that("a named list of tables before the first tbl_gpu gets the clear bind error from dplyr's binder and from rbind()", {
  skip_if_no_gpu()
  g <- tbl_gpu(data.frame(x = 1:3))
  g2 <- tbl_gpu(data.frame(x = 4:6))
  for (f in list(dplyr::bind_rows, rbind)) {
    e <- rlang::catch_cnd(f(list(a = g2), g), "error")
    expect_s3_class(e, "cuplyr_error_bind_unsupported")
    expect_match(conditionMessage(e), "named list of tbl_gpu")
    expect_false(grepl("bind_row_as_df|dots\\[\\[", f47_call_text(e)))
  }
  # a data frame that already holds a tbl_gpu column
  df <- vctrs::new_data_frame(list(a = g2), n = 3L)
  expect_error(dplyr::bind_rows(df, g), class = "cuplyr_error_bind_unsupported")
  expect_error(gpu_bind_rows(df, g), class = "cuplyr_error_bind_unsupported")
})

test_that("a named list of tables after the first tbl_gpu errors with the call of the binder", {
  skip_if_no_gpu()
  g <- tbl_gpu(data.frame(x = 1:3))
  g2 <- tbl_gpu(data.frame(x = 4:6))
  # spelled out, not looped over the functions: the error's call is checked
  errors <- list(bind_rows = rlang::catch_cnd(dplyr::bind_rows(g, list(a = g2)), "error"),
                 rbind = rlang::catch_cnd(rbind(g, list(a = g2)), "error"))
  for (binder in names(errors)) {
    e <- errors[[binder]]
    expect_s3_class(e, "cuplyr_error_bind_unsupported")
    expect_match(f47_call_text(e), binder, fixed = TRUE)
    expect_false(grepl("bind_row_as_df", f47_call_text(e)))
  }
})

# --- bind_cols(): the same hook -------------------------------------------------

test_that("dplyr::bind_cols() over tbl_gpu inputs matches dplyr and the direct route", {
  skip_if_no_gpu()
  expect_dplyr_both(f47_df(), function(d) dplyr::bind_cols(select(d, g, x), select(d, s, f)))
  g <- tbl_gpu(f47_df())
  a <- select(g, g, x)
  b <- select(g, x, s)
  f47_expect_same_as_cuplyr(
    suppressMessages(dplyr::bind_cols(a, b)), suppressMessages(gpu_bind_cols(a, b))
  )
  f47_expect_same_as_cuplyr(
    dplyr::bind_cols(a, b, .name_repair = "minimal"),
    gpu_bind_cols(a, b, .name_repair = "minimal")
  )
  tb <- tibble::tibble(z = 1:6)
  f47_expect_same_as_cuplyr(
    f47_no_download(dplyr::bind_cols(tb, a)), gpu_bind_cols(tb, a)
  )
  f47_expect_same_error_as_cuplyr(
    dplyr::bind_cols(a, tibble::tibble(z = 1:2)),
    gpu_bind_cols(a, tibble::tibble(z = 1:2)),
    "vctrs_error_incompatible_size"
  )
})

test_that("dplyr::bind_cols() with a .name_repair cuplyr doesn't take is a clear error", {
  skip_if_no_gpu()
  a <- tbl_gpu(data.frame(x = 1:3))
  b <- tbl_gpu(data.frame(x = 4:6))
  for (rep in list("unique_quiet", toupper, ~ toupper(.x))) {
    e <- rlang::catch_cnd(dplyr::bind_cols(a, b, .name_repair = rep), "error")
    expect_s3_class(e, "cuplyr_error_bind_unsupported")
    expect_false(inherits(e, "cuplyr_error_vctrs_bind_unsupported"))
    msg <- conditionMessage(e)
    expect_match(msg, ".name_repair", fixed = TRUE)
    for (v in c("unique", "universal", "check_unique", "minimal")) {
      expect_match(msg, v, fixed = TRUE)
    }
    expect_match(f47_call_text(e), "bind_cols", fixed = TRUE)
  }
  # the supported strings still work
  out <- collect(dplyr::bind_cols(a, b, .name_repair = "minimal"))
  expect_identical(names(out), c("x", "x"))
  expect_identical(names(collect(dplyr::bind_cols(a, b))), c("x...1", "x...2"))
})

# --- What stays unsupported, loudly ---------------------------------------------

test_that("direct vctrs::vec_rbind()/vec_cbind() on a tbl_gpu is still a clear error naming the alternatives", {
  skip_if_no_gpu()
  g1 <- tbl_gpu(tibble::tibble(x = 1:3))
  g2 <- tbl_gpu(tibble::tibble(x = 4:6))
  for (f in list(vctrs::vec_rbind, vctrs::vec_cbind)) {
    e <- rlang::catch_cnd(f(g1, g2), "error")
    expect_s3_class(e, "cuplyr_error_vctrs_bind_unsupported")
    for (alternative in c("dplyr::bind_rows()", "dplyr::bind_cols()", "list_rbind()",
                          "list_cbind()", "dplyr::bind_cols(list)")) {
      expect_match(conditionMessage(e), alternative, fixed = TRUE)
    }
  }
})

test_that("purrr::list_rbind() of tbl_gpu pieces errors (purrr rejects them before dispatch)", {
  skip_if_no_gpu()
  skip_if_not_installed("purrr")
  pieces <- group_split(tbl_gpu(f47_df()), g)
  expect_error(purrr::list_rbind(pieces), "data frame")
})
