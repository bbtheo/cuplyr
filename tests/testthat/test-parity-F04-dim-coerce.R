# F04: dim()/nrow()/ncol() on lazy tables, coercion
# (as.data.frame, as_tibble, as.list, as.matrix, collect() keeping groups),
# rbind/cbind, and `[` resetting .drop when no group column survives.

f04d_df <- data.frame(
  g = c("a", "b", "a", "c", "b"),
  x = c(1.5, 2, NA, 4.5, 0),
  i = c(1L, NA, 3L, 4L, 5L),
  s = c("p", "q", NA, "s", "t"),
  f = factor(c("u", "v", "u", NA, "v"), levels = c("u", "v", "w")),
  d = as.Date("2024-01-01") + c(0L, 1L, NA, 3L, 4L),
  l = c(TRUE, NA, FALSE, TRUE, FALSE)
)
f04d_tibble <- tibble::as_tibble(f04d_df)

# The rows of a tbl_gpu, ungrouped
f04d_rows <- function(x) tibble::as_tibble(collect(x))

f04d_label <- function(p, lazy) {
  paste(if (lazy) "lazy" else "eager", paste(deparse(body(p)), collapse = " "))
}

# `out` has the groups and `.drop` of the grouped_df or tibble `want`
f04d_same_grouping <- function(out, want, info = NULL) {
  expect_identical(dplyr::group_vars(out), dplyr::group_vars(want), info = info)
  expect_identical(dplyr::group_by_drop_default(out), dplyr::group_by_drop_default(want), info = info)
}

f04d_no_exec <- function(expr) {
  testthat::local_mocked_bindings(
    lower_and_execute = function(...) stop("F04: unexpected plan execution"),
    compute = function(...) stop("F04: unexpected compute()"),
    gpu_collect = function(...) stop("F04: unexpected gpu_collect()"),
    .package = "cuplyr"
  )
  force(expr)
}

# ---------------------------------------------------------------------------
# dim / nrow / ncol

test_that("dim(), nrow(), NROW() of a lazy table reflect its pending ops", {
  skip_if_no_gpu()
  pipelines <- list(
    function(t) dplyr::filter(t, i > 2L),
    function(t) dplyr::filter(t, i > 100L),
    function(t) dplyr::mutate(dplyr::filter(t, !is.na(x)), y = x * 2),
    function(t) dplyr::summarise(dplyr::group_by(t, g), n = dplyr::n()),
    function(t) dplyr::select(dplyr::slice_head(t, n = 2), g, x),
    function(t) dplyr::distinct(t, g)
  )
  for (p in pipelines) {
    label <- paste(deparse(body(p)), collapse = " ")
    oracle <- p(f04d_tibble)
    lz <- p(tbl_gpu(f04d_df, lazy = TRUE))
    eg <- p(tbl_gpu(f04d_df, lazy = FALSE))
    expect_identical(dim(lz), dim(oracle), info = label)
    expect_identical(nrow(lz), nrow(oracle), info = label)
    expect_identical(NROW(lz), NROW(oracle), info = label)
    expect_identical(ncol(lz), ncol(oracle), info = label)
    expect_identical(dim(eg), dim(oracle), info = label)
  }
})

test_that("nrow() on a lazy table does not change the caller's object", {
  skip_if_no_gpu()
  lzf <- dplyr::filter(tbl_gpu(f04d_df, lazy = TRUE), i > 2L)
  before <- unclass(lzf)
  n <- nrow(lzf)
  expect_identical(n, 3L)
  after <- unclass(lzf)
  expect_identical(after$lazy_ops, before$lazy_ops)
  expect_identical(after$schema, before$schema)
  expect_identical(after$exec_mode, "lazy")
  expect_identical(nrow(lzf), 3L)
  expect_identical(nrow(collect(lzf)), 3L)
})

test_that("ncol() and length() of a lazy table come from the schema without executing", {
  skip_if_no_gpu()
  lz <- dplyr::mutate(dplyr::filter(tbl_gpu(f04d_df, lazy = TRUE), i > 2L), y = x + 1, z = i * 2L)
  expect_identical(f04d_no_exec(ncol(lz)), 9L)
  expect_identical(f04d_no_exec(NCOL(lz)), 9L)
  expect_identical(f04d_no_exec(length(lz)), 9L)
  lz2 <- dplyr::select(dplyr::filter(tbl_gpu(f04d_df, lazy = TRUE), i > 2L), g, x)
  expect_identical(f04d_no_exec(ncol(lz2)), 2L)
  # the row count does run it
  expect_error(f04d_no_exec(nrow(lz2)), "unexpected")
  expect_error(f04d_no_exec(dim(lz2)), "unexpected")
})

test_that("dim() of an eager table or a lazy table without pending ops does not execute", {
  skip_if_no_gpu()
  expect_identical(f04d_no_exec(dim(tbl_gpu(f04d_df, lazy = FALSE))), c(5L, 7L))
  expect_identical(f04d_no_exec(dim(tbl_gpu(f04d_df, lazy = TRUE))), c(5L, 7L))
  expect_identical(f04d_no_exec(nrow(tbl_gpu(f04d_df, lazy = TRUE))), 5L)
})

test_that("x[nrow(x), ] on a lazy table with pending ops picks the right row", {
  skip_if_no_gpu()
  oracle <- dplyr::filter(f04d_tibble, i > 2L)
  lzf <- dplyr::filter(tbl_gpu(f04d_df, lazy = TRUE), i > 2L)
  expect_identical(f04d_rows(lzf[nrow(lzf), ]), oracle[nrow(oracle), ])
  expect_identical(
    f04d_rows(lzf[seq_len(nrow(lzf) - 1L), "s"]),
    oracle[seq_len(nrow(oracle) - 1L), "s"]
  )
})

# ---------------------------------------------------------------------------
# coercion

test_that("as.data.frame() returns the base data.frame tibble would", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(f04d_df, lazy = lazy)
    expect_identical(as.data.frame(gt), as.data.frame(f04d_tibble))
    expect_identical(
      as.data.frame(dplyr::group_by(gt, g, .drop = FALSE)),
      as.data.frame(dplyr::group_by(f04d_tibble, g, .drop = FALSE))
    )
    p <- function(t) dplyr::mutate(dplyr::filter(t, i > 2L), y = i * 2L)
    expect_identical(as.data.frame(p(gt)), as.data.frame(p(f04d_tibble)))
    expect_identical(as.data.frame(p(gt)[0, ]), as.data.frame(p(f04d_tibble)[0, ]))
  }
})

test_that("as_tibble() works on grouped and lazy tables and drops the groups", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(f04d_df, lazy = lazy)
    expect_identical(tibble::as_tibble(gt), f04d_tibble)
    expect_identical(dplyr::as_tibble(gt), f04d_tibble)
    expect_identical(
      tibble::as_tibble(dplyr::group_by(gt, g, l)),
      tibble::as_tibble(dplyr::group_by(f04d_tibble, g, l))
    )
    p <- function(t) dplyr::arrange(dplyr::filter(t, i > 2L), dplyr::desc(i))
    expect_identical(tibble::as_tibble(p(gt)), p(f04d_tibble))
  }
})

test_that("as.list(), lapply() and sapply() see the columns", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(f04d_df, lazy = lazy)
    expect_identical(as.list(gt), as.list(f04d_tibble))
    expect_identical(lapply(gt, class), lapply(f04d_tibble, class))
    expect_identical(sapply(gt, function(v) sum(is.na(v))), sapply(f04d_tibble, function(v) sum(is.na(v))))
    lzf <- dplyr::filter(gt, i > 2L)
    expect_identical(as.list(lzf), as.list(dplyr::filter(f04d_tibble, i > 2L)))
  }
})

test_that("as.matrix() matches tibble", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(f04d_df, lazy = lazy)
    expect_identical(as.matrix(dplyr::select(gt, x, i)), as.matrix(dplyr::select(f04d_tibble, x, i)))
    expect_identical(as.matrix(gt), as.matrix(f04d_tibble))
  }
})

test_that("collect() keeps the groups of a grouped tbl_gpu, as dplyr/dbplyr collect() do", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(f04d_df, lazy = lazy)
    pipelines <- list(
      function(t) dplyr::group_by(t, g),
      function(t) dplyr::group_by(t, g, .drop = FALSE),
      function(t) dplyr::group_by(t, f, .drop = FALSE),
      function(t) dplyr::filter(dplyr::group_by(t, g, l), i > 1L),
      function(t) dplyr::arrange(dplyr::summarise(dplyr::group_by(t, g, l), n = dplyr::n()), g, l),
      function(t) dplyr::mutate(dplyr::group_by(t, g), m = mean(x, na.rm = TRUE)),
      function(t) dplyr::filter(dplyr::group_by(t, g), i > 100L)
    )
    for (p in pipelines) {
      label <- f04d_label(p, lazy)
      out <- collect(p(gt))
      expected <- p(f04d_tibble)
      expect_s3_class(out, "grouped_df")
      expect_identical(out, expected, info = label)
    }
    # ungrouped stays a plain tibble
    expect_identical(collect(dplyr::ungroup(dplyr::group_by(gt, g))), f04d_tibble)
    # (the input is a plain data.frame, which stays one: F31)
    expect_identical(class(collect(gt)), class(f04d_df))
  }
})

# ---------------------------------------------------------------------------
# rbind / cbind

test_that("rbind() of tbl_gpus row-binds on the GPU like rbind() of tibbles", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(f04d_df, lazy = lazy)
    out <- rbind(gt, gt)
    expect_true(is_tbl_gpu(out))
    expect_identical(f04d_rows(out), rbind(f04d_tibble, f04d_tibble))
    out3 <- rbind(gt, dplyr::filter(gt, i > 2L), gt)
    expect_identical(
      f04d_rows(out3),
      rbind(f04d_tibble, dplyr::filter(f04d_tibble, i > 2L), f04d_tibble)
    )
    out_df <- rbind(gt, f04d_df[1:2, ])
    expect_true(is_tbl_gpu(out_df))
    expect_identical(f04d_rows(out_df), rbind(f04d_tibble, f04d_df[1:2, ]))
    gd <- dplyr::group_by(gt, g)
    ogd <- dplyr::group_by(f04d_tibble, g)
    out_g <- rbind(gd, gd)
    expect_identical(dplyr::group_vars(out_g), dplyr::group_vars(rbind(ogd, ogd)))
    expect_identical(collect(out_g), rbind(ogd, ogd))
  }
})

test_that("cbind() of tbl_gpus column-binds on the GPU", {
  skip_if_no_gpu()
  other <- data.frame(y = 5:1, w = letters[1:5])
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(f04d_df, lazy = lazy)
    out <- cbind(gt, tbl_gpu(other, lazy = lazy))
    expect_true(is_tbl_gpu(out))
    expect_identical(
      f04d_rows(out),
      tibble::as_tibble(cbind(f04d_tibble, tibble::as_tibble(other)))
    )
    out2 <- cbind(dplyr::select(gt, g, x), other)
    expect_true(is_tbl_gpu(out2))
    expect_identical(
      f04d_rows(out2),
      tibble::as_tibble(cbind(dplyr::select(f04d_tibble, g, x), other))
    )
  }
})

# ---------------------------------------------------------------------------
# .drop

test_that("x[, j] that drops every group column resets .drop like dplyr", {
  skip_if_no_gpu()
  oracle <- dplyr::group_by(f04d_tibble, g, .drop = FALSE)
  for (lazy in c(FALSE, TRUE)) {
    gd <- dplyr::group_by(tbl_gpu(f04d_df, lazy = lazy), g, .drop = FALSE)
    for (fn in list(function(t) t[, "x"], function(t) t["x"], function(t) t[2:3, c("x", "s")])) {
      out <- fn(gd)
      o <- fn(oracle)
      f04d_same_grouping(out, o)
      expect_identical(dplyr::group_by_drop_default(dplyr::group_by(out, x)),
                       dplyr::group_by_drop_default(dplyr::group_by(o, x)))
    }
    kept <- gd[, c("g", "x")]
    expect_identical(dplyr::group_by_drop_default(kept), FALSE)
  }
})

test_that("collect() keeps .drop = FALSE through verbs after group_by()", {
  skip_if_no_gpu()
  df <- data.frame(
    f = factor(c("a", "b", "a", "b"), levels = c("a", "b", "c")),
    x = c(3L, 1L, 2L, 5L),
    s = c("p", "q", "r", "s")
  )
  oracle_in <- tibble::as_tibble(df)
  pipelines <- list(
    function(t) dplyr::arrange(dplyr::group_by(t, f, .drop = FALSE), x),
    function(t) dplyr::mutate(dplyr::group_by(t, f, .drop = FALSE), y = x * 2L),
    function(t) dplyr::filter(dplyr::group_by(t, f, .drop = FALSE), x > 1L),
    function(t) dplyr::select(dplyr::group_by(t, f, .drop = FALSE), f, x),
    function(t) dplyr::rename(dplyr::group_by(t, f, .drop = FALSE), ff = f),
    function(t) dplyr::arrange(dplyr::mutate(dplyr::group_by(t, f, .drop = FALSE), y = -x), y)
  )
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(df, lazy = lazy)
    for (p in pipelines) {
      label <- f04d_label(p, lazy)
      out <- p(gt)
      expected <- p(oracle_in)
      expect_identical(dplyr::group_by_drop_default(out), FALSE, info = label)
      expect_identical(collect(out), expected, info = label)
      expect_identical(
        dplyr::summarise(collect(out), n = dplyr::n()),
        dplyr::summarise(expected, n = dplyr::n()),
        info = label
      )
    }
  }
})

test_that("count(), add_count(), slice_sample() and regrouping keep .drop = FALSE", {
  skip_if_no_gpu()
  df <- data.frame(
    f = factor(c("a", "b", "a", "b"), levels = c("a", "b", "c")),
    g = c("p", "q", "p", "p"),
    x = c(3L, 1L, 2L, 5L)
  )
  oracle_in <- dplyr::group_by(tibble::as_tibble(df), f, .drop = FALSE)
  pipelines <- list(
    function(t) dplyr::count(t, g),
    function(t) dplyr::add_count(t, g),
    function(t) dplyr::slice_sample(t, n = 1),
    function(t) dplyr::group_by(t, f, g),
    function(t) dplyr::group_by(t, g, .add = TRUE)
  )
  for (lazy in c(FALSE, TRUE)) {
    gt <- dplyr::group_by(tbl_gpu(df, lazy = lazy), f, .drop = FALSE)
    for (p in pipelines) {
      label <- f04d_label(p, lazy)
      out <- p(gt)
      expected <- p(oracle_in)
      f04d_same_grouping(out, expected, label)
      expect_identical(dplyr::n_groups(collect(out)), dplyr::n_groups(expected), info = label)
    }
  }
})

test_that("a join that removes every group column leaves .drop = TRUE for the next group_by()", {
  skip_if_no_gpu()
  df <- data.frame(f = factor(c("a", "b"), levels = c("a", "b", "c")), k = 1:2)
  y <- data.frame(k = 1:2, f = c("u", "v"))
  p_join <- function(t, u) dplyr::left_join(dplyr::group_by(t, f, .drop = FALSE), u, by = "k")
  oj <- p_join(tibble::as_tibble(df), tibble::as_tibble(y))
  for (lazy in c(FALSE, TRUE)) {
    j <- p_join(tbl_gpu(df, lazy = lazy), tbl_gpu(y, lazy = lazy))
    f04d_same_grouping(j, oj)
    o <- dplyr::group_by(j, f.x)
    oo <- dplyr::group_by(oj, f.x)
    expect_identical(dplyr::group_by_drop_default(o), dplyr::group_by_drop_default(oo))
    expect_identical(dplyr::n_groups(o), dplyr::n_groups(oo))
    expect_identical(collect(o), oo)
    expect_identical(dplyr::summarise(collect(o), n = dplyr::n()), dplyr::summarise(oo, n = dplyr::n()))
    # ungrouping explicitly also reports TRUE
    expect_identical(
      dplyr::group_by_drop_default(dplyr::ungroup(dplyr::group_by(tbl_gpu(df, lazy = lazy), f, .drop = FALSE))),
      TRUE
    )
  }
})

test_that(".drop = FALSE survives joins and a group-column rename; resets when ungrouped", {
  skip_if_no_gpu()
  df <- data.frame(f = factor(c("a", "b", "a"), levels = c("a", "b", "c")), x = c(3L, 1L, 2L))
  other <- data.frame(f = factor(c("a", "b"), levels = c("a", "b", "c")), y = c(10, 20))
  drop_of <- dplyr::group_by_drop_default
  for (lazy in c(FALSE, TRUE)) {
    g <- dplyr::group_by(tbl_gpu(df, lazy = lazy), f, .drop = FALSE)
    expect_false(drop_of(dplyr::left_join(g, tbl_gpu(other, lazy = lazy), by = "f")))
    expect_false(drop_of(dplyr::distinct(g, f, x)))
    # no grouping left: back to the default, as for a grouped_df
    expect_true(drop_of(dplyr::summarise(g, n = dplyr::n(), .groups = "drop")))
    last_dropped <- dplyr::summarise(g, n = dplyr::n())
    expect_identical(dplyr::group_vars(last_dropped), character())
    expect_true(drop_of(last_dropped))
    # a pick() that resolves to no column leaves the table ungrouped (a bare
    # tidyselect helper is an error in dplyr, F13)
    none <- dplyr::group_by(g, dplyr::pick(dplyr::any_of("zz")), .drop = FALSE)
    expect_identical(dplyr::group_vars(none), character())
    expect_true(drop_of(none))
    expect_true(.subset2(none, "group_drop"))
    # vctrs restore of a frame that lost every group column
    restored <- vctrs::vec_restore(data.frame(k = 1:2), g)
    expect_identical(dplyr::group_vars(restored), character())
    expect_true(drop_of(restored))
    expect_identical(dplyr::n_groups(dplyr::group_by(restored, k)), 2L)
  }
})

test_that("rbind()/cbind()/bind_cols() of grouped tables keep or drop the grouping as dplyr does", {
  skip_if_no_gpu()
  df <- data.frame(f = factor(c("a", "b"), levels = c("a", "b", "c")), k = 1:2)
  g <- dplyr::group_by(tbl_gpu(df), f, .drop = FALSE)
  og <- dplyr::group_by(tibble::as_tibble(df), f, .drop = FALSE)
  expect_false(dplyr::group_by_drop_default(rbind(g, g)))
  # with itself: ungrouped once names are repaired
  b <- suppressMessages(bind_cols(g, g))
  ob <- suppressMessages(dplyr::bind_cols(og, og))
  f04d_same_grouping(b, ob)
  expect_true(.subset2(b, "group_drop"))
  expect_identical(names(b), names(ob))
  cb <- suppressMessages(cbind(g, g))
  expect_identical(dplyr::group_vars(cb), character())
  expect_true(dplyr::group_by_drop_default(cb))
  # a group column that keeps its name stays the grouping
  other <- tbl_gpu(data.frame(z = c(TRUE, FALSE)))
  kept <- bind_cols(g, other)
  expect_identical(dplyr::group_vars(kept), "f")
  expect_false(dplyr::group_by_drop_default(kept))
  expect_identical(dplyr::group_vars(cbind(g, other)), "f")
})

test_that("internal frames are ungrouped and a CPU fallback verb still sees the grouping", {
  skip_if_no_gpu()
  gd <- dplyr::group_by(tbl_gpu(data.frame(g = c("a", "b"), x = 1:2)), g)
  expect_false(inherits(collect_frame(gd), "grouped_df"))
  expect_identical(dplyr::group_vars(dplyr::slice_min(gd, x, n = 1)), "g")
})
