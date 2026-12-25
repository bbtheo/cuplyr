# The order keys of order_by()/with_order()/order_by = are read by ir_cols()
# (`meta$order_reads`), also where the optimizer renames a predicate;
# union()/union_all() of an x with fixed group keys; group_trim() of a lazy
# table and its error call.

x68_df <- function() {
  data.frame(
    k = c(1L, 2L, 3L, 4L, 5L, 6L),
    o = c(4L, 3L, NA, 1L, 2L, 6L),
    x = c(1L, 5L, 3L, NA, 6L, 2L),
    g = c(1L, 1L, 2L, 2L, 2L, 1L)
  )
}

x68_same <- function(df, pipeline, ...) {
  expect_same_as_dplyr(df, pipeline, ...)
  expect_same_as_dplyr_lazy(df, pipeline, ...)
}

# the CPU fallback notices of building and collecting `make(d)`
x68_notices <- function(df, make, lazy) {
  got <- f124_capture(collect(make(tbl_gpu(df, lazy = lazy))))
  got$fallback
}

# ---- order_by() of a parenthesised call records its order key ----

test_that("order_by() of a parenthesised call stays on the GPU and keeps its order key", {
  skip_if_no_gpu()
  df <- x68_df()
  for (dot in list(quote(dplyr::order_by(o, (x + 1L))),
                   quote(dplyr::order_by(o, ((x * 2L)))),
                   quote(dplyr::order_by(o, (dplyr::min_rank(x)))))) {
    local({
      dot <- dot
      for (keep in c("all", "used", "unused")) {
        x68_same(df, function(d) dplyr::mutate(d, y = !!dot, .keep = keep))
      }
      for (lazy in c(FALSE, TRUE)) {
        expect_length(
          x68_notices(df, function(d) dplyr::mutate(d, y = !!dot), lazy), 0L
        )
      }
    })
  }
})

test_that("order_by() of a bare column goes to the CPU with a reason", {
  skip_if_no_gpu()
  df <- x68_df()
  x68_same(df, function(d) dplyr::mutate(d, y = dplyr::order_by(o, (x)), .keep = "used"))
  for (lazy in c(FALSE, TRUE)) {
    got <- x68_notices(df, function(d) dplyr::mutate(d, y = dplyr::order_by(o, (x))), lazy)
    expect_length(got, 1L)
    expect_match(got, "bare column", info = got)
  }
})

# ---- a pushed predicate renames the order keys with its columns ----

# the `meta$order_reads` and the column names of an IR tree
x68_order_reads <- function(ir) {
  if (!is.list(ir)) {
    return(character())
  }
  here <- if (is.list(ir$meta)) as.character(ir$meta$order_reads) else character()
  unique(c(here, unlist(lapply(ir$args, x68_order_reads))))
}
x68_ir_col_names <- function(ir) {
  if (!is.list(ir)) {
    return(character())
  }
  if (identical(ir$kind, "col")) {
    return(ir$name)
  }
  unique(unlist(lapply(ir$args, x68_ir_col_names)))
}

# (only the elementwise predicate moves below the rename(); the rank, lag and
# cumsum ones are window steps that stay above it, so for them this is a plain
# comparison with dplyr)
test_that("filter()s with an order key after rename() match dplyr", {
  skip_if_no_gpu()
  df <- x68_df()
  preds <- list(
    elementwise = quote(dplyr::order_by(p, x * 2L) > 4L),
    rank = quote(dplyr::order_by(p, dplyr::min_rank(x)) > 2L),
    window = quote(dplyr::lag(x, order_by = p) > 1L),
    cum = quote(dplyr::order_by(p, cumsum(x)) > 3L)
  )
  for (nm in names(preds)) {
    local({
      pred <- preds[[nm]]
      x68_same(df, function(d) d |> dplyr::rename(p = o) |> dplyr::filter(!!pred))
      x68_same(df, function(d) d |> dplyr::rename(p = o, q = x) |>
                 dplyr::rename(x = q) |> dplyr::filter(!!pred))
    })
  }
  # a swap: the key's new name is another column's old name
  x68_same(df, function(d) d |> dplyr::rename(o = x, x = o) |>
             dplyr::filter(dplyr::order_by(x, o * 2L) > 4L))
})

test_that("an elementwise order_by() predicate moves below a rename in the plan, renamed", {
  skip_if_no_gpu()
  # the renamed key, then a swap that reads each column under the other's name
  plans <- list(
    function(d) d |> dplyr::rename(p = o) |> dplyr::filter(dplyr::order_by(p, x * 2L) > 4L),
    function(d) d |> dplyr::rename(o = x, x = o) |> dplyr::filter(dplyr::order_by(x, o * 2L) > 4L)
  )
  for (i in seq_along(plans)) {
    info <- paste("plan", i)
    ast <- optimize_ast(plans[[i]](tbl_gpu(x68_df(), lazy = TRUE))$lazy_ops)
    # The predicate must sit below the rename, straight on the source: only
    # then has the renamer rewritten it. If the optimizer ever folds or moves
    # the rename instead, these checks no longer reach the renamer: rewrite
    # the test so that they do, don't loosen them.
    expect_identical(ast$type, "rename", info = info)
    expect_identical(ast$input$type, "filter", info = info)
    expect_identical(ast$input$input$type, "source", info = info)
    expect_length(ast$input$predicates, 1L)
    pred <- ast$input$predicates[[1L]]
    # in the source's names: the key is `o`, the values `x`
    expect_identical(x68_order_reads(pred$ir), "o", info = info)
    expect_identical(x68_ir_col_names(pred$ir), "x", info = info)
    expect_setequal(pred$cols, c("o", "x"))
    expect_identical(pred$cols, ir_cols(pred$ir), info = info)
  }
})

# the predicates of every filter node of an AST, joins' other sides included
x68_filter_preds <- function(node) {
  if (!is.list(node)) {
    return(list())
  }
  here <- if (identical(node$type, "filter")) node$predicates else list()
  c(here, unlist(lapply(node[c("input", "right", "left")], x68_filter_preds),
                 recursive = FALSE))
}

test_that("a join's pushed predicate renames the order key to the side's own name", {
  skip_if_no_gpu()
  df <- x68_df()
  other <- data.frame(k = c(1L, 2L, 3L), o = c(9L, 8L, 7L), z = c(1, 2, 3))
  p <- dplyr::inner_join(tbl_gpu(df, lazy = TRUE), tbl_gpu(other, lazy = TRUE), by = "k") |>
    dplyr::filter(dplyr::order_by(o.x, x * 2) > 4)
  ast <- optimize_ast(p$lazy_ops)
  # the whole predicate went to x's side: nothing is left above the join
  expect_identical(ast$type, "join")
  expect_length(x68_filter_preds(ast$right), 0L)
  preds <- x68_filter_preds(ast$left)
  expect_length(preds, 1L)
  pred <- preds[[1L]]
  # `o.x` over the join is x's own `o` below it
  expect_identical(x68_order_reads(pred$ir), "o")
  expect_identical(x68_ir_col_names(pred$ir), "x")
  expect_setequal(pred$cols, c("o", "x"))
  expect_identical(pred$cols, ir_cols(pred$ir))
})

# (as after rename(): only the elementwise predicate is pushed into the join's
# x side, the lag() one stays above the join)
test_that("filter()s with an order key over a join match dplyr", {
  skip_if_no_gpu()
  df <- x68_df()
  other <- data.frame(k = c(1L, 2L, 3L, 4L, 6L, 7L), o = c(9L, 8L, 7L, 6L, 5L, 4L),
                      z = c(1, 2, 3, 4, 5, 6))
  for (type in c("inner_join", "left_join")) {
    local({
      join <- getExportedValue("dplyr", type)
      # `o.x` is x's `o` over the join, `o` its own name below it
      x68_same(df, function(d) {
        y <- if (inherits(d, "tbl_gpu")) tbl_gpu(other, lazy = identical(d$exec_mode, "lazy")) else
          tibble::as_tibble(other)
        join(d, y, by = "k") |>
          dplyr::filter(dplyr::order_by(o.x, x * 2) > 4)
      })
      x68_same(df, function(d) {
        y <- if (inherits(d, "tbl_gpu")) tbl_gpu(other, lazy = identical(d$exec_mode, "lazy")) else
          tibble::as_tibble(other)
        join(d, y, by = "k") |>
          dplyr::filter(dplyr::lag(x, order_by = o.x) > 1L)
      })
    })
  }
})

# ---- union()/union_all() of an x with fixed group keys ----

x68_fixed_df <- function() {
  data.frame(g = factor(c("a", "a", "b", NA), levels = c("a", "b", "c")),
             h = c(1L, 1L, 2L, 3L), v = c(1, 2, 3, 4))
}

test_that("union()/union_all() of an x with fixed keys keep .drop = FALSE", {
  skip_if_no_gpu()
  df <- x68_fixed_df()
  xs <- list(
    preserve = function(d) d |> dplyr::group_by(g, .drop = FALSE) |>
      dplyr::filter(v > 1, .preserve = TRUE),
    slice = function(d) d |> dplyr::group_by(g, .drop = FALSE) |> dplyr::slice(1L),
    slice_head = function(d) d |> dplyr::group_by(g, .drop = FALSE) |>
      dplyr::slice_head(n = 1L)
  )
  for (nm in names(xs)) {
    local({
      x <- xs[[nm]]
      x68_same(df, function(d) union(x(d), x(d)) |> dplyr::summarise(n = dplyr::n()))
      x68_same(df, function(d) union_all(x(d), x(d)) |> dplyr::summarise(n = dplyr::n()))
      x68_same(df, function(d) union(x(d), x(d)) |> dplyr::count())
      x68_same(df, function(d) union_all(x(d), x(d)) |> dplyr::count(g))
      for (lazy in c(FALSE, TRUE)) {
        want <- dplyr::group_by_drop_default(union(x(tibble::as_tibble(df)), x(tibble::as_tibble(df))))
        got <- union(x(tbl_gpu(df, lazy = lazy)), x(tbl_gpu(df, lazy = lazy)))
        expect_identical(dplyr::group_by_drop_default(got), want, info = nm)
        want <- dplyr::group_by_drop_default(union_all(x(tibble::as_tibble(df)), x(tibble::as_tibble(df))))
        got <- union_all(x(tbl_gpu(df, lazy = lazy)), x(tbl_gpu(df, lazy = lazy)))
        expect_identical(dplyr::group_by_drop_default(got), want, info = nm)
      }
    })
  }
})

# A set operation regroups its result, as dplyr_reconstruct() does: a fixed
# key that no row holds is gone afterwards, unless `.drop = FALSE` keeps it as
# a factor level. (With a factor key, `.drop = FALSE` and no NA emptied, the
# regrouped keys equal the fixed ones, so these inputs are the ones that tell
# stale fixed keys apart.)
test_that("union()/union_all() regroup an x whose fixed keys hold no rows", {
  skip_if_no_gpu()
  df <- x68_fixed_df()
  xs <- list(
    # the NA group is emptied, and NA is no factor level
    factor_na = function(d) d |> dplyr::group_by(g, .drop = FALSE) |>
      dplyr::filter(!is.na(g), .preserve = TRUE),
    # groups 1 and 2 are emptied, and an integer key has no levels
    integer = function(d) d |> dplyr::group_by(h) |>
      dplyr::filter(v > 3, .preserve = TRUE)
  )
  for (nm in names(xs)) {
    local({
      x <- xs[[nm]]
      # x has more groups than its union
      tib <- tibble::as_tibble(df)
      expect_gt(
        nrow(dplyr::summarise(x(tib), n = dplyr::n())),
        nrow(dplyr::summarise(union(x(tib), x(tib)), n = dplyr::n())),
        label = paste("groups of x,", nm)
      )
      x68_same(df, function(d) x(d) |> dplyr::summarise(n = dplyr::n()))
      x68_same(df, function(d) union(x(d), x(d)) |> dplyr::summarise(n = dplyr::n()))
      x68_same(df, function(d) union_all(x(d), x(d)) |> dplyr::summarise(n = dplyr::n()))
      x68_same(df, function(d) union(x(d), x(d)) |> dplyr::count())
      x68_same(df, function(d) union_all(x(d), x(d)) |> dplyr::count())
    })
  }
})

# ---- group_trim() of a lazy table with pending steps ----

x68_trim_df <- function() {
  data.frame(g = factor(c("a", "a", "b"), levels = c("a", "b", "c")),
             x = c(1, 2, 3))
}

test_that("a lazy group_trim() with pending steps takes any .drop that if() accepts", {
  skip_if_no_gpu()
  df <- x68_trim_df()
  for (drop in list(TRUE, FALSE, 0, 1, 0L, 2L)) {
    local({
      drop <- drop
      x68_same(df, function(d) {
        d |> dplyr::mutate(z = x + 1) |> dplyr::group_by(g, .drop = TRUE) |>
          dplyr::group_trim(.drop = drop) |> dplyr::summarise(n = dplyr::n())
      })
      x68_same(df, function(d) {
        d |> dplyr::mutate(z = x + 1) |> dplyr::group_by(g, .drop = FALSE) |>
          dplyr::group_trim(.drop = drop) |> dplyr::count()
      })
    })
  }
  lazy <- tbl_gpu(df, lazy = TRUE) |> dplyr::mutate(z = x + 1) |>
    dplyr::group_by(g) |> dplyr::group_trim(.drop = 0)
  expect_false(dplyr::group_by_drop_default(lazy))
})

test_that("a lazy group_trim() with pending steps fails like dplyr for a bad .drop", {
  skip_if_no_gpu()
  df <- x68_trim_df()
  for (drop in list(NA, NULL, "a", c(TRUE, FALSE), logical())) {
    want <- tryCatch(
      dplyr::group_trim(dplyr::group_by(tibble::as_tibble(df), g), .drop = drop),
      error = function(e) e
    )
    expect_s3_class(want, "error")
    for (lazy in c(FALSE, TRUE)) {
      got <- tryCatch(
        tbl_gpu(df, lazy = lazy) |> dplyr::mutate(z = x + 1) |> dplyr::group_by(g) |>
          dplyr::group_trim(.drop = drop),
        error = function(e) e
      )
      expect_s3_class(got, "error")
      expect_identical(conditionMessage(got), conditionMessage(want))
      expect_identical(class(got), class(want))
    }
  }
})

test_that("group_trim()'s error has dplyr's call", {
  skip_if_no_gpu()
  df <- x68_trim_df()
  for (drop in list(NA, NULL, "a")) {
    want <- tryCatch(
      dplyr::group_trim(dplyr::group_by(tibble::as_tibble(df), g), .drop = drop),
      error = function(e) e
    )
    got <- tryCatch(
      dplyr::group_trim(dplyr::group_by(tbl_gpu(df), g), .drop = drop),
      error = function(e) e
    )
    # (dplyr's call is its own `if (.drop) {...}`: the heads print alike)
    expect_identical(conditionCall(got)[[1L]], quote(`if`))
    expect_identical(deparse(conditionCall(got)[[2L]]), deparse(conditionCall(want)[[2L]]))
    expect_identical(
      utils::head(strsplit(conditionMessage(got), "\n")[[1L]], 1L),
      utils::head(strsplit(conditionMessage(want), "\n")[[1L]], 1L)
    )
    expect_identical(
      deparse(conditionCall(got))[[1L]], deparse(conditionCall(want))[[1L]]
    )
  }
})
