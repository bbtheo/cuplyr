# Rowwise tables beyond test-parity-F49-rowwise.R: every verb with the rowwise
# variables in another order than the columns, `[<-`, row aggregates under a later
# filter, zero-row tables and messages.

test_that("every verb on a rowwise table matches dplyr, vars in dplyr's order (eager and lazy)", {
  skip_if_no_gpu()
  y <- tibble::tibble(g = c("a", "b", "d"), w = c(10, 20, 40))
  more <- rowwise_df()[1:2, ]
  rw <- dplyr::rowwise
  pipes <- list(
    function(x, side) dplyr::slice(rw(x, i2, g), 1),
    function(x, side) dplyr::slice_max(rw(x, id), i1),
    function(x, side) dplyr::distinct(rw(x, i2, g), i1),
    function(x, side) dplyr::count(rw(x, g), i1),
    function(x, side) dplyr::tally(rw(x, g)),
    function(x, side) dplyr::add_count(rw(x, g), g),
    function(x, side) dplyr::left_join(rw(x, i2, g), side(y), by = "g"),
    function(x, side) dplyr::full_join(rw(x, g, id), side(y), by = "g"),
    function(x, side) dplyr::semi_join(rw(x, g), side(y), by = "g"),
    function(x, side) dplyr::cross_join(rw(x, id), side(y)),
    function(x, side) cuplyr::bind_rows(rw(x, g), side(more)),
    function(x, side) cuplyr::bind_rows(side(more), rw(x, g)),
    function(x, side) cuplyr::bind_cols(rw(x, g), side(tibble::tibble(zz = 1:6))),
    function(x, side) dplyr::union(rw(x, g), side(more)),
    function(x, side) dplyr::setdiff(rw(x, g), side(more)),
    function(x, side) dplyr::arrange(rw(x, i2, g), dplyr::desc(id), .by_group = TRUE),
    function(x, side) dplyr::mutate(rw(x, i2, g), z = i1 + 1L),
    function(x, side) dplyr::mutate(rw(x, i2, g), z = i1 + 1L, .keep = "none"),
    function(x, side) dplyr::mutate(rw(x, i2, g), z = i1 + 1L, .keep = "used"),
    function(x, side) dplyr::mutate(rw(x, i2, g), z = i1 + 1L, .before = g),
    function(x, side) dplyr::transmute(rw(x, i2, g), z = i1 + 1L),
    function(x, side) dplyr::transmute(rw(x, i2, g), z = i1 + 1L, i2),
    function(x, side) dplyr::select(rw(x, i2, g), g, i2),
    function(x, side) dplyr::select(rw(x, i2, g), i1) |> suppressMessages(),
    function(x, side) dplyr::relocate(rw(x, i2, g), g, .before = id),
    function(x, side) dplyr::rename_with(rw(x, i2, g), toupper, c(i1, d1)),
    function(x, side) rw(x, i2, g)[2:3, c("i2", "g", "id")],
    function(x, side) head(rw(x, i2, g), 3),
    function(x, side) tail(rw(x, i2, g), 2),
    function(x, side) { z <- rw(x, i2, g); z$new <- 1; z },
    function(x, side) dplyr::summarise(rw(x, i2, g), z = i1 + 1L) |> suppressMessages(),
    function(x, side) dplyr::summarise(rw(x, i2, g), z = i1 + 1L, .groups = "rowwise"),
    function(x, side) dplyr::summarise(rw(x, g), z = list(i1)) |> suppressMessages(),
    function(x, side) dplyr::summarise(rw(x, g), z = dplyr::n()) |> suppressMessages(),
    function(x, side) dplyr::filter(rw(x, i2, g), i1 > 0),
    function(x, side) dplyr::filter(rw(x, g), dplyr::row_number() == 1),
    function(x, side) dplyr::filter(rw(x, g), dplyr::if_any(c(i1, i2), ~ .x > 2)),
    function(x, side) dplyr::filter_out(rw(x, g), sum(c(i1, i2), na.rm = TRUE) > 3),
    function(x, side) dplyr::reframe(rw(x, g), z = c(i1, i2)),
    function(x, side) dplyr::mutate(rw(x, g), z = dplyr::row_number()),
    function(x, side) dplyr::mutate(rw(x, g), z = mean(i1)),
    function(x, side) dplyr::mutate(rw(x, g), z = list(i1)),
    function(x, side) dplyr::mutate(rw(x, g), across(c(i1, i2), ~ .x + 1L)),
    function(x, side) dplyr::mutate(rw(x, g), across(c(d1, d2), mean)),
    function(x, side) dplyr::mutate(rw(x, g), z = sum(i1 * 2L)),
    function(x, side) dplyr::mutate(rw(x, g), z = median(c(i1, i2))),
    function(x, side) dplyr::mutate(rw(x, g), z = dplyr::cur_group()$g),
    function(x, side) dplyr::mutate(rw(x, g), z = dplyr::cur_group_id() + dplyr::n()),
    function(x, side) dplyr::mutate(rw(x, g), a = i1 + 1L, b = sum(dplyr::c_across(c(a, i2)))),
    function(x, side) dplyr::mutate(rw(x, g), i1 = i1 * 2L, s2 = sum(dplyr::c_across(c(i1, i2)))),
    function(x, side) dplyr::mutate(rw(x, id), i1 = i1 * 2L, s2 = sum(i1, i2)),
    function(x, side) dplyr::mutate(rw(x, g), z = sum(c(i1, i2)) / dplyr::n()),
    function(x, side) dplyr::group_by(rw(x, g), f, .add = TRUE),
    function(x, side) dplyr::group_by(rw(x, g), k = i1 > 2),
    function(x, side) dplyr::summarise(dplyr::group_by(rw(x, g), f), z = sum(i1, na.rm = TRUE)) |>
      suppressMessages(),
    function(x, side) {
      dplyr::mutate(rw(dplyr::group_by(x, g)), z = sum(dplyr::c_across(c(i1, i2)), na.rm = TRUE))
    },
    function(x, side) dplyr::nest_by(rw(x, g)),
    function(x, side) dplyr::group_modify(rw(x, g), ~ .x),
    function(x, side) dplyr::pull(rw(x, g), i1),
    function(x, side) dplyr::nest_join(rw(x, g), side(y), by = "g")
  )
  for (pipe in pipes) {
    side <- function(x) if (is_tbl_gpu(x)) function(v) tbl_gpu(v, lazy = x$exec_mode == "lazy") else identity
    expect_rowwise(rowwise_df(), function(x) pipe(x, side(x)), native = FALSE)
  }
})

test_that("pipelines whose shape dplyr rejects raise dplyr's error on a rowwise table", {
  skip_if_no_gpu()
  rw <- dplyr::rowwise
  pipes <- list(
    function(x) dplyr::mutate(rw(x, g), g = NULL),
    function(x) dplyr::filter(rw(x, g), c(TRUE, FALSE, TRUE, TRUE, FALSE, TRUE)),
    function(x) dplyr::summarise(rw(x, g), z = 1, .by = id),
    function(x) dplyr::summarise(rw(x, g), z = 1, .groups = "bogus"),
    function(x) dplyr::summarise(rw(x, g), z = c(1, 2)),
    function(x) dplyr::mutate(rw(x), z = sum(dplyr::c_across(c(i1, nope)))),
    function(x) dplyr::mutate(rw(x, g), z = sum(dplyr::c_across(g)))
  )
  for (pipe in pipes) {
    expect_rowwise_error(rowwise_df(), pipe)
  }
})

test_that("a rowwise glimpse() shows the vars, not a group count", {
  skip_if_no_gpu()
  out <- utils::capture.output(dplyr::glimpse(dplyr::rowwise(tbl_gpu(rowwise_df()), g, id)))
  expect_true(any(grepl("^Rowwise: g, id", out)))
  expect_false(any(grepl("^Groups:", out)))
})

test_that("a rowwise table's vctrs/cast round trips stay rowwise, never grouped by the vars", {
  skip_if_no_gpu()
  rw <- dplyr::rowwise(tbl_gpu(rowwise_df()), g)
  both <- vctrs::vec_ptype2(rw, rw)
  expect_true(is_rowwise_gpu(both))
  sliced <- vctrs::vec_slice(rw, 2:3)
  expect_true(is_rowwise_gpu(sliced))
  expect_identical(class(collect(sliced)), class(dplyr::rowwise(rowwise_df(), g)))
})

test_that("mutate_all()/mutate_if() on a rowwise table do not announce ignored groups", {
  skip_if_no_gpu()
  gt <- dplyr::rowwise(tbl_gpu(tibble::tibble(g = c("a", "b"), x = c(1, 2), y = c(3, 4))), g)
  expect_no_message(out <- suppressWarnings(dplyr::mutate_if(gt, is.numeric, ~ .x + 1)))
  expect_equal(collect(out)$x, c(2, 3))
})

test_that("group_trim() on a rowwise tbl_gpu returns it unchanged, natively", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:3, y = 4:6)
  withr::local_options(cuplyr.fallback = "error")
  got <- dplyr::group_trim(dplyr::rowwise(tbl_gpu(df), x))
  expect_true(is_tbl_gpu(got))
  expect_identical(collect(got), dplyr::group_trim(dplyr::rowwise(df, x)))
})

test_that("the implicit-keep rowwise summarise() message lists the vars like dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:2, y = 3:4, z = 5:6)
  for (vars in list("x", c("x", "y"), c("x", "y", "z"))) {
    want <- testthat::capture_messages(
      dplyr::summarise(dplyr::rowwise(df, dplyr::all_of(vars)), s = x + 1)
    )
    got <- testthat::capture_messages(
      dplyr::summarise(dplyr::rowwise(tbl_gpu(df), dplyr::all_of(vars)), s = x + 1)
    )
    expect_identical(got, want)
  }
})

test_that("whole-column [<- with several columns and NULL keeps a rowwise table rowwise", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:3, y = 4:6, z = 7:9)
  want <- dplyr::rowwise(df, x, y)
  want[c("y", "z")] <- list(0L, 1L)
  got <- dplyr::rowwise(tbl_gpu(df), x, y)
  got[c("y", "z")] <- list(0L, 1L)
  expect_identical(collect(got), want)

  want["y"] <- NULL
  got["y"] <- NULL
  expect_identical(dplyr::group_vars(got), dplyr::group_vars(want))
  expect_identical(collect(got), want)

  # a row subscript still errors
  g <- dplyr::rowwise(tbl_gpu(df), x)
  expect_error(g[1, "y"] <- 5L, "mutate\\(\\)")
})

# a body cuplyr can't inline, so mutate() falls back
per_value <- function(x) vapply(x, function(v) v + 1L, integer(1))

test_that("a swallowed native rowwise error reaches the fallback notification", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn")
  df <- tibble::tibble(a = 1:3, b = 4:6)
  rw <- dplyr::rowwise(tbl_gpu(df))
  out <- local({
    local_mocked_bindings(mutate_run = function(...) stop("native boom"))
    expect_warning(o <- dplyr::mutate(rw, s = a + b), "native boom")
    o
  })
  expect_identical(collect(out), dplyr::mutate(dplyr::rowwise(df), s = a + b))

  # A later, unrelated fallback does not repeat the old reason.
  expect_warning(dplyr::mutate(tbl_gpu(df), s = per_value(a)), "fell back")
  w <- tryCatch(dplyr::mutate(tbl_gpu(df), s = per_value(a)), warning = conditionMessage)
  expect_false(grepl("native boom", w))
})

test_that("rowwise [<- orders the vars by column after pending ops", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:4, y = 5:8, w = 9:12)
  want <- dplyr::filter(dplyr::rowwise(df, w, x), x > 1)
  want["z"] <- 0L
  got <- dplyr::filter(dplyr::rowwise(tbl_gpu(df, lazy = TRUE), w, x), x > 1)
  got["z"] <- 0L
  expect_identical(dplyr::group_vars(got), dplyr::group_vars(want))
  expect_identical(collect(got), want)
})

# --- row aggregates: NaN, .keep ---------------------------------------------------

test_that("row aggregates treat a GPU-computed NaN like dplyr, in either operand order", {
  skip_if_no_gpu()
  # row 1: r = NaN, z = 5; row 2: r = 0.5; row 3: r = NaN, z = NA; row 4: r = NA
  df <- tibble::tibble(x = c(0, 1, 0, NA), y = c(0, 2, 0, 1), z = c(5, 6, NA, 3))
  expect_rowwise(df, function(d) {
    dplyr::rowwise(d) |>
      dplyr::mutate(
        r = x / y,
        s_rm = sum(c(r, z), na.rm = TRUE),
        s_rm2 = sum(dplyr::c_across(c(z, r)), na.rm = TRUE),
        m_rm = mean(c(r, z), na.rm = TRUE),
        p_rm = prod(r, z, na.rm = TRUE),
        mn_zr = min(c(z, r)),
        mn_rz = min(c(r, z)),
        mx_zr = max(z, r),
        mx_rz = max(r, z)
      )
  })
  # rows without an all-missing pair (row 3 would make min/max(na.rm = TRUE)
  # warn and leave sum(NaN, NA) platform-dependent in R)
  df2 <- df[c(1, 2, 4), ]
  expect_rowwise(df2, function(d) {
    dplyr::rowwise(d) |>
      dplyr::mutate(
        r = x / y,
        s = sum(c(r, z)),
        m = mean(c(z, r)),
        p = prod(c(r, z)),
        mx_rz_rm = max(c(r, z), na.rm = TRUE),
        mx_zr_rm = max(z, r, na.rm = TRUE),
        mn_rz_rm = min(dplyr::c_across(c(r, z)), na.rm = TRUE),
        mn_zr_rm = min(z, r, na.rm = TRUE)
      )
  })
})

test_that(".keep = \"used\"/\"unused\" see the columns of rewritten row aggregates", {
  skip_if_no_gpu()
  df <- tibble::tibble(p = 1:2, q = 3:4, w = 5:6)
  pipes <- list(
    function(d) dplyr::mutate(dplyr::rowwise(d), k = length(dplyr::c_across(p:q)), .keep = "unused"),
    function(d) dplyr::mutate(dplyr::rowwise(d), k = length(c(p, q)), .keep = "used"),
    function(d) dplyr::mutate(dplyr::rowwise(d), k = sum(dplyr::c_across(p:q)), .keep = "unused"),
    function(d) dplyr::mutate(dplyr::rowwise(d), k = sum(dplyr::c_across(p:q)), .keep = "used"),
    function(d) dplyr::mutate(dplyr::rowwise(d), k = max(p, q), .keep = "used"),
    function(d) dplyr::mutate(dplyr::rowwise(d), k = mean(p), .keep = "unused"),
    function(d) dplyr::mutate(dplyr::rowwise(d), k = dplyr::n(), .keep = "used"),
    function(d) dplyr::mutate(dplyr::rowwise(d, w), k = sum(c(p, q)), .keep = "unused"),
    function(d) dplyr::mutate(dplyr::rowwise(d, w), k = length(dplyr::c_across(p:q)), .keep = "used")
  )
  for (pipe in pipes) {
    expect_rowwise(df, pipe)
  }
})

test_that("whole-column [<- and names<- on a rowwise tbl_gpu match dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:3, y = 4:6)

  want <- dplyr::rowwise(df, x)[1]
  want[, "z"] <- 3:1
  got <- dplyr::rowwise(tbl_gpu(df), x)[1]
  got[, "z"] <- 3:1
  expect_true(is_tbl_gpu(got))
  expect_identical(dplyr::group_vars(got), "x")
  expect_identical(collect(got), want)

  names(want) <- toupper(names(want))
  names(got) <- toupper(names(got))
  expect_identical(dplyr::group_vars(got), "X")
  expect_identical(collect(got), want)

  want2 <- dplyr::rowwise(df, x)
  want2["w"] <- 7:9
  want2[, "y"] <- c(0L, 0L, 1L)
  got2 <- dplyr::rowwise(tbl_gpu(df), x)
  got2["w"] <- 7:9
  got2[, "y"] <- c(0L, 0L, 1L)
  expect_identical(collect(got2), want2)
})

test_that("whole-column [<- works on a plain tbl_gpu too", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:3, y = 4:6)
  want <- df
  want[, "z"] <- 3:1
  want["y"] <- c(1.5, 2.5, 3.5)
  got <- tbl_gpu(df)
  got[, "z"] <- 3:1
  got["y"] <- c(1.5, 2.5, 3.5)
  expect_true(is_tbl_gpu(got))
  expect_identical(collect(got), want)
})

test_that("whole-column [<- on a rowwise tbl_gpu orders the vars like dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:3, y = 4:6)
  edits <- list(
    scalar = function(d) { d["z"] <- 1L; d },
    vector = function(d) { d[, "z"] <- 3:1; d },
    # dropping a var removes it from the rowwise vars
    null = function(d) { d["y"] <- NULL; d }
  )
  for (edit in edits) {
    expect_rowwise(df, function(d) edit(dplyr::rowwise(d, y, x)))
  }
  expect_rowwise(df, function(d) {
    dplyr::summarise(edits$scalar(dplyr::rowwise(d, y, x)), s = x + y, .groups = "drop")
  })
})

# Assignment through a logical matrix, such as x[is.na(x)] <- 0, either raises an
# error or gives tibble's result: never a silent no-op.
test_that("x[is.na(x)] <- 0 on a tbl_gpu is never a silent no-op", {
  skip_if_no_gpu()
  expect_error_or <- function(expr, want, label) {
    got <- tryCatch(collect(expr), error = function(e) NULL)
    expect_true(is.null(got) || identical(got, want), info = label)
  }
  # df6 has as many columns as a tbl_gpu has internal fields
  df6 <- tibble::tibble(a = c(1, NA), b = c(NA, 2), c = 1:2, d = 3:4, e = 5:6, f = 7:8)
  by_is_na <- function(d) { d[is.na(d)] <- 0; d }
  for (df in list(df6, df6[1:5], dplyr::mutate(df6, g = 1:2))) {
    host_mask <- is.na(df)
    by_mask <- function(d) { d[host_mask] <- 0; d }
    for (lazy in c(FALSE, TRUE)) {
      label <- paste0(ncol(df), " cols, lazy = ", lazy)
      gt <- tbl_gpu(df, lazy = lazy)
      expect_error_or(by_is_na(gt), by_is_na(df), paste("is.na idiom,", label))
      expect_error_or(by_mask(gt), by_is_na(df), paste("host matrix subscript,", label))
      # x itself is untouched either way
      expect_identical(collect(gt), df, info = label)
    }
  }
  expect_error_or(by_is_na(dplyr::rowwise(tbl_gpu(df6), c)), by_is_na(dplyr::rowwise(df6, c)), "rowwise")
  # is.na() itself must not answer about the internal fields
  got <- tryCatch(is.na(tbl_gpu(df6)), error = function(e) NULL)
  expect_true(is.null(got) || identical(got, is.na(df6)))
})

# --- a filter after a row aggregate: dplyr computes every row first ---------------

# Node types from the root down the `$input` chain.
plan_node_types <- function(ast) {
  out <- character()
  while (!is.null(ast)) {
    out <- c(out, ast$type)
    ast <- ast$input
  }
  out
}

test_that("an optimized lazy plan keeps a filter above a mutate with an integer row aggregate", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = c(1L, 7L, 3L), b = c(2L, 1L, 4L), d = c(1, 2, 3))
  rw <- dplyr::rowwise(tbl_gpu(df, lazy = TRUE))
  for (agg in c("sum(c(a, b))", "max(c(a, b))", "min(a, b)", "max(c(a, d), na.rm = TRUE)")) {
    q <- dplyr::filter(dplyr::mutate(rw, s = !!rlang::parse_expr(agg)), a < 5L)
    chain <- plan_node_types(optimize_ast(q$lazy_ops))
    expect_identical(chain[[1L]], "filter", info = agg)
    expect_false("filter" %in% chain[-1L], info = agg)
  }
  # a non-flagging aggregate and a plain mutate still let the filter through
  # (`d + 1` is a double: an integer `a + b` is checked for overflow, which keeps
  # the filter above it)
  for (e in c("mean(c(a, b))", "d + 1")) {
    q <- dplyr::filter(dplyr::mutate(rw, s = !!rlang::parse_expr(e)), a < 5L)
    chain <- plan_node_types(optimize_ast(q$lazy_ops))
    expect_false(identical(chain[[1L]], "filter"), info = e)
  }
})

test_that("a lazy row-sum filter after another filter sees only the surviving rows", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = c(1L, .Machine$integer.max, 3L), b = c(2L, 1L, 4L))
  p <- function(d) d |> dplyr::rowwise() |> dplyr::filter(a < 5L) |> dplyr::filter(sum(c(a, b)) > 0L)
  want <- p(df)
  expect_identical(collect(p(tbl_gpu(df, lazy = TRUE))), want)
  expect_identical(collect(p(tbl_gpu(df))), want)
})

test_that("a lazy double min(na.rm = TRUE) warns for an all-NA row a later filter removes", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = c(1, NA, 3), b = c(2, NA, 4))
  p <- function(d) d |> dplyr::rowwise() |> dplyr::mutate(m = min(c(a, b), na.rm = TRUE)) |>
    dplyr::filter(!is.na(a))
  want <- suppressWarnings(p(df))
  expect_warning(got <- collect(p(tbl_gpu(df, lazy = TRUE))), "no non-missing arguments to min")
  expect_identical(got, want)
})

test_that("a lazy rowwise min()/max() filter on a zero-row table warns like dplyr", {
  skip_if_no_gpu()
  df0 <- tibble::tibble(a = integer(), b = integer())
  p <- function(d) d |> dplyr::rowwise() |> dplyr::filter(max(c(a, b)) > 0L)
  want <- suppressWarnings(p(df0))
  withr::local_options(cuplyr.fallback = "error")
  expect_warning(got <- collect(p(tbl_gpu(df0, lazy = TRUE))), "no non-missing arguments to max")
  expect_identical(got, want)
})

test_that("a lazy zero-row integer min()/max() fails loudly, natively", {
  skip_if_no_gpu()
  df0 <- tibble::tibble(a = integer(), b = integer())
  withr::local_options(cuplyr.fallback = "error")
  q <- dplyr::mutate(dplyr::rowwise(tbl_gpu(df0, lazy = TRUE)), m = max(c(a, b)))
  expect_error(collect(q), class = "cuplyr_error_rowwise_retype")
  # an integer row aggregate whose later filter empties the table is fine
  df <- tibble::tibble(a = 1:3, b = 4:6)
  q <- dplyr::rowwise(tbl_gpu(df, lazy = TRUE)) |> dplyr::mutate(m = max(c(a, b))) |>
    dplyr::filter(b > 100L)
  expect_identical(collect(q), dplyr::rowwise(df) |> dplyr::mutate(m = max(c(a, b))) |>
                     dplyr::filter(b > 100L))
})

# A lazy plan has a fixed schema, so where dplyr's result type depends on the data
# a lazy pipeline gives dplyr's result or one of these errors.
expect_lazy_or_loud <- function(df, pipeline, want, info) {
  got <- tryCatch(
    suppressWarnings(collect(pipeline(tbl_gpu(df, lazy = TRUE)))),
    cuplyr_error_sum_overflow = function(e) NULL,
    cuplyr_error_rowwise_retype = function(e) NULL
  )
  if (is.null(got)) succeed() else expect_same_table(got, want, info)
}

test_that("an integer row sum that overflows stays dplyr's double (or fails loudly) when a filter follows", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.exec_mode = "eager")  # about the eager path
  withr::local_options(cuplyr.fallback = "silent")
  df <- tibble::tibble(a = c(1L, .Machine$integer.max, 3L), b = c(2L, 1L, 4L))
  pipes <- list(
    sum_c = function(d) d |> dplyr::rowwise() |> dplyr::mutate(s = sum(c(a, b))) |> dplyr::filter(a < 5L),
    sum_c_across = function(d) {
      d |> dplyr::rowwise() |> dplyr::mutate(s = sum(dplyr::c_across(a:b))) |> dplyr::filter(a < 5L)
    },
    sum_args_filter_out = function(d) {
      d |> dplyr::rowwise() |> dplyr::mutate(s = sum(a, b)) |> dplyr::filter_out(a > 5L)
    }
  )
  for (nm in names(pipes)) {
    p <- pipes[[nm]]
    oracle <- p(df)
    expect_type(oracle$s, "double")
    expect_same_table(collect(p(tbl_gpu(df))), oracle, paste(nm, "eager"))
    expect_lazy_or_loud(df, p, oracle, paste(nm, "lazy"))
  }
})

test_that("a lazy integer row aggregate followed by a filter stays integer when nothing overflows", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = c(1L, 7L, 3L, NA), b = c(2L, 1L, 4L, 5L))
  pipes <- list(
    sum = function(d) d |> dplyr::rowwise() |> dplyr::mutate(s = sum(c(a, b))) |> dplyr::filter(b < 5L),
    max = function(d) {
      d |> dplyr::rowwise() |> dplyr::mutate(s = max(dplyr::c_across(a:b))) |> dplyr::filter(b < 5L)
    },
    # the filter removes every row: dplyr still computed the max on 4 rows,
    # so the column is integer; no zero-row rule may fire here
    max_empty = function(d) d |> dplyr::rowwise() |> dplyr::mutate(s = max(c(a, b))) |> dplyr::filter(b > 100L)
  )
  for (nm in names(pipes)) {
    p <- pipes[[nm]]
    oracle <- p(df)
    expect_type(oracle$s, "integer")
    withr::with_options(list(cuplyr.fallback = "silent"), {
      expect_same_table(collect(p(tbl_gpu(df, lazy = FALSE))), oracle, paste(nm, "eager"))
      expect_same_table(collect(p(tbl_gpu(df, lazy = TRUE))), oracle, paste(nm, "lazy"))
    })
  }
  # the plain integer case stays native in lazy mode
  withr::with_options(list(cuplyr.fallback = "error"), {
    got <- collect(pipes$sum(tbl_gpu(df, lazy = TRUE)))
  })
  expect_same_table(got, pipes$sum(df), "sum lazy native")
})

test_that("rowwise min()/max() on a zero-row table have dplyr's type and warning", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.exec_mode = "eager")  # about the eager path
  withr::local_options(cuplyr.fallback = "silent", dplyr.summarise.inform = FALSE)
  df0 <- tibble::tibble(a = integer(), b = integer(), l = logical(), d = double())
  pipes <- list(
    max_c_int = function(x) dplyr::mutate(dplyr::rowwise(x), m = max(c(a, b))),
    min_c_int_narm = function(x) dplyr::mutate(dplyr::rowwise(x), m = min(c(a, b), na.rm = TRUE)),
    max_single_int = function(x) dplyr::mutate(dplyr::rowwise(x), m = max(a)),
    min_single_lgl = function(x) dplyr::mutate(dplyr::rowwise(x), m = min(l)),
    max_cacross_int = function(x) dplyr::mutate(dplyr::rowwise(x), m = max(dplyr::c_across(a:b))),
    max_args_lgl_narm = function(x) dplyr::mutate(dplyr::rowwise(x), m = max(l, a, na.rm = TRUE)),
    max_c_int_dbl = function(x) dplyr::mutate(dplyr::rowwise(x), m = max(c(a, d))),
    summarise_max_c_int = function(x) dplyr::summarise(dplyr::rowwise(x), m = max(c(a, b)), .groups = "drop"),
    summarise_min_cacross = function(x) {
      dplyr::summarise(dplyr::rowwise(x), m = min(dplyr::c_across(a:l)), .groups = "drop")
    }
  )
  for (nm in names(pipes)) {
    p <- pipes[[nm]]
    oracle <- suppressWarnings(p(df0))
    expect_type(oracle$m, "double")
    expect_warning(got <- collect(p(tbl_gpu(df0))), "no non-missing arguments to m(in|ax)", info = nm)
    expect_same_table(got, oracle, paste(nm, "eager"))
    expect_lazy_or_loud(df0, p, oracle, paste(nm, "lazy"))
  }
  # sum() of a zero-row integer table stays integer (sum(integer()) is 0L)
  expect_rowwise(df0, function(x) dplyr::mutate(dplyr::rowwise(x), s = sum(c(a, b))), native = FALSE)
})
