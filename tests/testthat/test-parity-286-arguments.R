# #286: an argument a function doesn't know, or a malformed value, is an error
# instead of being ignored.
#
# 1. tbl_gpu() / as_tbl_gpu(): a misspelled or positional argument
# 2. collect(n = ) is a row limit, validated and truncated as in dbplyr's head();
#    unknown arguments to collect() and
#    compute() are errors
# 3. print(n = ) / format(n = ) set how many rows the preview shows
# 4. as_tbl_gpu() coerces what tibble::as_tibble() coerces; tbl_gpu() of a
#    non-data-frame is a clear error
# 5. summarise(.groups = ) validates like dplyr: same class, message and call

p286_err <- function(expr) tryCatch({ expr; NULL }, error = identity)

p286_call <- function(e) {
  if (is.null(e) || is.null(e$call)) return(NA_character_)
  rlang::format_error_call(e$call)
}

# An error raised by a misspelled or extra argument: rlang's dots class, naming
# the user's function and `what`.
p286_expect_dots_error <- function(e, fn, what, info = NULL) {
  expect_s3_class(e, "rlib_error_dots_nonempty")
  if (is.null(e)) return(invisible())
  expect_identical(p286_call(e), paste0("`", fn, "()`"), info = info)
  expect_match(rlang::cnd_message(e), what, fixed = TRUE, info = info)
}

p286_df <- tibble::tibble(
  g = c(1L, 2L, 1L, 2L, 1L),
  a = c(3, 1, 2, 5, 4),
  s = c("c", "a", "b", "e", "d")
)

# ---------------------------------------------------------------------------
# 1. tbl_gpu() and as_tbl_gpu()
# ---------------------------------------------------------------------------

test_that("tbl_gpu() refuses a misspelled argument instead of ignoring it", {
  skip_if_no_gpu()
  p286_expect_dots_error(p286_err(tbl_gpu(p286_df, lazzy = FALSE)), "tbl_gpu", "lazzy")
  p286_expect_dots_error(p286_err(tbl_gpu(p286_df, exec_mode = "eager")), "tbl_gpu", "exec_mode")
})

test_that("tbl_gpu() refuses `lazy` given by position and says it must be named", {
  skip_if_no_gpu()
  e <- p286_err(tbl_gpu(p286_df, FALSE))
  p286_expect_dots_error(e, "tbl_gpu", "`lazy`")
})

test_that("tbl_gpu() on a tbl_gpu refuses misspelled and positional arguments", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(p286_df, lazy = lazy)
    p286_expect_dots_error(p286_err(tbl_gpu(gt, lazzy = FALSE)), "tbl_gpu", "lazzy",
                           info = paste("lazy =", lazy))
    p286_expect_dots_error(p286_err(tbl_gpu(gt, FALSE)), "tbl_gpu", "`lazy`",
                           info = paste("lazy =", lazy))
  }
})

test_that("as_tbl_gpu() refuses a misspelled argument, naming as_tbl_gpu()", {
  skip_if_no_gpu()
  p286_expect_dots_error(p286_err(as_tbl_gpu(p286_df, lazzy = FALSE)), "as_tbl_gpu", "lazzy")
  p286_expect_dots_error(p286_err(as_tbl_gpu(p286_df, FALSE)), "as_tbl_gpu", "`lazy`")
  gt <- tbl_gpu(p286_df)
  p286_expect_dots_error(p286_err(as_tbl_gpu(gt, lazzy = FALSE)), "as_tbl_gpu", "lazzy")
})

test_that("the dots check does not evaluate the arguments", {
  skip_if_no_gpu()
  p286_expect_dots_error(p286_err(tbl_gpu(p286_df, lazzy = stop("evaluated"))), "tbl_gpu", "lazzy")
  p286_expect_dots_error(p286_err(as_tbl_gpu(p286_df, lazzy = stop("evaluated"))), "as_tbl_gpu", "lazzy")
})

test_that("tbl_gpu() and as_tbl_gpu() still take `lazy` by name", {
  skip_if_no_gpu()
  expect_false(is_lazy(tbl_gpu(p286_df, lazy = FALSE)))
  expect_true(is_lazy(tbl_gpu(p286_df, lazy = TRUE)))
  expect_false(is_lazy(tbl_gpu(p286_df, lazy = "eager")))
  expect_false(is_lazy(as_tbl_gpu(p286_df, lazy = FALSE)))
  expect_true(is_lazy(as_tbl_gpu(p286_df, lazy = TRUE)))
  gt <- tbl_gpu(p286_df, lazy = TRUE)
  expect_false(is_lazy(tbl_gpu(gt, lazy = FALSE)))
  expect_false(is_lazy(as_tbl_gpu(gt, lazy = FALSE)))
  expect_identical(tibble::as_tibble(collect(tbl_gpu(p286_df))), p286_df)
})

# ---------------------------------------------------------------------------
# 2. collect(n = ) and compute()
# ---------------------------------------------------------------------------

test_that("collect(n = ) returns the first n rows of the result, eager and lazy", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    info <- paste("lazy =", lazy)
    gt <- tbl_gpu(p286_df, lazy = lazy)
    expect_identical(collect(gt, n = 2), utils::head(p286_df, 2), info = info)
    expect_identical(collect(gt, n = 3L), utils::head(p286_df, 3), info = info)
    expect_identical(collect(gt, n = 0), p286_df[0, ], info = info)
    expect_identical(collect(gt, n = 10), p286_df, info = info)
    expect_identical(collect(gt, n = Inf), p286_df, info = info)
    # the limit applies after the pipeline, in the result's row order
    expect_identical(
      collect(dplyr::arrange(dplyr::filter(gt, a > 1), a), n = 2),
      utils::head(dplyr::arrange(dplyr::filter(p286_df, a > 1), a), 2),
      info = info
    )
    # the table itself is unchanged
    expect_identical(collect(gt), p286_df, info = info)
  }
})

test_that("collect(n = ) on a grouped table limits the whole result and stays grouped", {
  skip_if_no_gpu()
  grouped <- dplyr::group_by(p286_df, g)
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(grouped, lazy = lazy)
    expect_identical(collect(gt, n = 3), dplyr::group_by(utils::head(p286_df, 3), g),
                     info = paste("lazy =", lazy))
  }
  nodrop <- dplyr::group_by(dplyr::mutate(p286_df, f = factor(s, levels = c(letters[1:5], "z"))),
                            f, .drop = FALSE)
  got <- collect(tbl_gpu(nodrop, lazy = FALSE), n = 2)
  expect_identical(dplyr::group_vars(got), "f")
  expect_false(dplyr::group_by_drop_default(got))
  expect_identical(dplyr::ungroup(got), dplyr::ungroup(utils::head(nodrop, 2)))
})

test_that("collect(n = ) on a rowwise table keeps it rowwise", {
  skip_if_no_gpu()
  rw <- dplyr::rowwise(p286_df, s)
  for (lazy in c(FALSE, TRUE)) {
    expect_identical(collect(tbl_gpu(rw, lazy = lazy), n = 2),
                     dplyr::rowwise(utils::head(p286_df, 2), s),
                     info = paste("lazy =", lazy))
  }
})

test_that("collect(n = ) keeps a plain data.frame a data.frame", {
  skip_if_no_gpu()
  df <- as.data.frame(p286_df)
  got <- collect(tbl_gpu(df, lazy = FALSE), n = 2)
  expect_identical(got, utils::head(df, 2))
})

test_that("collect(n = ) on a zero-column table keeps the first n rows", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    got <- collect(tbl_gpu(p286_df[, 0], lazy = lazy), n = 2)
    expect_identical(dim(got), c(2L, 0L), info = paste("lazy =", lazy))
  }
})

test_that("collect(n = ) truncates a fractional n, as dbplyr does", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(p286_df, lazy = lazy)
    expect_identical(collect(gt, n = 2.7), utils::head(p286_df, 2), info = paste("lazy =", lazy))
    expect_identical(collect(gt, n = 0.5), p286_df[0, ], info = paste("lazy =", lazy))
  }
})

test_that("collect(n = ) refuses a value that is not one number >= 0, as dbplyr does", {
  skip_if_no_gpu()
  gt <- tbl_gpu(p286_df, lazy = FALSE)
  for (bad in list(-1, -Inf, NA, NA_real_, NaN, "5", c(1, 2), numeric(0), TRUE, NULL)) {
    e <- p286_err(collect(gt, n = bad))
    info <- deparse(bad)
    expect_s3_class(e, "error")
    expect_identical(p286_call(e), "`collect()`", info = info)
    expect_match(rlang::cnd_message(e), "`n`", fixed = TRUE, info = info)
  }
})

test_that("collect(n = ) checks n before a lazy plan runs", {
  skip_if_no_gpu()
  # the plan would warn about an integer overflow if it ran
  lz <- dplyr::mutate(tbl_gpu(data.frame(a = .Machine$integer.max), lazy = TRUE), b = a + 1L)
  warned <- NULL
  e <- tryCatch(
    withCallingHandlers(collect(lz, n = -1), warning = function(w) {
      warned <<- conditionMessage(w)
      invokeRestart("muffleWarning")
    }),
    error = identity
  )
  expect_s3_class(e, "error")
  expect_match(rlang::cnd_message(e), "`n`", fixed = TRUE)
  expect_null(warned)
})

test_that("collect(n = ) on a restored table raises the table-gone error", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    h <- unserialize(serialize(tbl_gpu(p286_df, lazy = lazy), NULL))
    e <- p286_err(collect(h, n = 2))
    info <- paste("lazy =", lazy)
    expect_s3_class(e, "cuplyr_error_table_invalid")
    expect_identical(p286_call(e), "`collect()`", info = info)
    # the same error as collect() without n
    expect_identical(conditionMessage(e), conditionMessage(p286_err(collect(h))), info = info)
  }
})

test_that("collect(n = ) regroups the rows it keeps after slice() or filter() with .preserve", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L, 3L), x = 1:4)
  pipelines <- list(
    function(d) dplyr::filter(dplyr::group_by(d, g), g != 2L, .preserve = TRUE),
    function(d) dplyr::slice(dplyr::group_by(d, g), 1, .preserve = TRUE)
  )
  for (pipeline in pipelines) {
    # dplyr's head() of a grouped_df regroups the rows it keeps
    want <- utils::head(pipeline(df), 2)
    for (lazy in c(FALSE, TRUE)) {
      got <- collect(pipeline(tbl_gpu(df, lazy = lazy)), n = 2)
      info <- paste("lazy =", lazy, deparse1(body(pipeline)))
      expect_identical(dplyr::group_data(got), dplyr::group_data(want), info = info)
      expect_identical(dplyr::ungroup(got), dplyr::ungroup(want), info = info)
    }
  }
})

test_that("collect(n = ) keeps the element names of the rows it keeps", {
  skip_if_no_gpu()
  dn <- tibble::tibble(x = c(a = 1, b = 2, c = 3), y = 1:3)
  for (lazy in c(FALSE, TRUE)) {
    got <- collect(tbl_gpu(dn, lazy = lazy), n = 2)
    expect_identical(got, utils::head(dn, 2), info = paste("lazy =", lazy))
  }
})

test_that("collect(n = ) on a lazy CSV scan gives the first n rows", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:30, y = as.double(30:1))
  f <- withr::local_tempfile(fileext = ".csv")
  utils::write.csv(df, f, row.names = FALSE)
  all <- collect(read_csv_gpu(f))
  expect_identical(collect(read_csv_gpu(f), n = 3), utils::head(all, 3))
  expect_identical(collect(dplyr::arrange(read_csv_gpu(f), y), n = 3),
                   utils::head(dplyr::arrange(all, y), 3))
})

test_that("collect(n = ) copies only the n rows from the GPU", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = as.double(1:1000), g = rep(1:4, 250))
  for (lazy in c(FALSE, TRUE)) {
    info <- paste("lazy =", lazy)
    gt <- tbl_gpu(df, lazy = lazy)
    log <- local_transfer_log()
    collect(gt, n = 5)
    collect(dplyr::arrange(gt, dplyr::desc(a)), n = 5)
    collect(dplyr::group_by(gt, g), n = 5)
    expect_true(length(log$rows) > 0L, info = info)
    expect_true(all(log$rows <= 5L), info = paste(info, "rows:", paste(log$rows, collapse = ",")))
  }
})

test_that("collect(n = ) on a grouped table keeps an unspecified column unspecified", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L), u = vctrs::unspecified(3))
  want <- utils::head(dplyr::group_by(df, g), 2)
  for (lazy in c(FALSE, TRUE)) {
    got <- collect(dplyr::group_by(tbl_gpu(df, lazy = lazy), g), n = 2)
    expect_identical(got, want, info = paste("lazy =", lazy))
  }
})

test_that("collect() and compute() refuse a misspelled argument", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    info <- paste("lazy =", lazy)
    gt <- dplyr::filter(tbl_gpu(p286_df, lazy = lazy), a > 1)
    p286_expect_dots_error(p286_err(collect(gt, nn = 5)), "collect", "nn", info = info)
    p286_expect_dots_error(p286_err(collect(gt, 5)), "collect", "5", info = info)
    p286_expect_dots_error(p286_err(compute(gt, nme = "x")), "compute", "nme", info = info)
    # `name` is accepted, as dplyr's generic documents it
    expect_identical(collect(compute(gt, name = "x")), dplyr::filter(p286_df, a > 1), info = info)
  }
})

# ---------------------------------------------------------------------------
# 3. print(n = ) and format(n = )
# ---------------------------------------------------------------------------

# The "$ ..." body lines of printed output.
p286_body <- function(lines) lines[startsWith(cli::ansi_strip(lines), "$ ")]

p286_head_lines <- function(lines) lines[!startsWith(cli::ansi_strip(lines), "$ ")]

# pillar's glimpse() body of the first `n` rows of `tib`.
p286_glimpse_body <- function(tib, n, width) {
  tib <- tibble::as_tibble(dplyr::ungroup(tib))
  out <- utils::capture.output(pillar::glimpse(utils::head(tib, n), width = width))
  out[-(1:2)]
}

p286_print <- function(x, ...) utils::capture.output(print(x, ...))

test_that("print(n = ) shows that many rows of each column", {
  skip_if_no_gpu()
  tib <- tibble::as_tibble(mtcars[1:2])
  gpu <- tbl_gpu(tib, lazy = FALSE)
  plain <- p286_print(gpu, width = 80)
  for (n in list(3, 3L, 0, 20, Inf)) {
    for (w in c(40, 80, 200)) {
      info <- paste0("n = ", n, ", width = ", w)
      out <- p286_print(gpu, n = n, width = w)
      expect_identical(p286_body(out), p286_glimpse_body(tib, n, w), info = info)
      expect_identical(p286_head_lines(out), p286_head_lines(p286_print(gpu, width = w)), info = info)
    }
  }
  # NULL is the default, 10 rows
  expect_identical(p286_print(gpu, n = NULL, width = 80), plain)
  expect_identical(p286_body(plain), p286_glimpse_body(tib, 10, 80))
})

test_that("format(n = ) gives the lines print(n = ) writes", {
  skip_if_no_gpu()
  gpu <- tbl_gpu(mtcars[1:3], lazy = FALSE)
  expect_identical(format(gpu, n = 3, width = 60), p286_print(gpu, n = 3, width = 60))
})

test_that("print(n = ) applies to a lazy table and a grouped table", {
  skip_if_no_gpu()
  tib <- tibble::as_tibble(mtcars[1:3])
  lz <- dplyr::filter(tbl_gpu(tib, lazy = TRUE), mpg > 15)
  want <- dplyr::filter(tib, mpg > 15)
  for (n in c(3, 25)) {
    out <- p286_print(lz, n = n, width = 120)
    expect_identical(p286_body(out), p286_glimpse_body(want, n, 120), info = paste("n =", n))
    expect_identical(p286_head_lines(out), p286_head_lines(p286_print(lz, width = 120)))
  }
  gg <- dplyr::group_by(tbl_gpu(tib, lazy = FALSE), cyl)
  out <- p286_print(gg, n = 4, width = 80)
  expect_identical(p286_body(out), p286_glimpse_body(tib, 4, 80))
  expect_identical(p286_head_lines(out), p286_head_lines(p286_print(gg, width = 80)))
})

test_that("print(n = ) applies to the preview of a lazy CSV scan", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:30, y = as.double(30:1))
  f <- withr::local_tempfile(fileext = ".csv")
  utils::write.csv(df, f, row.names = FALSE)
  lz <- read_csv_gpu(f)
  want <- tibble::as_tibble(collect(read_csv_gpu(f)))
  for (n in c(3, 20)) {
    out <- p286_print(lz, n = n, width = 200)
    expect_identical(p286_body(out), p286_glimpse_body(want, n, 200), info = paste("n =", n))
  }
})

test_that("print(n = ) falls back to the default for a negative n, as tibble does", {
  skip_if_no_gpu()
  gpu <- tbl_gpu(mtcars[1:3], lazy = FALSE)
  expect_identical(p286_print(gpu, n = -1, width = 60), p286_print(gpu, width = 60))
})

test_that("print() takes tibble's other layout arguments without failing", {
  skip_if_no_gpu()
  gpu <- tbl_gpu(mtcars[1:3], lazy = FALSE)
  plain <- p286_print(gpu, width = 60)
  # every column is shown, so neither changes anything
  expect_identical(p286_print(gpu, width = 60, max_extra_cols = 1), plain)
  expect_identical(p286_print(gpu, width = 60, max_footer_lines = 1), plain)
})

# ---------------------------------------------------------------------------
# 4. as_tbl_gpu() of a matrix or a list; tbl_gpu() of a non-data-frame
# ---------------------------------------------------------------------------

test_that("as_tbl_gpu() uploads what tibble::as_tibble() accepts", {
  skip_if_no_gpu()
  m <- matrix(c(1, 2, 3, 4), 2, dimnames = list(NULL, c("a", "b")))
  l <- list(a = 1:3, b = c("x", "y", "z"))
  for (lazy in c(FALSE, TRUE)) {
    info <- paste("lazy =", lazy)
    gm <- as_tbl_gpu(m, lazy = lazy)
    expect_true(is_tbl_gpu(gm))
    expect_identical(is_lazy(gm), lazy, info = info)
    expect_identical(collect(gm), tibble::as_tibble(m), info = info)
    expect_identical(collect(as_tbl_gpu(l, lazy = lazy)), tibble::as_tibble(l), info = info)
  }
  mi <- matrix(1:6, 3, dimnames = list(NULL, c("p", "q")))
  expect_identical(collect(as_tbl_gpu(mi)), tibble::as_tibble(mi))
})

test_that("as_tbl_gpu() of a matrix without column names repairs them as as_tibble() does", {
  skip_if_no_gpu()
  m <- matrix(1:4, 2)
  want <- suppressWarnings(tibble::as_tibble(m))
  expect_identical(suppressWarnings(collect(as_tbl_gpu(m))), want)
  # tibble's own deprecation warning comes through
  withr::local_options(lifecycle_verbosity = "warning")
  expect_warning(as_tbl_gpu(m), class = "lifecycle_warning_deprecated")
})

test_that("as_tbl_gpu() of an object as_tibble() can't take is an error, not a dispatch failure", {
  skip_if_no_gpu()
  e <- p286_err(as_tbl_gpu(function() 1))
  expect_s3_class(e, "error")
  expect_false(grepl("no applicable method", conditionMessage(e), fixed = TRUE))
})

test_that("as_tbl_gpu() does not evaluate a language object", {
  skip_if_no_gpu()
  expect_error(tibble::as_tibble(quote(p286_df)))
  expect_error(as_tbl_gpu(quote(p286_df)))
})

test_that("tbl_gpu() of a non-data-frame is a clear error that names tbl_gpu()", {
  skip_if_no_gpu()
  for (x in list(matrix(1:4, 2), list(a = 1:3), 1:3)) {
    e <- p286_err(tbl_gpu(x))
    info <- class(x)[1]
    expect_s3_class(e, "rlang_error")
    expect_identical(p286_call(e), "`tbl_gpu()`", info = info)
    expect_false(grepl("no applicable method", conditionMessage(e), fixed = TRUE), info = info)
    expect_match(conditionMessage(e), "data frame", fixed = TRUE, info = info)
    expect_match(conditionMessage(e), "as_tbl_gpu()", fixed = TRUE, info = info)
  }
})

# ---------------------------------------------------------------------------
# 5. summarise(.groups = )
# ---------------------------------------------------------------------------

p286_sdf <- tibble::tibble(
  cyl = c(4, 6, 4, 8, 6, 4),
  am = c(0, 1, 1, 0, 0, 1),
  mpg = c(21, 22.8, 21.4, 18.7, 18.1, 14.3)
)

p286_bad_groups <- list(c("drop", "keep"), character(0), NA, NA_character_, "dorp", 1, TRUE,
                        c(a = "drop"), structure("drop", class = "p286_str"))

# (the parity helpers upload `df` as given and give dplyr `as_tibble(df)`, which
# drops groups: so every pipeline groups the table itself)

test_that("summarise(.groups = ) on a grouped table rejects malformed values as dplyr does", {
  skip_if_no_gpu()
  for (bad in p286_bad_groups) {
    same_error(p286_sdf, function(x) summarise(group_by(x, cyl, am), m = mean(mpg), .groups = bad))
    # with no summary expressions
    same_error(p286_sdf, function(x) summarise(group_by(x, cyl, am), .groups = bad))
  }
  # one grouping column: still checked
  same_error(p286_sdf, function(x) summarise(group_by(x, cyl), m = mean(mpg), .groups = character(0)))
})

p286_twice <- function(v) sum(v) * 2

test_that("summarise(.groups = ) rejects a malformed value when the summary runs on the CPU", {
  skip_if_no_gpu()
  for (bad in list(c("drop", "keep"), character(0), NA)) {
    same_error(p286_sdf, function(x) summarise(group_by(x, cyl, am), m = p286_twice(mpg), .groups = bad))
  }
})

test_that("summarise(.groups = ) on a rowwise table rejects malformed values as dplyr does", {
  skip_if_no_gpu()
  for (bad in c(list("drop_last"), p286_bad_groups)) {
    same_error(p286_sdf, function(x) summarise(rowwise(x, cyl), m = mean(mpg), .groups = bad))
  }
})

test_that("summarise(.groups = ) still takes every valid value", {
  skip_if_no_gpu()
  for (ok in list(NULL, "drop_last", "drop", "keep", "rowwise")) {
    same_value(p286_sdf, function(x) suppressMessages(summarise(group_by(x, cyl, am), m = mean(mpg), .groups = ok)))
  }
  for (ok in list(NULL, "drop", "keep", "rowwise")) {
    same_value(p286_sdf, function(x) suppressMessages(summarise(rowwise(x, cyl), m = mean(mpg), .groups = ok)))
  }
})

test_that("summarise(.groups = ) is not checked on an ungrouped table, as in dplyr", {
  skip_if_no_gpu()
  for (any in c(p286_bad_groups, list("rowwise", "drop"))) {
    same_value(p286_sdf, function(x) summarise(x, m = mean(mpg), .groups = any))
  }
})
