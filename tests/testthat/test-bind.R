# bind_rows() and bind_cols() with tbl_gpu inputs, compared with dplyr 1.2.1.

# `fn` on the tables uploaded, eager and lazy, gives what it gives on the plain
# tables (without a tbl_gpu, bind_rows() and bind_cols() are dplyr's): the same
# class, groups and data, or an error with the same message.
expect_bind_same <- function(fn, ..., info = NULL) {
  tables <- list(...)
  run <- function(tables) {
    tryCatch(suppressMessages(do.call(fn, tables)), error = function(e) e)
  }
  want <- run(tables)
  for (lazy in c(FALSE, TRUE)) {
    label <- paste(c(info, if (lazy) "lazy" else "eager"), collapse = ", ")
    out <- run(lapply(tables, tbl_gpu, lazy = lazy))
    if (inherits(want, "error") || inherits(out, "error")) {
      message_of <- function(x) if (inherits(x, "error")) conditionMessage(x) else "no error"
      expect_identical(message_of(out), message_of(want), info = label)
      next
    }
    expect_s3_class(out, "tbl_gpu")
    got <- collect(out)
    expect_identical(class(got), class(want), info = label)
    expect_equal(dplyr::group_data(got), dplyr::group_data(want), info = label)
    expect_identical(tibble::as_tibble(dplyr::ungroup(got)),
                     tibble::as_tibble(dplyr::ungroup(want)), info = label)
  }
  invisible(want)
}

# Plain functions like dplyr's: a generic would force `!!!` splices to pick a
# method.
test_that("bind_rows and bind_cols are plain functions, not S3 generics", {
  expect_null(getS3method("bind_rows", "tbl_gpu", optional = TRUE))
  expect_null(getS3method("bind_cols", "tbl_gpu", optional = TRUE))
  expect_false(any(grepl("UseMethod", deparse(body(bind_rows)))))
  expect_false(any(grepl("UseMethod", deparse(body(bind_cols)))))
})

test_that("bind_rows() and bind_cols() are dplyr's without a tbl_gpu", {
  df1 <- data.frame(x = 1:2, y = c("a", "b"))
  df2 <- data.frame(x = 3:4, y = c("c", "d"))
  expect_equal(bind_rows(df1, df2), dplyr::bind_rows(df1, df2))
  expect_equal(bind_rows(list(df1, df2)), dplyr::bind_rows(list(df1, df2)))

  y <- df2["y"]
  expect_equal(bind_cols(df1["x"], y), dplyr::bind_cols(df1["x"], y))
  expect_equal(bind_cols(list(df1["x"], y)), dplyr::bind_cols(list(df1["x"], y)))
  expect_identical(bind_cols(tibble::as_tibble(df1["x"]), y),
                   dplyr::bind_cols(tibble::as_tibble(df1["x"]), y))

  # a list first
  from_list <- bind_cols(list(z = 1:2), df1)
  expect_identical(from_list, dplyr::bind_cols(list(z = 1:2), df1))
  expect_identical(class(from_list), "data.frame")
  expect_identical(class(bind_cols(df1, df1, .name_repair = "minimal")), "data.frame")
})

# bind_rows(): columns by name, NA for a missing one, vctrs' common type

bind_rows_cases <- list(
  "two tables" = list(
    data.frame(a = 1:3, b = c("x", "y", "z")), data.frame(a = 4:6, b = c("p", "q", "r"))
  ),
  "many tables" = lapply(1:5, function(i) {
    data.frame(x = (i - 1) * 10 + 1:10, y = letters[(i - 1) * 2 + 1:2])
  }),
  "a single table" = list(data.frame(a = 1:5, b = c("a", "b", "c", "d", "e"))),
  "columns in another order" = list(
    data.frame(z = 1:2, x = 3:4, y = 5:6), data.frame(x = 7:8, y = 9:10, z = 11:12),
    data.frame(y = 13:14, z = 15:16, x = 17:18)
  ),
  "a column missing from the second table" = list(
    data.frame(a = 1:3, b = 4:6), data.frame(a = 7:9)
  ),
  "a column missing from the first table" = list(
    data.frame(a = 1:3), data.frame(a = 4:6, b = 7:9)
  ),
  "no shared column, one per type" = list(
    data.frame(int_col = 1:2, dbl_col = c(1.5, 2.5)),
    data.frame(str_col = c("a", "b"), lgl_col = c(TRUE, FALSE))
  ),
  "integer and double" = list(data.frame(x = 1:3), data.frame(x = c(4.5, 5.5, 6.5))),
  "logical and integer" = list(data.frame(x = c(TRUE, FALSE, TRUE)), data.frame(x = 4:6)),
  "logical and double" = list(data.frame(x = c(TRUE, FALSE)), data.frame(x = c(2.5, 3.5))),
  "factors with the same levels" = list(
    data.frame(x = factor(c("hi", "lo"), levels = c("lo", "mid", "hi"))),
    data.frame(x = factor(c("mid", "hi"), levels = c("lo", "mid", "hi")))
  ),
  "two Dates" = list(
    data.frame(a = as.Date(c("2020-01-01", "2020-01-02"))),
    data.frame(a = as.Date("2020-01-03"))
  ),
  "an empty second table" = list(data.frame(a = 1:3), data.frame(a = integer(0))),
  "only empty tables" = list(
    data.frame(a = integer(0), b = character(0)), data.frame(a = integer(0), b = character(0))
  ),
  # type errors: the labels follow the tables' positions, and the left one is
  # always `..1`, whichever table set the type so far
  "error: integer and character" = list(data.frame(x = 1:3), data.frame(x = c("p", "q"))),
  "error: double and character" = list(
    data.frame(x = c(1.5, 2.25, 3.75)), data.frame(x = c("p", "q"))
  ),
  "error: logical and character" = list(
    data.frame(x = c(TRUE, FALSE, TRUE)), data.frame(x = c("p", "q"))
  ),
  "error: character and integer" = list(data.frame(x = c("p", "q")), data.frame(x = 1:3)),
  "error: the third table conflicts" = list(
    data.frame(x = 1), data.frame(x = 2L), data.frame(x = "a")
  ),
  "error: factor and integer" = list(data.frame(x = factor(c("a", "b"))), data.frame(x = 1:2))
)

for (case in names(bind_rows_cases)) {
  test_that(paste0("bind_rows() matches dplyr: ", case), {
    skip_if_no_gpu()
    want <- do.call(expect_bind_same, c(list(bind_rows), bind_rows_cases[[case]]))
    expect_identical(inherits(want, "vctrs_error_incompatible_type"), startsWith(case, "error"))
  })
}

test_that("bind_rows() plans dplyr's common type before collect()", {
  skip_if_no_gpu()
  expect_common_type <- function(x, y, gpu_type) {
    x <- data.frame(x = x)
    y <- data.frame(x = y)
    expect_bind_same(bind_rows, x, y, info = gpu_type)
    expect_equal(bind_rows(tbl_gpu(x), tbl_gpu(y))$schema$types, gpu_type)
  }
  # factor codes are decoded through the column's own levels
  expect_common_type(factor(c("m", "f", "m")), c("a", "b"), "STRING")
  # the levels are unioned, the first table's first
  expect_common_type(factor(c("a", "b")), factor(c("b", "c")), "DICTIONARY32")
  day <- as.Date("2020-01-01")
  time <- as.POSIXct("2020-01-02 10:00:00", tz = "UTC")
  expect_common_type(day, time, "TIMESTAMP_MICROSECONDS")
  expect_common_type(time, day, "TIMESTAMP_MICROSECONDS")
})

test_that("bind_rows(.id = ) names the source tables", {
  skip_if_no_gpu()
  df1 <- data.frame(a = 1:2, b = 3:4)
  df2 <- data.frame(a = 5:6, b = 7:8)
  want <- expect_bind_same(function(x, y) bind_rows(first = x, second = y, .id = "source"),
                           df1, df2)
  expect_equal(names(want)[1], "source")
  expect_bind_same(function(x, y, z) bind_rows(x, y, z, .id = "id"), df1, df2, df1)
})

test_that("bind_rows() keeps the groups of the first table", {
  skip_if_no_gpu()
  df1 <- data.frame(g = c("a", "a", "b", "b"), x = 1:4)
  df2 <- data.frame(g = c("b", "b"), x = 3:4)
  other <- data.frame(h = c("c", "d"), x = 3:4)
  expect_bind_same(function(a) bind_rows(group_by(a, g)), df1)
  expect_bind_same(function(a, b) bind_rows(group_by(a, g), group_by(b, g)), df1, df2)
  want <- expect_bind_same(function(a, b) bind_rows(group_by(a, g), group_by(b, h)), df1, other)
  expect_identical(group_vars(want), "g")
})

test_that("bind_rows() and bind_cols() upload a plain data frame input", {
  skip_if_no_gpu()
  plain <- data.frame(x = 3:4)
  expect_bind_same(function(a) bind_rows(a, plain), data.frame(x = 1:2))
  expect_bind_same(function(a) bind_cols(a, plain), data.frame(a = 1:2))
})

# bind_cols(): one row count, repaired names, the first table's groups

bind_cols_cases <- list(
  "two tables" = list(data.frame(a = 1:3, b = 4:6), data.frame(c = 7:9, d = 10:12)),
  "one table per type" = list(
    data.frame(int_col = 1:3), data.frame(dbl_col = c(1.5, 2.5, 3.5)),
    data.frame(str_col = c("a", "b", "c")), data.frame(lgl_col = c(TRUE, FALSE, TRUE))
  ),
  "a single table" = list(data.frame(a = 1:5, b = 6:10)),
  "empty tables" = list(data.frame(a = integer(0)), data.frame(b = character(0))),
  "duplicated names" = list(data.frame(a = 1:3, b = 4:6), data.frame(a = 7:9, b = 10:12)),
  "error: more rows in the second table" = list(data.frame(a = 1:3), data.frame(b = 1:5)),
  "error: more rows in the first table" = list(data.frame(a = 1:10), data.frame(b = 1:5)),
  "error: another row count in the third table" = list(
    data.frame(a = 1:5), data.frame(b = 1:5), data.frame(c = 1:3)
  )
)

for (case in names(bind_cols_cases)) {
  test_that(paste0("bind_cols() matches dplyr: ", case), {
    skip_if_no_gpu()
    want <- do.call(expect_bind_same, c(list(bind_cols), bind_cols_cases[[case]]))
    expect_identical(inherits(want, "vctrs_error_incompatible_size"), startsWith(case, "error"))
  })
}

test_that("bind_cols() size errors are vctrs' class, with data frame arguments labelled `..N`", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:3)
  other <- tibble::tibble(z = 1:2)
  expect_error(bind_cols(tbl_gpu(df), tbl_gpu(other)), class = "vctrs_error_incompatible_size")
  # dplyr clears the names of data frame inputs, so `a` never shows up
  expect_bind_same(function(x) bind_cols(a = x, other), df)
  want <- expect_bind_same(function(x) bind_cols(x, a = other), df)
  expect_match(conditionMessage(want), "Can't recycle `..1` (size 3) to match `..2` (size 2)",
               fixed = TRUE)
})

test_that("bind_cols(.name_repair = ) handles duplicated names like dplyr", {
  skip_if_no_gpu()
  df1 <- data.frame(a = 1:3)
  df2 <- data.frame(a = 4:6)
  want <- expect_bind_same(function(x, y) bind_cols(x, y, .name_repair = "unique"), df1, df2)
  expect_false(any(duplicated(names(want))))
  expect_error(
    bind_cols(tbl_gpu(df1), tbl_gpu(df2), .name_repair = "check_unique"),
    "unique|duplicate"
  )
  expect_equal(names(bind_cols(tbl_gpu(df1), tbl_gpu(df2), .name_repair = "minimal")), c("a", "a"))
})

test_that("bind_cols() keeps the groups of the first table only", {
  skip_if_no_gpu()
  df <- data.frame(g1 = c("a", "a", "b"), g2 = c(1, 2, 1), x = 1:3)
  y <- data.frame(y = 4:6)
  expect_bind_same(function(a, b) bind_cols(group_by(a, g1), b), df, y)
  expect_bind_same(function(a, b) bind_cols(group_by(a, g1, g2), b), df, y)
  want <- expect_bind_same(function(a, b) bind_cols(b, group_by(a, g1)), df, y)
  expect_identical(group_vars(want), character(0))
})

test_that("bind_cols() and bind_rows() results feed each other", {
  skip_if_no_gpu()
  expect_bind_same(function(a, b) bind_rows(bind_cols(a, b), bind_cols(a, b)),
                   data.frame(a = 1:2), data.frame(b = 3:4))
  expect_bind_same(function(a, b) bind_cols(bind_rows(a, a), bind_rows(b, b)),
                   data.frame(a = 1:2), data.frame(b = 5:6))
})

# The class of a bind_cols() result: the first input's, with its groups or
# rowwise-ness (dplyr_reconstruct()). When the first input is a list or a
# vector, vec_cbind()'s type of the data frames: a data.frame when they all
# are, a tibble when one is, rowwise when one is rowwise.

bare <- data.frame(a = 1:10, b = rep(1:2, each = 5))
tib <- tibble::tibble(c = 1:10, d = rep(1:2, each = 5))

test_that("bind_cols() of tbl_gpu inputs is a tbl_gpu that collects to dplyr's result", {
  skip_if_no_gpu()
  expect_dplyr_both(tib, function(t) bind_cols(t, transmute(t, e = c * 2L)))
  expect_dplyr_both(tib, function(t) bind_cols(group_by(t, d), transmute(t, e = c)))
  expect_bind_same(bind_cols, tib, bare)
  want <- expect_bind_same(function(x) bind_cols(x, x), bare)
  expect_identical(class(want), "data.frame")
})

test_that("bind_cols() keeps a grouped or rowwise first input's class (#1692)", {
  skip_if_no_gpu()
  expect_bind_same(function(x, y) bind_cols(group_by(x, d), y), tib, bare)
  expect_bind_same(function(x, y) bind_cols(rowwise(x), y), tib, bare)
  # plain first inputs, the tbl_gpu later
  expect_bind_same(function(y) bind_cols(group_by(tib, d), y), bare)
  # a grouping column renamed by name repair no longer groups
  expect_bind_same(function(y) bind_cols(group_by(tib, d), y), tib)
})

test_that("bind_cols() with a data frame, a list or a vector first and a tbl_gpu later collects to dplyr's result", {
  skip_if_no_gpu()
  d5 <- list(c = 1:10, d = rep(1:2, each = 5))
  e <- 11:20
  expect_bind_same(function(y) bind_cols(bare, y), tib)
  expect_bind_same(function(y) bind_cols(tib, y), bare)
  expect_bind_same(function(y) bind_cols(d5, y), bare)
  expect_bind_same(function(y) bind_cols(d5, y), tib)
  expect_bind_same(function(y) bind_cols(d5, y, tib), bare)
  expect_bind_same(function(y) bind_cols(d5, bare, y), tib)
  expect_bind_same(function(y) bind_cols(e = e, y), bare)
  expect_bind_same(function(y) bind_cols(e = e, y), tib)
})

test_that("bind_cols() with a vector or list first follows dplyr for grouped and rowwise inputs later", {
  skip_if_no_gpu()
  e <- 11:20
  d5 <- list(e = 1:10, f = rep(1:2, each = 5))
  expect_bind_same(function(y) bind_cols(e = e, rowwise(y)), bare)
  expect_bind_same(function(y) bind_cols(e = e, rowwise(y, a)), bare)
  expect_bind_same(function(y) bind_cols(d5, rowwise(y, a)), bare)
  expect_bind_same(function(y, z) bind_cols(e = e, y, rowwise(z)), bare, tib)
  # a grouped one leaves the result ungrouped
  expect_bind_same(function(y) bind_cols(e = e, group_by(y, b)), bare)
  # a data frame first decides the class
  expect_bind_same(function(y) bind_cols(bare, rowwise(y)), tib)
})

# Argument flattening: list2(), bind_rows()'s unwrap of a single bare list, and
# splicing by vctrs::obj_is_list() (one level of unnamed lists for bind_rows(),
# recursive for bind_cols())

d1 <- tibble::tibble(x = 1:3, s = c("a", "b", "c"))
d2 <- tibble::tibble(x = 4:6, s = c("d", "e", "f"))
d3 <- tibble::tibble(y = 7:9)

test_that("bind_rows() does not splice an S3 list that doesn't inherit from list (#3924)", {
  skip_if_no_gpu()
  special <- function(...) structure(list(...), class = "special_lst")
  expect_bind_same(function(a) bind_rows(special(a, a)), d1)
  expect_bind_same(function(a) bind_rows(a, special(a, a)), d1)
  expect_bind_same(function(a) bind_rows(NULL, special(a, a)), d1)
  # ... but does splice one whose class ends in "list"
  listy <- function(...) structure(list(...), class = c("my_list", "list"))
  expect_bind_same(function(a, b) bind_rows(listy(a, b)), d1, d2)
  expect_bind_same(function(a, b) bind_rows(a, listy(a, b)), d1, d2)
})

test_that("bind_rows() ignores empty lists (#2826)", {
  skip_if_no_gpu()
  expect_bind_same(function(a) bind_rows(list(a, list())), d1)
  expect_bind_same(function(a) bind_rows(a, list(), NULL), d1)
})

test_that("bind_rows() unwraps a single bare list, then splices one level", {
  skip_if_no_gpu()
  expect_bind_same(function(a, b) bind_rows(list(list(a, b), b)), d1, d2)
  expect_bind_same(function(a, b) bind_rows(list(list(a, b))), d1, d2)
  expect_bind_same(function(a, b) bind_rows(a, list(list(b))), d1, d2)
  expect_bind_same(function(a, b) bind_rows(a, !!!list(b, a)), d1, d2)
})

test_that("bind_rows(.id =) takes names from named lists and dots", {
  skip_if_no_gpu()
  expect_bind_same(function(a, b) bind_rows(list(a = a, b = b), .id = "id"), d1, d2)
  expect_bind_same(function(a, b) bind_rows(a = a, list(b = b, b), .id = "id"), d1, d2)
  expect_bind_same(function(a, b) bind_rows(list(a = a, b = NULL, c = b), .id = "id"), d1, d2)
  expect_bind_same(function(a, b) bind_rows(a, b, .id = "id"), d1, d2)
  # names are dropped without .id
  expect_bind_same(function(a, b) bind_rows(p = a, q = b), d1, d2)
})

test_that("bind_rows(.id =) numbers NA names like empty ones (#7100)", {
  skip_if_no_gpu()
  expect_bind_same(function(a) {
    xs <- list(a, a, a)
    names(xs) <- c("p", NA, "r")
    bind_rows(xs, .id = "id")
  }, d1)
})

test_that("bind_rows() treats named lists and named vectors as rows", {
  skip_if_no_gpu()
  expect_bind_same(function(a) bind_rows(a, list(x = 7L, s = "q")), d1)
  expect_bind_same(function(a) bind_rows(a, c(x = 7L)), d1)
})

test_that("bind_rows() rejects inputs that aren't data frames like dplyr does", {
  skip_if_no_gpu()
  expect_bind_same(function(a) bind_rows(a, 1:3), d1)
  expect_bind_same(function(a) bind_rows(a, .id = 1), d1)
  # dplyr packs these into a tibble with a data frame column, which a tbl_gpu
  # can't hold
  g1 <- tbl_gpu(d1)
  expect_error(bind_rows(g1, list(a = g1, b = g1)), class = "cuplyr_error_bind_unsupported")
  expect_error(bind_rows(a = g1, b = 1), class = "cuplyr_error_bind_unsupported")
  expect_error(bind_rows(list(a = g1, b = 1:3)), class = "cuplyr_error_bind_unsupported")
})

test_that("bind_cols() flattens nested lists recursively", {
  skip_if_no_gpu()
  expect_bind_same(function(a, c) bind_cols(list(list(a), c)), d1, d3)
  expect_bind_same(function(a, c) bind_cols(a, list(NULL, list(c))), d1, d3)
  expect_bind_same(function(a, c) bind_cols(list(p = a, list(q = c))), d1, d3)
})

test_that("bind_cols() adds vectors as columns next to a tbl_gpu", {
  skip_if_no_gpu()
  expect_bind_same(function(a) bind_cols(a, k = 11:13), d1)
  expect_bind_same(function(a) bind_cols(a, k = 1L), d1)
  expect_bind_same(function(a) bind_cols(k = c(1.5, 2.5, 3.5), a), d1)
  expect_bind_same(function(a) bind_cols(a, list(k = 11:13, m = "z")), d1)
  # A record type stays one column instead of being spliced into its fields
  # (11 columns). dplyr keeps it as a POSIXlt column, which a tbl_gpu can't
  # hold, so the upload fails exactly as tbl_gpu(tibble(y = lt)) does.
  lt <- as.POSIXlt(as.POSIXct(c("2020-01-01", "2020-01-02", "2020-01-03"), tz = "UTC"))
  expect_error(bind_cols(tbl_gpu(d1), y = lt), class = "cuplyr_error_unsupported_class")
})

test_that("bind_cols() keeps factor levels", {
  skip_if_no_gpu()
  f <- factor(c("a", "b", "a"), levels = c("b", "a"))
  with_f <- tibble::tibble(f = f)
  expect_bind_same(bind_cols, with_f, d3)
  expect_bind_same(bind_cols, d3, with_f)
  expect_bind_same(function(c) bind_cols(c, k = f), d3)
  expect_bind_same(function(a) bind_cols(a, a), with_f)
})

test_that("bind_rows()/bind_cols() evaluate spliced arguments once", {
  skip_if_no_gpu()
  t1 <- tibble::tibble(x = 1:3)
  n <- 0L
  f <- function(...) {
    n <<- n + 1L
    list(...)
  }

  # no tbl_gpu: the call falls through to dplyr
  out <- bind_rows(t1, !!!f(tibble::tibble(x = 4L)))
  expect_identical(n, 1L)
  expect_identical(out, tibble::tibble(x = 1:4))

  n <- 0L
  out <- bind_cols(t1, !!!f(tibble::tibble(y = 4:6)))
  expect_identical(n, 1L)
  expect_identical(out, tibble::tibble(x = 1:3, y = 4:6))

  # a tbl_gpu among the spliced inputs
  n <- 0L
  out <- bind_rows(t1, !!!f(tbl_gpu(data.frame(x = 4L))))
  expect_identical(n, 1L)
  expect_identical(collect(out), tibble::tibble(x = 1:4))
})

# Lazy inputs

test_that("bind_rows() and the union set operations compute each lazy input once", {
  skip_if_no_gpu()
  mk <- function(cut) {
    dplyr::filter(as_lazy(tbl_gpu(data.frame(x = 1:10, s = letters[1:10]))), x > cut)
  }
  lz1 <- mk(2L)
  lz2 <- mk(5L)
  # compute() runs the optimizer once per lazy pipeline (eager verbs, like
  # union()'s distinct(), never do), so optimize_ast() calls count computes
  n <- 0L
  orig <- optimize_ast
  local_mocked_bindings(optimize_ast = function(...) {
    n <<- n + 1L
    orig(...)
  })
  expect_computes <- function(expr, times) {
    n <<- 0L
    force(expr)
    expect_identical(n, times)
    expr
  }

  expect_computes(compute(lz1), 1L)
  out <- expect_computes(bind_rows(lz1, lz2), 2L)
  expect_identical(collect(out)$x, c(3:10, 6:10))
  expect_computes(bind_rows(list(lz1, lz2), .id = "id"), 2L)
  out <- expect_computes(dplyr::union_all(lz1, lz2), 2L)
  expect_identical(collect(out)$x, c(3:10, 6:10))
  out <- expect_computes(dplyr::union(lz1, lz2), 2L)
  expect_identical(sort(collect(out)$x), 3:10)
})

# bind_cols() uploads each plain piece under its repaired result name, so the
# upload warnings (here an infinite Date) name result columns

inf_date <- as.Date(c(Inf, 2))

test_that("bind_cols() warnings name the right column of a multi-column piece", {
  skip_if_no_gpu()
  g <- tbl_gpu(tibble::tibble(a = 1:2))
  piece <- tibble::tibble(a = 1:2, b = inf_date, a = c(1, 2), .name_repair = "minimal")
  warnings <- capture_warnings(out <- suppressMessages(collect(bind_cols(g, piece))))
  expect_length(warnings, 1L)
  expect_match(warnings, "`b` \\(1 value\\)")
  expect_named(out, c("a...1", "a...2", "b", "a...4"))
})

test_that("bind_cols() takes a grouped data frame piece and warns under its names", {
  skip_if_no_gpu()
  g <- tbl_gpu(tibble::tibble(x = 1:2))
  piece <- dplyr::group_by(tibble::tibble(a = inf_date, k = 1:2), k)
  warnings <- capture_warnings(out <- collect(bind_cols(g, piece)))
  expect_length(warnings, 1L)
  expect_match(warnings, "`a` \\(1 value\\)")
  expect_named(out, c("x", "a", "k"))
})

test_that("bind_cols(.name_repair = 'minimal') keeps the duplicated name in the warning", {
  skip_if_no_gpu()
  g <- tbl_gpu(tibble::tibble(a = 1:2))
  warnings <- capture_warnings(
    out <- collect(bind_cols(g, a = inf_date, .name_repair = "minimal"))
  )
  expect_length(warnings, 1L)
  expect_match(warnings, "`a` \\(1 value\\)")
  expect_identical(names(out), c("a", "a"))
})

test_that("mutate() with several constants names each output column in one warning", {
  skip_if_no_gpu()
  g <- tbl_gpu(tibble::tibble(a = 1:2))
  warnings <- capture_warnings(
    out <- collect(mutate(g, d = as.Date(c(Inf, 2)), e = as.Date(c(1, Inf))))
  )
  expect_length(warnings, 1L)
  expect_match(warnings, "`d` \\(1 value\\), `e` \\(1 value\\)")
  expect_identical(names(out), c("a", "d", "e"))
})

test_that("a grouped first input's duplicate-name error comes before any upload warning", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    g <- group_by(tbl_gpu(tibble::tibble(a = 1:2), lazy = lazy), a)
    for (piece in list(list(a = inf_date), list(tibble::tibble(a = inf_date)))) {
      warnings <- capture_warnings(
        expect_error(
          bind_cols(g, !!!piece, .name_repair = "minimal"),
          class = "tibble_error_column_names_must_be_unique"
        )
      )
      expect_identical(warnings, character())
    }
  }
})

test_that("named bind_cols() pieces of every kind leave schema names plain", {
  skip_if_no_gpu()
  g <- tbl_gpu(tibble::tibble(a = 1:2))
  gp <- tbl_gpu(tibble::tibble(p = 3:4, q = 5:6))
  out <- bind_cols(
    first = g, none = tibble::tibble(.rows = 2), piece = gp,
    df = tibble::tibble(r = 7:8), s = 9:10
  )
  expect_identical(out$schema$names, c("a", "p", "q", "r", "s"))
  expect_null(names(out$schema$names))
  expect_identical(colnames(out), c("a", "p", "q", "r", "s"))
})

test_that("bind_rows() and bind_cols() take an input named `call`, as in dplyr", {
  skip_if_no_gpu()
  x <- data.frame(k = 1:2, v = c(1.5, 2.5))
  y <- data.frame(k = 3L, v = 3.5)
  z <- data.frame(w = c("a", "b"))
  for (lazy in c(FALSE, TRUE)) {
    up <- function(d) tbl_gpu(d, lazy = lazy)
    rows <- bind_rows(first = up(x), call = up(y), .id = "source")
    cols <- bind_cols(up(x), call = up(z))
    expect_s3_class(rows, "tbl_gpu")
    expect_s3_class(cols, "tbl_gpu")
    expect_equal(tibble::as_tibble(collect(rows)),
                 tibble::as_tibble(dplyr::bind_rows(first = x, call = y, .id = "source")), info = paste("lazy =", lazy))
    expect_equal(tibble::as_tibble(collect(cols)),
                 tibble::as_tibble(suppressMessages(dplyr::bind_cols(x, call = z))), info = paste("lazy =", lazy))
  }
})
