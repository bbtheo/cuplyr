# #69: calls that dplyr rejects must not return a result on a tbl_gpu: cuplyr
# raises dplyr's error (class, call, parent class, message), eager and lazy, and
# the ordinary neighbours of each call stay native.
#
# dplyr facts these tests rely on:
# - if_else() is vctrs::vec_if_else(): `true`/`false`/`missing` must recycle
#   to the size of `condition`, so a size-1 condition with a column value is
#   "Can't recycle `true` (size 3) to size 1." (vctrs_error_incompatible_size)
#   unless the group/table has one row. An all-constant if_else() is a scalar.
# - lag()/lead() call check_number_whole(n), which rejects `n = NULL`.
# - sum(na.rm = x) is base sum() of nothing with a length-n na.rm: "'length =
#   3' in coercion to 'logical(1)'".
# - arrange() evaluates `-key` as `..i = -key` in a mutate(): `-` of a Date,
#   POSIXct or string column is an error; of a factor, a warning and NA keys.
# - arrange() of an environment variable sorts by its value (size n), ignores
#   a size-1 value or NULL, and errors on any other size.

use_dplyr("if_else", "lag", "lead", "desc", "case_when", "between", "first", "last", "nth",
          "consecutive_id", "ntile", "cumall")

p69_df <- function() {
  data.frame(
    g = c(1, 1, 2),
    x = c(3, 1, 2),
    y = 4:6,
    i = c(3L, NA, 1L),
    b = c(TRUE, FALSE, NA),
    dt = as.Date("2020-01-01") + c(2, 0, 1),
    ts = as.POSIXct("2020-01-01", tz = "UTC") + c(2, 0, 1),
    s = c("b", "a", "c"),
    f = factor(c("b", "a", "c")),
    stringsAsFactors = FALSE
  )
}

# --- if_else() with a size-1 condition ------------------------------------------

test_that("if_else() with a size-1 condition and a column value is dplyr's recycling error", {
  skip_if_no_gpu()
  df <- p69_df()
  th <- NaN
  cpu <- expect_same_error_as_dplyr(df, function(d) mutate(d, z = if_else(is.nan(th), x, y)))
  expect_s3_class(cpu$parent, "vctrs_error_incompatible_size")
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = if_else(TRUE, x, 0)))
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = if_else(FALSE, 0, x)))
  # the column in `missing` only
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = if_else(TRUE, 1, 0, missing = x)))
  # an NA condition (a logical NA literal)
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = if_else(NA, x, 0)))
  # inside a larger expression
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = if_else(th > 0, x, y) + 1))
  # an injected scalar
  flag <- TRUE
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = if_else(!!flag, x, y)))
  # transmute() too
  expect_same_error_as_dplyr(df, function(d) transmute(d, z = if_else(TRUE, x, y)))
})

test_that("if_else() with a size-1 condition errors per group, in filter() and in summarise()", {
  skip_if_no_gpu()
  df <- p69_df()
  expect_same_error_as_dplyr(df, function(d) d |> group_by(g) |> mutate(z = if_else(TRUE, x, 0)))
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = if_else(TRUE, x, 0), .by = g))
  expect_same_error_as_dplyr(df, function(d) filter(d, if_else(TRUE, x > 1, FALSE)))
  expect_same_error_as_dplyr(df, function(d) summarise(d, m = sum(if_else(TRUE, x, 0))))
  expect_same_error_as_dplyr(df, function(d) {
    d |> group_by(g) |> summarise(m = sum(if_else(TRUE, x, 0)))
  })
})

test_that("if_else() with a size-1 condition works where dplyr's sizes agree", {
  skip_if_no_gpu()
  df <- p69_df()
  # a one-row table: every argument has size 1
  expect_dplyr_both(df[1, , drop = FALSE], function(d) mutate(d, z = if_else(TRUE, x, 0)))
  # a grouped table whose every group has one row
  expect_dplyr_both(df, function(d) {
    d |> group_by(x) |> mutate(z = if_else(TRUE, x, 0))
  }, arrange_by = "x")
  # zero rows: dplyr errors (size 0 can't recycle to size 1)
  expect_same_error_as_dplyr(df[0, , drop = FALSE], function(d) mutate(d, z = if_else(TRUE, x, 0)))
})

test_that("if_else() with a column condition or all-constant arguments stays native", {
  skip_if_no_gpu()
  df <- p69_df()
  th <- NaN
  expect_dplyr_native(df, function(d) mutate(d, z = if_else(x > 1, x, 0)))
  expect_dplyr_native(df, function(d) mutate(d, z = if_else(b, x, 0, missing = -1)))
  # all arguments constant: a scalar, recycled by mutate()
  expect_dplyr_native(df, function(d) mutate(d, z = if_else(is.nan(th), 1, 0)))
  expect_dplyr_native(df, function(d) d |> group_by(g) |> mutate(z = if_else(x > 1, y, 0L)))
  expect_dplyr_native(df, function(d) filter(d, if_else(x > 1, TRUE, FALSE)))
  # case_when()'s catch-all `TRUE ~` is a valid size-1 condition
  expect_dplyr_native(df, function(d) mutate(d, z = case_when(x > 2 ~ 1, TRUE ~ x)))
})

test_that("if_else() with a one-value condition that is not a literal is dplyr's error", {
  skip_if_no_gpu()
  df <- p69_df()
  th <- 0
  # constant conditions the parser does not fold to a literal
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = if_else(th > -1, x, y)))
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = if_else(th %in% c(0, 1), x, y)))
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = if_else(between(th, -1, 1), x, y)))
  # one value per group: n(), an aggregate
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = if_else(n() > 2, x, y)))
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = if_else(sum(x) > 0, x, y)))
  expect_same_error_as_dplyr(df, function(d) d |> group_by(g) |> mutate(z = if_else(n() > 1, x, y)))
  expect_same_error_as_dplyr(df, function(d) filter(d, if_else(n() > 2, x > 1, FALSE)))
  expect_same_error_as_dplyr(df, function(d) summarise(d, m = sum(if_else(n() > 2, x, 0))))
})

test_that("if_else() with a one-value condition and one-value values stays native", {
  skip_if_no_gpu()
  df <- p69_df()
  flag <- TRUE
  th <- 0
  # a literal-condition if_else() inside an expression that reads a column
  expect_dplyr_native(df, function(d) mutate(d, z = x + if_else(flag, 1, 0)))
  expect_dplyr_native(df, function(d) mutate(d, z = x + if_else(th > -1, 1, 0)))
  # size-1 values: aggregates
  expect_dplyr_native(df, function(d) mutate(d, z = if_else(flag, mean(x), median(x))))
  expect_dplyr_native(df, function(d) d |> group_by(g) |> mutate(z = if_else(n() > 1, mean(x), 0)))
  expect_dplyr_native(df, function(d) {
    d |> group_by(g) |> summarise(m = if_else(flag, mean(x), median(x)))
  }, arrange_by = "g")
  # a rowwise table: every row is its own group of size 1, so dplyr recycles
  # (native on the GPU before the size-1 check existed)
  expect_dplyr_native(df, function(d) d |> rowwise() |> mutate(z = if_else(flag, x, y)))
  expect_dplyr_native(df, function(d) d |> rowwise() |> mutate(z = if_else(NA, x, y)))
  expect_dplyr_native(df, function(d) d |> rowwise() |> mutate(z = if_else(NA, x, y, missing = y)))
  # rowwise after a pending step that keeps rows (any route)
  expect_dplyr_both(df, function(d) {
    d |> filter(x > 1) |> rowwise() |> mutate(z = if_else(flag, x, y))
  })
})

test_that("on a zero-row rowwise table a one-value if_else() condition is dplyr's error", {
  skip_if_no_gpu()
  df <- p69_df()
  flag <- TRUE
  # dplyr evaluates the expression once on the empty columns: size 0 can't
  # recycle to the condition's size 1
  expect_same_error_as_dplyr(df, function(d) {
    d |> filter(x > 100) |> rowwise() |> mutate(z = if_else(NA, x, y))
  })
  expect_same_error_as_dplyr(df, function(d) {
    d |> filter(x > 100) |> rowwise() |> mutate(z = if_else(flag, x, y))
  })
  expect_same_error_as_dplyr(df[0, , drop = FALSE], function(d) {
    d |> rowwise() |> mutate(z = if_else(NA, x, y))
  })
  expect_same_error_as_dplyr(df[0, , drop = FALSE], function(d) {
    d |> rowwise() |> mutate(z = if_else(flag, x, y))
  })
  expect_same_error_as_dplyr(df[0, , drop = FALSE], function(d) {
    d |> rowwise() |> transmute(z = if_else(flag, x, y))
  })
})

test_that("more one-value if_else() conditions are dplyr's error", {
  skip_if_no_gpu()
  df <- p69_df()
  expect_same_error_as_dplyr(df, function(d) {
    d |> group_by(g) |> mutate(z = if_else(cur_group_id() == 1L, x, y))
  })
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = if_else(n() > 1, x, y), .by = g))
  expect_same_error_as_dplyr(df, function(d) {
    mutate(d, dplyr::across(c(x, y), ~ if_else(n() > 2, .x, 0)))
  })
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = if_else(first(x) > 1, x, y)))
})

test_that("an if_else() condition that is not logical is dplyr's error", {
  skip_if_no_gpu()
  df <- p69_df()
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = if_else(1, mean(x), 0)))
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = if_else("a", mean(x), 0)))
  expect_same_error_as_dplyr(df, function(d) filter(d, if_else(1, n() > 2, TRUE)))
  # a double column as the condition
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = if_else(x, x, 0)))
})

test_that("an NA if_else() condition with one-value values gives dplyr's NA or `missing`", {
  skip_if_no_gpu()
  df <- p69_df()
  flag <- NA
  expect_dplyr_both(df, function(d) mutate(d, z = if_else(NA, mean(x), 0)))
  expect_dplyr_both(df, function(d) mutate(d, z = x + if_else(NA, 1, 0)))
  expect_dplyr_both(df, function(d) d |> group_by(g) |> mutate(z = if_else(NA, n(), 0L)))
  expect_dplyr_both(df, function(d) filter(d, if_else(NA, n() > 2, TRUE)))
  expect_dplyr_both(df, function(d) mutate(d, z = if_else(NA, mean(x), 0, missing = -1)))
  expect_dplyr_both(df, function(d) mutate(d, z = if_else(flag, mean(x), median(x))))
  expect_dplyr_both(df, function(d) {
    d |> group_by(g) |> summarise(m = if_else(flag, mean(x), median(x)))
  }, arrange_by = "g")
})

# --- which conditions if_else() keeps native -------------------------------------
#
# A condition that is not logical goes to dplyr (its error); a bare NA condition is
# a logical NA on the GPU; a logical condition built by any op stays native, and so
# do the internal if_else() desugars (cumall(), consecutive_id(), ntile(),
# slice_*()). On a rowwise table with rows each group is one row, so the size-1
# check never declines there, and that scope ends with the rowwise call; on zero
# rows, or rows only the pending steps can count, it declines and dplyr decides.

p69_zero_df <- function() transform(p69_df(), x = c(3, 0, 2), i = c(1L, 0L, NA))

test_that("a logical condition built by any op stays native", {
  skip_if_no_gpu()
  df <- p69_zero_df()
  expect_dplyr_native(df, function(d) mutate(d, z = if_else(!b, x, 0)))
  expect_dplyr_native(df, function(d) mutate(d, z = if_else(!x, x, 0)))
  expect_dplyr_native(df, function(d) mutate(d, z = if_else(b & x > 1, x, 0)))
  expect_dplyr_native(df, function(d) mutate(d, z = if_else(xor(b, x > 1), x, 0)))
  expect_dplyr_native(df, function(d) mutate(d, z = if_else(is.na(i), 0L, i)))
  expect_dplyr_native(df, function(d) mutate(d, z = if_else(f == "a", x, 0)))
  expect_dplyr_native(df, function(d) mutate(d, z = if_else(f %in% c("a", "b"), x, 0)))
  expect_dplyr_native(df, function(d) mutate(d, z = if_else(grepl("a", s), x, 0)))
  expect_dplyr_native(df, function(d) mutate(d, z = if_else(between(x, 1, 3), x, 0)))
  expect_dplyr_native(df, function(d) mutate(d, z = if_else(x > 1, if_else(b, 1, 2), 3)))
  expect_dplyr_native(df, function(d) filter(d, if_else(is.na(b), TRUE, b)))
})

test_that("the internal if_else() desugars stay native", {
  skip_if_no_gpu()
  df <- p69_zero_df()
  expect_dplyr_native(df, function(d) mutate(d, z = cumall(x > 1)))
  expect_dplyr_native(df, function(d) mutate(d, z = consecutive_id(g)))
  expect_dplyr_native(df, function(d) mutate(d, z = ntile(x, 2)))
  # (the grouped slice_*() desugars: a numeric slice_max() takes its own GPU
  # path unless the option says "sort")
  withr::local_options(cuplyr.topk_path = "sort")
  expect_dplyr_native(df, function(d) d |> group_by(g) |> slice_max(x, n = 1), arrange_by = "g")
  expect_dplyr_native(df, function(d) {
    d |> group_by(g) |> slice_max(x, prop = 0.5)
  }, arrange_by = "g")
  expect_dplyr_native(df, function(d) d |> group_by(g) |> slice_min(s, n = -1), arrange_by = "g")
  expect_dplyr_native(df, function(d) d |> group_by(g) |> slice_head(prop = 0.5), arrange_by = "g")
})

test_that("a typed NA condition and an NA condition in summarise() give dplyr's value", {
  skip_if_no_gpu()
  df <- p69_zero_df()
  expect_dplyr_native(df, function(d) mutate(d, z = if_else(NA, 1, 0) + x))
  expect_dplyr_native(df, function(d) mutate(d, z = if_else(NA, mean(x), 0, missing = -1)))
  expect_same_as_dplyr(df, function(d) d |> group_by(g) |> summarise(m = if_else(NA, mean(x), 0)),
                       arrange_by = "g")
})

test_that("a non-logical one-value condition is dplyr's error, whatever its type", {
  skip_if_no_gpu()
  df <- p69_zero_df()
  cpu <- expect_same_error_as_dplyr(df, function(d) mutate(d, z = if_else(1L, mean(x), 0)))
  expect_s3_class(cpu, "dplyr:::mutate_error")
  # the notice gives the type as the reason, not the size
  withr::local_options(cuplyr.fallback = "warn")
  expect_warning(try(collect(mutate(tbl_gpu(df), z = if_else(1, x, y))), silent = TRUE),
                 "condition of type FLOAT64")
})

test_that("rowwise verbs keep a one-value condition native, and the scope ends with them", {
  skip_if_no_gpu()
  df <- p69_zero_df()
  expect_dplyr_native(df, function(d) d |> rowwise() |> filter(if_else(TRUE, x > 1, FALSE)))
  expect_dplyr_native(df, function(d) d |> rowwise() |> mutate(z = if_else(TRUE, x, 0)))
  # a non-logical condition is still dplyr's error on a rowwise table
  expect_same_error_as_dplyr(df, function(d) d |> rowwise() |> mutate(z = if_else(1, x, y)))
  # after a rowwise call (one that ran, one that errored), an ordinary table
  # declines again: dplyr's recycling error
  tbl_gpu(df) |> rowwise() |> mutate(z = if_else(TRUE, x, y)) |> collect()
  expect_identical(rowwise_state$depth, 0L)
  expect_identical(rowwise_state$rewriting, 0L)
  cpu <- expect_same_error_as_dplyr(df, function(d) mutate(d, z = if_else(TRUE, x, y)))
  expect_s3_class(cpu$parent, "vctrs_error_incompatible_size")
})

test_that("every rowwise verb on zero rows gives dplyr's recycling error", {
  skip_if_no_gpu()
  df <- p69_zero_df()
  d0 <- df[0, , drop = FALSE]
  expect_same_error_as_dplyr(d0, function(d) d |> rowwise() |> filter(if_else(TRUE, x > 1, FALSE)))
  expect_same_error_as_dplyr(d0, function(d) d |> rowwise() |> summarise(z = if_else(NA, x, y)))
  expect_same_error_as_dplyr(d0, function(d) d |> rowwise(g) |> mutate(z = if_else(TRUE, x, y)))
  expect_same_error_as_dplyr(df, function(d) {
    d |> filter(x > 100) |> rowwise() |> filter(if_else(TRUE, x > 1, FALSE))
  })
  expect_same_error_as_dplyr(df, function(d) {
    d |> filter(x > 100) |> rowwise() |> summarise(z = if_else(NA, x, y))
  })
  # on rows, the same calls stay native
  expect_dplyr_native(df, function(d) d |> rowwise() |> summarise(z = if_else(NA, x, y)))
  expect_dplyr_native(df, function(d) d |> rowwise() |> transmute(z = if_else(TRUE, x, y)))
  expect_dplyr_native(df, function(d) d |> rowwise() |> filter(if_else(NA, x > 1, TRUE)))
})

# --- lag()/lead() with `n = NULL`, arguments written `= NULL` -------------------

test_that("lag()/lead() with `n = NULL` is dplyr's error", {
  skip_if_no_gpu()
  df <- p69_df()
  cpu <- expect_same_error_as_dplyr(df, function(d) mutate(d, z = lag(x, n = NULL)))
  expect_match(conditionMessage(cpu$parent), "`n` must be a whole number, not `NULL`", fixed = TRUE)
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = lead(x, n = NULL)))
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = lag(x, NULL)))
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = lag(x, n = NULL, default = 0)))
  expect_same_error_as_dplyr(df, function(d) d |> group_by(g) |> mutate(z = lag(x, NULL)))
  expect_same_error_as_dplyr(df, function(d) filter(d, !is.na(lag(x, n = NULL))))
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = lead(x, n = NULL) + 1))
})

test_that("lag()/lead() with a valid or absent `n`, and NULL defaults, stay native", {
  skip_if_no_gpu()
  df <- p69_df()
  expect_dplyr_native(df, function(d) mutate(d, z = lag(x)))
  expect_dplyr_native(df, function(d) mutate(d, z = lead(x, n = 2)))
  expect_dplyr_native(df, function(d) mutate(d, z = lag(x, 1L, default = NULL)))
  expect_dplyr_native(df, function(d) mutate(d, z = lag(x, order_by = NULL)))
  expect_dplyr_native(df, function(d) d |> group_by(g) |> mutate(z = lead(x, n = 1L)))
})

test_that("an argument written `= NULL` whose default is not NULL is R's error", {
  skip_if_no_gpu()
  df <- p69_df()
  # first()/last()/nth() check_bool(na_rm)
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = first(x, na_rm = NULL)))
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = last(x, na_rm = NULL)))
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = nth(x, 2, na_rm = NULL)))
  # base R: paste()'s sep, nchar()'s type
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = paste(s, s, sep = NULL)))
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = nchar(s, type = NULL)))
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = trimws(s, whitespace = NULL)))
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = grepl("a", s, ignore.case = NULL)))
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = sub("a", "b", s, perl = NULL)))
})

test_that("arguments written `= NULL` that are NULL by default stay native", {
  skip_if_no_gpu()
  df <- p69_df()
  expect_dplyr_native(df, function(d) mutate(d, z = first(x, default = NULL)))
  expect_dplyr_native(df, function(d) mutate(d, z = nth(x, 2, order_by = NULL)))
  expect_dplyr_native(df, function(d) mutate(d, z = paste(s, s, collapse = NULL)))
  expect_dplyr_native(df, function(d) mutate(d, z = paste0(s, "_", collapse = NULL)))
  # base nchar() accepts `allowNA = NULL` (any route)
  expect_dplyr_both(df, function(d) mutate(d, z = nchar(s, allowNA = NULL)))
})

# --- sum(na.rm = x): the lone argument is named ---------------------------------

test_that("sum(na.rm = <column>) is dplyr's error in mutate() and filter()", {
  skip_if_no_gpu()
  df <- p69_df()
  expect_same_error_as_dplyr(df, function(d) mutate(d, s = sum(na.rm = x)))
  expect_same_error_as_dplyr(df, function(d) mutate(d, s = sum(na.rm = b)))
  expect_same_error_as_dplyr(df, function(d) d |> group_by(g) |> mutate(s = sum(na.rm = x)))
  expect_same_error_as_dplyr(df, function(d) mutate(d, s = sum(na.rm = x) + 1))
  expect_same_error_as_dplyr(df, function(d) filter(d, sum(na.rm = x) > 1))
  # already right: summarise(), and mean()/max() in mutate()
  expect_same_error_as_dplyr(df, function(d) summarise(d, s = sum(na.rm = x)))
  expect_same_error_as_dplyr(df, function(d) d |> group_by(g) |> summarise(s = sum(na.rm = x)))
  expect_same_error_as_dplyr(df, function(d) mutate(d, s = mean(na.rm = x)))
  expect_same_error_as_dplyr(df, function(d) mutate(d, s = max(na.rm = x)))
})

test_that("sum() with an unnamed column, with or without na.rm, stays native", {
  skip_if_no_gpu()
  df <- p69_df()
  expect_dplyr_native(df, function(d) mutate(d, s = sum(x)))
  expect_dplyr_native(df, function(d) mutate(d, s = sum(i, na.rm = TRUE)))
  expect_dplyr_native(df, function(d) mutate(d, s = sum(i, na.rm = FALSE)))
  expect_dplyr_native(df, function(d) d |> group_by(g) |> mutate(s = sum(x)))
  # the shape dplyr's add_tally(wt = ) emits
  expect_dplyr_native(df, function(d) add_tally(d, wt = y))
  # a name that sum() puts in `...` is data: same value as dplyr (any route)
  expect_dplyr_both(df, function(d) mutate(d, s = sum(x = x)))
})

# --- arrange() with `-` of a column R can't negate ------------------------------

test_that("arrange(-<Date/POSIXct/string>) is dplyr's error", {
  skip_if_no_gpu()
  df <- p69_df()
  cpu <- expect_same_error_as_dplyr(df, function(d) arrange(d, -dt))
  expect_match(conditionMessage(cpu$parent), 'unary - is not defined for "Date" objects', fixed = TRUE)
  expect_same_error_as_dplyr(df, function(d) arrange(d, -ts))
  expect_same_error_as_dplyr(df, function(d) arrange(d, -s))
  # later key, after a valid one
  expect_same_error_as_dplyr(df, function(d) arrange(d, x, -dt))
  # grouped, with and without .by_group (the key's index counts the groups)
  expect_same_error_as_dplyr(df, function(d) d |> group_by(g) |> arrange(-dt))
  expect_same_error_as_dplyr(df, function(d) d |> group_by(g) |> arrange(-dt, .by_group = TRUE))
  # zero rows: still an error in dplyr
  expect_same_error_as_dplyr(df[0, , drop = FALSE], function(d) arrange(d, -s))
  expect_same_error_as_dplyr(df[0, , drop = FALSE], function(d) arrange(d, -dt))
  # after a lazy step
  expect_same_error_as_dplyr(df, function(d) d |> mutate(e = dt + 1) |> arrange(-e))
})

test_that("arrange(-<factor>) warns like dplyr and keeps dplyr's order", {
  skip_if_no_gpu()
  df <- p69_df()
  warning <- "not meaningful for factors"
  expect_warning(expected <- arrange(tibble::as_tibble(df), -f), warning)
  for (lazy in c(FALSE, TRUE)) {
    expect_warning(out <- collect(arrange(tbl_gpu(df, lazy = lazy), -f)), warning)
    expect_equal(oracle_normalize(out), oracle_normalize(expected), info = paste("lazy:", lazy))
  }
})

test_that("arrange(-x) and desc() of a negatable or any column stay native", {
  skip_if_no_gpu()
  df <- p69_df()
  expect_dplyr_native(df, function(d) arrange(d, -x))
  expect_dplyr_native(df, function(d) arrange(d, -i))
  expect_dplyr_native(df, function(d) arrange(d, -y, x))
  expect_dplyr_native(df, function(d) arrange(d, -b, x))
  expect_dplyr_native(df, function(d) arrange(d, desc(dt)))
  expect_dplyr_native(df, function(d) arrange(d, desc(ts)))
  expect_dplyr_native(df, function(d) arrange(d, desc(s)))
  expect_dplyr_native(df, function(d) d |> group_by(g) |> arrange(-x, .by_group = TRUE))
})

# --- a NULL operand -------------------------------------------------------------

test_that("a NULL operand is dplyr's size error", {
  skip_if_no_gpu()
  df <- p69_df()
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = cumsum(x) + NULL))
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = x * NULL))
  nl <- NULL
  expect_same_error_as_dplyr(df, function(d) mutate(d, z = x + nl))
  expect_same_error_as_dplyr(df, function(d) filter(d, cumsum(x) + NULL > 1))
})

# --- arrange() of an environment variable ---------------------------------------

test_that("arrange() of an environment variable sorts, ignores or errors like dplyr", {
  skip_if_no_gpu()
  df <- p69_df()
  v <- c(2, 1, 3)
  k <- 5
  nl <- NULL
  v2 <- c(1, 2)
  expect_dplyr_both(df, function(d) arrange(d, v))
  expect_dplyr_both(df, function(d) arrange(d, -v))
  expect_dplyr_both(df, function(d) arrange(d, desc(v)))
  expect_dplyr_both(df, function(d) arrange(d, k))
  expect_dplyr_both(df, function(d) arrange(d, nl))
  expect_dplyr_both(df, function(d) arrange(d, k, x))
  expect_same_error_as_dplyr(df, function(d) arrange(d, v2))
  # a column wins over a variable of the same name
  x <- c(9, 8, 7)
  expect_dplyr_native(df, function(d) arrange(d, x))
})
