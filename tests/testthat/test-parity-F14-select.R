# tidyselect predicates in select()/relocate()/rename_with(), grouped select(),
# colnames(), and rename by position with duplicated names.
#
# - where(fn) tests the column VALUES' type, in every tidyselect slot. A predicate
#   a static check proves a base type test is answered from the column types; every
#   other one (anyNA, n_distinct, mean, a user function) is resolved on the real
#   data with a notified CPU fallback.
# - select() on a grouped table prepends the grouping columns it doesn't
#   select, with "Adding missing grouping variables: `g`", unless a rename
#   already uses that name; groups follow the column (by position), so
#   select(group_by(d, a), a = b) is ungrouped.
# - rename(df, x2 = 2) renames column 2 in place, also when names repeat.

f14s_df <- function() {
  data.frame(
    x = c(1L, 2L, 2L, NA),
    s = c("a", "b", "b", NA),
    v = c(1.5, NA, 2.5, 2.5),
    d = as.Date(c("2024-01-01", NA, "2024-01-03", "2024-01-03")),
    f = factor(c("u", "v", "v", "u")),
    t = c("p", "q", "r", "p"),
    stringsAsFactors = FALSE
  )
}

# Parity with the "Adding missing grouping variables" message muted on both
# sides (the message itself is checked separately).
f14s_quiet <- function(df, pipeline, ...) {
  expect_dplyr_both(df, function(d) suppressMessages(pipeline(d)), ...)
}

# x and v have an NA, k one distinct value.
f14v_df <- function() {
  data.frame(
    x = c(1L, NA, 3L), s = c("a", "b", "c"), v = c(NA, 2.5, 1), k = c(1, 1, 1),
    d = as.Date(c("2024-01-01", "2024-01-02", NA)),
    stringsAsFactors = FALSE
  )
}

f14s_is_date <- function(x) inherits(x, "Date")

# --- where() predicates see column types --------------------------------

test_that("relocate(where()) moves the matching columns", {
  skip_if_no_gpu()
  df <- f14s_df()
  expect_dplyr_native(df, function(d) relocate(d, where(is.character)))
  expect_dplyr_native(df, function(d) relocate(d, where(is.numeric), .after = where(is.character)))
  expect_dplyr_native(df, function(d) relocate(d, where(is.factor), .before = x))
  expect_dplyr_native(df, function(d) relocate(d, where(f14s_is_date)))
  expect_dplyr_native(df, function(d) relocate(d, s, .after = where(is.double)))
})

test_that("the dplyr conformance relocate block case works", {
  skip_if_no_gpu()
  df <- data.frame(x = 1, a = "a", y = 2, b = "a", stringsAsFactors = FALSE)
  g <- tbl_gpu(df)
  expect_named(relocate(g, where(is.character)), c("a", "b", "x", "y"))
  expect_named(
    relocate(g, where(is.character), .after = where(is.numeric)),
    c("x", "y", "a", "b")
  )
})

test_that("select(where()) selects by column type", {
  skip_if_no_gpu()
  df <- f14s_df()
  expect_dplyr_native(df, function(d) select(d, where(is.numeric)))
  expect_dplyr_native(df, function(d) select(d, where(is.character), x))
  expect_dplyr_native(df, function(d) select(d, !where(is.numeric)))
  expect_dplyr_native(df, function(d) select(d, where(is.factor)))
  expect_dplyr_native(df, function(d) select(d, where(is.integer)))
  expect_dplyr_native(df, function(d) select(d, where(f14s_is_date), last_col()))
  expect_dplyr_native(df, function(d) select(d, where(~ is.double(.x)) & !v))
})

test_that("where() sees the types of columns created by pending lazy ops", {
  skip_if_no_gpu()
  df <- f14s_df()
  expect_dplyr_both(df, function(d) d |> mutate(w = v * 2, k = x > 1L) |> select(where(is.logical)))
  expect_dplyr_both(df, function(d) d |> mutate(w = x + 1L) |> relocate(where(is.integer)))
})

test_that("where() predicates that read column values select from the real data", {
  skip_if_no_gpu()
  df <- f14v_df()
  expect_dplyr_both(df, function(d) select(d, where(~ anyNA(.x))))
  expect_dplyr_both(df, function(d) select(d, where(~ !anyNA(.x))))
  expect_dplyr_both(df, function(d) select(d, where(~ dplyr::n_distinct(.x) > 1)))
  expect_dplyr_both(df, function(d) select(d, where(~ is.numeric(.x) && mean(.x, na.rm = TRUE) > 1.9)))
  expect_dplyr_both(df, function(d) select(d, where(function(col) is.numeric(col) && !anyNA(col))))
  expect_dplyr_both(df, function(d) select(d, where(function(col) all(col > 0, na.rm = TRUE))))
  expect_dplyr_both(df, function(d) select(d, -where(~ anyNA(.x))))
  expect_dplyr_both(df, function(d) select(d, s, where(~ anyNA(.x))))
  # would fail on a zero-row column, fine on the real one
  expect_dplyr_both(df, function(d) select(d, where(~ is.numeric(.x) && isTRUE(.x[[1]] > 0))))
  expect_dplyr_both(df, function(d) relocate(d, where(~ !anyNA(.x))))
  expect_dplyr_both(df, function(d) relocate(d, where(~ anyNA(.x)), .after = k))
  expect_dplyr_both(df, function(d) relocate(d, k, .after = where(~ anyNA(.x))))
  expect_dplyr_both(df, function(d) relocate(d, k, .before = where(~ anyNA(.x))))
  expect_dplyr_both(df, function(d) rename_with(d, toupper, .cols = where(~ anyNA(.x))))
  expect_dplyr_both(df, function(d) {
    rename_with(d, toupper, .cols = where(~ dplyr::n_distinct(.x) == 1))
  })

  # thresholds that no small stand-in for the column would reach
  df2 <- data.frame(a = 1:6, b = c(1, 1, 1, 2, 2, 2),
                    s = c("x@y.com", "a", "b", "c", "d", "e"),
                    m = c(NA, NA, 1, 2, 3, 4), stringsAsFactors = FALSE)
  expect_dplyr_both(df2, function(d) select(d, where(~ dplyr::n_distinct(.x) > 2)))
  expect_dplyr_both(df2, function(d) select(d, where(~ dplyr::n_distinct(.x) < 4)))
  expect_dplyr_both(df2, function(d) select(d, where(~ sum(is.na(.x)) > 1)))
  expect_dplyr_both(df2, function(d) select(d, where(~ any(grepl("@", .x)))))
  expect_dplyr_both(df2, function(d) select(d, where(~ is.numeric(.x) && max(.x, na.rm = TRUE) > 5)))
  expect_dplyr_both(df2, function(d) select(d, where(~ length(.x) < 3)))
  expect_dplyr_both(df2, function(d) select(d, where(~ all(.x > -10, na.rm = TRUE))))
  expect_dplyr_both(df2, function(d) {
    relocate(d, where(~ dplyr::n_distinct(.x) > 2), .after = last_col())
  })
  expect_dplyr_both(df2, function(d) {
    rename_with(d, toupper, .cols = where(~ dplyr::n_distinct(.x) > 2))
  })
  f14s_quiet(df2, function(d) select(group_by(d, b), where(~ dplyr::n_distinct(.x) > 2)))
})

test_that("value predicates see the rows of a lazy pipeline and keep grouping", {
  skip_if_no_gpu()
  df <- f14v_df()
  expect_dplyr_both(df, function(d) d |> filter(!is.na(x)) |> select(where(~ !anyNA(.x))))
  expect_dplyr_both(df, function(d) d |> mutate(z = x * 2L) |> select(where(~ anyNA(.x))))
  f14s_quiet(df, function(d) d |> group_by(k) |> select(where(~ anyNA(.x))))
})

test_that("a value predicate is a notified fallback; type predicates are not", {
  skip_if_no_gpu()
  df <- f14v_df()
  g <- tbl_gpu(df)
  withr::local_options(cuplyr.fallback = "error")
  expect_error(select(g, where(~ anyNA(.x))), "fell back to CPU")
  expect_error(relocate(g, where(~ !anyNA(.x))), "fell back to CPU")
  expect_error(rename_with(g, toupper, .cols = where(~ anyNA(.x))), "fell back to CPU")
  expect_no_error(select(g, where(is.numeric)))
  expect_no_error(select(g, where(~ is.double(.x))))
  expect_no_error(select(g, starts_with("x"), -s))
})

test_that("type-test lambdas and closures stay native", {
  skip_if_no_gpu()
  df <- data.frame(
    x = 1:3, v = c(1.5, 2.5, NA), s = c("a", "b", "c"),
    d = as.Date(c("2024-01-01", NA, "2024-01-03")),
    o = factor(c("lo", "hi", "lo"), levels = c("lo", "hi"), ordered = TRUE),
    f = factor(c("u", "v", "u")), stringsAsFactors = FALSE
  )
  is_num_or_fct <- function(col) is.numeric(col) || is.factor(col)
  not_date <- function(x) {
    !inherits(x, "Date")
  }
  lam <- ~ is.character(.x) | is.ordered(.x)
  expect_dplyr_native(df, function(d) select(d, where(is.ordered)))
  expect_dplyr_native(df, function(d) select(d, where(~ is.numeric(.x) && !is.integer(.x))))
  expect_dplyr_native(df, function(d) {
    select(d, where(function(col) inherits(col, "factor") && !is.ordered(col)))
  })
  expect_dplyr_native(df, function(d) select(d, where(\(z) (is.logical(z) || base::is.double(z)))))
  expect_dplyr_native(df, function(d) select(d, where(is_num_or_fct)))
  expect_dplyr_native(df, function(d) select(d, where(not_date)))
  expect_dplyr_native(df, function(d) select(d, where(lam)))
  asf <- rlang::as_function(~ inherits(.x, "Date"))
  expect_dplyr_native(df, function(d) select(d, where(asf)))
  expect_dplyr_native(df, function(d) relocate(d, where(is.ordered), .after = x))
  expect_dplyr_native(df, function(d) rename_with(d, toupper, .cols = where(~ is.factor(.))))
})

test_that("predicates the static check can't prove type-only fall back", {
  skip_if_no_gpu()
  g <- tbl_gpu(f14v_df())
  withr::local_options(cuplyr.fallback = "error")
  # a user function named like a base type test
  is.numeric <- function(x) TRUE
  expect_error(select(g, where(~ is.numeric(.x))), "fell back to CPU")
  rm(is.numeric)
  # a type test applied to something other than the column
  expect_error(select(g, where(~ is.numeric(.x[1]))), "fell back to CPU")
  expect_error(select(g, where(function(x) is.numeric(1))), "fell back to CPU")
  # inherits() with a class that is not a constant
  cls <- "Date"
  expect_error(select(g, where(~ inherits(.x, cls))), "fell back to CPU")
  # a closure that does more than test the type
  f <- function(x) {
    y <- x
    is.numeric(y)
  }
  expect_error(select(g, where(f)), "fell back to CPU")
  # a call tidyselect evaluates that is not a known helper
  expect_error(select(g, identity(c("x", "s"))), "fell back to CPU")
})

test_that("predicate fallbacks give dplyr's answers", {
  skip_if_no_gpu()
  df <- f14v_df()
  is.numeric <- function(x) TRUE
  expect_dplyr_both(df, function(d) select(d, where(~ is.numeric(.x))))
  rm(is.numeric)
  expect_dplyr_both(df, function(d) select(d, identity(c("x", "s"))))
})

test_that("group_cols() sees the table's groups", {
  skip_if_no_gpu()
  df <- data.frame(a = 1:3, b = c(1, 1, 2), c = c("x", "y", "z"), stringsAsFactors = FALSE)
  expect_dplyr_native(df, function(d) relocate(group_by(d, b), group_cols()))
  expect_dplyr_native(df, function(d) relocate(group_by(d, c, b), group_cols(), .after = a))
  expect_dplyr_native(df, function(d) rename_with(group_by(d, b), toupper, .cols = group_cols()))
  expect_dplyr_native(df, function(d) suppressMessages(select(group_by(d, b), -group_cols())))
  expect_dplyr_native(df, function(d) select(group_by(d, b), group_cols(), a))
  # and on the real data, when the selection also needs a fallback
  expect_dplyr_both(df, function(d) {
    relocate(group_by(d, b), group_cols(), where(~ dplyr::n_distinct(.x) > 2))
  })
})

test_that("the static check classifies predicates (no GPU)", {
  env <- rlang::current_env()
  expect_true(where_predicate_is_type_only(quote(is.numeric), env))
  expect_true(where_predicate_is_type_only(quote(base::is.ordered), env))
  expect_true(where_predicate_is_type_only(quote(~ !is.character(.x)), env))
  expect_true(where_predicate_is_type_only(quote(function(x) { inherits(x, "Date") }), env))
  expect_false(where_predicate_is_type_only(quote(~ anyNA(.x)), env))
  expect_false(where_predicate_is_type_only(quote(~ is.numeric(.x) && mean(.x) > 1), env))
  expect_false(where_predicate_is_type_only(quote(function(x, y) is.numeric(y)), env))
  expect_false(where_predicate_is_type_only(quote(~ inherits(.x, "Date", which = TRUE)), env))
  expect_false(where_predicate_is_type_only(quote(lubridate_is_date), env))
  expect_true(selection_is_type_only(rlang::quos(a, -b, starts_with("x"), 1:2, all_of(v)), NULL, c("a", "b")))
  expect_false(selection_is_type_only(rlang::quos(a, foo(b)), NULL, c("a", "b")))
})

test_that("a column that doesn't exist is tidyselect's own error", {
  skip_if_no_gpu()
  g <- tbl_gpu(f14v_df())
  withr::local_options(cuplyr.fallback = "error")
  expect_error(select(g, where(is.numeric), nope), class = "vctrs_error_subscript_oob")
  expect_error(relocate(g, nope), class = "vctrs_error_subscript_oob")
})

test_that("where(is.ordered) and level predicates see the real factor type", {
  skip_if_no_gpu()
  df <- data.frame(o = factor(c("lo", "hi", "lo"), levels = c("lo", "hi"), ordered = TRUE),
                   f = factor(c("u", "v", "u"), levels = c("u", "v", "w")), x = 1:3)
  expect_dplyr_both(df, function(d) select(d, where(is.ordered)))
  expect_dplyr_both(df, function(d) relocate(d, where(is.ordered), .after = x))
  expect_dplyr_both(df, function(d) rename_with(d, toupper, .cols = where(is.ordered)))
  expect_dplyr_both(df, function(d) select(d, where(~ is.factor(.x) && nlevels(.x) > 2)))
})

test_that("rename_with(.cols = where()) renames only the matching columns", {
  skip_if_no_gpu()
  df <- f14s_df()
  expect_dplyr_native(df, function(d) rename_with(d, toupper, .cols = where(is.character)))
  expect_dplyr_native(df, function(d) rename_with(d, ~ paste0(.x, "_n"), .cols = where(is.numeric)))
})

# --- Grouped select(): missing grouping columns, groups follow the column -----

test_that("select() on a grouped table adds missing grouping columns", {
  skip_if_no_gpu()
  df <- f14s_df()
  f14s_quiet(df, function(d) d |> group_by(s) |> select(x))
  f14s_quiet(df, function(d) d |> group_by(s) |> select(-s))
  f14s_quiet(df, function(d) d |> group_by(x, s) |> select(v))
  f14s_quiet(df, function(d) d |> group_by(s, x) |> select(v, x))
  f14s_quiet(df, function(d) d |> group_by(s) |> select(where(is.numeric)))
  f14s_quiet(df, function(d) d |> group_by(s) |> select())
})

test_that("grouped select() says which grouping columns it adds", {
  skip_if_no_gpu()
  df <- f14s_df()
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(df, lazy = lazy)
    expect_message(select(group_by(g, s), x),
                   "Adding missing grouping variables: `s`", fixed = TRUE)
    expect_message(select(group_by(g, x, s), v),
                   "Adding missing grouping variables: `x`, `s`", fixed = TRUE)
    expect_message(select(group_by(g, s)),
                   "Adding missing grouping variables: `s`", fixed = TRUE)
    expect_no_message(select(group_by(g, s), s, x))
    expect_no_message(select(group_by(g, s), s2 = s, x))
    expect_no_message(select(group_by(g, x), x = v))
    expect_no_message(select(g, x))
  }
})

test_that("grouped select() groups follow the selected columns by position", {
  skip_if_no_gpu()
  df <- data.frame(a = 1:2, b = 3:4, c = 5:6)
  # a renamed group column keeps its group under the new name
  f14s_quiet(df, function(d) d |> group_by(a) |> select(a2 = a, b))
  f14s_quiet(df, function(d) d |> group_by(a, b) |> select(b2 = b, a2 = a))
  # another column renamed onto the group's name: the group is gone
  f14s_quiet(df, function(d) d |> group_by(a) |> select(a = b))
  # ... and the other grouping column is added back
  f14s_quiet(df, function(d) d |> group_by(a, b) |> select(a = c))
  f14s_quiet(df, function(d) d |> group_by(a, b) |> select(b = c))
  f14s_quiet(df, function(d) d |> group_by(a, b) |> select(c, a2 = a))
})

test_that("relocate() and rename() keep groups attached to their column", {
  skip_if_no_gpu()
  df <- data.frame(a = 1:2, b = 3:4, c = 5:6)
  expect_dplyr_both(df, function(d) d |> group_by(a) |> relocate(a, .after = c))
  expect_dplyr_both(df, function(d) d |> group_by(a) |> relocate(a2 = a, .after = c))
  expect_dplyr_both(df, function(d) d |> group_by(a, b) |> rename(z = a))
  expect_dplyr_both(df, function(d) d |> group_by(a) |> rename(a = b, b = a))
})

test_that("the conformance non-syntactic grouping column case works", {
  skip_if_no_gpu()
  df <- data.frame(`a b` = 1L, check.names = FALSE)
  for (lazy in c(FALSE, TRUE)) {
    g <- group_by(tbl_gpu(df, lazy = lazy), `a b`)
    expect_message(res <- select(g), "Adding missing grouping variables: `a b`",
                   fixed = TRUE)
    expect_named(res, "a b")
    expect_identical(group_vars(res), "a b")
    expect_identical(collect(ungroup(res))$`a b`, 1L)
  }
})

# --- colnames() and rename to UTF-8 names -------------------------------------

test_that("colnames() of a tbl_gpu are its column names", {
  skip_if_no_gpu()
  df <- f14s_df()
  g <- tbl_gpu(df)
  expect_identical(colnames(g), names(df))
  lz <- tbl_gpu(df, lazy = TRUE) |> mutate(w = v + 1) |> select(w, s)
  expect_identical(colnames(lz), c("w", "s"))
  expect_identical(colnames(group_by(g, s)), names(df))
})

test_that("rename() to a UTF-8 name is visible through names() and colnames()", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(data.frame(a = 1), lazy = lazy) |> rename("幸" := a)
    expect_identical(colnames(g), "幸")
    expect_identical(names(g), "幸")
    expect_identical(names(collect(g)), "幸")
  }
  expect_dplyr_both(data.frame(a = 1, b = "z"), function(d) rename(d, "幸" = a, "été" = b))
})

# --- rename by position with duplicated names ---------------------------------

test_that("rename by position keeps the column in place with duplicated names", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1, x = 2, y = 3, .name_repair = "minimal")
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(df, lazy = lazy)
    r2 <- rename(g, x2 = 2)
    expect_named(r2, c("x", "x2", "y"))
    out <- collect(r2)
    expect_named(out, c("x", "x2", "y"))
    expect_identical(out$x2, 2)
    expect_identical(out$x, 1)

    r1 <- rename(g, x1 = 1)
    expect_named(r1, c("x1", "x", "y"))
    out1 <- collect(r1)
    expect_identical(out1$x1, 1)
    expect_identical(out1$x, 2)
  }
})

test_that("rename by position keeps the position with unique names", {
  skip_if_no_gpu()
  df <- f14s_df()
  expect_dplyr_native(df, function(d) rename(d, s2 = 2))
  expect_dplyr_native(df, function(d) rename(d, last = 6, first = 1))
  expect_dplyr_both(df, function(d) d |> group_by(s) |> rename(s2 = 2))
})
