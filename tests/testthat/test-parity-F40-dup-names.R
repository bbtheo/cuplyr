# Tables with repeated column names, which tibble allows with .name_repair = "minimal":
# - select()/relocate()/rename()/distinct()/`[`/`$`/`[[`/names<- address columns by
#   position; select(d, 2) is the SECOND column, whatever its name.
# - Factor levels stay with their column by position.
# - Selecting the duplicated name itself (select(d, x), everything()) is dplyr's
#   vctrs_error_names_must_be_unique, and verbs that read columns refuse the table.
# as_tibble() repairs duplicated names, so the oracle helpers can't take these tables:
# f40d_same() compares with dplyr on the minimal-name tibble. What a grouped table
# allows is in test-parity-F40-dup-allowlist.R.

f40d_df <- function() tibble::tibble(x = 1, x = 2, y = 3, .name_repair = "minimal")

f40d_two_rows <- function() {
  tibble::tibble(x = c(1, 5), x = c(2, 6), y = c(3, 7), .name_repair = "minimal")
}

# Rows that only the second `x` tells apart.
f40d_twins <- function() {
  tibble::tibble(x = c(1, 1), x = c(1, 2), y = c(3, 3), .name_repair = "minimal")
}

# dplyr's error from a verb that evaluates expressions on such a table.
f40d_refused <- "Can't transform a data frame with duplicate names."

f40d_check <- function(res, names, values) {
  expect_named(res, names)
  out <- collect(res)
  expect_named(out, names)
  expect_identical(unname(unlist(as.list(out))), values)
}

test_that("select() by position picks the right duplicated column (eager and lazy)", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(f40d_df(), lazy = lazy)
    f40d_check(select(g, 2), "x", 2)
    f40d_check(select(g, 1), "x", 1)
    f40d_check(select(g, -1), c("x", "y"), c(2, 3))
    f40d_check(select(g, 2:3), c("x", "y"), c(2, 3))
    f40d_check(select(g, 2, y), c("x", "y"), c(2, 3))
    f40d_check(select(g, 3, 2), c("y", "x"), c(3, 2))
    f40d_check(select(g, a = 2, b = 1), c("a", "b"), c(2, 1))
    f40d_check(select(g, b = 1, y), c("b", "y"), c(1, 3))
    f40d_check(select(g, last_col(1)), "x", 2)
  }
})

test_that("relocate() by position keeps both duplicated columns", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(f40d_df(), lazy = lazy)
    f40d_check(relocate(g, 2), c("x", "x", "y"), c(2, 1, 3))
    f40d_check(relocate(g, y), c("y", "x", "x"), c(3, 1, 2))
    f40d_check(relocate(g, y, .before = 2), c("x", "y", "x"), c(1, 3, 2))
    f40d_check(relocate(g, 1, .after = last_col()), c("x", "y", "x"), c(2, 3, 1))
    f40d_check(relocate(g, z = 2), c("z", "x", "y"), c(2, 1, 3))
  }
})

test_that("positional select() composes with later verbs and compute()", {
  skip_if_no_gpu()
  dd <- f40d_two_rows()
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(dd, lazy = lazy)
    out <- g |> select(2, 3) |> mutate(z = x + y) |> filter(z > 5) |> collect()
    expect_identical(out, tibble::tibble(x = 6, y = 7, z = 13))
    out2 <- g |> select(2, 3) |> filter(y > 0) |> compute() |> collect()
    expect_identical(out2, tibble::tibble(x = c(2, 6), y = c(3, 7)))
    out3 <- g |> relocate(y, .before = 2) |> select(3) |> collect()
    expect_identical(out3, tibble::tibble(x = c(2, 6)))
    out4 <- g |> select(1, 3) |> arrange(desc(x)) |> compute() |> collect()
    expect_identical(out4, tibble::tibble(x = c(5, 1), y = c(7, 3)))
  }
})

test_that("selecting a duplicated name is dplyr's names-must-be-unique error", {
  skip_if_no_gpu()
  g <- tbl_gpu(f40d_df())
  expect_error(select(g, x), class = "vctrs_error_names_must_be_unique")
  expect_error(select(g, everything()), class = "vctrs_error_names_must_be_unique")
  expect_error(select(g, 4), class = "vctrs_error_subscript_oob")
})

# `pipeline` on the duplicated-name tibble `df` (dplyr) and on its tbl_gpu.
f40d_same <- function(df, pipeline) {
  expected <- suppressMessages(pipeline(df))
  for (lazy in c(FALSE, TRUE)) {
    got <- suppressMessages(collect(pipeline(tbl_gpu(df, lazy = lazy))))
    expect_identical(got, expected, info = paste("lazy =", lazy))
  }
}

test_that("positional select()/relocate()/rename() keep factor columns right (review B1)", {
  skip_if_no_gpu()
  dd <- tibble::tibble(x = factor("a"), x = 2.5, y = 1, .name_repair = "minimal")
  ff <- tibble::tibble(x = factor("a"), x = factor(c("b"), levels = c("z", "b")),
                       .name_repair = "minimal")
  df2 <- tibble::tibble(x = 1.5, x = factor("a"), .name_repair = "minimal")
  f40d_same(dd, function(d) select(d, 2))
  f40d_same(dd, function(d) select(d, 1, y))
  f40d_same(dd, function(d) select(d, a = 2, b = 1))
  f40d_same(dd, function(d) relocate(d, 2))
  f40d_same(ff, function(d) select(d, 2))
  f40d_same(ff, function(d) relocate(d, 2))
  f40d_same(ff, function(d) rename(d, z = 2))
  f40d_same(df2, function(d) d)
  f40d_same(df2, function(d) select(d, b = 2, a = 1))
  # both columns under their shared name: dplyr's names-must-be-unique error
  expect_error(select(tbl_gpu(df2), 2, 1), class = "vctrs_error_names_must_be_unique")
})

test_that("one column selected twice under two names is positional too", {
  skip_if_no_gpu()
  d <- tibble::tibble(x = 1, y = factor("u"))
  f40d_same(d, function(d) select(d, a = x, b = x))
  f40d_same(d, function(d) select(d, a = y, y, b = y))
  f40d_same(d, function(d) select(d, b = 1, a = 1, y))
})

test_that("verbs that read columns error on duplicated names like dplyr (review B2)", {
  skip_if_no_gpu()
  dd <- f40d_df()
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(dd, lazy = lazy)
    expect_error(collect(filter(g, y > 0)), f40d_refused, fixed = TRUE)
    expect_error(collect(filter_out(g, y > 5)), f40d_refused, fixed = TRUE)
    expect_error(collect(mutate(g, z = x * 10)), f40d_refused, fixed = TRUE)
    expect_error(collect(transmute(g, z = y)), f40d_refused, fixed = TRUE)
    expect_error(collect(summarise(g, n = dplyr::n())), f40d_refused, fixed = TRUE)
    expect_error(collect(arrange(g, y)), f40d_refused, fixed = TRUE)
  }
  # after a positional select() that makes the names unique, verbs work
  f40d_same(dd, function(d) d |> select(2, 3) |> mutate(z = x * 10) |> filter(y > 0) |> arrange(z))
})

test_that("distinct()/unique() and `[` address duplicated columns by position (review B3)", {
  skip_if_no_gpu()
  dd <- f40d_twins()
  d2 <- f40d_two_rows()
  f40d_same(dd, function(d) distinct(d))
  f40d_same(dd, function(d) unique(d))
  f40d_same(dd, function(d) distinct(d, y))
  f40d_same(d2, function(d) d[, 1:2])
  f40d_same(d2, function(d) d[2])
  f40d_same(d2, function(d) d[c(3, 2)])
  f40d_same(d2, function(d) d[2, ])
  f40d_same(d2, function(d) head(d, 1))
  f40d_same(d2, function(d) tail(d, 1))
})

test_that("slice*() and joins raise dplyr's duplicated-name errors (review B4)", {
  skip_if_no_gpu()
  dd <- f40d_two_rows()
  jmsg <- "Input columns in `x` must be unique."
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(dd, lazy = lazy)
    h <- tbl_gpu(tibble::tibble(y = 3), lazy = lazy)
    expect_error(collect(slice(g, 1)), f40d_refused, fixed = TRUE)
    expect_error(collect(slice(g)), f40d_refused, fixed = TRUE)
    expect_error(collect(slice_head(g, n = 1)), f40d_refused, fixed = TRUE)
    expect_error(collect(slice_tail(g, n = 1)), f40d_refused, fixed = TRUE)
    expect_error(collect(slice_min(g, y, n = 1)), f40d_refused, fixed = TRUE)
    expect_error(collect(slice_max(g, y, n = 1)), f40d_refused, fixed = TRUE)
    expect_error(collect(slice_sample(g, n = 1)), f40d_refused, fixed = TRUE)
    expect_error(collect(semi_join(g, h, by = "y")), jmsg, fixed = TRUE)
    expect_error(collect(anti_join(g, h, by = "y")), jmsg, fixed = TRUE)
    expect_error(collect(left_join(g, h, by = "y")), jmsg, fixed = TRUE)
    expect_error(collect(inner_join(g, h, by = "y")), jmsg, fixed = TRUE)
  }
})

# The same, with `names(<result>) <- nm` after the pipeline.
f40d_same_names <- function(df, pipeline, nm) {
  expected <- pipeline(df)
  names(expected) <- nm
  for (lazy in c(FALSE, TRUE)) {
    g <- pipeline(tbl_gpu(df, lazy = lazy))
    names(g) <- nm
    expect_identical(collect(g), expected, info = paste("lazy =", lazy))
  }
}

test_that("names<- that duplicates names keeps factor levels with their columns (review B5)", {
  skip_if_no_gpu()
  d <- tibble::tibble(f = factor("a", levels = c("a", "b")),
                      h = factor("z", levels = c("y", "z")), v = 1)
  f40d_same_names(d, function(d) relocate(d, h), c("x", "x", "v"))
  f40d_same_names(d, function(d) select(d, h, f), c("x", "x"))
  f40d_same_names(d, function(d) select(d, v, h, f), c("x", "x", "x"))
  dd <- tibble::tibble(x = factor("a"), x = factor("z", levels = c("y", "z")), y = 1,
                       .name_repair = "minimal")
  f40d_same_names(dd, function(d) d, c("a", "b", "y"))
  f40d_same_names(dd, function(d) relocate(d, 2), c("p", "q", "y"))
})

test_that("names<- on duplicated names re-keys levels by position (N1a)", {
  skip_if_no_gpu()
  d <- tibble::tibble(x = factor("a"), x = factor("z", levels = c("y", "z")), y = 2.5,
                      .name_repair = "minimal")
  rename_all <- function(d) {
    names(d) <- c("a", "b", "y")
    d
  }
  f40d_same(d, rename_all)
  # and back to duplicated names, through pending lazy ops
  f40d_same_names(d, function(d) relocate(rename_all(d), b), c("x", "x", "y"))
})

test_that("bind_cols() reads levels by position on a duplicated-name input (N1b)", {
  skip_if_no_gpu()
  d <- tibble::tibble(x = factor("a"), x = 2.5, .name_repair = "minimal")
  out <- suppressMessages(cuplyr::bind_cols(tbl_gpu(d), tbl_gpu(tibble::tibble(z = 1))))
  expect_identical(collect(out), suppressMessages(dplyr::bind_cols(d, tibble::tibble(z = 1))))
  out_min <- cuplyr::bind_cols(tbl_gpu(d), tbl_gpu(d), .name_repair = "minimal")
  expect_identical(collect(out_min), dplyr::bind_cols(d, d, .name_repair = "minimal"))
})

test_that("head()/tail() keep factor levels on duplicated names", {
  skip_if_no_gpu()
  d <- tibble::tibble(x = factor(c("a", "b")), x = factor(c("z", "y"), levels = c("y", "z")),
                      .name_repair = "minimal")
  f40d_same(d, function(d) head(d, 1))
  f40d_same(d, function(d) tail(d, 1))
})

test_that("an untracked factor_levels list on duplicated names fails closed", {
  schema <- list(names = c("x", "x"), types = c("DICTIONARY32", "DICTIONARY32"),
                 factor_levels = list(x = c("y", "z"), x = c("a", "b")))
  expect_error(levels_by_position(schema), class = "cuplyr_error_internal")
  tagged <- schema
  tagged$factor_levels <- levels_from_positions(c("x", "x"), list("a", "z"))
  expect_identical(levels_by_position(tagged), list("a", "z"))
  # a tagged list that has lost an entry is refused too
  tagged$factor_levels <- tagged$factor_levels[1]
  attr(tagged$factor_levels, "by_position") <- TRUE
  expect_error(levels_by_position(tagged), class = "cuplyr_error_internal")
  # unique names keep the by-name lookup, whatever the list order
  uniq <- list(names = c("f", "h"), types = c("DICTIONARY32", "DICTIONARY32"),
               factor_levels = list(h = "z", f = "a"))
  expect_identical(levels_by_position(uniq), list("a", "z"))
})

# --- the fail-closed rule of push_op(), and the other verbs ---------------------

test_that("push_op() refuses a by-name node on a duplicated-name table", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(f40d_twins(), lazy = lazy)
    expect_error(push_op(g, ast_filter(input_node(g), list())), f40d_refused, fixed = TRUE)
    expect_error(push_op(g, ast_select(input_node(g), c("x", "y"))), f40d_refused, fixed = TRUE)
    expect_error(push_op(g, ast_distinct(input_node(g), "y")), f40d_refused, fixed = TRUE)
    expect_error(push_op(g, ast_rename(input_node(g), "y", "z")), f40d_refused, fixed = TRUE)
    out <- push_op(g, ast_select(input_node(g), c("x", "y"), positions = c(2L, 3L)))
    expect_identical(collect(out), tibble::tibble(x = c(1, 2), y = c(3, 3)))
  }
})

test_that("distinct() keys a bare duplicated name on its first column, like dplyr", {
  skip_if_no_gpu()
  dd <- f40d_twins()
  f40d_same(dd, function(d) distinct(d, x))
  f40d_same(dd, function(d) distinct(d, x, .keep_all = TRUE))
  f40d_same(dd, function(d) distinct(d, y, .keep_all = TRUE))
  f40d_same(dd, function(d) d |> distinct() |> select(2, 3))
  ff <- tibble::tibble(x = 1, x = factor(c("b", "a"), levels = c("b", "a")), .name_repair = "minimal")
  f40d_same(ff, function(d) distinct(d))
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(dd, lazy = lazy)
    # dplyr computes these keys with mutate(), which refuses the table
    expect_error(collect(distinct(g, z = y)), f40d_refused, fixed = TRUE)
    expect_error(collect(distinct(g, NULL)), f40d_refused, fixed = TRUE)
  }
})

test_that("$ and [[ address duplicated columns like tibble", {
  skip_if_no_gpu()
  dd <- f40d_two_rows()
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(dd, lazy = lazy)
    expect_identical(g$x, dd$x)
    expect_identical(g[[2]], dd[[2]])
    expect_identical(g[["y"]], dd[["y"]])
  }
})

test_that("group_by(), pull(), count() and the other joins refuse duplicated names", {
  skip_if_no_gpu()
  dd <- f40d_twins()
  for (lazy in c(FALSE, TRUE)) {
    g <- tbl_gpu(dd, lazy = lazy)
    h <- tbl_gpu(tibble::tibble(y = 3), lazy = lazy)
    expect_error(group_by(g, y), "Column name `x` must not be duplicated.", fixed = TRUE)
    expect_error(group_by(g), "Column name `x` must not be duplicated.", fixed = TRUE)
    expect_error(pull(g, y), "must be uniquely named", fixed = TRUE)
    expect_error(collect(count(g)), f40d_refused, fixed = TRUE)
    expect_error(collect(add_count(g)), f40d_refused, fixed = TRUE)
    expect_error(collect(cross_join(g, h)), "Input columns in `x` must be unique.", fixed = TRUE)
    expect_error(collect(full_join(g, h, by = "y")), "Input columns in `x` must be unique.",
                 fixed = TRUE)
    expect_error(collect(right_join(h, g, by = "y")), "Input columns in `y` must be unique.",
                 fixed = TRUE)
  }
})

test_that("set operations and bind_rows() follow dplyr on duplicated names", {
  skip_if_no_gpu()
  dd <- f40d_two_rows()
  f40d_same(dd, function(d) union(d, d))
  f40d_same(dd, function(d) intersect(d, d))
  f40d_same(dd, function(d) setdiff(d, d))
  f40d_same(dd, function(d) union_all(d, d))
  f40d_same(dd, function(d) bind_rows(d, d))
  expect_message(bind_rows(tbl_gpu(dd), tbl_gpu(dd)), "New names")
})
