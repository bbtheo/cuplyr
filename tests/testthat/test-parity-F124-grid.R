# Each min()/max() decision path (summarise, window mutate, window filter, `.by`,
# `.drop = FALSE`) on each source: an eager table, a lazy in-memory table (with
# and without pending steps) and a lazy parquet scan (bare, and with a filter the
# optimizer pushes into the scan). On a parquet plan the question "can a group be
# empty?" may be answered by a small query at the verb. That query is invisible:
# every warning comes when the plan runs, in dplyr's order, each run, and the
# read asks only for the columns it needs.
# Helpers: helper-parity-F124.R, helper-parity-F85.R (pq_write()).

f124g_df <- function() {
  set.seed(124)
  n <- 600L
  g <- rep(1:5, length.out = n)
  tibble::tibble(
    g = g,
    f = factor(rep(c("p", "q", "r"), length.out = n), levels = c("p", "q", "r", "z")),
    a = sample.int(1000L, n, replace = TRUE),
    an = ifelse(g == 5L, NA_integer_, sample.int(1000L, n, replace = TRUE)),
    b = runif(n),
    l = rep(c(TRUE, FALSE), length.out = n),
    s = sample(c("u", "v", "w"), n, replace = TRUE),
    v1 = runif(n), v2 = runif(n), v3 = runif(n)
  )
}

# `pipeline` on the tables of each source against dplyr on the tibbles: values,
# column types, group vars, the schema a lazy table reports before collect(),
# dplyr's warnings in order over the verb and collect() (`messages = FALSE`: only
# their number), and no CPU fallback. `tables` is one data frame or a list of two;
# "parquet_x"/"parquet_y": only that one is a parquet scan, the other a lazy
# table. A plan over a scan neither warns nor breaks at the verb, and its read
# asks for `cols` (NULL: not checked). `lazy_break = FALSE` also forbids a plan
# break on the lazy in-memory table (a dot whose type does not depend on the data
# has nothing to run early for). `parquet_break = TRUE` only where summarise()
# runs its plan at the verb by design (an integer min()/max()): the summarise is
# part of what runs, so the read is still pruned.
f124g_check <- function(tables, pipeline, cols, info, lazy_break = TRUE, parquet_break = FALSE,
                        sources = c("eager", "lazy", "parquet"), messages = TRUE) {
  if (is.data.frame(tables)) tables <- list(tables)
  oracle <- f124_capture(do.call(pipeline, tables))
  want <- oracle_normalize(oracle$value)
  paths <- lapply(tables, pq_write, envir = environment())
  read <- function(i, kind) {
    switch(kind,
      eager = tbl_gpu(tables[[i]], lazy = FALSE),
      lazy = tbl_gpu(tables[[i]], lazy = TRUE),
      parquet = read_parquet_gpu(paths[[i]], lazy = TRUE)
    )
  }
  for (s in sources) {
    lbl <- paste0(info, " [", s, "]")
    kinds <- switch(s, parquet_x = c("parquet", "lazy"), parquet_y = c("lazy", "parquet"),
                    rep(s, length(tables)))
    src <- Map(read, seq_along(tables), kinds)
    parquet_last_read(reset = TRUE)
    verb <- f124_capture(do.call(pipeline, src))
    expect_identical(verb$value$groups, dplyr::group_vars(oracle$value), info = paste(lbl, "group vars"))
    planned <- if (s != "eager") f124_col_types(tidyselect_proxy(current_schema(verb$value)))
    col <- f124_capture(collect(verb$value))
    got <- oracle_normalize(col$value)
    expect_identical(f124_col_types(got), f124_col_types(want), info = paste(lbl, "collected types"))
    expect_equal(got, want, info = paste(lbl, "values"))
    if (!is.null(planned)) {
      expect_identical(planned, f124_col_types(want), info = paste(lbl, "lazy schema before collect()"))
    }
    warned <- c(verb$warnings, col$warnings)
    if (messages) {
      expect_identical(f124_msgs(warned), f124_msgs(oracle$warnings), info = paste(lbl, "warnings, in order"))
    } else {
      expect_identical(length(warned), length(oracle$warnings), info = paste(lbl, "warning count"))
    }
    expect_identical(c(verb$fallback, col$fallback), character(), info = paste(lbl, "CPU fallback"))
    if (s == "eager") {
      expect_length(col$warnings, 0L)
    }
    scan <- "parquet" %in% kinds
    if (scan && !parquet_break) {
      expect_identical(f124_msgs(verb$warnings), character(), info = paste(lbl, "warnings at the verb"))
    }
    if ((scan && !parquet_break) || (s == "lazy" && !lazy_break)) {
      expect_identical(c(verb$plan_break, col$plan_break), character(), info = paste(lbl, "plan break"))
    }
    if (scan) {
      rd <- parquet_last_read()
      expect_false(is.null(rd), info = paste(lbl, "a read happened"))
      if (!is.null(cols)) expect_setequal(rd$columns, cols)
    }
  }
}

test_that("window mutate() min()/max() with no empty group, every source", {
  skip_if_no_gpu()
  df <- f124g_df()
  # (an integer window max() on a bare scan reads one column)
  f124g_check(df, function(d) select(mutate(d, m = max(a)), m), "a", "ungrouped int")
  f124g_check(df, function(d) select(mutate(group_by(d, g), m = min(a)), g, m), c("g", "a"),
              "grouped int")
  f124g_check(df, function(d) select(mutate(d, m = max(a), .by = g), g, m), c("g", "a"), ".by int")
  f124g_check(df, function(d) select(mutate(d, m = max(l)), m), "l", "logical")
  f124g_check(df, function(d) select(mutate(d, m = max(b)), m), "b", "double")
  f124g_check(df, function(d) select(mutate(d, r = runif(1) * 0, m = max(b)), m), "b",
              "next to an impure call")
  f124g_check(df, function(d) select(mutate(d, m = max(a) + 1L, k = m * 2L), k), "a",
              "an expression and a later dot")
  # row-preserving steps before the call keep the row count known
  f124g_check(df, function(d) select(mutate(arrange(mutate(d, z = a * 2L), b), m = max(z)), m),
              c("a", "b"), "after row-preserving steps", lazy_break = FALSE)
})

test_that("window mutate() after a filter (rows unknown at the verb), every source", {
  skip_if_no_gpu()
  df <- f124g_df()
  # some rows left: integer type, no warning
  f124g_check(df, function(d) select(mutate(filter(d, b > 0.5), m = max(a)), m), c("a", "b"),
              "filter, int")
  f124g_check(df, function(d) select(mutate(group_by(filter(d, b > 0.5), g), m = min(a)), g, m),
              c("g", "a", "b"), "filter, grouped int")
  # no row left: dplyr's double and warning
  f124g_check(df, function(d) select(mutate(filter(d, b > 2), m = max(a)), m), c("a", "b"),
              "empty filter, int")
  f124g_check(df, function(d) select(mutate(filter(d, b > 2), m = max(a), .by = g), g, m),
              c("g", "a", "b"), "empty filter, .by int")
  f124g_check(df, function(d) select(mutate(filter(d, b > 2), m = max(b)), m), "b",
              "empty filter, double")
  # a dot whose type does not depend on the data never runs anything early
  f124g_check(df, function(d) select(mutate(filter(d, b > 0.5), top = a == max(a)), top),
              c("a", "b"), "filter, comparison", lazy_break = FALSE)
  f124g_check(df, function(d) select(mutate(filter(d, b > 2), top = a == max(a)), top),
              c("a", "b"), "empty filter, comparison", lazy_break = FALSE)
  f124g_check(df, function(d) select(mutate(filter(d, b > 0.5), m = max(b)), m), "b",
              "filter, double", lazy_break = FALSE)
  f124g_check(df, function(d) select(mutate(filter(d, b > 0.5), r = runif(1) * 0, m = max(b)), m),
              "b", "filter, next to an impure call")
})

test_that("window filter() min()/max(), every source", {
  skip_if_no_gpu()
  df <- f124g_df()
  f124g_check(df, function(d) select(filter(group_by(d, g), a == max(a)), g, a), c("g", "a"),
              "grouped filter", lazy_break = FALSE)
  f124g_check(df, function(d) select(filter(d, a == min(a), .by = g), g, a), c("g", "a"),
              ".by filter", lazy_break = FALSE)
  f124g_check(df, function(d) select(filter(group_by(filter(d, b > 2), g), a == max(a)), g, a),
              c("g", "a", "b"), "empty, grouped filter", lazy_break = FALSE)
})

test_that(".drop = FALSE groupings with an empty group, every source", {
  skip_if_no_gpu()
  df <- f124g_df()
  # level "z" has no row: an integer max() is a double, one warning naming it
  f124g_check(df, function(d) select(mutate(group_by(d, f, .drop = FALSE), m = max(a)), f, m),
              c("f", "a"), ".drop = FALSE int")
  f124g_check(df, function(d) select(mutate(group_by(d, f, .drop = FALSE), m = max(b)), f, m),
              c("f", "b"), ".drop = FALSE double")
  f124g_check(df, function(d) select(mutate(group_by(d, f, .drop = FALSE), top = a == max(a)), f, top),
              c("f", "a"), ".drop = FALSE comparison")
  f124g_check(df, function(d) {
    select(mutate(group_by(filter(d, b > 0.5), f, .drop = FALSE), m = min(a)), f, m)
  }, c("f", "a", "b"), "filter, then .drop = FALSE int")
  # every level has a row once "z" is dropped from the levels: integer, no warning
  df2 <- dplyr::mutate(df, f = factor(as.character(f), levels = c("p", "q", "r")))
  f124g_check(df2, function(d) select(mutate(group_by(d, f, .drop = FALSE), m = max(a)), f, m),
              c("f", "a"), ".drop = FALSE, no empty group")
})

test_that("summarise() min()/max(), every source", {
  skip_if_no_gpu()
  df <- f124g_df()
  withr::local_collate("C")
  chk <- function(pipeline, cols, info, ...) f124g_check(df, pipeline, cols, info, ...)
  chk(function(d) summarise(d, m = min(a)), "a", "ungrouped", parquet_break = TRUE)
  chk(function(d) summarise(group_by(d, g), m = max(an, na.rm = TRUE)), c("g", "an"), "all-NA group",
      parquet_break = TRUE)
  chk(function(d) summarise(d, m = max(an, na.rm = TRUE), .by = g), c("g", "an"), ".by all-NA group",
      parquet_break = TRUE)
  chk(function(d) summarise(group_by(d, g), m = max(b), n = min(s)), c("g", "b", "s"), "double, string")
  chk(function(d) summarise(filter(d, b > 2), m = min(a)), c("a", "b"), "empty filter", parquet_break = TRUE)
  # (a lazy summarise() over a .drop = FALSE grouping computes its whole input
  # first, for any aggregation: the columns are not checked here)
  chk(function(d) summarise(group_by(d, f, .drop = FALSE), m = max(a)), NULL, ".drop = FALSE",
      parquet_break = TRUE)
})

test_that("a zero-row parquet file", {
  skip_if_no_gpu()
  df <- f124g_df()[0, ]
  f124g_check(df, function(d) select(mutate(d, m = max(a)), m), "a", "int")
  f124g_check(df, function(d) select(mutate(group_by(d, g), m = min(a)), g, m), c("g", "a"), "grouped int")
  f124g_check(df, function(d) select(mutate(d, m = max(b)), m), "b", "double")
  f124g_check(df, function(d) summarise(d, m = min(a)), "a", "summarise", parquet_break = TRUE)
})

test_that("a parquet file emptied after a min()/max() type was decided from its footer", {
  skip_if_no_gpu()
  df <- f124g_df()
  path <- pq_write(df)
  q <- mutate(read_parquet_gpu(path, lazy = TRUE), m = max(a))
  expect_identical(current_schema(q)$types[[match("m", current_schema(q)$names)]], "INT32")
  write_parquet_gpu(tbl_gpu(df[0, ], lazy = FALSE), path)
  # (the plan said <int>; dplyr gives a double for a zero-row file: refused)
  expect_error(collect(q), class = "cuplyr_error_parquet")
})

# --- warnings of a parquet plan -------------------------------------------------

test_that("pending steps that warn warn once on a parquet plan", {
  skip_if_no_gpu()
  dA <- tibble::tibble(g = c(1L, 1L, 2L, 2L, 3L), d = c(1, 2, NA, NA, 5))
  f124g_check(dA, function(x) {
    mutate(summarise(group_by(x, g), s = max(d, na.rm = TRUE), n = n()), gap = max(n) - n)
  }, NULL, "A: a summarise() hit, then an integer max()")
  dB <- tibble::tibble(a = 1:10, b = as.double(1:10))
  f124g_check(dB, function(x) mutate(mutate(filter(x, a > 100L), m1 = max(b)), m2 = max(a)),
              NULL, "B: a carried double max(), then an integer max()")
  dC <- tibble::tibble(a = c(1L, .Machine$integer.max, 5L), b = c(0.9, 0.1, 0.8),
                       v1 = c(1, 2, 3), v2 = c(4, 5, 6))
  # (cuplyr's own integer-overflow warning is a plain simpleWarning: count only)
  f124g_check(dC, function(x) mutate(filter(mutate(x, z = a + 1L, w = v1 * 2), b > 0.5), m = max(a)),
              NULL, "C: a pending integer overflow", messages = FALSE)
})

test_that("warnings keep dplyr's order on a parquet plan", {
  skip_if_no_gpu()
  dD <- tibble::tibble(f = factor(c("a", "b"), levels = c("a", "b", "c")), a = 1:2, b = c(1, 2))
  carried <- function(x, above) group_by(mutate(filter(x, b > above), m1 = max(b)), f, .drop = FALSE)
  f124g_check(dD, function(x) mutate(carried(x, 100), m2 = max(a)),
              NULL, "D: carried max(), then .drop = FALSE integer max()")
  f124g_check(dD, function(x) mutate(carried(x, 100), m2 = max(b)),
              NULL, "D2: carried max(), then .drop = FALSE double max()")
  f124g_check(dD, function(x) filter(carried(x, 100), a == max(a)),
              NULL, "D3: carried max(), then a .drop = FALSE window filter()")
  # rows left, one level empty
  f124g_check(dD, function(x) mutate(carried(x, 1.5), m2 = max(a)),
              NULL, "D4: .drop = FALSE after a filter, one group with rows")
  f124g_check(dD, function(x) filter(carried(x, 1.5), a == max(a)),
              NULL, "D5: a .drop = FALSE window filter(), rows left")
  # a later select() drops the column: the window node still runs, as dplyr's
  # mutate() still evaluates
  f124g_check(dD, function(x) select(mutate(carried(x, 100), m2 = max(a)), -m2),
              NULL, "D6: dropped by a later select()")
})

test_that("each run of a parquet plan gives its min()/max() warnings again", {
  skip_if_no_gpu()
  dD <- tibble::tibble(f = factor(c("a", "b"), levels = c("a", "b", "c")), a = 1:2, b = c(1, 2))
  path <- pq_write(dD)
  pl <- function(x) mutate(group_by(mutate(filter(x, b > 100), m1 = max(b)), f, .drop = FALSE), m2 = max(a))
  want <- f124_msgs(f124_capture(pl(dD))$warnings)
  expect_length(want, 2L)
  verb <- f124_capture(pl(read_parquet_gpu(path, lazy = TRUE)))
  expect_length(verb$warnings, 0L)
  for (run in 1:2) {
    col <- f124_capture(collect(verb$value))
    expect_identical(f124_msgs(col$warnings), want, info = paste("run", run))
  }
})

test_that("joins below a min()/max() verb", {
  skip_if_no_gpu()
  dx <- tibble::tibble(k = 1:3, f = factor(c("a", "b", "c"), levels = c("a", "b", "c", "d")),
                       a = c(10L, 20L, 30L), b = c(0.5, 0.6, 0.7), wide1 = c(1, 2, 3))
  dy <- tibble::tibble(k = 2:4, c = c(100L, 200L, 300L), wide2 = c(9, 8, 7))
  dy0 <- tibble::tibble(k = 7:8, c = c(1L, 2L), wide2 = c(1, 2))
  joined <- function(dx, dy, pipeline, info) {
    f124g_check(list(dx, dy), pipeline, NULL, info,
                sources = c("eager", "lazy", "parquet", "parquet_x", "parquet_y"))
  }
  joined(dx, dy, function(x, y) mutate(inner_join(x, y, by = "k"), m = max(a)), "J1 inner, rows")
  joined(dx, dy0, function(x, y) mutate(inner_join(x, y, by = "k"), m = max(a)), "J2 inner, no rows")
  joined(dx, dy, function(x, y) mutate(filter(left_join(x, y, by = "k"), c > 150L), m = max(a) + 1L),
         "J3 left, filter")
  joined(dx, dy, function(x, y) mutate(group_by(inner_join(x, y, by = "k"), f, .drop = FALSE), m = max(a)),
         "J4 inner, .drop = FALSE")
  joined(dx, dy0, function(x, y) mutate(semi_join(x, y, by = "k"), m = min(a)), "J5 semi, no rows")
  # max() of a column of the right table
  joined(dx, dy, function(x, y) mutate(group_by(inner_join(x, y, by = "k"), f, .drop = FALSE), m = max(c)),
         "J6 inner, .drop = FALSE, y's column")
})

# --- the facts query at the verb: what it reads, evaluates and lets through -----

test_that("a min()/max() of a double, string or timestamp column is type-fixed", {
  schema <- list(names = c("a", "b", "s", "d", "l"),
                 types = c("INT32", "FLOAT64", "STRING", "TIMESTAMP_DAYS", "BOOL8"))
  fixed <- function(...) minmax_dots_type_fixed(rlang::enquos(...), schema)
  expect_true(fixed(m = max(b)))
  expect_true(fixed(m = min(s), n = max(d)))
  expect_true(fixed(r = runif(1), m = max(b)))
  expect_true(fixed(x = a + 1L))
  expect_true(fixed(m = base::max(b)))
  # an integer or logical argument, an expression, a flag, a second argument
  expect_false(fixed(m = max(a)))
  expect_false(fixed(m = max(l)))
  expect_false(fixed(m = max(b + 1)))
  expect_false(fixed(m = max(b, na.rm = TRUE)))
  expect_false(fixed(m = max(b, a)))
  # a name no column has (an earlier dot's, a variable), or one a dot makes
  expect_false(fixed(m = max(zz)))
  expect_false(fixed(b = as.integer(b), m = max(b)))
  # inside another call
  expect_true(fixed(m = max(b) - b))
  expect_false(fixed(m = max(a) - a))
})

test_that("the facts query of a parquet plan reads no unread column and warns nowhere", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = c(1L, .Machine$integer.max, 5L, 7L), b = c(0.9, 0.1, 0.8, 0.7),
                       k = 1:4, v1 = c(1, 2, 3, 4))
  path <- pq_write(df)
  parquet_last_read(reset = TRUE)
  ws <- character()
  q <- withCallingHandlers(
    mutate(filter(mutate(read_parquet_gpu(path, lazy = TRUE), z = a + 1L, w = v1 * 2), b > 0.5),
           m = max(k)),
    warning = function(w) {
      ws <<- c(ws, conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  expect_length(ws, 0L)
  expect_setequal(parquet_last_read()$columns, "b")
  # the option is restored: the next plan keeps its unread mutates
  expect_null(cuplyr:::.optimizer_opts$prune_unread)
  col <- f124_capture(collect(q))
  expect_length(col$warnings, 1L)
  expect_identical(col$value$m, rep(4L, 3L))
})

test_that("a double min()/max() next to runif() on a parquet plan evaluates runif() once", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = 1:6, b = c(0.9, 0.1, 0.8, 0.7, 0.2, 0.6))
  path <- pq_write(df)
  calls <- 0L
  draw <- function() {
    calls <<- calls + 1L
    0.5
  }
  q <- mutate(filter(read_parquet_gpu(path, lazy = TRUE), b > 0.5), r = draw(), m = max(b))
  expect_identical(calls, 1L)
  expect_identical(collect(q)$r, rep(0.5, 4L))
  expect_identical(calls, 1L)
})

test_that("the query at the verb reads only the columns it needs", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = c(1L, 2000000000L, 5L, 7L), b = c(0.9, 0.1, 0.8, 0.7),
                       k = c(10L, 20L, 30L, 40L), v1 = c(1, 2, 3, 4), v2 = c(4, 5, 6, 7))
  path <- pq_write(df)
  parquet_last_read(reset = TRUE)
  # an integer predicate (pushed into the scan) before an integer max()
  q <- suppressWarnings(mutate(filter(read_parquet_gpu(path, lazy = TRUE), k > 15L), m = max(a)))
  rd <- parquet_last_read()
  if (!is.null(rd)) expect_setequal(rd$columns, "k")
  parquet_last_read(reset = TRUE)
  out <- collect(select(q, m))
  expect_identical(out$m, rep(2000000000L, 3L))
  expect_true(length(parquet_last_read()$predicates) > 0L)
  expect_setequal(parquet_last_read()$columns, c("a", "k"))
})

test_that("a double min()/max() next to runif() needs nothing at the verb", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = 1:6, b = c(0.9, 0.1, 0.8, 0.7, 0.2, 0.6))
  path <- pq_write(df)
  parquet_last_read(reset = TRUE)
  q <- mutate(filter(read_parquet_gpu(path, lazy = TRUE), b > 0.5), r = runif(1), m = max(b))
  expect_null(parquet_last_read())
  out <- collect(q)
  expect_identical(out$m, rep(0.9, 4L))
  # one evaluation of runif(1) for the whole column, as in dplyr
  expect_length(unique(out$r), 1L)
})

test_that("a column-free call next to an integer max() runs as often as in dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = 1:6, b = c(0.9, 0.1, 0.8, 0.7, 0.2, 0.6), w = c(1, 2, 3, 4, 5, 6))
  path <- pq_write(df)
  calls <- 0L
  draw <- function() {
    calls <<- calls + 1L
    0.5
  }
  pl <- function(x, thr) mutate(filter(x, b > thr), r = draw(), e = a == max(a), m = max(a) + draw())
  for (thr in c(0.5, 100)) {
    calls <- 0L
    want <- suppressWarnings(pl(df, thr))
    want_calls <- calls
    for (s in c("lazy", "parquet")) {
      calls <- 0L
      src <- if (s == "lazy") tbl_gpu(df, lazy = TRUE) else read_parquet_gpu(path, lazy = TRUE)
      got <- suppressWarnings(collect(pl(src, thr)))
      expect_identical(calls, want_calls, info = paste(s, thr, "draw() calls"))
      expect_equal(oracle_normalize(got), oracle_normalize(want), info = paste(s, thr, "values"))
    }
  }
})

test_that("the facts query lets an invalid-option warning through", {
  skip_if_no_gpu()
  forget <- function() rm(list = ls(cuplyr_opt_state, all.names = TRUE), envir = cuplyr_opt_state)
  forget()
  withr::defer(forget())
  withr::local_options(cuplyr.roll_path = "bogus")
  df <- tibble::tibble(a = 1:10, b = as.double(1:10))
  path <- pq_write(df)
  verb <- f124_capture(mutate(filter(mutate(read_parquet_gpu(path, lazy = TRUE), r = roll_mean(b, 3)),
                                     r > 100), m = max(a)))
  col <- f124_capture(collect(verb$value))
  ws <- c(verb$warnings, col$warnings)
  invalid <- vapply(ws, inherits, logical(1), "cuplyr_warning_invalid_option")
  expect_identical(sum(invalid), 1L)
  # the min()/max() warning is still the plan's
  expect_length(Filter(function(w) !inherits(w, "cuplyr_warning_invalid_option"), verb$warnings), 0L)
  expect_true(any(grepl("max(a)", f124_msgs(col$warnings), fixed = TRUE)))
  expect_identical(typeof(col$value$m), "double")
})

test_that("the facts query restores the optimizer flag when it fails", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = 1:4, b = c(0.9, 0.1, 0.8, 0.7))
  path <- tempfile(fileext = ".parquet")
  write_parquet_gpu(tbl_gpu(df, lazy = FALSE), path)
  x <- filter(read_parquet_gpu(path, lazy = TRUE), b > 0.5)
  unlink(path)
  prev <- .optimizer_opts$prune_unread
  expect_error(mutate(x, m = max(a)), class = "cuplyr_error_parquet")
  expect_identical(.optimizer_opts$prune_unread, prev)
  expect_false(isTRUE(.optimizer_opts$prune_unread))
})

test_that("a filter() that keeps a parquet plan's groups stays lazy and reads only its keys", {
  skip_if_no_gpu()
  df <- tibble::tibble(f = factor(c("a", "b", "b", "a"), levels = c("a", "b", "c")),
                       s = c(NA, "x", "y", "x"), a = 1:4, b = c(1, 2, 3, 4), w = c(9, 8, 7, 6))
  path <- pq_write(df)
  cases <- list(
    list(keys = "f", drop = FALSE, preserve = FALSE, read = c("f", "b")),
    list(keys = "s", drop = FALSE, preserve = FALSE, read = c("s", "b")),
    list(keys = c("f", "s"), drop = FALSE, preserve = FALSE, read = c("f", "s", "b")),
    list(keys = "s", drop = TRUE, preserve = TRUE, read = c("s", "b"))
  )
  for (cs in cases) {
    lbl <- paste(paste(cs$keys, collapse = "+"), "drop", cs$drop, "preserve", cs$preserve)
    pl <- function(x) {
      filter(group_by(filter(x, b > 1), !!!rlang::syms(cs$keys), .drop = cs$drop),
             a > 3, .preserve = cs$preserve)
    }
    want <- pl(df)
    parquet_last_read(reset = TRUE)
    got <- pl(read_parquet_gpu(path, lazy = TRUE))
    expect_true(has_pending_ops(got), info = lbl)
    expect_setequal(parquet_last_read()$columns, cs$read)
    out <- collect(got)
    expect_equal(oracle_normalize(out), oracle_normalize(want), info = lbl)
    expect_equal(dplyr::group_data(out), dplyr::group_data(want), info = paste(lbl, "group_data"))
  }
})
