# Column names and attributes beyond test-parity-21-names.R and -attrs.R: the routes that
# keep element names and attributes with their rows, the shape of `$col_attrs`,
# joins, set operations, rebuilt group keys and constant names. dplyr on the
# same table is the oracle. Its rules:
# - a plain data.frame: summarise() and reframe() end in as.data.frame(), which
#   drops element names and keeps the other attributes;
# - `.drop = FALSE` keys: compute_groups() rebuilds the keys only when a key is a
#   factor; a rebuilt factor key has levels and class only, a rebuilt other key
#   keeps its attributes and first-occurrence names;
# - a constant name (quantile()'s "50%") goes through a join on the GPU where
#   every output row of the column comes from a matched row.

c21_df <- function() {
  tibble::tibble(
    g = c(1, 1, 2, 2, 3),
    b = stats::setNames(c(5L, 3L, 4L, 1L, 2L), c("v", "w", "x", "y", "z")),
    lab = structure(c(1.5, 2.5, NA, 4.5, 5.5), label = "L")
  )
}

# A labelled factor key with an unused level next to a labelled string key
c21_mix <- function() {
  tibble::tibble(f = structure(factor(c("u", "v", "u"), levels = c("u", "v", "w")), label = "F"),
                 s = structure(c("p", "q", "p"), label = "S"), v = 1:3)
}

# dplyr on `df` as given (a plain data.frame stays one) against tbl_gpu(df),
# eager and lazy, column by column with their attributes.
c21_same_df <- function(df, pipeline) {
  expected <- as.list(dplyr::ungroup(pipeline(df)))
  for (lazy in c(FALSE, TRUE)) {
    got <- as.list(dplyr::ungroup(collect(pipeline(tbl_gpu(df, lazy = lazy)))))
    expect_equal(got, expected, info = paste("lazy =", lazy))
  }
}

# The value of `expr` and the CPU-fallback conditions it signalled
c21_cpu <- function(expr) {
  conds <- list()
  value <- withr::with_options(
    list(cuplyr.fallback = NULL, cuplyr.plan_break = NULL),
    withCallingHandlers(
      expr,
      cuplyr_cpu_fallback = function(c) conds[[length(conds) + 1L]] <<- c,
      warning = function(w) invokeRestart("muffleWarning")
    )
  )
  list(value = value, conds = conds)
}

# --- $col_attrs and the row routes -------------------------------------------

test_that("a table without names or attributes has no $col_attrs, through any verb", {
  skip_if_no_gpu()
  df <- data.frame(a = 1:5, f = factor(letters[1:5]), d = as.Date("2020-01-01") + 0:4,
                   t = as.POSIXct("2020-01-01", tz = "Europe/Helsinki") + 0:4)
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(df, lazy = lazy)
    expect_null(.subset2(gt, "col_attrs"))
    out <- gt |> filter(a > 1) |> mutate(k = a * 2) |> arrange(desc(a)) |>
      group_by(f) |> summarise(n = n())
    expect_null(.subset2(out, "col_attrs"))
  }
})

test_that("$col_attrs holds only what a column has", {
  skip_if_no_gpu()
  gt <- tbl_gpu(c21_df(), lazy = FALSE)
  ca <- .subset2(gt, "col_attrs")
  expect_named(ca, c("b", "lab"))
  expect_identical(ca$b$names, c("v", "w", "x", "y", "z"))
  expect_identical(ca$lab$attrs, list(label = "L"))
  # equal names are one constant
  same <- tbl_gpu(tibble::tibble(a = stats::setNames(1:3, rep("n", 3))), lazy = FALSE)
  expect_identical(.subset2(same, "col_attrs")$a$names_const, "n")
  # the entry follows a rename and goes with a dropped column
  expect_named(.subset2(rename(gt, bb = b), "col_attrs"), c("bb", "lab"))
  expect_named(.subset2(select(gt, g, lab), "col_attrs"), "lab")
  gt2 <- gt
  names(gt2) <- c("g", "b2", "lab")
  expect_named(.subset2(gt2, "col_attrs"), c("b2", "lab"))
  expect_identical(collect(gt2)$b2, c21_df()$b)
})

test_that("head(), tail() and `[` move the names with the rows", {
  skip_if_no_gpu()
  df <- c21_df()
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(df, lazy = lazy)
    expect_identical(collect(head(gt, 2)), head(df, 2))
    expect_identical(collect(tail(gt, 2)), tail(df, 2))
    expect_identical(collect(gt[c(4, 2), ]), df[c(4, 2), ])
  }
})

test_that("`[` that adds rows gives the added rows no name, as tibble does", {
  skip_if_no_gpu()
  df <- tibble::tibble(b = c(a = 1, a = 2), k = 1:2)
  expect_identical(.subset2(tbl_gpu(df), "col_attrs")$b$names_const, "a")
  for (rows in list(c(1, 5), c(2, NA), 2:1)) {
    oracle_tables(function(d) d[rows, ], df)
  }
})

test_that("a constant attribute survives where dplyr keeps it, and a named column does not mislead", {
  skip_if_no_gpu()
  df <- c21_df()
  # constants stay native through row verbs even next to a named column ... which routes it
  expect_dplyr_both(df, function(x) arrange(select(x, g, lab), desc(lab)))
  # a named column that a verb drops does not route
  expect_dplyr_native(df, function(x) filter(select(x, g, lab), lab > 2))
  # names are on the right rows after a chain that moves them twice
  expect_dplyr_both(df, function(x) slice(arrange(filter(x, g > 1), b), 2:3))
})

test_that("a CPU route reports the column whose names it moves", {
  skip_if_no_gpu()
  gt <- tbl_gpu(c21_df())
  expect_error(no_fallback(filter(gt, g > 1)), "b", class = "cuplyr_error_fallback")
})

test_that("the reason names the columns that caused the route", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    g = c(1, 2, 1),
    b = stats::setNames(1:3, c("p", "q", "r")),
    d = stats::setNames(4:6, c("p", "q", "r")),
    lab = structure(1:3, label = "L")
  )
  got <- c21_cpu(collect(filter(tbl_gpu(df), b > 1L)))
  expect_match(got$conds[[1L]]$reason, "columns `b`, `d` have element names", fixed = TRUE)
  got <- c21_cpu(collect(summarise(group_by(tbl_gpu(df), b), n = n())))
  expect_match(got$conds[[1L]]$reason, "column `b` has element names", fixed = TRUE)
  expect_no_match(got$conds[[1L]]$reason, "`d`", fixed = TRUE)
})

test_that("a constant whose class holds extra state is the type check's to report", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = 1:3)
  # (the difftime has no GPU type, so the CPU run's result is refused: the
  # reason of the notice is what counts)
  got <- c21_cpu(try(collect(mutate(tbl_gpu(df), p = as.difftime(2, units = "hours"), q = x + 1L)),
                     silent = TRUE))
  expect_gt(length(got$conds), 0L)
  expect_match(got$conds[[1L]]$reason, "^unsupported type")
  expect_no_match(got$conds[[1L]]$reason, "names or attributes")
  expect_true(col_value_has_attrs(structure(1, label = "L")))
  expect_false(col_value_has_attrs(as.difftime(2, units = "hours")))
  expect_false(col_value_has_attrs(c(a = 1)))
})

test_that("a rename or select(new = old) moves the metadata with its column", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    a = structure(1:3, label = "A"),
    b = structure(c("x", "y", "z"), label = "B"),
    k = 1:3
  )
  expect_dplyr_both(df, function(d) select(d, a = b))
  expect_dplyr_both(df, function(d) rename(d, b = a, a = b))
  expect_dplyr_both(df, function(d) select(d, b, k, a = k))
  gt <- tbl_gpu(df)
  expect_identical(.subset2(select(gt, a = b), "col_attrs")$a$attrs, list(label = "B"))
  # the unspecified marker follows the same map
  u <- tibble::tibble(a = vctrs::unspecified(2), b = 1:2)
  expect_null(.subset2(select(tbl_gpu(u), a = b), "unspecified"))
  expect_identical(.subset2(select(tbl_gpu(u), c = a), "unspecified"), "c")
})

test_that("a verb called through a wrapper keeps the names", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1, 1, 2), b = stats::setNames(c(3L, 1L, 2L), c("x", "y", "z")))
  f <- function(d, ...) filter(d, ...)
  a <- function(d, ...) arrange(d, ...)
  expect_dplyr_both(df, function(t) f(t, b > 1L))
  expect_dplyr_both(df, function(t) a(t, b))
})

test_that("the column-attribute helpers leave a host result and attribute-free joins alone", {
  skip_if_no_gpu()
  host <- data.frame(col_attrs = 1:2)
  expect_identical(col_attrs_drop_names(host), host)
  a <- tbl_gpu(tibble::tibble(k = 1:2), lazy = FALSE)
  expect_false(join_names_need_cpu(a, a, "full"))
  expect_false(join_names_need_cpu(a, data.frame(k = 1L), "left"))
})

# --- mutate(): constants, later dots, attributes R validates ------------------

test_that("mutate() constants with names or attributes keep them", {
  skip_if_no_gpu()
  expect_dplyr_both(tibble::tibble(a = 1:3), function(x) mutate(x, z = structure(7, foo = "bar")))
})

test_that("later dots see the names of a named constant", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = 1:3)
  expect_dplyr_both(df, function(x) mutate(x, v = c(p = 1), w = v + 1, u = v))
  expect_dplyr_both(df, function(x) mutate(x, s = stats::setNames(1:3, c("q", "r", "t")), s2 = s * 2L))
  expect_dplyr_both(df, function(x) mutate(x, s = stats::setNames(1:3, c("q", "r", "t")), s2 = s, a2 = a + 1L))
  expect_dplyr_both(df, function(x) transmute(x, v = c(p = 1), u = v))
})

test_that("an attribute R checks against the length never breaks collect()", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 4, 9), y = 1:3)
  expect_dplyr_both(df, function(t) mutate(t, across(x, stats::lag)))
  expect_dplyr_both(df, function(t) filter(mutate(t, across(x, stats::lag)), y > 1L))
  expect_dplyr_both(df, function(t) arrange(mutate(t, across(x, stats::lag)), desc(y)))
  expect_dplyr_both(df, function(t) filter(mutate(t, across(x, stats::lag)), y > 5L))
})

test_that("collect() never fails on a column attribute R validates", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(1, 4, 9), y = 1:3)
  lagged <- mutate(tbl_gpu(df), x = stats::lag(x))
  for (res in list(
    collect(lagged),
    collect(filter(lagged, y > 1L)),
    collect(slice(lagged, 2:3)),
    collect(distinct(lagged)),
    collect(group_by(lagged, y))
  )) {
    expect_true(is.numeric(res$x))
  }
  expect_equal(attr(collect(filter(lagged, y > 1L))$x, "tsp"), c(0, 2, 1))
})

# --- joins, set operations and rows_*() ---------------------------------------

test_that("cross joins, set operations and row verbs follow dplyr's names", {
  skip_if_no_gpu()
  df <- c21_df()
  other <- tibble::tibble(g = c(1, 9), b = stats::setNames(c(5L, 7L), c("v", "k")),
                          lab = c(0, 1))
  oracle_tables(function(x, y) cross_join(x, y), df, tibble::tibble(h = c("p", "q")))
  oracle_tables(function(x, y) union_all(x, y), df, other)
  oracle_tables(function(x, y) arrange(union(x, y), g, lab), df, other)
  oracle_tables(function(x, y) intersect(x, y), df, other)
  oracle_tables(function(x, y) setdiff(x, y), df, other)
})

test_that("set operations and rows_*() evaluate y once", {
  skip_if_no_gpu()
  x <- tibble::tibble(a = 1:3, b = stats::setNames(1:3, c("p", "q", "r")))
  n <- 0L
  yf <- function() {
    n <<- n + 1L
    x[2:3, ]
  }
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(x, lazy = lazy)
    for (verb in c("union", "rows_append", "intersect")) {
      f <- getExportedValue("dplyr", verb)
      n <- 0L
      out <- collect(f(gt, yf()))
      expect_identical(n, 1L, info = verb)
      expect_equal(out, f(x, x[2:3, ]), info = verb)
    }
  }
})

test_that("set operations and rows_*() follow dplyr on constant attributes", {
  skip_if_no_gpu()
  x <- tibble::tibble(a = 1:3, s = structure(c("p", "q", "r"), label = "S"))
  y <- x[2:3, ]
  oracle_tables(function(x, y) arrange(union(x, y), a), x, y)
  oracle_tables(function(x, y) arrange(union_all(x, y), a), x, y)
  oracle_tables(function(x, y) intersect(x, y), x, y)
  oracle_tables(function(x, y) setdiff(x, y), x, y)
  oracle_tables(function(x, y) rows_append(x, y), x, y)
  oracle_tables(function(x, y) rows_update(x, y, by = "a"), x, y)
})

test_that("a merged factor key has no attributes, as vctrs' cast leaves it", {
  skip_if_no_gpu()
  x <- tibble::tibble(k = structure(factor(c("p", "q")), label = "K"), v = 1:2)
  y <- tibble::tibble(k = factor(c("p", "q")), w = 1:2)
  oracle_tables(function(x, y) left_join(x, y, by = "k"), x, y)
  oracle_tables(function(x, y) inner_join(x, y, by = "k"), x, y)
  oracle_tables(function(x, y) arrange(full_join(x, y, by = "k"), k), x, y)
  # both keys stay as they are
  oracle_tables(function(x, y) left_join(x, y, by = "k", keep = TRUE), x, y)
  # a filtering join returns x
  oracle_tables(function(x, y) semi_join(x, y, by = "k"), x, y)
})

test_that("a merged key keeps x's entry when only y's key is cast", {
  skip_if_no_gpu()
  x <- tibble::tibble(k = structure(stats::setNames(c("p", "q"), c("a", "a")), label = "K"), v = 1:2)
  y <- tibble::tibble(k = factor(c("p", "z")), w = 1:2)
  xd <- tibble::tibble(k = structure(c(1, 2), label = "K"), v = 1:2)
  yi <- tibble::tibble(k = c(1L, 5L), w = 1:2)
  oracle_tables(function(x, y) left_join(x, y, by = "k"), x, y)
  oracle_tables(function(x, y) inner_join(x, y, by = "k"), xd, yi)
  oracle_tables(function(x, y) arrange(full_join(x, y, by = "k"), k), xd, yi)
  # x's key is the one cast: no attributes
  oracle_tables(function(x, y) left_join(x, y, by = "k"), yi, xd)
})

test_that("a constant name on a join key follows dplyr", {
  skip_if_no_gpu()
  d <- tibble::tibble(g = c(1, 1, 2, 2, 3), x = c(1, 2, 3, 4, 5))
  s <- function(t) summarise(group_by(t, g), q = quantile(x, 0.5))
  y_same <- tibble::tibble(q = c(1.5, 3.5, 9), w = 1:3)
  y_cast <- tibble::tibble(q = c(5L, 7L), w = 1:2)
  oracle_tables(function(d, y) inner_join(s(d), y, by = "q"), d, y_same)
  oracle_tables(function(d, y) left_join(s(d), y, by = "q"), d, y_same)
  oracle_tables(function(d, y) arrange(full_join(s(d), y, by = "q"), q), d, y_same)
  oracle_tables(function(d, y) arrange(right_join(s(d), y, by = "q"), q), d, y_same)
  oracle_tables(function(d, y) left_join(s(d), y, by = "q"), d, y_cast)
  oracle_tables(function(d, y) inner_join(s(d), y, by = "q", keep = TRUE), d, y_same)
  # x's key is the one cast (integer to double)
  xk <- tibble::tibble(k = stats::setNames(1:3, c("n", "n", "n")), v = 1:3)
  yk <- tibble::tibble(k = c(1, 3, 5), w = 1:3)
  oracle_tables(function(x, y) inner_join(x, y, by = "k"), xk, yk)
  oracle_tables(function(x, y) left_join(x, y, by = "k"), xk, yk)
})

test_that("a quantile() summary keeps its name through joins and binds", {
  skip_if_no_gpu()
  d <- tibble::tibble(g = c(1, 1, 2, 2, 3), x = c(1, 2, 3, 4, 5))
  y <- tibble::tibble(g = c(1, 2, 4), w = c(10, 20, 40))
  s <- function(t) summarise(group_by(t, g), q = quantile(x, 0.9))
  m <- function(t) summarise(group_by(t, g), q = mean(x))
  # every row of q comes from a matched (or kept) row of the summary: on the GPU
  no_fallback({
    oracle_tables(function(d, y) inner_join(s(d), y, by = "g"), d, y)
    oracle_tables(function(d, y) left_join(s(d), y, by = "g"), d, y)
    oracle_tables(function(d, y) semi_join(s(d), y, by = "g"), d, y)
    oracle_tables(function(d, y) anti_join(s(d), y, by = "g"), d, y)
    oracle_tables(function(d, y) arrange(inner_join(y, s(d), by = "g"), g), d, y)
  })
  # null-extended rows of q: dplyr's names
  oracle_tables(function(d, y) arrange(left_join(y, s(d), by = "g"), g), d, y)
  oracle_tables(function(d, y) arrange(full_join(s(d), y, by = "g"), g), d, y)
  oracle_tables(function(d) bind_rows(s(d), s(d)), d)
  oracle_tables(function(d) bind_rows(s(d), m(d)), d)
})

test_that("a constant name stays on the GPU in right and cross joins where every row is kept", {
  skip_if_no_gpu()
  x <- tibble::tibble(k = c(1, 2), a = c(3, 4))
  d <- tibble::tibble(k = c(1, 1, 3), x = c(1, 2, 3))
  s <- function(t) summarise(group_by(t, k), q = quantile(x, 0.5))
  no_fallback({
    oracle_tables(function(x, d) arrange(right_join(x, s(d), by = "k"), k), x, d)
    oracle_tables(function(x, d) arrange(right_join(x, s(d), by = "k", keep = TRUE), k.y), x, d)
    oracle_tables(function(x, d) cross_join(s(d), x), x, d)
    oracle_tables(function(x, d) cross_join(x, s(d)), x, d)
    oracle_tables(function(x, d) inner_join(s(d), x, by = "k", keep = TRUE), x, d)
  })
  # x's constant name on rows a right join adds: dplyr's names
  oracle_tables(function(x, d) arrange(right_join(s(d), x, by = "k"), k), x, d)
})

# --- summarise(), reframe() and quantile() ------------------------------------

test_that("quantile() names: names = FALSE, digits and probabilities", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1, 1, 2, 2, 3), x = c(1, 2, 3, 4, 5))
  expect_dplyr_native(df, function(t) summarise(group_by(t, g), q = quantile(x, 0.123456789)))
  expect_dplyr_native(df, function(t) summarise(group_by(t, g), q = quantile(x, 0.123456789, digits = 3)))
  expect_dplyr_native(df, function(t) summarise(group_by(t, g), q = quantile(x, 0.5, names = FALSE)))
  expect_dplyr_native(df, function(t) summarise(t, q = quantile(x, 0.5), m = mean(x)))
  # other shapes around it are dplyr's
  expect_dplyr_both(df, function(t) summarise(group_by(t, g), q = quantile(x, 0.5)[[1]]))
  expect_dplyr_both(df, function(t) summarise(group_by(t, g), q = quantile(x, 0.5), r = q + 1))
})

test_that("a column named quantile is no quantile() call", {
  skip_if_no_gpu()
  d <- tibble::tibble(g = c(1, 1, 2), quantile = c(1, 2, 3))
  no_fallback(expect_same_as_dplyr(d, function(t) summarise(t, m = mean(quantile) + 1, .by = g)))
})

test_that("count() and summarise() by a named column give dplyr's result", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1, 2, 1), b = stats::setNames(1:3, c("p", "q", "r")))
  got <- c21_cpu(collect(count(tbl_gpu(df), b)))
  expect_identical(got$conds[[1L]]$verb, "count")
  oracle_tables(function(t) count(t, b), df)
  oracle_tables(function(t) summarise(group_by(t, b), n = n()), df)
})

test_that("summarise() and reframe() on a plain data.frame drop element names, as dplyr does", {
  skip_if_no_gpu()
  df <- data.frame(h = c(1, 1, 2), x = c(1, 2, 3))
  df$lab <- structure(c(5, 6, 7), label = "L")
  c21_same_df(df, function(t) summarise(t, q = quantile(x, 0.5), .by = h))
  c21_same_df(df, function(t) summarise(t, q = quantile(x, 0.5)))
  c21_same_df(df, function(t) summarise(t, q = quantile(x, 0.5) + 0, .by = h))
  c21_same_df(df, function(t) summarise(t, m = mean(x), .by = lab))
  c21_same_df(df, function(t) reframe(t, r = range(x), .by = h))
  # grouped: group_by() makes a tibble, which keeps them
  c21_same_df(df, function(t) summarise(group_by(t, h), q = quantile(x, 0.5)))
  # a named column of a plain data.frame
  # (built directly: data.frame() and `$<-` drop a column's element names)
  dn <- structure(list(g = c(1, 1, 2), b = stats::setNames(c(3L, 1L, 2L), c("x", "y", "z"))),
                  class = "data.frame", row.names = c(NA, -3L))
  expect_named(dn$b, c("x", "y", "z"))
  c21_same_df(dn, function(t) t)
  c21_same_df(dn, function(t) filter(t, b > 1L))
  c21_same_df(dn, function(t) arrange(t, b))
  c21_same_df(dn, function(t) mutate(t, k = 1))
  c21_same_df(dn, function(t) summarise(t, n = n(), .by = b))
  c21_same_df(dn, function(t) summarise(group_by(t, b), n = n()))
  c21_same_df(dn, function(t) reframe(t, n = n(), .by = b))
})

test_that("summarise() of a plain data.frame keeps a key's other attributes and drops its constant name", {
  skip_if_no_gpu()
  df <- structure(list(h = structure(c(1, 1, 2), label = "H", names = c("n", "n", "n")), x = c(1, 2, 3)),
                  class = "data.frame", row.names = c(NA, -3L))
  c21_same_df(df, function(t) summarise(t, m = mean(x), .by = h))
  for (lazy in c(FALSE, TRUE)) {
    expect_s3_class(collect(summarise(tbl_gpu(df, lazy = lazy), m = mean(x), .by = h)), "data.frame", exact = TRUE)
  }
})

test_that("summarise(.groups = \"rowwise\") on a plain data.frame drops element names", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1, 2, 3), h = c(1, 1, 2))
  c21_same_df(df, function(t) summarise(t, q = quantile(x, 0.5), .groups = "rowwise"))
  # a grouped input is a tibble: names stay
  c21_same_df(df, function(t) summarise(group_by(t, h), q = quantile(x, 0.5), .groups = "rowwise"))
})

test_that("summarise(.groups = \"rowwise\") takes the key check of every summarise()", {
  skip_if_no_gpu()
  d <- tibble::tibble(b = stats::setNames(c(2L, 1L, 2L), c("x", "y", "z")), v = c(1, 2, 3))
  expect_dplyr_both(d, function(t) summarise(group_by(t, b), n = n(), .groups = "rowwise"))
  expect_dplyr_both(d, function(t) summarise(t, n = n(), .by = b, .groups = NULL))
  # a rowwise result of a plain data.frame: no names
  df <- data.frame(b = stats::setNames(c(2L, 1L, 2L), c("x", "y", "z")), v = c(1, 2, 3))
  c21_same_df(df, function(t) summarise(t, q = quantile(v, 0.5), .groups = "rowwise"))
})

# --- group keys, rebuilt keys (.drop = FALSE) and fixed keys ------------------

test_that("group_keys() and group_data() keep the keys' attributes and names", {
  skip_if_no_gpu()
  lab <- tibble::tibble(
    s = structure(c("a", "b", "a"), label = "S"),
    b = stats::setNames(c(1L, 2L, 1L), c("x", "y", "z")),
    v = 1:3
  )
  oracle_tables(function(t) group_keys(group_by(t, s)), lab)
  oracle_tables(function(t) group_keys(group_by(t, b)), lab)
  oracle_tables(function(t) group_keys(group_by(t, s, b)), lab)
  oracle_tables(function(t) group_data(group_by(t, s))$s, lab)
  oracle_tables(function(t) group_data(group_by(t, b))$b, lab)
})

test_that("reframe() and .drop = FALSE keys keep their attributes", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    g = structure(c(1L, 1L, 2L), label = "G"),
    f = structure(factor(c("u", "u", "v"), levels = c("u", "v", "w")), label = "F"),
    x = c(1, 2, 3)
  )
  expect_dplyr_both(df, function(t) reframe(t, m = range(x), .by = g))
  expect_dplyr_both(df, function(t) reframe(group_by(t, g), m = mean(x)))
  expect_dplyr_both(df, function(t) summarise(group_by(t, f, .drop = FALSE), n = n()))
  expect_dplyr_both(df, function(t) count(t, f, .drop = FALSE))
})

test_that(".drop = FALSE keys follow dplyr's compute_groups()", {
  skip_if_no_gpu()
  # every level observed, and one unused
  df <- tibble::tibble(f = structure(factor(c("u", "v", "u")), label = "F"), x = 1:3)
  df2 <- tibble::tibble(f = structure(factor(c("u", "v", "u"), levels = c("u", "v", "w")), label = "F"),
                        x = 1:3)
  # no factor key: .drop = FALSE changes nothing
  kn <- tibble::tibble(b = stats::setNames(c(1L, 2L, 1L), c("x", "y", "z")),
                       s = structure(c("p", "q", "p"), label = "S"), v = 1:3)
  # a factor key next to a non-factor key
  mix <- tibble::add_column(c21_mix(), b = stats::setNames(c(1L, 2L, 1L), c("x", "y", "z")), .before = "v")
  for (d in list(df, df2)) {
    expect_dplyr_both(d, function(t) summarise(group_by(t, f, .drop = FALSE), n = n()))
    expect_dplyr_both(d, function(t) summarise(group_by(t, f, .drop = FALSE)))
    expect_dplyr_both(d, function(t) count(t, f, .drop = FALSE))
    oracle_tables(function(t) group_keys(group_by(t, f, .drop = FALSE)), d)
  }
  expect_dplyr_both(kn, function(t) summarise(group_by(t, b, .drop = FALSE), n = n()))
  expect_dplyr_both(kn, function(t) summarise(group_by(t, s, .drop = FALSE), n = n()))
  expect_dplyr_both(mix, function(t) summarise(group_by(t, f, s, .drop = FALSE), n = n(), .groups = "drop"))
  expect_dplyr_both(mix, function(t) summarise(group_by(t, s, f, .drop = FALSE), n = n(), .groups = "drop"))
  oracle_tables(function(t) group_keys(group_by(t, b, .drop = FALSE)), kn)
  oracle_tables(function(t) group_data(group_by(t, b, .drop = FALSE))$b, kn)
  oracle_tables(function(t) group_keys(group_by(t, f, s, .drop = FALSE)), mix)
  oracle_tables(function(t) group_keys(group_by(t, f, b, .drop = FALSE)), mix)
})

test_that("rebuilt .drop = FALSE keys take the names of the first group with their value", {
  skip_if_no_gpu()
  d <- tibble::tibble(f = factor(c("u", "v", "u", "u"), levels = c("u", "v", "w")),
                      b = stats::setNames(c(2L, 1L, 1L, 2L), c("x", "y", "z", "t")),
                      g = factor(c("a", "a", "b", "a"), levels = c("a", "b", "c")),
                      v = 1:4)
  # every row of one key named alike, under a factor key with an unused level
  dc <- tibble::tibble(f = factor(c("u", "v"), levels = c("u", "v", "w")),
                       b = stats::setNames(c(1L, 1L), c("k", "k")), v = 1:2)
  for (keys in list(c("f", "b", "g"), c("b", "f"), c("f", "b"))) {
    oracle_tables(function(t) group_keys(group_by(t, dplyr::across(dplyr::all_of(keys)), .drop = FALSE)), d)
  }
  oracle_tables(function(t) group_keys(group_by(t, f, b, .drop = FALSE)), dc)
  oracle_tables(function(t) summarise(group_by(t, f, b, .drop = FALSE), n = n(), .groups = "drop"), dc)
})

test_that("rows under an empty parent key never take a constant name", {
  skip_if_no_gpu()
  d <- tibble::tibble(f = factor(c("u", "u"), levels = c("u", "v")),
                      b = stats::setNames(c(1L, 2L), c("k", "k")), x = c(1, 2))
  for (groups in c("rowwise", "drop", "keep")) {
    expect_dplyr_both(d, function(t) summarise(group_by(t, f, b, .drop = FALSE), n = n(), .groups = groups))
  }
  expect_dplyr_both(d, function(t) reframe(group_by(t, f, b, .drop = FALSE), n = n()))
  expect_dplyr_both(d, function(t) count(t, f, b, .drop = FALSE))
  oracle_tables(function(t) group_keys(group_by(t, f, b, .drop = FALSE)), d)
})

test_that("an NA in a rebuilt key next to an ordered factor gets dplyr's names", {
  skip_if_no_gpu()
  d <- tibble::tibble(
    f = factor(c("u", "u", "v"), levels = c("u", "v", "w"), ordered = TRUE),
    b = structure(stats::setNames(c(2L, NA, NA), c("q", "r", "s")), label = "B"),
    x = c(1, 2, 3)
  )
  expect_dplyr_both(d, function(t) summarise(group_by(t, f, b, .drop = FALSE), n = n(), .groups = "drop"))
  expect_dplyr_both(d, function(t) count(t, f, b, .drop = FALSE))
  oracle_tables(function(t) group_keys(group_by(t, f, b, .drop = FALSE)), d)
})

test_that("quantile() keeps its name over the empty groups of a .drop = FALSE summarise", {
  skip_if_no_gpu()
  d <- tibble::tibble(g = factor(c("a", "a", "b"), levels = c("a", "b", "c")),
                      s = structure(c("p", "q", "p"), label = "S"), x = c(1, 2, 3))
  expect_dplyr_native(d, function(t) summarise(group_by(t, g, .drop = FALSE), q = quantile(x, 0.5)))
  expect_dplyr_native(d, function(t) summarise(group_by(t, g, s, .drop = FALSE), n = n(), .groups = "drop"))
})

test_that("reframe() over rebuilt keys gives a constant key name dplyr's rows", {
  skip_if_no_gpu()
  d <- tibble::tibble(f = factor(c("u", "u", "v"), levels = c("u", "v", "w")),
                      b = structure(stats::setNames(c(1L, 2L, 1L), c("k", "k", "k")), label = "B"),
                      x = c(1, 2, 3))
  expect_dplyr_both(d, function(t) reframe(group_by(t, f, b, .drop = FALSE), q = quantile(x, c(0.25, 0.75))))
  expect_dplyr_both(d, function(t) reframe(group_by(t, b, f, .drop = FALSE), m = mean(x)))
  # no factor key: nothing is rebuilt, the name stays native
  expect_dplyr_native(d, function(t) reframe(group_by(t, b, .drop = FALSE), m = mean(x)))
})

test_that("fixed keys of a .drop = FALSE table follow dplyr's rebuilt keys", {
  skip_if_no_gpu()
  fixed <- function(t) filter(group_by(t, f, s, .drop = FALSE), v == 2L)
  oracle_tables(function(t) group_keys(fixed(t)), c21_mix())
  oracle_tables(function(t) group_data(fixed(t))$f, c21_mix())
  oracle_tables(function(t) group_data(fixed(t))$s, c21_mix())
  oracle_tables(function(t) summarise(fixed(t), n = n(), .groups = "drop"), c21_mix())
})

test_that("a zero-dot summarise() over fixed keys keeps the keys' attributes", {
  skip_if_no_gpu()
  mix <- c21_mix()
  expect_dplyr_both(mix, function(t) summarise(filter(group_by(t, f, s, .drop = FALSE), v == 2L), .groups = "drop"))
  expect_dplyr_both(mix, function(t) summarise(group_by(t, f, s, .drop = FALSE), .groups = "drop"))
  # slice(.preserve = TRUE) of a .drop = TRUE grouping: nothing is rebuilt
  expect_dplyr_both(mix, function(t) summarise(slice(group_by(t, f, s), 0L, .preserve = TRUE), .groups = "drop"))
})

test_that("a CPU route over fixed keys gives the keys dplyr's attributes", {
  skip_if_no_gpu()
  # (paste(collapse =) has no native form: the whole call runs in dplyr)
  expect_dplyr_both(c21_mix(), function(t) {
    summarise(filter(group_by(t, f, s, .drop = FALSE), v == 2L), p = paste(v, collapse = "-"), .groups = "drop")
  })
  expect_dplyr_both(c21_mix(), function(t) {
    summarise(slice(group_by(t, f, s), 0L, .preserve = TRUE), p = paste(v, collapse = "-"), .groups = "drop")
  })
})
