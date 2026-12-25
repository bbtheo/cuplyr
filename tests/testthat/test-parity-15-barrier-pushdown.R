# A lazy plan's filter() moves below arrange() and rename(), and below a
# grouped summarise() and a grouped window mutate() when it reads only their
# key columns. It stays after distinct() (by decision: no gain measured, a loss
# when the filter keeps everything). The results must stay dplyr's; the plan
# text shows the filter below the step; the traps where the two orders differ
# keep the filter above. `barrier_filter_pushdown(FALSE)` (internal) gives the
# plans without the change.

# (dplyr is not attached under load_all(): the helpers the pipelines call)
for (p15_fn in c("first", "nth", "lag", "lead", "min_rank", "row_number", "desc", "if_any", "if_all",
                 "cur_group_id", "n", "count", "add_count", "rename_with", "relocate")) {
  assign(p15_fn, getExportedValue("dplyr", p15_fn))
}

df15 <- tibble::tibble(
  g = c(1L, 1L, 2L, 2L, 3L, NA, 3L, 1L, 2L, NA),
  h = c("a", "b", "a", "b", "a", "b", NA, "a", "c", "a"),
  f = factor(c("u", "v", "u", "w", "v", "u", "w", NA, "u", "v"), levels = c("u", "v", "w", "z")),
  x = c(5, 3, NA, 1, 3, 2, 0, -1, 5, 2),
  y = 1:10,
  dt = as.Date("2020-01-01") + c(0L, 1L, 2L, 3L, 4L, 5L, 6L, NA, 1L, 3L)
)

# The plan text of a lazy table, one trimmed line per element. show_query()
# prints from the source up, so a step printed earlier runs earlier.
p15_lines <- function(p) trimws(utils::capture.output(show_query(p)))

# Index of the first line starting with `prefix` (start = TRUE) or holding
# `text` (start = FALSE), NA when there is none.
p15_at <- function(lines, text, start = FALSE) {
  hit <- if (start) startsWith(lines, text) else grepl(text, lines, fixed = TRUE)
  which(hit)[1L]
}

# The first filter line starting with `filter_prefix` runs before (`below`) or
# after the first line holding `step_text`.
expect_filter_order <- function(p, filter_prefix, step_text, below) {
  lines <- p15_lines(p)
  text <- paste(lines, collapse = "\n")
  filter_at <- p15_at(lines, filter_prefix, start = TRUE)
  step_at <- p15_at(lines, step_text)
  expect_false(is.na(filter_at), info = paste0("no line starting with ", filter_prefix, " in:\n", text))
  expect_false(is.na(step_at), info = paste0("no line holding ", step_text, " in:\n", text))
  if (!is.na(filter_at) && !is.na(step_at)) {
    expect_true(if (below) filter_at < step_at else filter_at > step_at,
                info = paste0(filter_prefix, " and ", step_text, ":\n", text))
  }
}

expect_filter_below <- function(p, filter_prefix, step_text) {
  expect_filter_order(p, filter_prefix, step_text, below = TRUE)
}

expect_filter_above <- function(p, filter_prefix, step_text) {
  expect_filter_order(p, filter_prefix, step_text, below = FALSE)
}

# `code` with the barrier pushdown switched off.
with_barrier_pushdown_off <- function(code) {
  old <- barrier_filter_pushdown(FALSE)
  on.exit(barrier_filter_pushdown(old), add = TRUE)
  force(code)
}

lazy15 <- function(df = df15) tbl_gpu(df, lazy = TRUE)

# `pipe` gives dplyr's rows on a lazy table, and both sides warn with `text`.
expect_same_warning <- function(df, pipe, text) {
  want <- value_and_warnings(pipe(df))
  got <- value_and_warnings(collect(pipe(lazy15(df))))
  expect_equal(tibble::as_tibble(got$value), tibble::as_tibble(want$value))
  expect_true(any(grepl(text, want$warnings)))
  expect_true(any(grepl(text, got$warnings)), info = paste(got$warnings, collapse = "; "))
}

# -----------------------------------------------------------------------------
# The switch
# -----------------------------------------------------------------------------

test_that("barrier_filter_pushdown() reads and sets the switch, and FALSE keeps every filter where it is written", {
  skip_if_no_gpu()
  expect_true(barrier_filter_pushdown())
  old <- barrier_filter_pushdown(FALSE)
  expect_true(old)
  expect_false(barrier_filter_pushdown())
  expect_true(isFALSE(barrier_filter_pushdown(TRUE)))
  expect_true(barrier_filter_pushdown())

  p <- lazy15() |> arrange(x) |> filter(y > 2L)
  expect_filter_below(p, "filter(", "arrange(")
  with_barrier_pushdown_off(expect_filter_above(p, "filter(", "arrange("))
  s <- lazy15() |> group_by(g) |> summarise(m = mean(x)) |> filter(g > 1L)
  expect_filter_below(s, "filter(", "summarise(")
  with_barrier_pushdown_off(expect_filter_above(s, "filter(", "summarise("))
})

# -----------------------------------------------------------------------------
# arrange()
# -----------------------------------------------------------------------------

test_that("a filter after arrange() runs before the sort and keeps dplyr's rows and order", {
  skip_if_no_gpu()
  pipes <- list(
    function(d) d |> arrange(x) |> filter(y > 2L),
    function(d) d |> arrange(desc(h), x) |> filter(h != "a" | is.na(x)),
    function(d) d |> arrange(x, dt) |> filter(!is.na(g), y %% 2L == 0L),
    function(d) d |> arrange(f) |> filter(f %in% c("u", "w")),
    function(d) d |> arrange(x) |> mutate(z = y * 2L) |> filter(y > 3L),
    function(d) d |> arrange(x) |> mutate(z = y * 2) |> filter(y > 3L),
    function(d) d |> arrange(desc(x)) |> filter(y > 2L) |> head(3L),
    function(d) d |> filter(y > 1L) |> arrange(x) |> filter(g != 2L) |> select(g, x)
  )
  oracle_lazy_each(df15, pipes)
  expect_filter_below(lazy15() |> arrange(x) |> filter(y > 2L), "filter(", "arrange(")
  expect_filter_below(lazy15() |> arrange(x) |> mutate(z = y * 2) |> filter(y > 3L), "filter(", "arrange(")
  # (an integer product is checked for overflow on every row dplyr's mutate()
  # sees: the filter stays above that mutate, so it never reaches the sort)
  expect_filter_above(lazy15() |> arrange(x) |> mutate(z = y * 2L) |> filter(y > 3L), "filter(", "mutate(z")
  expect_filter_below(lazy15() |> arrange(desc(h), x) |> filter(h != "a" | is.na(x)), "filter(", "arrange(")
})

test_that("arrange(.by_group = TRUE) on a grouped table: the filter runs first, groups kept", {
  skip_if_no_gpu()
  pipe <- function(d) d |> group_by(g) |> arrange(x, .by_group = TRUE) |> filter(y %% 2L == 0L)
  expect_same_as_dplyr_lazy(df15, pipe)
  expect_filter_below(pipe(lazy15()), "filter(", "arrange(")
  pipe2 <- function(d) d |> group_by(h) |> arrange(desc(y), .by_group = TRUE) |> filter(x > 1)
  expect_same_as_dplyr_lazy(df15, pipe2)
})

test_that("predicates that depend on row order or position stay after arrange()", {
  skip_if_no_gpu()
  pipes <- list(
    function(d) d |> arrange(x) |> filter(row_number() <= 3L),
    function(d) d |> arrange(x) |> filter(cumsum(y) < 20L),
    function(d) d |> arrange(desc(x)) |> filter(lag(y, default = 0L) < 4L),
    function(d) d |> arrange(x) |> filter(x > mean(x, na.rm = TRUE)),
    function(d) d |> group_by(g) |> arrange(x) |> filter(y == first(y)),
    function(d) d |> group_by(g) |> arrange(desc(x)) |> filter(y == nth(y, 2L)),
    function(d) d |> group_by(g) |> arrange(x) |> filter(n() > 2L),
    function(d) d |> group_by(h) |> arrange(y) |> filter(lead(x) > x)
  )
  oracle_lazy_each(df15, pipes)
  # the window step that computes the position stays above the sort
  l <- p15_lines(lazy15() |> arrange(x) |> filter(row_number() <= 3L))
  expect_true(p15_at(l, "arrange(") < p15_at(l, "row_number()"), info = paste(l, collapse = "\n"))
  l <- p15_lines(lazy15() |> group_by(g) |> arrange(x) |> filter(n() > 2L))
  expect_true(p15_at(l, "arrange(") < p15_at(l, "n()"), info = paste(l, collapse = "\n"))
})

test_that("an integer-overflow predicate moved below arrange() still warns as dplyr does", {
  skip_if_no_gpu()
  pipe <- function(d) d |> arrange(x) |> filter(y * 1000000000L > 0L)
  expect_same_warning(df15, pipe, "integer overflow")
})

test_that("arrange() then filter() on zero rows", {
  skip_if_no_gpu()
  empty <- df15[0, ]
  expect_same_as_dplyr_lazy(empty, function(d) d |> arrange(x) |> filter(y > 2L))
  expect_same_as_dplyr_lazy(empty, function(d) d |> group_by(g) |> summarise(m = mean(x)) |> filter(g > 1L))
  expect_same_as_dplyr_lazy(empty, function(d) d |> distinct(g, h) |> filter(h == "a"))
})

# -----------------------------------------------------------------------------
# rename()
# -----------------------------------------------------------------------------

test_that("a filter after rename() reads the old names below it", {
  skip_if_no_gpu()
  pipes <- list(
    function(d) d |> rename(z = x) |> filter(z > 2),
    function(d) d |> rename(z = x) |> filter(.data$z > 2),
    function(d) d |> rename(z = x, w = y) |> filter(if_any(c(z, w), ~ .x > 4)),
    function(d) d |> rename(z = x) |> filter(if_all(c(z, y), \(v) v > 0)),
    function(d) d |> rename(ff = f) |> filter(ff == "u"),
    function(d) d |> rename(day = dt) |> filter(day >= as.Date("2020-01-03"))
  )
  oracle_lazy_each(df15, pipes)
  p <- lazy15() |> rename(z = x) |> filter(z > 2)
  expect_filter_below(p, "filter(x", "rename(")
  expect_filter_below(lazy15() |> rename(z = x) |> filter(.data$z > 2), "filter(x", "rename(")
})

test_that("rename() that swaps two names maps each predicate column back to its source", {
  skip_if_no_gpu()
  # (x and y trade names: the new x holds the integers, the new y the doubles)
  pipe <- function(d) d |> rename(x = y, y = x) |> filter(x > 3L, y > 0)
  expect_same_as_dplyr_lazy(df15, pipe)
  pipe2 <- function(d) d |> rename(x = y, y = x) |> filter(x %% 2L == 0L | is.na(y))
  expect_same_as_dplyr_lazy(df15, pipe2)
  expect_filter_below(pipe(lazy15()), "filter(", "rename(")
})

test_that("a renamed group key: the grouped filter crosses the rename", {
  skip_if_no_gpu()
  pipe <- function(d) d |> group_by(g) |> rename(k = g) |> filter(k > 1L)
  expect_same_as_dplyr_lazy(df15, pipe)
  expect_filter_below(pipe(lazy15()), "filter(g", "rename(")
  pipe2 <- function(d) d |> rename(k = g) |> group_by(k) |> summarise(s = sum(x, na.rm = TRUE)) |> filter(k >= 2L)
  expect_same_as_dplyr_lazy(df15, pipe2)
  l <- p15_lines(pipe2(lazy15()))
  expect_true(p15_at(l, "filter(g", start = TRUE) < p15_at(l, "rename("), info = paste(l, collapse = "\n"))
})

test_that("rename_with(), a renaming select() and relocate() take the same route", {
  skip_if_no_gpu()
  pipes <- list(
    function(d) d |> rename_with(toupper, c(x, y)) |> filter(X > 2, Y < 8L),
    function(d) d |> select(z = x, y, g) |> filter(z > 2),
    function(d) d |> relocate(z = x, .after = y) |> filter(z > 0)
  )
  oracle_lazy_each(df15, pipes)
  for (pipe in pipes) expect_filter_below(pipe(lazy15()), "filter(x", "rename(")
})

# -----------------------------------------------------------------------------
# summarise()
# -----------------------------------------------------------------------------

test_that("a filter on the group keys runs before a grouped summarise()", {
  skip_if_no_gpu()
  pipes <- list(
    function(d) d |> group_by(g) |> summarise(m = mean(x), n = n()) |> filter(g > 1L),
    function(d) d |> group_by(g) |> summarise(m = mean(x), n = n()) |> filter(is.na(g)),
    function(d) d |> group_by(g) |> summarise(m = mean(x), n = n()) |> filter(g != 2L),
    function(d) d |> group_by(h) |> summarise(s = sum(x, na.rm = TRUE)) |> filter(h %in% c("a", NA)),
    function(d) d |> group_by(f) |> summarise(n = n()) |> filter(f != "u"),
    function(d) d |> group_by(dt) |> summarise(n = n()) |> filter(dt > as.Date("2020-01-03")),
    function(d) d |> count(g, h) |> filter(h == "a"),
    function(d) d |> filter(y > 1L) |> group_by(g) |> summarise(m = mean(x)) |> filter(g < 3L) |> arrange(desc(m))
  )
  oracle_lazy_each(df15, pipes)
  for (pipe in pipes[c(1L, 4L, 5L, 7L)]) expect_filter_below(pipe(lazy15()), "filter(", "summarise(")
})

test_that(".groups and .by: the result's groups and row order are dplyr's", {
  skip_if_no_gpu()
  pipes <- list(
    function(d) d |> group_by(g, h) |> summarise(m = mean(x), .groups = "keep") |> filter(h == "a"),
    function(d) d |> group_by(g, h) |> summarise(m = mean(x)) |> filter(g >= 2L, h != "b"),
    function(d) d |> group_by(g, h) |> summarise(m = mean(x), .groups = "drop") |> filter(g == 1L),
    function(d) d |> summarise(m = mean(x), .by = c(h, g)) |> filter(g == 1L | is.na(g)),
    function(d) d |> summarise(n = n(), .by = f) |> filter(!is.na(f))
  )
  oracle_lazy_each(df15, pipes)
  expect_filter_below(pipes[[1]](lazy15()), "filter(", "summarise(")
  expect_filter_below(pipes[[4]](lazy15()), "filter(", "summarise(")
})

test_that("only the key predicates of a mixed filter cross the summarise()", {
  skip_if_no_gpu()
  pipe <- function(d) d |> group_by(g) |> summarise(m = mean(x), n = n()) |> filter(g > 1L, m > 2)
  expect_same_as_dplyr_lazy(df15, pipe)
  expect_filter_below(pipe(lazy15()), "filter(g", "summarise(")
  expect_filter_above(pipe(lazy15()), "filter(m", "summarise(")
  # one predicate reading a key and an aggregate stays whole
  pipe2 <- function(d) d |> group_by(g) |> summarise(m = mean(x)) |> filter(g > 2L | m > 4)
  expect_same_as_dplyr_lazy(df15, pipe2)
  expect_filter_above(pipe2(lazy15()), "filter(", "summarise(")
})

test_that("an ungrouped summarise() keeps the filter after it", {
  skip_if_no_gpu()
  pipes <- list(
    function(d) d |> summarise(n = n(), s = sum(x, na.rm = TRUE)) |> filter(FALSE),
    function(d) d |> summarise(n = n()) |> filter(n > 3L)
  )
  oracle_lazy_each(df15, pipes)
  expect_filter_above(pipes[[1]](lazy15()), "filter(", "summarise(")
  # grouped, a constant predicate keeps or drops every group either way
  expect_same_as_dplyr_lazy(df15, function(d) d |> group_by(g) |> summarise(n = n()) |> filter(FALSE))
  expect_same_as_dplyr_lazy(df15, function(d) d |> group_by(g) |> summarise(n = n()) |> filter(TRUE))
})

test_that("a key the summarise() recomputes is not a key for the filter", {
  skip_if_no_gpu()
  pipes <- list(
    function(d) d |> group_by(g, h) |> summarise(h = first(x)) |> filter(h > 2),
    function(d) d |> group_by(r = y %% 2L) |> summarise(g = max(g, na.rm = TRUE)) |> filter(g > 1L)
  )
  oracle_lazy_each(df15, pipes)
})

test_that("factor keys with .drop = FALSE keep dplyr's empty groups", {
  skip_if_no_gpu()
  pipes <- list(
    function(d) d |> group_by(f, .drop = FALSE) |> summarise(n = n()) |> filter(f != "u"),
    function(d) d |> group_by(f, .drop = FALSE) |> summarise(n = n()) |> filter(f %in% c("u", "z")),
    function(d) d |> group_by(f, h, .drop = FALSE) |> summarise(n = n(), .groups = "drop") |> filter(f == "z" | h == "a")
  )
  oracle_lazy_each(df15, pipes)
})

test_that("summaries around the reducers, temp columns and cur_group_id() stay dplyr's", {
  skip_if_no_gpu()
  pipes <- list(
    function(d) d |> group_by(g) |> summarise(s = sum(x, na.rm = TRUE), r = s / n()) |> filter(g > 1L),
    function(d) d |> group_by(g) |> summarise(m = mean(x * 2, na.rm = TRUE)) |> filter(g > 1L),
    function(d) d |> group_by(g) |> summarise(id = cur_group_id(), m = mean(x)) |> filter(g > 1L),
    function(d) d |> group_by(g) |> summarise(m = mean(x)) |> filter(runif(n()) < 2),
    function(d) d |> group_by(g) |> summarise(m = mean(x)) |> filter(runif(n()) > 2)
  )
  oracle_lazy_each(df15, pipes)
  expect_filter_below(pipes[[1]](lazy15()), "filter(", "summarise(")
  expect_filter_below(pipes[[2]](lazy15()), "filter(g", "summarise(")
})

test_that("a double key is never filtered before the summarise(): 0 and -0 share a group", {
  skip_if_no_gpu()
  dk <- tibble::tibble(k = c(0, -0, NA, NaN, 1, 1), v = c(1L, 2L, 3L, 4L, 5L, 6L), w = c(1, 2, 3, 4, 5, 6))
  pipes <- list(
    function(d) d |> group_by(k) |> summarise(s = sum(w)) |> filter(1 / k > 0),
    function(d) d |> group_by(k) |> summarise(s = sum(w)) |> filter(is.nan(k)),
    function(d) d |> group_by(k) |> summarise(s = sum(w), n = n()) |> filter(is.na(k)),
    function(d) d |> group_by(k) |> mutate(s = sum(w)) |> filter(1 / k > 0),
    function(d) d |> distinct(k, .keep_all = TRUE) |> filter(1 / k > 0),
    function(d) d |> distinct(k) |> filter(is.nan(k))
  )
  oracle_lazy_each(dk, pipes)
  # -0 first: distinct() keeps the -0 row, whose 1/k is -Inf
  dk2 <- tibble::tibble(k = c(-0, 0, 1), v = 1:3)
  expect_same_as_dplyr_lazy(dk2, function(d) d |> distinct(k, .keep_all = TRUE) |> filter(1 / k > 0))
  expect_same_as_dplyr_lazy(dk2, function(d) d |> group_by(k) |> summarise(s = sum(v)) |> filter(1 / k > 0))
})

test_that("min()/max() that warn for a dropped group still warn", {
  skip_if_no_gpu()
  dw <- tibble::tibble(g = c(1L, 1L, 2L, 2L, 3L), x = c(1, 2, NA, NA, 5))
  for (pipe in list(
    function(d) d |> group_by(g) |> summarise(m = min(x, na.rm = TRUE)) |> filter(g != 2L),
    function(d) d |> group_by(g) |> mutate(m = max(x, na.rm = TRUE)) |> filter(g != 2L)
  )) {
    expect_same_warning(dw, pipe, "no non-missing arguments")
  }
})

test_that("an integer-overflow key predicate keeps dplyr's rows and warning", {
  skip_if_no_gpu()
  pipe <- function(d) d |> group_by(g) |> summarise(m = mean(x)) |> filter(g * 1500000000L > 0L)
  expect_same_warning(df15, pipe, "integer overflow")
})

# -----------------------------------------------------------------------------
# Window steps (grouped mutate() with a window function)
# -----------------------------------------------------------------------------

test_that("a key filter after a grouped window mutate() runs before the window", {
  skip_if_no_gpu()
  pipes <- list(
    function(d) d |> group_by(g) |> mutate(c = cumsum(x)) |> filter(g > 1L),
    function(d) d |> mutate(c = cumsum(x), .by = g) |> filter(g > 1L),
    function(d) d |> group_by(g) |> mutate(l = lag(y, order_by = x)) |> filter(g %in% c(1L, 3L)),
    function(d) d |> group_by(h) |> mutate(r = min_rank(x)) |> filter(h == "a"),
    function(d) d |> group_by(f) |> mutate(s = mean(x, na.rm = TRUE)) |> filter(f == "u"),
    function(d) d |> add_count(g) |> filter(g >= 2L),
    function(d) d |> group_by(g) |> filter(y > mean(y)) |> filter(g != 1L)
  )
  oracle_lazy_each(df15, pipes)
  expect_filter_below(pipes[[1]](lazy15()), "filter(g", "cumsum(x)")
  expect_filter_below(pipes[[2]](lazy15()), "filter(g", "cumsum(x)")
  expect_filter_below(pipes[[3]](lazy15()), "filter(g", "lag(")
  expect_filter_below(pipes[[4]](lazy15()), "filter(h", "min_rank(")
  expect_filter_below(pipes[[6]](lazy15()), "filter(g", "n()")
  expect_filter_below(pipes[[7]](lazy15()), "filter(g", "mean(y)")
})

test_that("ungrouped windows and predicates on window outputs keep the filter after the window", {
  skip_if_no_gpu()
  pipes <- list(
    function(d) d |> mutate(r = row_number(), c = cumsum(y)) |> filter(g > 1L),
    function(d) d |> group_by(g) |> mutate(c = cumsum(x)) |> filter(c > 3),
    function(d) d |> group_by(g) |> mutate(c = cumsum(x)) |> filter(g > 1L, c > 3),
    function(d) d |> group_by(g) |> mutate(id = cur_group_id()) |> filter(g > 1L)
  )
  oracle_lazy_each(df15, pipes)
  expect_filter_above(pipes[[1]](lazy15()), "filter(g", "row_number()")
  expect_filter_above(pipes[[2]](lazy15()), "filter(c", "cumsum(x)")
  expect_filter_below(pipes[[3]](lazy15()), "filter(g", "cumsum(x)")
  expect_filter_above(pipes[[3]](lazy15()), "filter(c", "cumsum(x)")
})

test_that("an integer cumsum() that overflows in a dropped group still warns", {
  skip_if_no_gpu()
  dw <- tibble::tibble(g = c(1L, 1L, 2L, 2L, 3L), big = c(1L, 1L, 2000000000L, 2000000000L, 1L))
  pipe <- function(d) d |> group_by(g) |> mutate(c = cumsum(big)) |> filter(g != 2L)
  expect_same_warning(dw, pipe, "integer overflow")
})

# -----------------------------------------------------------------------------
# distinct()
# -----------------------------------------------------------------------------

# A filter is not moved before distinct(), not even one on the distinct
# columns: measured, it gained nothing and cost time when it kept every row.
test_that("a filter on the distinct columns stays after distinct()", {
  skip_if_no_gpu()
  pipes <- list(
    function(d) d |> distinct(g, h) |> filter(g > 1L),
    function(d) d |> distinct(h) |> filter(is.na(h) | h == "b"),
    function(d) d |> distinct(g, .keep_all = TRUE) |> filter(g != 1L),
    function(d) d |> distinct(f, dt, .keep_all = TRUE) |> filter(f == "u"),
    function(d) d |> group_by(g) |> distinct(h) |> filter(g > 1L),
    function(d) d |> group_by(g) |> distinct(h) |> filter(h == "a"),
    function(d) d |> distinct(z = y %% 3L) |> filter(z == 1L),
    function(d) d |> distinct() |> filter(g > 1L)
  )
  oracle_lazy_each(df15, pipes)
  # a key predicate, with and without .keep_all = TRUE, a grouped distinct()
  # (on the group key and on the distinct column) and distinct() of every column
  for (pipe in pipes) expect_filter_above(pipe(lazy15()), "filter(", "distinct(")
})

test_that("distinct(.keep_all = TRUE): a predicate on another column stays after it", {
  skip_if_no_gpu()
  dd <- tibble::tibble(k = c(1L, 1L, 2L, 2L), v = c(1, 2, 3, 4), s = c("p", "q", "p", "q"))
  pipes <- list(
    function(d) d |> distinct(k, .keep_all = TRUE) |> filter(v == 2),
    function(d) d |> distinct(k, .keep_all = TRUE) |> filter(s == "q"),
    function(d) d |> distinct(k, .keep_all = TRUE) |> filter(k == 2L, s == "q")
  )
  oracle_lazy_each(dd, pipes)
  expect_filter_above(pipes[[1]](lazy15(dd)), "filter(", "distinct(")
  expect_filter_above(pipes[[2]](lazy15(dd)), "filter(", "distinct(")
})

# -----------------------------------------------------------------------------
# Chains, and the parquet reader
# -----------------------------------------------------------------------------

test_that("a filter crosses several steps in a row", {
  skip_if_no_gpu()
  pipe <- function(d) {
    d |> rename(k = g) |> arrange(x) |> group_by(k) |> summarise(m = mean(x), n = n()) |>
      arrange(desc(m)) |> filter(k != 2L)
  }
  expect_same_as_dplyr_lazy(df15, pipe)
  l <- p15_lines(pipe(lazy15()))
  first_step <- min(p15_at(l, "rename("), p15_at(l, "arrange("), na.rm = TRUE)
  expect_true(p15_at(l, "filter(g", start = TRUE) < first_step, info = paste(l, collapse = "\n"))
})

test_that("a filter that crosses arrange() or summarise() reaches the parquet reader", {
  skip_if_no_gpu()
  df <- tibble::tibble(
    id = 1:2000,
    g = rep(1:20, each = 100L),
    x = as.double((seq_len(2000L) * 7919L) %% 2000L)
  )
  path <- pq_write(df, row_group_size = 200L)
  scan <- read_parquet_gpu(path, lazy = TRUE)

  withr::with_options(list(cuplyr.parquet_pushdown = TRUE), {
    r <- pq_run(scan |> arrange(x) |> filter(id <= 150L))
    expect_gt(length(r$read$predicates), 0L)
    expect_lt(r$read$row_groups_after_stats, r$read$row_groups_total)
    expect_equal(tibble::as_tibble(r$result), df |> arrange(x) |> filter(id <= 150L))

    r2 <- pq_run(scan |> group_by(g) |> summarise(m = mean(x), n = n()) |> filter(g == 3L))
    expect_gt(length(r2$read$predicates), 0L)
    expect_lt(r2$read$row_groups_after_stats, r2$read$row_groups_total)
    expect_equal(tibble::as_tibble(r2$result), df |> group_by(g) |> summarise(m = mean(x), n = n()) |> filter(g == 3L))
  })

  expect_parquet_same_as_dplyr(df, function(d) d |> arrange(x) |> filter(id <= 150L), row_group_size = 200L)
  expect_parquet_same_as_dplyr(
    df, function(d) d |> group_by(g) |> summarise(m = mean(x), n = n()) |> filter(g == 3L),
    row_group_size = 200L
  )
  expect_parquet_same_as_dplyr(df, function(d) d |> distinct(g) |> filter(g > 18L), row_group_size = 200L)
})

test_that("eager tables are unchanged: each verb runs where it is written", {
  skip_if_no_gpu()
  for (pipe in list(
    function(d) d |> arrange(x) |> filter(y > 2L),
    function(d) d |> group_by(g) |> summarise(m = mean(x)) |> filter(g > 1L),
    function(d) d |> distinct(g, .keep_all = TRUE) |> filter(g != 1L)
  )) {
    expect_same_as_dplyr(df15, pipe)
  }
})

# -----------------------------------------------------------------------------
# Guards: every predicate of one filter() sees the same rows
# -----------------------------------------------------------------------------

test_that("a key predicate stays with a sibling that warns by its rows (summarise)", {
  skip_if_no_gpu()
  a <- tibble::tibble(g = c(1L, 1L, 2L), x = c(1, 2, 3))
  pipe <- function(d) d |> group_by(g) |> summarise(n = n()) |> filter(g > 1L, n * 1500000000L > 0L)
  expect_same_warning(a, pipe, "integer overflow")
})

test_that("a filter split over a mutate keeps a sibling that warns by its rows", {
  skip_if_no_gpu()
  b <- tibble::tibble(x = c(1, 2), y = c(2000000000L, 1L))
  pipe <- function(d) d |> mutate(z = abs(y)) |> filter(x > 1, z * 2L > 0L)
  expect_same_warning(b, pipe, "integer overflow")
})

test_that("quantile() over a group with NA errors even when the filter drops that group", {
  skip_if_no_gpu()
  q <- tibble::tibble(g = c(1L, 2L, 2L), x = c(1, NA, 3))
  pipe <- function(d) d |> group_by(g) |> summarise(q = quantile(x, 0.5)) |> filter(g != 2L)
  expect_error(pipe(q), "missing values")
  expect_error(collect(pipe(tbl_gpu(q, lazy = TRUE))), "missing values")
})
