# F88: what a reason may say about `[`, the call heads counted as GPU-handled,
# cur_group_id() in summarise() and the counting verbs.
#
# - Vector `[` (and `{`, `:`) is not something cuplyr runs on the GPU, so a
#   reason must not say "`[()` runs on the GPU, but not in this form here".
# - Every head in `fallback_syntax_heads` (the call heads
#   `fallback_has_gpu_handler()` counts as GPU-handled without an engine op)
#   really runs on the GPU in some verb.
# - When summarise()'s native cur_group_id() path declines, the notice says why
#   it declined, not "only as a whole expression".
# - A plan break or CPU fallback raised inside count()/tally()/add_count()/
#   add_tally() reports that verb and the user's `wt` expression.

# Tests see the package namespace; bind the dplyr functions these pipelines
# call bare, as library(dplyr) would.
for (.f88f in c("first", "cur_group_id", "cur_group", "cur_group_rows", "cur_column",
                "c_across", "pick", "desc", "n", "across", "starts_with")) {
  if (!exists(.f88f, mode = "function")) assign(.f88f, getExportedValue("dplyr", .f88f))
}
rm(.f88f)

f88f_pending <- function(t) filter(t, x > 1) |> mutate(w = x + 1)

test_that("F88 B12: `[` inside mutate/filter/summarise is said to have no GPU implementation", {
  skip_if_no_gpu()
  cases <- list(
    list(f = function(t) mutate(t, d = x - x[1]), expr = "x - x[1]"),
    list(f = function(t) group_by(t, g) |> mutate(d = x - x[1]), expr = "x - x[1]"),
    list(f = function(t) group_by(t, g) |> summarise(s = sum(x[y > 3])), expr = "sum(x[y > 3])"),
    list(f = function(t) filter(t, x > x[1]), expr = "x > x[1]")
  )
  for (cs in cases) {
    f88_expect_blamed(cs$f, cs$expr, "`[()` has no GPU implementation", not = "runs on the GPU")
  }
  # control: first(x) is the native way to write it
  f88_expect_native(function(t) mutate(t, d = x - first(x)))
})

test_that("F88 B12: `[`, `{` and `:` do not count as GPU-handled heads", {
  skip_if_no_gpu()
  for (h in c("[", "{", ":")) {
    expect_false(fallback_has_gpu_handler(h), info = h)
  }
  f <- function(t) mutate(t, d = {x + 1})
  for (lazy in c(FALSE, TRUE)) {
    got <- run_notices(f, lazy = lazy)
    expect_equal(f88_flat(got$value), f88_flat(f(f88_xyg)))
    for (cpu in got$cpu) {
      expect_no_match(cpu$reason, "`{()` runs on the GPU", fixed = TRUE)
    }
  }
})

test_that("F88: every head in fallback_syntax_heads runs on the GPU in some verb", {
  skip_if_no_gpu()
  # One native pipeline per head: a sort, pronoun, selection or context role,
  # or a rewrite some verb runs on the GPU. Each names the head itself.
  uses <- list(
    desc = function(t) arrange(t, desc(x)),
    `$` = function(t) mutate(t, z = .data$x + 1),
    `[[` = function(t) mutate(t, z = .data[["x"]] + 1),
    `(` = function(t) mutate(t, z = (x + 1) * 2),
    `~` = function(t) mutate(t, across(x, ~ .x + 1)),
    `function` = function(t) mutate(t, across(x, function(v) v + 1)),
    c = function(t) filter(t, x %in% c(1, 2)),
    c_across = function(t) rowwise(t) |> mutate(s = sum(c_across(x:y))),
    across = function(t) summarise(t, across(c(x, y), mean)),
    if_any = function(t) filter(t, if_any(c(x, y), ~ .x > 5)),
    if_all = function(t) filter(t, if_all(c(x, y), ~ .x > 2)),
    pick = function(t) arrange(t, pick(y)),
    where = function(t) summarise(t, across(where(is.numeric), mean)),
    everything = function(t) select(t, x, y) |> summarise(across(everything(), mean)),
    all_of = function(t) summarise(t, across(all_of(c("x", "y")), mean)),
    any_of = function(t) summarise(t, across(any_of(c("x", "q")), mean)),
    contains = function(t) summarise(t, across(contains("x"), mean)),
    matches = function(t) summarise(t, across(matches("^x"), mean)),
    num_range = function(t) mutate(t, x1 = x, x2 = y) |> summarise(across(num_range("x", 1:2), mean)),
    last_col = function(t) summarise(t, across(last_col(1), mean)),
    cur_group_id = function(t) group_by(t, g) |> mutate(id = cur_group_id()),
    cur_group = function(t) group_by(t, g) |> mutate(k = cur_group()$g),
    cur_group_rows = function(t) group_by(t, g) |> summarise(k = length(cur_group_rows())),
    cur_column = function(t) mutate(t, across(c(x, y), ~ .x + nchar(cur_column()))),
    n = function(t) group_by(t, g) |> summarise(k = n()),
    range = function(t) reframe(t, r = range(x))
  )
  heads <- fallback_syntax_heads
  expect_true(length(heads) > 0L)
  # every head counted as GPU-handled has a proof
  expect_length(setdiff(heads, names(uses)), 0L)
  for (h in intersect(heads, names(uses))) {
    expect_true(h %in% all.names(body(uses[[h]])), info = h)
    f88_expect_native(uses[[h]])
  }
})

test_that("F88 B13: a declined cur_group_id() summarise() says why, not 'whole expression'", {
  skip_if_no_gpu()
  dfid <- tibble::tibble(id = 1:6, x = c(1, 2, 3, 4, 5, 6), g = c("a", "a", "b", "b", "c", "c"))
  gs <- function(t) group_by(t, g)
  cases <- list(
    # an unnamed dot beside the id takes its names from dplyr
    list(f = function(t) summarise(gs(t), id = cur_group_id(), across(c(x, y), mean)),
         dots = c("cur_group_id()", "across(c(x, y), mean)"), pattern = "unnamed"),
    list(f = function(t) summarise(gs(t), id = cur_group_id(), mean(x)),
         dots = c("cur_group_id()", "mean(x)"), pattern = "unnamed"),
    # an unnamed id dot
    list(f = function(t) summarise(gs(t), cur_group_id(), m = mean(x)),
         dots = c("cur_group_id()", "mean(x)"), pattern = "unnamed"),
    # `id` is already a column of the input
    list(df = dfid, f = function(t) summarise(gs(t), id = cur_group_id(), m = mean(x)),
         dots = c("cur_group_id()", "mean(x)"), pattern = "`id`.*column|column.*`id`"),
    # the id takes a grouping column's name
    list(f = function(t) summarise(gs(t), g = cur_group_id(), m = mean(x)),
         dots = c("cur_group_id()", "mean(x)"), pattern = "`g`"),
    # a later dot reads `id`
    list(f = function(t) summarise(gs(t), id = cur_group_id(), m = mean(x) + id),
         dots = c("cur_group_id()", "mean(x) + id"), pattern = "`id`.*read|read.*`id`"),
    # a name used twice
    list(f = function(t) summarise(gs(t), id = cur_group_id(), m = mean(x), m = max(x)),
         dots = c("cur_group_id()", "mean(x)", "max(x)"), pattern = "`m`"),
    # ungrouped with nothing else to summarise
    list(f = function(t) summarise(t, id = cur_group_id()),
         dots = "cur_group_id()", pattern = "ungrouped|no group|without group")
  )
  for (k in seq_along(cases)) {
    cs <- cases[[k]]
    for (lazy in c(FALSE, TRUE)) {
      cpu <- f88_expect_blamed(cs$f, cs$dots, NULL, not = "whole expression",
                               df = cs$df %||% f88_xyg, modes = lazy)
      expect_match(cpu$reason, cs$pattern, info = paste("case", k))
    }
  }
  # cur_group_id() inside a larger expression keeps the "whole expression" reason
  f88_expect_blamed(function(t) summarise(gs(t), id = cur_group_id() + 1, m = mean(x)),
                    "cur_group_id() + 1", "only as a whole expression")
  # controls: both native
  f88_expect_native(function(t) summarise(gs(t), id = cur_group_id(), m = mean(x)))
  f88_expect_native(function(t) summarise(gs(t), across(c(x, y), mean)))
})

test_that("F88 N27: a plan break inside count()/tally() reports that verb and the wt expression", {
  skip_if_no_gpu()
  # a double wt expression stays in the plan: no break at all
  f <- function(t) count(f88f_pending(t), g, wt = x * 2)
  got <- run_notices(f, f88_small, lazy = TRUE)
  expect_equal(f88_flat(got$value), f88_flat(f(f88_small)))
  expect_length(got$pb, 0L)
  # an integer wt sums at the verb (the result type depends on the data)
  cases <- list(
    count = function(t) count(f88f_pending(t), g, wt = i * 2L),
    tally = function(t) group_by(f88f_pending(t), g) |> tally(wt = i * 2L)
  )
  for (verb in names(cases)) {
    got <- run_notices(cases[[verb]], f88_small, lazy = TRUE)
    expect_equal(f88_flat(got$value), f88_flat(cases[[verb]](f88_small)))
    expect_length(got$cpu, 0L)
    expect_length(got$pb, 1L)
    pb <- got$pb[[1L]]
    expect_identical(pb$verb, verb)
    expect_identical(pb$expr, "i * 2L")
    expect_true(is.numeric(pb$steps) && pb$steps >= 1)
  }
  # a plan break after a count() call is not relabelled as count()
  got <- run_notices(function(t) summarise(f88f_pending(t), s = sum(i + 1L)), f88_small, lazy = TRUE)
  expect_length(got$pb, 1L)
  expect_identical(got$pb[[1L]]$verb, "summarise")
  expect_identical(got$pb[[1L]]$expr, "sum(i + 1L)")
})

test_that("F88 N27: an add_tally() CPU fallback reports add_tally and the wt expression", {
  skip_if_no_gpu()
  f88_expect_blamed(function(t) group_by(t, g) |> add_tally(wt = qnorm(x / 10)), "qnorm(x / 10)",
                    f88_no_qnorm, verb = "add_tally")
})

test_that("F88 B14: arrange() never blames a selection inside across()/pick()", {
  skip_if_no_gpu()
  df <- tibble::tibble(x = c(3, 1, 2, 3, 1, 2), y = c(2, 3, 4, 5, 6, 7),
                       g = c("a", "a", "b", "b", "c", "c"))
  pipelines <- list(
    function(t) arrange(t, across(x:y, desc)),
    function(t) arrange(t, across(x:y)),
    function(t) arrange(t, across(c(x, y), desc)),
    function(t) arrange(t, across(starts_with("x") | y, desc))
  )
  for (f in pipelines) {
    for (lazy in c(FALSE, TRUE)) {
      got <- run_notices(f, df, lazy)
      expect_equal(f88_flat(got$value), f88_flat(f(df)))
      for (cpu in got$cpu) {
        for (text in c("`:()`", "`c()`", "`starts_with()`", "`|()`", "`desc()` has no GPU")) {
          expect_no_match(cpu$reason, text, fixed = TRUE)
        }
      }
    }
  }
  # control: a selection with `:` is native in arrange()
  f88_expect_native(function(t) arrange(t, pick(x:y)), df)
})

test_that("F88 N33: a cur_group_id() decline names the dot as the user wrote it", {
  skip_if_no_gpu()
  f88_expect_blamed(
    function(t) group_by(t, g) |> summarise(id = cur_group_id(), k = length(cur_group_rows()) + id),
    c("cur_group_id()", "length(cur_group_rows()) + id"), NULL, not = "whole expression"
  )
})

test_that("F88 N32: a dot before the cur_group_id() dot is not said to read it later", {
  skip_if_no_gpu()
  id <- 10
  f <- function(t) group_by(t, g) |> summarise(m = mean(x) + id, id = cur_group_id())
  for (lazy in c(FALSE, TRUE)) {
    got <- run_notices(f, lazy = lazy)
    expect_equal(f88_flat(got$value), f88_flat(f(f88_xyg)))
    for (cpu in got$cpu) {
      expect_no_match(cpu$reason, "later", fixed = TRUE)
      expect_no_match(cpu$reason, "whole expression", fixed = TRUE)
    }
  }
})
