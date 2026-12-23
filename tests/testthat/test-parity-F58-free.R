# F58: an eager verb (and compute() of a lazy plan) frees its intermediates when
# it returns, instead of leaving them to R's garbage collector:
# - right after the call, with the result still referenced, a full gc() releases
#   (almost) nothing more at the allocator;
# - dropping the result and collecting frees everything the call allocated;
# - nothing the user still holds is freed: inputs, lazy sources, self-joins,
#   verbs that hand back their input, results that share input columns.
#
# Measured at the allocator, which is exact under cuplyr's pool. Every
# intermediate is at least one column of 1e6 rows (4 MB or more), so the slack
# only absorbs allocator rounding and small metadata buffers.

use_dplyr("filter", "mutate", "transmute", "summarise", "reframe", "group_by", "ungroup",
          "arrange", "desc", "distinct", "count", "add_count", "slice", "slice_max", "slice_sample",
          "sample_n", "select", "rename", "relocate", "group_trim", "left_join", "inner_join",
          "semi_join", "union", "intersect", "rows_update", "bind_cols", "compute", "pull", "n",
          "cur_group_id")

f58_slack <- 512 * 1024

f58_mem_df <- function(n = 1e6) {
  set.seed(5858)
  data.frame(
    g = sample.int(100L, n, replace = TRUE),
    k = sample.int(1e5L, n, replace = TRUE),
    x = runif(n),
    y = runif(n),
    f = factor(sample(c("a", "b", "c"), n, replace = TRUE), levels = c("a", "b", "c", "d")),
    h = factor(sample(c("u", "v"), n, replace = TRUE), levels = c("u", "v", "w"))
  )
}

f58_mem_dfy <- function() {
  set.seed(5859)
  data.frame(k = 1:1e5, v = runif(1e5))
}

# Runs `f()` and checks what it holds at the allocator once it has returned:
# what a full gc() then releases while the result is alive, and what is left
# after the result is dropped too. Returns the collected result.
f58_expect_freed <- function(f, label) {
  collect_garbage <- function() for (i in 1:2) invisible(gc(full = TRUE))
  gc_gpu()
  before <- gpu_alloc_used_bytes()
  res <- f()
  returned <- gpu_alloc_used_bytes()
  collect_garbage()
  collected <- gpu_alloc_used_bytes()
  out <- tibble::as_tibble(collect(res))
  rm(res)
  collect_garbage()
  dropped <- gpu_alloc_used_bytes()
  expect_lte(returned - collected, f58_slack, label = paste(label, "bytes a gc() still released"))
  expect_lte(dropped - before, f58_slack, label = paste(label, "bytes left after the result"))
  out
}

# One pipeline per case, run on tables (a, b) and on data frames. The tables
# made from them (`bk`, b with a double key; `fh`, a grouped filter) are built
# before the measurement: a temporary the caller makes and drops is the user's.
f58_inputs <- function(a, b) {
  list(a = a, b = b, bk = mutate(b, k = as.numeric(k)),
       fh = group_by(filter(a, x > 0.1), f, h))
}

f58_eager_cases <- list(
  filter = function(t) filter(t$a, x > 0.5),
  filter_2pred = function(t) filter(t$a, x > 0.5, y < 0.5),
  filter_grouped_window = function(t) filter(group_by(t$a, g), x > mean(x)),
  mutate = function(t) mutate(t$a, z = x + y),
  mutate_chained_exprs = function(t) mutate(t$a, z = x + y, w = z * 2),
  mutate_vector_literal = function(t) mutate(t$a, i = seq_len(1e6)),
  mutate_window = function(t) mutate(t$a, z = cumsum(x)),
  mutate_grouped_window = function(t) mutate(group_by(t$a, g), z = x - mean(x)),
  mutate_cur_group_id = function(t) mutate(group_by(t$a, g), id = cur_group_id() * 2L),
  mutate_by_cur_group_id = function(t) mutate(t$a, id = cur_group_id() * 2L, .by = g),
  transmute_cur_group_id = function(t) transmute(group_by(t$a, g), id = cur_group_id() * 2L),
  summarise_grouped = function(t) summarise(group_by(t$a, g), m = mean(x), s = sum(y), n = n()),
  summarise_expr = function(t) summarise(group_by(t$a, g), m = mean(x * y)),
  summarise_by = function(t) summarise(t$a, m = mean(x), .by = g),
  reframe_by_range = function(t) reframe(t$a, r = range(x), .by = g),
  reframe_by_quantile = function(t) {
    reframe(t$a, q = stats::quantile(x, c(0.25, 0.75)), .by = g)
  },
  arrange = function(t) arrange(t$a, g, desc(x)),
  distinct = function(t) distinct(t$a, g, k),
  distinct_computed_key = function(t) distinct(t$a, k2 = k %% 10L),
  count = function(t) count(t$a, g),
  count_computed_key = function(t) count(t$a, gg = g %% 2L),
  add_count_computed_key = function(t) add_count(t$a, gg = g %% 3L),
  slice = function(t) slice(t$a, 1:5e5),
  slice_max_grouped = function(t) slice_max(group_by(t$a, g), x, n = 1),
  group_trim_two_factors = function(t) group_trim(t$fh),
  left_join = function(t) left_join(t$a, t$b, by = "k"),
  left_join_key_cast = function(t) left_join(t$a, t$bk, by = "k"),
  left_join_data_frame = function(t) left_join(t$a, f58_mem_dfy(), by = "k", copy = TRUE),
  inner_join = function(t) inner_join(t$a, t$b, by = "k"),
  semi_join = function(t) semi_join(t$a, t$b, by = "k"),
  bind_rows = function(t) dplyr::bind_rows(t$a, t$a),
  bind_rows_fill = function(t) dplyr::bind_rows(t$a, t$b),
  union = function(t) union(select(t$a, g, k), select(t$a, g, k)),
  union_key_cast = function(t) union(select(t$a, k), select(t$bk, k)),
  intersect = function(t) intersect(select(t$a, g, k), select(t$a, g, k)),
  rows_update = function(t) {
    rows_update(select(t$a, k, x), tibble::tibble(k = 1:10, x = 0), by = "k",
                unmatched = "ignore", copy = TRUE)
  }
)

test_that("eager verbs free their intermediates when they return", {
  skip_if_no_gpu()
  skip_if_insufficient_gpu_memory(2e9)
  df <- f58_mem_df()
  dfy <- f58_mem_dfy()
  a <- tbl_gpu(df, lazy = FALSE)
  b <- tbl_gpu(dfy, lazy = FALSE)
  gpu <- f58_inputs(a, b)
  cpu <- f58_inputs(df, dfy)
  for (name in names(f58_eager_cases)) {
    case <- f58_eager_cases[[name]]
    out <- f58_expect_freed(function() case(gpu), name)
    expect_equal(out, tibble::as_tibble(case(cpu)), label = name)
  }
  # The inputs survived every call.
  expect_collects(a, df)
  expect_collects(b, dfy)
})

# compute() of a plan, and eager verbs that compute a lazy input first: the
# computed input is an intermediate of the call too.
f58_lazy_cases <- list(
  "filter/mutate/arrange" =
    function(a, b) compute(arrange(mutate(filter(a, x > 0.5), z = x + y), z)),
  "filter/summarise" =
    function(a, b) compute(summarise(group_by(filter(a, x > 0.2), g), m = mean(x))),
  "mutate/left_join/filter" =
    function(a, b) compute(filter(left_join(mutate(a, z = x * 2), b, by = "k"), z > 1)),
  "dplyr::bind_rows() of lazy inputs" =
    function(a, b) dplyr::bind_rows(filter(a, x > 0.5), filter(a, x < 0.1)),
  "cuplyr::bind_rows() of lazy inputs" =
    function(a, b) cuplyr::bind_rows(filter(a, x > 0.5), filter(a, x < 0.1)),
  "bind_cols() of lazy inputs" =
    function(a, b) bind_cols(select(mutate(a, y = x * 2), y), select(mutate(a, z = x * 3), z))
)

test_that("compute() of a lazy pipeline frees its intermediates", {
  skip_if_no_gpu()
  skip_if_insufficient_gpu_memory(2e9)
  df <- f58_mem_df()
  dfy <- f58_mem_dfy()
  la <- tbl_gpu(df, lazy = TRUE)
  lb <- tbl_gpu(dfy, lazy = TRUE)
  for (name in names(f58_lazy_cases)) {
    case <- f58_lazy_cases[[name]]
    out <- f58_expect_freed(function() case(la, lb), name)
    expect_equal(out, tibble::as_tibble(case(df, dfy)), label = name)
  }
  for (draw in list(function(x) slice_sample(x, n = 10), function(x) sample_n(x, 10))) {
    out <- f58_expect_freed(function() draw(filter(la, x > 0.5)), "a sample of a lazy input")
    expect_equal(nrow(out), 10L)
    expect_true(all(out$x > 0.5))
  }
  # The lazy sources and their pending plans still work.
  expect_collects(la, df)
  expect_collects(filter(la, x > 0.5), filter(df, x > 0.5))
})

# --- Never free what the user still holds ---

test_that("verbs that hand back (or share) their input never free it", {
  skip_if_no_gpu()
  df <- f58_mem_df(2000)
  a <- tbl_gpu(df, lazy = FALSE)
  verbs <- list(
    function(d) filter(d, TRUE), function(d) rename(d, xx = x), function(d) select(d, x, g),
    function(d) arrange(d), function(d) group_by(d, g), function(d) mutate(d),
    function(d) relocate(d, x)
  )
  results <- lapply(verbs, function(verb) verb(a))
  invisible(gc(full = TRUE))
  expect_collects(a, df)
  for (i in seq_along(verbs)) expect_collects(results[[i]], verbs[[i]](df))

  # A chain of verbs on results that share columns with `a`.
  chain <- function(d) d |> select(x, g) |> mutate(z = x + 1) |> rename(gg = g)
  chained <- chain(a)
  rm(results)
  invisible(gc(full = TRUE))
  expect_collects(chained, chain(df))
  expect_collects(a, df)
})

test_that("self-joins and joins of lazy tables never free a source", {
  skip_if_no_gpu()
  df <- f58_mem_df(2000)
  dfy <- data.frame(k = 1:500, v = seq(0, 1, length.out = 500))
  a <- tbl_gpu(df, lazy = FALSE)
  b <- tbl_gpu(dfy, lazy = FALSE)
  self_join <- function(d) {
    inner_join(select(d, k, x), select(d, k, y), by = "k", relationship = "many-to-many")
  }
  expect_equal(nrow(collect(self_join(a))), nrow(self_join(df)))

  la <- tbl_gpu(df, lazy = TRUE)
  lb <- tbl_gpu(dfy, lazy = TRUE)
  joins <- function(x, y) x |> left_join(y, by = "k") |> semi_join(y, by = "k")
  plan <- joins(la, lb)
  first <- compute(plan)
  second <- compute(plan)
  invisible(gc(full = TRUE))
  expect_collects(first, joins(df, dfy))
  expect_collects(second, joins(df, dfy))
  for (x in list(a, la)) expect_collects(x, df)
  for (y in list(b, lb)) expect_collects(y, dfy)
})

test_that("intermediate lazy tables the user holds stay valid", {
  skip_if_no_gpu()
  df <- f58_mem_df(2000)
  la <- tbl_gpu(df, lazy = TRUE)
  l1 <- filter(la, x > 0.3)
  l2 <- mutate(l1, z = x * y)
  c1 <- compute(l1)
  c2 <- compute(l2)
  c3 <- compute(arrange(c1, x))
  invisible(gc(full = TRUE))
  e1 <- filter(df, x > 0.3)
  expect_collects(c1, e1)
  expect_collects(c2, mutate(e1, z = x * y))
  expect_collects(c3, arrange(e1, x))
  expect_collects(l2, mutate(e1, z = x * y))
  expect_collects(la, df)
})

# Tables that user code creates while a verb runs (an argument assigned inline,
# a memoised upload, a table built inside a predicate) belong to the user.
test_that("tables user code creates during a verb call stay valid", {
  skip_if_no_gpu()
  dim_df <- data.frame(k = 1:3, v = c(10, 20, 30))
  adf <- data.frame(k = c(1L, 2L, 2L, 3L), x = c(1, 2, 3, 4))
  a <- tbl_gpu(adf, lazy = FALSE)
  # an upload of `df` on the first call, the same table afterwards
  memoised <- function(df) {
    made <- NULL
    function() {
      if (is.null(made)) made <<- tbl_gpu(df, lazy = FALSE)
      made
    }
  }

  # (a) y assigned inside the call
  r1 <- left_join(a, b <- tbl_gpu(dim_df, lazy = FALSE), by = "k")
  invisible(gc(full = TRUE))
  expect_collects(b, dim_df)
  expect_collects(r1, left_join(adf, dim_df, by = "k"))
  r2 <- semi_join(a, s <- tbl_gpu(dim_df[1:2, ], lazy = FALSE), by = "k")
  expect_collects(s, dim_df[1:2, ])
  expect_collects(r2, semi_join(adf, dim_df[1:2, ], by = "k"))

  # (b) a memoised y, first built inside a join, reused by the next call
  dim_tbl <- memoised(dim_df)
  for (i in 1:2) {
    expect_collects(inner_join(a, dim_tbl(), by = "k"), inner_join(adf, dim_df, by = "k"))
  }
  expect_collects(dim_tbl(), dim_df)

  # (c) a set operation
  a2df <- data.frame(k = 9L, x = 9)
  u <- union(a, a2 <- tbl_gpu(a2df, lazy = FALSE))
  expect_collects(a2, a2df)
  expect_collects(u, union(adf, a2df))

  # (d) a memoised table first built while filter()/mutate() evaluate an expression
  keys <- memoised(data.frame(kk = c(1L, 3L)))
  f1 <- filter(a, k %in% pull(keys(), kk))
  expect_collects(keys(), data.frame(kk = c(1L, 3L)))
  expect_collects(f1, filter(adf, k %in% c(1L, 3L)))

  keys <- memoised(data.frame(kk = c(2L, 3L)))
  m1 <- mutate(group_by(a, k), hit = k %in% pull(keys(), kk), id = cur_group_id())
  expect_collects(keys(), data.frame(kk = c(2L, 3L)))
  expect_collects(m1, mutate(group_by(adf, k), hit = k %in% c(2L, 3L), id = cur_group_id()))

  # (e) a lazy plan whose y was created inline, computed later
  lres <- left_join(tbl_gpu(adf, lazy = TRUE), b2 <- tbl_gpu(dim_df, lazy = FALSE), by = "k")
  c1 <- compute(lres)
  invisible(gc(full = TRUE))
  expect_collects(b2, dim_df)
  expect_collects(c1, left_join(adf, dim_df, by = "k"))
  expect_collects(lres, left_join(adf, dim_df, by = "k"))
  expect_collects(a, adf)
})
