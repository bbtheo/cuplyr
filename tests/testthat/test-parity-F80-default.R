# GPU tables are lazy by default.
#
# - resolve_exec_mode(): `lazy =` > options(cuplyr.exec_mode) >
#   CUPLYR_EXEC_MODE > "lazy".
# - Every way a GPU table is born follows that rule, and a verb's result keeps its
#   input's mode (a multi-input verb is lazy when any GPU-table input is lazy). An
#   eager input stays eager everywhere, including a join whose `y` is uploaded by
#   `copy = TRUE`.
# - User errors are raised at the verb, in both modes.
# - No plan-break or fallback notice fires on common pipelines.

f80_df <- function() {
  tibble::tibble(
    g = c(1L, 1L, 2L, 2L, 3L),
    x = c(1.5, NA, 3, 4.25, -1),
    s = c("a", "b", NA, "d", "e")
  )
}

f80_keys <- function() {
  tibble::tibble(g = c(1L, 2L, 4L), lab = c("one", "two", "four"))
}

f80_mode <- function(x) .subset2(x, "exec_mode")

# Rows of a result as a plain tibble sorted by every column, so content can be
# compared whatever the row order.
f80_rows <- function(x) dplyr::arrange(f80_plain(x), dplyr::across(dplyr::everything()))

f80_plain <- function(x) {
  if (is_tbl_gpu(x)) x <- collect(x)
  tibble::as_tibble(dplyr::ungroup(x))
}

f80_breaks <- function(expr) conditions_of(expr, "cuplyr_plan_break")

# ---------------------------------------------------------------------------
# 1. The default and its switches
# ---------------------------------------------------------------------------

test_that("resolve_exec_mode() defaults to lazy, with the old precedence", {
  local_default_exec_mode()
  expect_identical(resolve_exec_mode(NULL), "lazy")

  withr::with_envvar(c(CUPLYR_EXEC_MODE = "eager"), {
    expect_identical(resolve_exec_mode(NULL), "eager")
    # option beats the environment variable
    withr::with_options(list(cuplyr.exec_mode = "lazy"),
                        expect_identical(resolve_exec_mode(NULL), "lazy"))
    # the argument beats both
    expect_identical(resolve_exec_mode(TRUE), "lazy")
  })
  withr::with_options(list(cuplyr.exec_mode = "eager"), {
    expect_identical(resolve_exec_mode(NULL), "eager")
    expect_identical(resolve_exec_mode(TRUE), "lazy")
    expect_identical(resolve_exec_mode("lazy"), "lazy")
  })
  withr::with_envvar(c(CUPLYR_EXEC_MODE = "lazy"),
    withr::with_options(list(cuplyr.exec_mode = "eager"),
                        expect_identical(resolve_exec_mode(NULL), "eager")))
  expect_identical(resolve_exec_mode(FALSE), "eager")
  expect_identical(resolve_exec_mode("eager"), "eager")
})

test_that("tbl_gpu() and as_tbl_gpu() make lazy tables by default", {
  skip_if_no_gpu()
  local_default_exec_mode()
  df <- f80_df()
  expect_identical(f80_mode(tbl_gpu(df)), "lazy")
  expect_identical(f80_mode(as_tbl_gpu(df)), "lazy")
  # a grouped_df and a rowwise_df upload lazy too
  expect_identical(f80_mode(tbl_gpu(dplyr::group_by(df, g))), "lazy")
  expect_identical(f80_mode(tbl_gpu(dplyr::rowwise(df))), "lazy")

  expect_identical(f80_mode(tbl_gpu(df, lazy = FALSE)), "eager")
  withr::with_options(list(cuplyr.exec_mode = "eager"),
                      expect_identical(f80_mode(tbl_gpu(df)), "eager"))
  withr::with_envvar(c(CUPLYR_EXEC_MODE = "eager"),
                     expect_identical(f80_mode(tbl_gpu(df)), "eager"))
})

test_that("a verb on a default table records a plan and collects dplyr's result", {
  skip_if_no_gpu()
  local_default_exec_mode()
  df <- f80_df()
  gt <- tbl_gpu(df)
  res <- gt |> dplyr::filter(x > 0) |> dplyr::mutate(z = x * 2)
  expect_true(has_pending_ops(res))
  expect_identical(f80_mode(res), "lazy")
  expect_equal(
    tibble::as_tibble(collect(res)),
    df |> dplyr::filter(x > 0) |> dplyr::mutate(z = x * 2)
  )
  # nrow(), dim(), $ and pull() answer from the plan without changing it
  expect_identical(nrow(res), 3L)
  expect_identical(dim(res), c(3L, 4L))
  expect_equal(res$z, c(3, 6, 8.5))
  expect_equal(dplyr::pull(res, s), c("a", NA, "d"))
  expect_true(has_pending_ops(res))
})

test_that("tbl_gpu() of a tbl_gpu, as_lazy() and as_eager() keep their documented behaviour", {
  skip_if_no_gpu()
  local_default_exec_mode()
  df <- f80_df()
  lz <- tbl_gpu(df) |> dplyr::filter(x > 0)
  # no `lazy =`: the table comes back as it is, plan included
  same <- tbl_gpu(lz)
  expect_identical(f80_mode(same), "lazy")
  expect_true(has_pending_ops(same))
  # lazy = FALSE runs the plan and switches to eager
  eg <- tbl_gpu(lz, lazy = FALSE)
  expect_identical(f80_mode(eg), "eager")
  expect_false(has_pending_ops(eg))
  expect_equal(f80_rows(eg), f80_rows(dplyr::filter(df, x > 0)))
  expect_identical(f80_mode(as_eager(lz)), "eager")
  expect_identical(f80_mode(as_lazy(tbl_gpu(df, lazy = FALSE))), "lazy")
  expect_identical(f80_mode(tbl_gpu(tbl_gpu(df, lazy = FALSE))), "eager")
  expect_identical(f80_mode(tbl_gpu(tbl_gpu(df, lazy = FALSE), lazy = TRUE)), "lazy")
})

test_that("compute() and collapse() of a lazy pipeline keep it lazy with nothing pending", {
  skip_if_no_gpu()
  local_default_exec_mode()
  df <- f80_df()
  lz <- tbl_gpu(df) |> dplyr::filter(x > 0)
  done <- dplyr::compute(lz)
  expect_identical(f80_mode(done), "lazy")
  expect_false(has_pending_ops(done))
  expect_equal(f80_rows(done), f80_rows(dplyr::filter(df, x > 0)))
  # a verb after compute() records again
  expect_true(has_pending_ops(dplyr::mutate(done, z = 1)))
  expect_identical(f80_mode(dplyr::collapse(lz)), "lazy")
})

# ---------------------------------------------------------------------------
# 2. Every verb keeps its input's mode
# ---------------------------------------------------------------------------

# Each entry: function(d, yy, ydf) of the main table `d`, a second table `yy`
# of the same kind (tbl_gpu or tibble) and the plain tibble `ydf`.
f80_verbs <- list(
  filter        = function(d, yy, ydf) dplyr::filter(d, x > 0),
  mutate        = function(d, yy, ydf) dplyr::mutate(d, z = x * 2),
  mutate_by     = function(d, yy, ydf) dplyr::mutate(d, m = mean(x, na.rm = TRUE), .by = g),
  window_mutate = function(d, yy, ydf) dplyr::mutate(dplyr::group_by(d, g), cs = cumsum(dplyr::coalesce(x, 0))),
  transmute     = function(d, yy, ydf) dplyr::transmute(d, g, z = x + 1),
  select        = function(d, yy, ydf) dplyr::select(d, g, s),
  rename        = function(d, yy, ydf) dplyr::rename(d, gg = g),
  rename_with   = function(d, yy, ydf) dplyr::rename_with(d, toupper),
  relocate      = function(d, yy, ydf) dplyr::relocate(d, s),
  arrange       = function(d, yy, ydf) dplyr::arrange(d, dplyr::desc(x)),
  group_by      = function(d, yy, ydf) dplyr::group_by(d, g),
  ungroup       = function(d, yy, ydf) dplyr::ungroup(dplyr::group_by(d, g)),
  summarise_grp = function(d, yy, ydf) dplyr::summarise(dplyr::group_by(d, g), m = mean(x, na.rm = TRUE), n = dplyr::n()),
  summarise_all = function(d, yy, ydf) dplyr::summarise(d, m = max(x, na.rm = TRUE)),
  summarise_expr = function(d, yy, ydf) dplyr::summarise(dplyr::group_by(d, g), m = mean(x * 2, na.rm = TRUE)),
  reframe       = function(d, yy, ydf) dplyr::reframe(d, r = range(x, na.rm = TRUE)),
  count         = function(d, yy, ydf) dplyr::count(d, g),
  tally         = function(d, yy, ydf) dplyr::tally(dplyr::group_by(d, g)),
  add_count     = function(d, yy, ydf) dplyr::add_count(d, g),
  distinct      = function(d, yy, ydf) dplyr::distinct(d, g),
  slice         = function(d, yy, ydf) dplyr::slice(d, 2:3),
  slice_head    = function(d, yy, ydf) dplyr::slice_head(d, n = 2),
  slice_tail    = function(d, yy, ydf) dplyr::slice_tail(d, n = 2),
  slice_min     = function(d, yy, ydf) dplyr::slice_min(d, x, n = 2),
  slice_max_grp = function(d, yy, ydf) dplyr::slice_max(dplyr::group_by(d, g), x, n = 1),
  slice_sample  = function(d, yy, ydf) dplyr::slice_sample(d, n = 5),
  rowwise       = function(d, yy, ydf) dplyr::mutate(dplyr::rowwise(d), z = x + 1),
  cpu_mutate    = function(d, yy, ydf) dplyr::mutate(d, z = stats::qnorm(stats::pnorm(x))),
  cpu_filter    = function(d, yy, ydf) dplyr::filter(d, stats::qnorm(stats::pnorm(x)) > 0),
  left_join     = function(d, yy, ydf) dplyr::left_join(d, yy, by = "g"),
  inner_join    = function(d, yy, ydf) dplyr::inner_join(d, yy, by = "g"),
  right_join    = function(d, yy, ydf) dplyr::right_join(d, yy, by = "g"),
  full_join     = function(d, yy, ydf) dplyr::full_join(d, yy, by = "g"),
  semi_join     = function(d, yy, ydf) dplyr::semi_join(d, yy, by = "g"),
  anti_join     = function(d, yy, ydf) dplyr::anti_join(d, yy, by = "g"),
  cross_join    = function(d, yy, ydf) dplyr::cross_join(dplyr::select(d, g), dplyr::select(yy, lab)),
  copy_join     = function(d, yy, ydf) dplyr::left_join(d, ydf, by = "g", copy = TRUE),
  copy_semi     = function(d, yy, ydf) dplyr::semi_join(d, ydf, by = "g", copy = TRUE),
  bind_rows     = function(d, yy, ydf) bind_rows(d, d),
  bind_rows_df  = function(d, yy, ydf) bind_rows(d, tibble::tibble(g = 9L, x = 9, s = "z")),
  bind_cols     = function(d, yy, ydf) bind_cols(dplyr::select(d, g), dplyr::transmute(d, x2 = x)),
  union         = function(d, yy, ydf) dplyr::union(d, d),
  union_all     = function(d, yy, ydf) dplyr::union_all(d, d),
  intersect     = function(d, yy, ydf) dplyr::intersect(d, dplyr::filter(d, g > 1)),
  setdiff       = function(d, yy, ydf) dplyr::setdiff(d, dplyr::filter(d, g > 1)),
  symdiff       = function(d, yy, ydf) dplyr::symdiff(d, dplyr::filter(d, g > 1)),
  rows_append   = function(d, yy, ydf) dplyr::rows_append(d, dplyr::filter(d, g == 3L))
)

# `bind_rows()`/`bind_cols()` are cuplyr's (dplyr's refuse a tbl_gpu); a tibble
# goes through them to dplyr unchanged.
f80_run_verbs <- function(make, mode) {
  df <- f80_df()
  keys <- f80_keys()
  for (nm in names(f80_verbs)) {
    fn <- f80_verbs[[nm]]
    gpu <- fn(make(df), make(keys), keys)
    cpu <- fn(df, keys, keys)
    expect_true(is_tbl_gpu(gpu), info = nm)
    if (!is_tbl_gpu(gpu)) next
    expect_identical(f80_mode(gpu), mode, info = nm)
    if (!identical(nm, "slice_sample")) {
      expect_equal(f80_rows(gpu), f80_rows(cpu), info = nm)
    }
  }
}

test_that("every verb on a default (lazy) table returns a lazy table with dplyr's rows", {
  skip_if_no_gpu()
  local_default_exec_mode()
  expect_identical(f80_mode(tbl_gpu(f80_df())), "lazy")
  f80_run_verbs(function(d) tbl_gpu(d), "lazy")
})

test_that("every verb on an eager table returns an eager table with dplyr's rows", {
  skip_if_no_gpu()
  local_default_exec_mode()
  f80_run_verbs(function(d) tbl_gpu(d, lazy = FALSE), "eager")
})

test_that("a multi-input verb is lazy when any GPU-table input is lazy", {
  skip_if_no_gpu()
  local_default_exec_mode()
  df <- f80_df()
  lz <- tbl_gpu(df)
  eg <- tbl_gpu(df, lazy = FALSE)
  for (pair in list(list(lz, eg), list(eg, lz))) {
    a <- pair[[1]]
    b <- pair[[2]]
    expect_identical(f80_mode(bind_rows(a, b)), "lazy")
    expect_identical(f80_mode(dplyr::union_all(a, b)), "lazy")
    expect_identical(f80_mode(dplyr::left_join(a, dplyr::distinct(b, g), by = "g")), "lazy")
  }
  expect_identical(f80_mode(bind_rows(df, lz)), "lazy")
  expect_identical(f80_mode(bind_rows(df, eg)), "eager")
  expect_equal(f80_rows(bind_rows(df, lz)), f80_rows(dplyr::bind_rows(df, df)))
})

test_that("group_split() pieces and column assignment keep the input's mode", {
  skip_if_no_gpu()
  local_default_exec_mode()
  df <- f80_df()
  for (lazy in c(TRUE, FALSE)) {
    mode <- if (lazy) "lazy" else "eager"
    gt <- tbl_gpu(df, lazy = lazy)
    pieces <- dplyr::group_split(dplyr::group_by(gt, g))
    expect_length(pieces, 3L)
    for (p in pieces) expect_identical(f80_mode(p), mode)
    gt$z <- 1
    expect_identical(f80_mode(gt), mode)
    gt$w <- seq_len(5)
    expect_identical(f80_mode(gt), mode)
    expect_equal(f80_rows(gt), f80_rows(dplyr::mutate(df, z = 1, w = seq_len(5))))
  }
})

# ---------------------------------------------------------------------------
# 3. Errors stay at the verb
# ---------------------------------------------------------------------------

test_that("user errors are raised at the verb call on the lazy default, as eagerly", {
  skip_if_no_gpu()
  local_default_exec_mode()
  df <- f80_df()
  keys <- f80_keys()
  pre <- function(d) dplyr::mutate(dplyr::filter(d, g > 0), z = g * 2L)
  verbs <- list(
    filter_missing    = function(d) dplyr::filter(d, no_such > 1),
    filter_not_lgl    = function(d) dplyr::filter(d, x),
    mutate_missing    = function(d) dplyr::mutate(d, q = no_such + 1),
    mutate_type       = function(d) dplyr::mutate(d, q = s + 1),
    select_missing    = function(d) dplyr::select(d, no_such),
    rename_missing    = function(d) dplyr::rename(d, a = no_such),
    relocate_missing  = function(d) dplyr::relocate(d, no_such),
    arrange_missing   = function(d) dplyr::arrange(d, no_such),
    group_by_missing  = function(d) dplyr::group_by(d, no_such),
    summarise_missing = function(d) dplyr::summarise(dplyr::group_by(d, g), m = mean(no_such)),
    summarise_groups  = function(d) dplyr::summarise(dplyr::group_by(d, g), n = dplyr::n(), .groups = "bogus"),
    distinct_missing  = function(d) dplyr::distinct(d, no_such),
    count_missing     = function(d) dplyr::count(d, no_such),
    slice_bad_n       = function(d) dplyr::slice_head(d, n = "a"),
    join_missing_key  = function(d) dplyr::left_join(d, tbl_gpu(keys), by = "no_such")
  )
  for (nm in names(verbs)) {
    fn <- verbs[[nm]]
    # dplyr errors too, so this is a user error and not a cuplyr limit
    expect_error(fn(pre(df)), info = paste(nm, "(dplyr)"))
    lz <- pre(tbl_gpu(df))
    expect_true(has_pending_ops(lz), info = nm)
    expect_same_error(error_of(fn(lz)), error_of(fn(pre(tbl_gpu(df, lazy = FALSE)))), info = nm)
  }
})

# ---------------------------------------------------------------------------
# 4. Notices on common pipelines
# ---------------------------------------------------------------------------

f80_common_pipelines <- list(
  summary = function(d, k) d |>
    dplyr::filter(x > 0) |>
    dplyr::mutate(z = x * 2) |>
    dplyr::group_by(g) |>
    dplyr::summarise(m = mean(z), n = dplyr::n()) |>
    dplyr::arrange(dplyr::desc(m)),
  join = function(d, k) d |>
    dplyr::left_join(k, by = "g") |>
    dplyr::filter(!is.na(lab)) |>
    dplyr::select(g, x, lab),
  count = function(d, k) d |> dplyr::count(g) |> dplyr::arrange(dplyr::desc(n)),
  by_window = function(d, k) d |>
    dplyr::mutate(m = mean(x), .by = g) |>
    dplyr::filter(x >= m),
  distinct_slice = function(d, k) d |> dplyr::distinct(g, s) |> dplyr::slice_head(n = 2),
  rename_relocate = function(d, k) d |> dplyr::rename(grp = g) |> dplyr::relocate(s) |> dplyr::arrange(grp)
)

test_that("common lazy-default pipelines raise no notices, even with both notices on", {
  skip_if_no_gpu()
  local_default_exec_mode()
  df <- f80_df()
  keys <- f80_keys()
  for (nm in names(f80_common_pipelines)) {
    fn <- f80_common_pipelines[[nm]]
    # defaults: nothing at all
    expect_silent(res <- collect(fn(tbl_gpu(df), tbl_gpu(keys))))
    expect_equal(f80_rows(res), f80_rows(fn(df, keys)), info = nm)
    # notices on: still nothing
    withr::with_options(list(cuplyr.plan_break = "warn", cuplyr.fallback = "warn"), {
      expect_no_condition(collect(fn(tbl_gpu(df), tbl_gpu(keys))), class = "cuplyr_plan_break")
      expect_no_condition(collect(fn(tbl_gpu(df), tbl_gpu(keys))), class = "cuplyr_cpu_fallback")
      expect_no_warning(collect(fn(tbl_gpu(df), tbl_gpu(keys))))
    })
  }
})

# ---------------------------------------------------------------------------
# 5. Dead options and test helpers
# ---------------------------------------------------------------------------

test_that(".onLoad and the backend set-up no longer set the dead options cuplyr.lazy and cuplyr.verbose", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.lazy = NULL, cuplyr.verbose = NULL)
  cuplyr:::.onLoad(dirname(system.file(package = "cuplyr")), "cuplyr")
  cuplyr:::cuplyr_backend_setup()
  expect_null(getOption("cuplyr.lazy"))
  expect_null(getOption("cuplyr.verbose"))
  expect_false(is.null(getOption("cuplyr.gpu_available")))
})

test_that("expect_same_as_dplyr() tests eager tables and expect_same_as_dplyr_lazy() lazy ones", {
  skip_if_no_gpu()
  local_default_exec_mode()
  df <- f80_df()
  seen <- character()
  pipeline <- function(d) {
    if (is_tbl_gpu(d)) seen <<- c(seen, f80_mode(d))
    dplyr::filter(d, g > 1)
  }
  expect_same_as_dplyr(df, pipeline)
  expect_identical(seen, "eager")
  seen <- character()
  expect_same_as_dplyr_lazy(df, pipeline)
  expect_identical(seen, "lazy")
})

# ---------------------------------------------------------------------------
# 6. Lazy-mode gaps the default exposes (the conformance probe's flips)
# ---------------------------------------------------------------------------

test_that("nrow() and dim() of lazy joins and set operations give the result's size", {
  skip_if_no_gpu()
  local_default_exec_mode()
  x <- tibble::tibble(k = c(1L, 1L, 2L, NA), a = 1:4)
  y <- tibble::tibble(k = c(1L, 3L, NA), b = c("p", "q", "r"))
  cases <- list(
    inner = function(a, b) dplyr::inner_join(a, b, by = "k"),
    left  = function(a, b) dplyr::left_join(a, b, by = "k"),
    full  = function(a, b) dplyr::full_join(a, b, by = "k"),
    semi  = function(a, b) dplyr::semi_join(a, b, by = "k"),
    anti  = function(a, b) dplyr::anti_join(a, b, by = "k"),
    cross = function(a, b) dplyr::cross_join(a, dplyr::select(b, b)),
    pending = function(a, b) dplyr::inner_join(dplyr::filter(a, a > 1), b, by = "k"),
    union = function(a, b) dplyr::union(dplyr::select(a, k), dplyr::select(b, k)),
    intersect = function(a, b) dplyr::intersect(dplyr::select(a, k), dplyr::select(b, k)),
    setdiff = function(a, b) dplyr::setdiff(dplyr::select(a, k), dplyr::select(b, k)),
    bind_rows = function(a, b) bind_rows(dplyr::select(a, k), dplyr::select(b, k))
  )
  for (nm in names(cases)) {
    gpu <- cases[[nm]](tbl_gpu(x), tbl_gpu(y))
    cpu <- cases[[nm]](x, y)
    expect_identical(nrow(gpu), nrow(cpu), info = nm)
    expect_identical(dim(gpu), dim(cpu), info = nm)
    expect_identical(ncol(gpu), ncol(cpu), info = nm)
  }
})

test_that("join checks that read the data (unmatched, relationship) error when the plan runs on the lazy default, at the verb when eager", {
  skip_if_no_gpu()
  local_default_exec_mode()
  withr::local_options(lifecycle_verbosity = "quiet")
  x <- tibble::tibble(k = c(1L, 1L, 2L), a = 1:3)
  y <- tibble::tibble(k = c(1L, 3L), b = c("p", "q"))
  one <- tibble::tibble(x = 1:2)
  cases <- list(
    left_unmatched  = function(a, b) dplyr::left_join(a, b, by = "k", unmatched = "error"),
    inner_unmatched = function(a, b) dplyr::inner_join(a, b, by = "k", unmatched = "error"),
    one_to_one      = function(a, b) dplyr::left_join(a, b, by = "k", relationship = "one-to-one"),
    one_to_many     = function(a, b) dplyr::inner_join(b, a, by = "k", relationship = "many-to-one"),
    pending_x       = function(a, b) dplyr::left_join(dplyr::filter(a, a > 0), b, by = "k", relationship = "one-to-one"),
    cross_rel       = function(a, b) dplyr::left_join(dplyr::select(a, a), dplyr::select(a, a), by = character(), relationship = "many-to-one")
  )
  for (nm in names(cases)) {
    fn <- cases[[nm]]
    expect_error(fn(x, y), info = paste(nm, "(dplyr)"))
    # the lazy join stays in the plan, its check runs at collect()
    expect_same_error(error_of(collect(fn(tbl_gpu(x), tbl_gpu(y)))),
                      error_of(fn(tbl_gpu(x, lazy = FALSE), tbl_gpu(y, lazy = FALSE))), info = nm)
  }
  # a zero-column x with `unmatched = "error"` (dplyr's own conformance case)
  # (a by = character() join has no key to check, so it still raises at the verb)
  e0 <- error_of(dplyr::left_join(tbl_gpu(tibble::tibble()), tbl_gpu(tibble::tibble(x = 1)),
                                           by = character(), unmatched = "error"))
  expect_s3_class(e0, "error")
  # checks that pass keep the join lazy and give dplyr's rows
  ok <- dplyr::left_join(tbl_gpu(x), tbl_gpu(y), by = "k", relationship = "many-to-one")
  expect_identical(f80_mode(ok), "lazy")
  expect_true(has_pending_ops(ok))
  expect_equal(f80_rows(ok), f80_rows(dplyr::left_join(x, y, by = "k", relationship = "many-to-one")))
})

test_that("a vector constant of the wrong size errors at the verb on the lazy default", {
  skip_if_no_gpu()
  local_default_exec_mode()
  df <- tibble::tibble(x = 1:4, g = c(1L, 1L, 2L, 2L))
  z <- 1:5
  cases <- list(
    fresh        = function(d) dplyr::mutate(d, y = 1:2),
    injected     = function(d) dplyr::mutate(d, z = !!z),
    pending      = function(d) dplyr::mutate(dplyr::filter(d, x > 1), y = 1:4),
    twice        = function(d) dplyr::mutate(d, y = 11:14, y = 1:2),
    transmute    = function(d) dplyr::transmute(d, y = 1:2),
    group_by     = function(d) dplyr::group_by(d, z = 1:3)
  )
  for (nm in names(cases)) {
    fn <- cases[[nm]]
    expect_error(fn(df), info = paste(nm, "(dplyr)"))
    expect_same_error(error_of(fn(tbl_gpu(df))), error_of(fn(tbl_gpu(df, lazy = FALSE))), info = nm)
  }
  # the right size works, also after pending ops
  good <- dplyr::mutate(dplyr::filter(tbl_gpu(df), x > 1), y = 1:3)
  expect_equal(f80_rows(good), f80_rows(dplyr::mutate(dplyr::filter(df, x > 1), y = 1:3)))
  expect_equal(f80_rows(dplyr::mutate(tbl_gpu(df), y = 4:1)), f80_rows(dplyr::mutate(df, y = 4:1)))
})

test_that("rowwise mutate() that makes list columns gives dplyr's result on the lazy default", {
  skip_if_no_gpu()
  local_default_exec_mode()
  pipelines <- list(
    unlist_new = function(d) dplyr::mutate(dplyr::rowwise(d), y = list(1), z = y),
    chained    = function(d) dplyr::mutate(dplyr::mutate(dplyr::rowwise(d), a = list(1)), b = list(a + 1))
  )
  df <- tibble::tibble(x = 1:3)
  for (nm in names(pipelines)) {
    fn <- pipelines[[nm]]
    r_lazy <- fn(tbl_gpu(df))
    r_eager <- fn(tbl_gpu(df, lazy = FALSE))
    r_cpu <- fn(df)
    if (is_tbl_gpu(r_lazy)) r_lazy <- collect(r_lazy)
    if (is_tbl_gpu(r_eager)) r_eager <- collect(r_eager)
    expect_identical(class(r_lazy), class(r_eager), info = nm)
    expect_equal(r_lazy, r_eager, info = nm)
    expect_equal(tibble::as_tibble(r_lazy), tibble::as_tibble(r_cpu), info = nm)
  }
})

# ---------------------------------------------------------------------------
# 7. An integer sum() past R's integer range is a double, as in dplyr
# ---------------------------------------------------------------------------

f80_sum_pipelines <- list(
  mutate        = function(x) dplyr::mutate(x, s = sum(i)),
  mutate_grp    = function(x) dplyr::mutate(dplyr::group_by(x, g), s = sum(i)),
  mutate_by     = function(x) dplyr::mutate(x, s = sum(i), .by = g),
  summarise_grp = function(x) dplyr::summarise(dplyr::group_by(x, g), s = sum(i)),
  summarise_all = function(x) dplyr::summarise(x, s = sum(i), n = dplyr::n()),
  summarise_by  = function(x) dplyr::summarise(x, s = sum(i), .by = g),
  pending       = function(x) dplyr::summarise(dplyr::group_by(dplyr::filter(x, g > 0L), g), s = sum(i)),
  downstream    = function(x) dplyr::mutate(dplyr::summarise(dplyr::group_by(x, g), s = sum(i)), t = s + 1L),
  rowwise       = function(x) dplyr::mutate(dplyr::rowwise(x), s = sum(dplyr::c_across(c(g, i)))),
  logical_sum   = function(x) dplyr::summarise(dplyr::group_by(x, g), s = sum(b))
)

test_that("an integer sum() that leaves the integer range is dplyr's double on the lazy default", {
  skip_if_no_gpu()
  local_default_exec_mode()
  big <- tibble::tibble(g = c(1L, 1L, 2L), i = c(.Machine$integer.max, 1L, 5L), b = c(TRUE, TRUE, FALSE))
  small <- tibble::tibble(g = c(1L, 1L, 2L), i = c(7L, 1L, 5L), b = c(TRUE, NA, FALSE))
  for (data in list(big = big, small = small)) {
    for (nm in names(f80_sum_pipelines)) {
      fn <- f80_sum_pipelines[[nm]]
      cpu <- f80_plain(fn(data))
      gpu_lazy <- fn(tbl_gpu(data))
      expect_identical(f80_mode(gpu_lazy), "lazy", info = nm)
      res <- f80_plain(gpu_lazy)
      # values and column types, as dplyr gives them (integer in range, double past it)
      expect_equal(res, cpu, info = nm)
      expect_identical(vapply(res, typeof, ""), vapply(cpu, typeof, ""), info = nm)
      # and as the eager table gives them
      expect_equal(f80_plain(fn(tbl_gpu(data, lazy = FALSE))), res, info = paste(nm, "(eager)"))
    }
  }
})

# ---------------------------------------------------------------------------
# 8. filter() with an integer window sum on the lazy default matches dplyr
# ---------------------------------------------------------------------------

test_that("filter() and filter_out() with an integer window sum match dplyr on the lazy default", {
  skip_if_no_gpu()
  local_default_exec_mode()
  M <- .Machine$integer.max
  d <- tibble::tibble(g = c(1, 1, 2, 2), x = c(M, 5L, 50000L, 50000L))
  e <- tibble::tibble(x = c(1L, 2L), y = c(M, 5L))
  cases <- list(
    by_mixed      = list(d, function(t) dplyr::filter(t, x * sum(x) > 0L, .by = g)),
    grouped_mixed = list(d, function(t) dplyr::filter(dplyr::group_by(t, g), x * sum(x) > 0L)),
    nested        = list(e, function(t) dplyr::filter(t, max(x * sum(y)) > 0L)),
    plain         = list(d, function(t) dplyr::filter(t, sum(x) > 10L, .by = g)),
    pending       = list(d, function(t) dplyr::filter(dplyr::filter(t, g > 0), x * sum(x) > 0L, .by = g)),
    filter_out    = list(d, function(t) dplyr::filter_out(t, x * sum(x) > 0L, .by = g))
  )
  for (nm in names(cases)) {
    data <- cases[[nm]][[1]]
    fn <- cases[[nm]][[2]]
    cpu <- value_and_warnings(fn(data))
    gpu <- value_and_warnings({
      res <- fn(tbl_gpu(data))
      stopifnot(identical(f80_mode(res), "lazy"))
      collect(res)
    })
    expect_equal(f80_plain(gpu$value), f80_plain(cpu$value), info = nm)
    # dplyr's "NAs produced by integer overflow" warning is raised (or not) alike
    expect_identical(length(gpu$warnings) > 0L, length(cpu$warnings) > 0L, info = nm)
    eg <- value_and_warnings(collect(fn(tbl_gpu(data, lazy = FALSE))))
    expect_equal(f80_plain(eg$value), f80_plain(gpu$value), info = paste(nm, "(eager)"))
  }
})

test_that("an integer sum on a table with nothing pending raises no plan-break notice", {
  skip_if_no_gpu()
  local_default_exec_mode()
  withr::local_options(cuplyr.plan_break = "warn")
  d <- tibble::tibble(g = c(1L, 1L, 2L), x = c(.Machine$integer.max, 1L, 5L))
  cases <- list(
    summarise_by  = function(t) dplyr::summarise(t, total = sum(x), .by = g),
    summarise_grp = function(t) dplyr::summarise(dplyr::group_by(t, g), total = sum(x)),
    count_wt      = function(t) dplyr::count(t, g, wt = x),
    mutate_by     = function(t) dplyr::mutate(t, total = sum(x), .by = g)
  )
  for (nm in names(cases)) {
    fn <- cases[[nm]]
    expect_no_condition(res <- collect(fn(tbl_gpu(d))), class = "cuplyr_plan_break")
    expect_equal(f80_plain(res), f80_plain(fn(d)), info = nm)
  }
})

# --- values the GPU has no type for go to dplyr at the verb -------------------

test_that("an unsupported constant gives dplyr's error at the verb, in both modes", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1, 1, 2, 2, 2), x = 1:5)
  cases <- list(
    function(d) mutate(d, out = rlang::env(a = 1)),
    function(d) transmute(d, out = rlang::env(a = 1)),
    function(d) group_by(d, e = rlang::env(a = 1)),
    function(d) mutate(d, y = mean),
    function(d) mutate(group_by(d, g), out = rlang::env(a = 1)),
    function(d) mutate(rowwise(d), out = rnorm),
    function(d) mutate(d, out = x + rlang::env(a = 1))
  )
  for (i in seq_along(cases)) {
    want <- error_of(cases[[i]](df))
    for (lazy in c(FALSE, TRUE)) {
      expect_same_error(error_of(cases[[i]](tbl_gpu(df, lazy = lazy))), want, info = paste(i, lazy))
    }
  }
})

test_that("a POSIXlt value is dplyr's result at the verb, in both modes", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1, 1, 2), x = 1:3)
  for (lazy in c(FALSE, TRUE)) {
    out <- tibble::as_tibble(collect(mutate(tbl_gpu(df, lazy = lazy), t = as.POSIXlt("2024-01-02", tz = "UTC"))))
    expect_identical(out$x, df$x)
    expect_equal(as.POSIXct(out$t), rep(as.POSIXct("2024-01-02", tz = "UTC"), 3L), ignore_attr = TRUE)
  }
})

# --- an integer sum() is decided by the data ----------------------------------

f80_big <- function() tibble::tibble(g = c(1, 1, 2, 2), i = c(.Machine$integer.max, 1L, 5L, 6L))

test_that("a lazy integer sum is dplyr's double or integer, whichever the data gives", {
  skip_if_no_gpu()
  big <- f80_big()
  small <- tibble::tibble(g = c(1, 1, 2, 2), i = 1:4)
  pipes <- list(
    function(d) mutate(d, s = sum(i)),
    function(d) mutate(group_by(d, g), s = sum(i)),
    function(d) mutate(d, s = sum(i), .by = g),
    function(d) summarise(d, s = sum(i)),
    function(d) summarise(group_by(d, g), s = sum(i)),
    function(d) summarise(d, s = sum(i), .by = g),
    function(d) transmute(d, s = sum(i) + 1L),
    function(d) count(d, g, wt = i),
    function(d) mutate(rowwise(d), s = sum(c(g, i)) + 0L),
    function(d) mutate(rowwise(d), s = sum(i, i)),
    function(d) summarise(rowwise(d), s = sum(dplyr::c_across(i)), t = sum(i, i)),
    function(d) filter(rowwise(d), sum(i, i) > 5)
  )
  for (df in list(big, small)) {
    df <- dplyr::mutate(df, g = as.integer(g))
    for (k in seq_along(pipes)) {
      want <- suppressWarnings(pipes[[k]](df))
      lz <- suppressWarnings(pipes[[k]](tbl_gpu(df, lazy = TRUE)))
      expect_true(is_lazy(lz), info = as.character(k))
      # (summarise(.by =) orders its groups with a pending arrange()/select()
      # after the step that ran)
      if (!identical(k, 6L)) expect_false(has_pending_ops(lz), info = as.character(k))
      got <- suppressWarnings(collect(lz))
      expect_identical(lapply(got, class), lapply(want, class), info = as.character(k))
      expect_equal(tibble::as_tibble(got), tibble::as_tibble(want), ignore_attr = TRUE, info = as.character(k))
    }
  }
})

test_that("a lazy integer sum runs the pending steps first, with a plan-break notice", {
  skip_if_no_gpu()
  df <- f80_big()
  lz <- filter(tbl_gpu(df, lazy = TRUE), g > 0)
  expect_true(has_pending_ops(lz))
  for (verb in list(
    function(d) summarise(d, s = sum(i)),
    function(d) mutate(d, s = sum(i)),
    function(d) mutate(rowwise(d), s = sum(i, i))
  )) {
    breaks <- f80_breaks(suppressWarnings(verb(lz)))
    expect_length(breaks, 1L)
    expect_match(breaks[[1]]$reason, "integer sum()", fixed = TRUE)
    expect_equal(breaks[[1]]$steps, 1L)
  }
  # nothing pending: nothing to announce; BOOL8 sums stay in the plan
  expect_length(f80_breaks(summarise(tbl_gpu(df, lazy = TRUE), s = sum(i))), 0L)
  flags <- tbl_gpu(tibble::tibble(g = c(1, 1, 2), l = c(TRUE, FALSE, TRUE)), lazy = TRUE)
  expect_length(f80_breaks(summarise(filter(flags, g > 0), s = sum(l))), 0L)
  expect_true(has_pending_ops(summarise(filter(flags, g > 0), s = sum(l))))
  # ntile(x) counts its non-missing rows with an internal integer sum that can't
  # overflow, so it stays in the plan
  nt <- mutate(filter(tbl_gpu(tibble::tibble(x = c(3L, 1L, NA, 2L)), lazy = TRUE), TRUE), b = ntile(x, 2L))
  expect_true(has_pending_ops(nt))
  expect_length(f80_breaks(mutate(filter(tbl_gpu(df, lazy = TRUE), g > 0), b = ntile(i, 2L))), 0L)
  # eager tables are untouched
  eg <- tbl_gpu(df, lazy = FALSE)
  expect_length(f80_breaks(suppressWarnings(summarise(eg, s = sum(i)))), 0L)
})

# --- a join that checks its rows is no plan break -----------------------------

test_that("a restrictive join stays in the plan: no plan break, its check runs at collect()", {
  skip_if_no_gpu()
  x <- tibble::tibble(k = 1:3, a = c(10, 20, 30))
  y <- tibble::tibble(k = 1:3, b = c("p", "q", "r"))
  lx <- tbl_gpu(x, lazy = TRUE)
  ly <- tbl_gpu(y, lazy = TRUE)
  breaks <- f80_breaks(j1 <- left_join(lx, ly, by = "k", relationship = "one-to-one"))
  expect_length(breaks, 0L)
  expect_true(has_pending_ops(j1))

  breaks <- f80_breaks(j2 <- left_join(filter(lx, a > 0), ly, by = "k", relationship = "one-to-one"))
  expect_length(breaks, 0L)
  expect_true(has_pending_ops(j2))
  expect_equal(tibble::as_tibble(collect(j2)),
               tibble::as_tibble(left_join(filter(x, a > 0), y, by = "k", relationship = "one-to-one")))
})

test_that("a by = character() join that checks its rows runs at the verb, and its notice does not count it as an early step", {
  skip_if_no_gpu()
  x <- tibble::tibble(k = 1:3, a = c(10, 20, 30))
  y <- tibble::tibble(b = "p")
  lx <- tbl_gpu(x, lazy = TRUE)
  ly <- tbl_gpu(y, lazy = TRUE)
  breaks <- f80_breaks(left_join(lx, ly, by = character(), relationship = "many-to-one"))
  expect_length(breaks, 1L)
  expect_match(conditionMessage(breaks[[1]]), "left_join() ran on the GPU at the verb", fixed = TRUE)
  expect_no_match(conditionMessage(breaks[[1]]), "pending step")

  breaks <- f80_breaks(left_join(filter(lx, a > 0), ly, by = character(), unmatched = "error"))
  expect_length(breaks, 1L)
  expect_match(conditionMessage(breaks[[1]]), "with 1 pending step", fixed = TRUE)
})

# --- a set operation's result mode with a rowwise x ---------------------------

test_that("a set operation with a rowwise x is lazy when either side is", {
  skip_if_no_gpu()
  x <- tibble::tibble(a = c(1, 2, 2), b = c("p", "q", "q"))
  y <- tibble::tibble(a = c(2, 3), b = c("q", "r"))
  for (op in list(dplyr::union, dplyr::union_all, dplyr::intersect, dplyr::setdiff)) {
    want <- op(dplyr::rowwise(x), y)
    for (xl in c(FALSE, TRUE)) for (yl in c(FALSE, TRUE)) {
      got <- op(dplyr::rowwise(tbl_gpu(x, lazy = xl)), tbl_gpu(y, lazy = yl))
      expect_identical(is_lazy(got), xl || yl, info = paste(xl, yl))
      expect_equal(tibble::as_tibble(collect(got)), tibble::as_tibble(want), ignore_attr = TRUE)
    }
  }
})

# --- filter() with an integer window sum runs at the verb ---------------------

test_that("lazy filter() with an integer window sum gives dplyr's rows and warning", {
  skip_if_no_gpu()
  d <- tibble::tibble(g = c(1, 1, 2, 2), x = c(.Machine$integer.max, 5L, 50000L, 50000L))
  e <- tibble::tibble(x = c(1L, 2L), y = c(.Machine$integer.max, 5L))
  cases <- list(
    list(d, function(t) filter(t, x * sum(x) > 0L, .by = g)),
    list(d, function(t) filter(group_by(t, g), x * sum(x) > 0L)),
    list(e, function(t) filter(t, max(x * sum(y)) > 0L)),
    list(d, function(t) filter_out(group_by(t, g), x * sum(x) > 0L))
  )
  for (k in seq_along(cases)) {
    data <- cases[[k]][[1]]
    fn <- cases[[k]][[2]]
    cpu <- value_and_warnings(fn(data))
    lz <- value_and_warnings(fn(tbl_gpu(data, lazy = TRUE)))
    # the verb ran (that is where the warning is), and the result is lazy with
    # nothing pending
    expect_true(is_lazy(lz$value), info = paste("case", k))
    expect_false(has_pending_ops(lz$value), info = paste("case", k))
    expect_identical(length(lz$warnings) > 0L, length(cpu$warnings) > 0L, info = paste("case", k))
    expect_equal(f80_plain(lz$value), f80_plain(cpu$value), info = paste("case", k))
    expect_identical(dplyr::group_vars(collect(lz$value)), dplyr::group_vars(cpu$value), info = paste("case", k))
  }
})

test_that("a lazy filter() integer-sum break notices the user's steps only", {
  skip_if_no_gpu()
  d <- tibble::tibble(g = c(1L, 1L, 2L), x = c(.Machine$integer.max, 1L, 5L))
  fresh <- tbl_gpu(d, lazy = TRUE)
  expect_length(f80_breaks(filter(fresh, sum(x) > 10L, .by = g)), 0L)
  # cur_group_id() puts a helper step on the table before the break
  expect_length(f80_breaks(filter(fresh, sum(x) > 10L, dplyr::cur_group_id() > 0L)), 0L)
  expect_length(f80_breaks(filter_out(fresh, sum(x) > 10L, .by = g)), 0L)
  pending <- filter(fresh, g > 0L)
  breaks <- f80_breaks(filter(pending, sum(x) > 10L, dplyr::cur_group_id() > 0L))
  expect_length(breaks, 1L)
  expect_identical(breaks[[1]]$verb, "filter")
  expect_equal(breaks[[1]]$steps, 1L)
  breaks <- f80_breaks(filter_out(pending, sum(x) > 10L, .by = g))
  expect_length(breaks, 1L)
  expect_identical(breaks[[1]]$verb, "filter_out")
  # a logical sum stays in the plan
  flags <- tbl_gpu(tibble::tibble(g = c(1L, 1L, 2L), l = c(TRUE, FALSE, TRUE)), lazy = TRUE)
  res <- filter(filter(flags, g > 0L), sum(l) > 0L, .by = g)
  expect_true(has_pending_ops(res))
  expect_equal(f80_plain(res), f80_plain(dplyr::filter(collect(flags), sum(l) > 0L, .by = g)))
})

test_that("a lazy filter() with an integer sum and cur_group_id() matches dplyr", {
  skip_if_no_gpu()
  d <- tibble::tibble(g = c(1, 1, 2, 2), x = c(.Machine$integer.max, 5L, 50000L, 50000L))
  fns <- list(
    function(t) filter(t, x * sum(x) > 0L, dplyr::cur_group_id() > 0L, .by = g),
    function(t) filter(group_by(t, g), x * sum(x) > 0L, dplyr::cur_group_id() >= 1L),
    function(t) filter(t, sum(x) > 10L, dplyr::cur_group_id() == 1L)
  )
  for (k in seq_along(fns)) {
    cpu <- suppressWarnings(fns[[k]](d))
    lz <- suppressWarnings(fns[[k]](tbl_gpu(d, lazy = TRUE)))
    expect_true(is_lazy(lz), info = paste("case", k))
    got <- f80_plain(lz)
    expect_equal(got, f80_plain(cpu), info = paste("case", k))
    expect_false("..cur_group_id.." %in% names(got), info = paste("case", k))
  }
})

# --- a CPU rerun after the break starts from the computed table ---------------

# Counts the filter nodes lowered while `expr` runs: how often a user's pending
# `filter()` step is executed.
f80_filter_runs <- function(expr) {
  runs <- 0L
  real <- cuplyr:::lower_and_execute
  testthat::local_mocked_bindings(
    lower_and_execute = function(ast, ...) {
      if (identical(.subset2(ast, "type"), "filter")) runs <<- runs + 1L
      real(ast, ...)
    },
    .package = "cuplyr"
  )
  value <- expr
  list(value = value, runs = runs)
}

test_that("an overflow rerun after a lazy break runs the user's plan once", {
  skip_if_no_gpu()
  d <- tibble::tibble(g = c(1L, 1L, 2L), x = c(.Machine$integer.max, 5L, 7L))
  pending <- filter(tbl_gpu(d, lazy = TRUE), g > 0L)
  m <- f80_filter_runs(suppressWarnings(
    mutate(group_by(pending, g), s = sum(x), id = dplyr::cur_group_id())
  ))
  expect_identical(m$runs, 1L)
  expect_equal(f80_plain(m$value),
               f80_plain(mutate(group_by(d, g), s = sum(x), id = dplyr::cur_group_id())))
  f <- f80_filter_runs(suppressWarnings(
    filter(pending, x * sum(x) > 0L, dplyr::cur_group_id() > 0L, .by = g)
  ))
  expect_identical(f$runs, 1L)
  expect_equal(f80_plain(f$value),
               f80_plain(suppressWarnings(filter(d, x * sum(x) > 0L, dplyr::cur_group_id() > 0L, .by = g))))
})

# --- summarise(.by) notices ---------------------------------------------------

test_that("summarise(.by) notices count the user's steps and name the user's columns", {
  skip_if_no_gpu()
  d <- tibble::tibble(g = c(1L, 1L, 2L), i = c(.Machine$integer.max, 1L, 5L), v = c(1, 2, 3))
  fresh <- tbl_gpu(d, lazy = TRUE)
  for (fn in list(
    function(t) summarise(t, s = sum(i), .by = g),
    function(t) summarise(t, mx = max(i), .by = g),
    function(t) summarise(t, s = sum(i * 2L), .by = g),
    function(t) summarise(t, m = mean(v * 2), .by = g)
  )) {
    expect_length(f80_breaks(suppressWarnings(fn(fresh))), 0L)
  }
  pending <- filter(fresh, v > 0)
  breaks <- f80_breaks(summarise(pending, s = sum(i), m = mean(v), .by = g))
  expect_length(breaks, 1L)
  expect_equal(breaks[[1]]$steps, 1L)
  expect_identical(breaks[[1]]$reason, "an integer sum() (result type depends on the data): s")
  breaks <- f80_breaks(summarise(pending, mx = max(i), m = mean(v), .by = g))
  expect_length(breaks, 1L)
  expect_equal(breaks[[1]]$steps, 1L)
  expect_match(breaks[[1]]$reason, "an integer min()/max() (result type depends on the data): mx", fixed = TRUE)
  expect_no_match(breaks[[1]]$reason, "summarise_first", fixed = TRUE)
  expect_no_match(breaks[[1]]$reason, ", m", fixed = TRUE)
  # a double expression is a plan mutate: nothing breaks
  breaks <- f80_breaks(summarise(pending, m = mean(v * 2), .by = g))
  expect_length(breaks, 0L)
  # results are dplyr's
  expect_equal(f80_plain(summarise(pending, s = sum(i), mx = max(i), .by = g)),
               f80_plain(summarise(d, s = sum(i), mx = max(i), .by = g)))
})

# --- the join size check reads memory without the device properties ------------

test_that("gpu_memory_state() reads the device's memory without gpu_info()", {
  skip_if_no_gpu()
  testthat::local_mocked_bindings(
    gpu_info = function() stop("gpu_info() must not be called"),
    .package = "cuplyr"
  )
  st <- gpu_memory_state()
  expect_true(st$available)
  expect_gt(st$total_bytes, 0)
  expect_gte(st$total_bytes, st$free_bytes)
  expect_equal(st$used_bytes, st$total_bytes - st$free_bytes)
  # a lazy join of two fresh tables still makes its size check
  x <- tbl_gpu(data.frame(id = 1:10), lazy = TRUE)
  expect_no_error(left_join(x, x, by = "id"))
})
