# The CPU fallback of whole verbs (gpu_fallback(), R/fallback.R): collect with
# grouping restored, run dplyr's verb, upload the result with the groups, exec
# mode and factor levels of the input. Also the list of verbs that must stay native.

fallback_df <- tibble::tibble(
  g = c(1, 1, 2, 2, 3),
  x = c(10, 20, 30, 40, 50),
  s = c("a", "b", "a", "b", "a")
)

# =============================================================================
# Verbs that take a data frame to a data frame
# =============================================================================

fallback_verb_cases <- list(
  reframe = function(d) dplyr::reframe(d, mx = unique(x), .by = g),
  slice = function(d) dplyr::group_by(d, g) |> dplyr::slice(1),
  slice_head = function(d) dplyr::group_by(d, g) |> dplyr::slice_head(n = 1),
  slice_tail = function(d) dplyr::group_by(d, g) |> dplyr::slice_tail(n = 1),
  slice_min = function(d) dplyr::slice_min(d, x, n = 1, by = g),
  slice_max = function(d) dplyr::slice_max(d, x, n = 1, by = g),
  slice_sample = function(d) {
    set.seed(42)
    dplyr::slice_sample(d, n = 3)
  },
  group_modify = function(d) {
    dplyr::group_modify(dplyr::group_by(d, g), ~ dplyr::summarise(.x, s = sum(x)))
  }
)
for (nm in names(fallback_verb_cases)) {
  test_dplyr_both(sprintf("%s() fallback matches dplyr oracle", nm), fallback_df,
                  fallback_verb_cases[[nm]], arrange_by = if (nm == "slice_sample") c("g", "x") else "g")
}

rows_df <- tibble::tibble(id = 1:3, v = c("a", "b", "c"))

test_dplyr_both("rows_insert() adds new rows matching dplyr", rows_df,
                function(d) dplyr::rows_insert(d, tibble::tibble(id = 4, v = "d"), by = "id", copy = TRUE))

test_dplyr_both("rows_append() adds rows matching dplyr", rows_df,
                function(d) dplyr::rows_append(d, tibble::tibble(id = 4, v = "d"), copy = TRUE))

test_dplyr_both("rows_upsert() updates and inserts rows matching dplyr", rows_df,
                function(d) {
                  dplyr::rows_upsert(d, tibble::tibble(id = c(1, 4), v = c("Z", "d")), by = "id", copy = TRUE)
                })

test_dplyr_both("rows_delete() removes rows matching dplyr", rows_df,
                function(d) dplyr::rows_delete(d, tibble::tibble(id = 1), by = "id", copy = TRUE))

test_that("rows_update(), rows_patch() and group_trim() match the dplyr oracle (native)", {
  skip_if_no_gpu()
  y <- tibble::tibble(g = 1, s = "a", x = 999)
  expect_dplyr_native(fallback_df, function(d) dplyr::rows_update(d, y, by = c("g", "s"), copy = TRUE))
  expect_dplyr_native(fallback_df, function(d) dplyr::rows_patch(d, y, by = c("g", "s"), copy = TRUE))
  expect_dplyr_native(fallback_df, function(d) {
    dplyr::group_trim(dplyr::filter(dplyr::group_by(d, g), g != 2))
  })
})

test_dplyr_both("do() with an unnamed expression matches dplyr on ungrouped input",
                fallback_df, function(d) dplyr::do(d, head(., 2)))

test_dplyr_both("do() with an unnamed expression matches dplyr on grouped input (per-group dispatch)",
                fallback_df, function(d) dplyr::group_by(d, g) |> dplyr::do(head(., 1)))

test_that("sample_n() and sample_frac() draw a seeded sample matching dplyr", {
  skip_if_no_gpu()
  expect_dplyr_both(fallback_df, function(d) {
    set.seed(123)
    suppressWarnings(dplyr::sample_n(d, 3))
  })
  expect_dplyr_both(fallback_df, function(d) {
    set.seed(123)
    suppressWarnings(dplyr::sample_frac(d, 0.6))
  })
})

test_that("rows_*() stay native with a GPU `y`, and reject in_place = TRUE", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  gt <- tbl_gpu(rows_df)
  insert <- tbl_gpu(tibble::tibble(id = 4L, v = "d"))
  update <- tbl_gpu(tibble::tibble(id = 1L, v = "Z"))
  upsert <- tbl_gpu(tibble::tibble(id = c(1L, 4L), v = c("Z", "d")))
  delete <- tbl_gpu(tibble::tibble(id = 1L))

  expect_no_error(collect(dplyr::rows_insert(gt, insert, by = "id")))
  expect_no_error(collect(dplyr::rows_append(gt, insert)))
  expect_no_error(collect(dplyr::rows_update(gt, update, by = "id")))
  expect_no_error(collect(dplyr::rows_patch(gt, update, by = "id")))
  expect_no_error(collect(dplyr::rows_upsert(gt, upsert, by = "id")))
  expect_no_error(collect(dplyr::rows_delete(gt, delete, by = "id")))

  for (verb in list(dplyr::rows_insert, dplyr::rows_update, dplyr::rows_patch, dplyr::rows_upsert,
                    dplyr::rows_delete)) {
    expect_error(verb(gt, update, by = "id", in_place = TRUE), "in_place")
  }
  expect_error(dplyr::rows_append(gt, update, in_place = TRUE), "in_place")
  expect_error(
    dplyr::rows_update(gt, tibble::tibble(id = 1, v = "Z"), by = "id", copy = TRUE, in_place = TRUE),
    "in_place"
  )
})

# =============================================================================
# Verbs whose result a tbl_gpu can't hold: a list, or a list-column
# =============================================================================

test_that("nest_join(), do(name = ), group_nest() and nest_by() return a plain list-column data frame", {
  skip_if_no_gpu()
  y <- tibble::tibble(g = c(1, 2), extra = c("A", "B"))
  cases <- list(
    nest_join = function(d) {
      dplyr::nest_join(dplyr::distinct(dplyr::select(d, g)), y, by = "g", copy = TRUE)
    },
    do = function(d) dplyr::do(dplyr::group_by(d, g), top_x = max(.$x)),
    group_nest = function(d) dplyr::group_nest(dplyr::group_by(d, g)),
    nest_by = function(d) dplyr::nest_by(d, g)
  )
  for (nm in names(cases)) {
    result <- cases[[nm]](tbl_gpu(fallback_df))
    expect_false(is_tbl_gpu(result), info = nm)
    expect_true(any(vapply(result, is.list, logical(1))), info = nm)
    expect_equal(nrow(result), nrow(cases[[nm]](fallback_df)), info = nm)
  }
})

test_that("group_map() returns a plain list matching dplyr", {
  skip_if_no_gpu()
  result <- tbl_gpu(fallback_df) |> dplyr::group_by(g) |> dplyr::group_map(~ sum(.x$x))
  expect_type(result, "list")
  expect_false(is_tbl_gpu(result))
  expect_equal(result, dplyr::group_map(dplyr::group_by(fallback_df, g), ~ sum(.x$x)))
})

# =============================================================================
# Grouping, exec mode, factors and the cuplyr.fallback option
# =============================================================================

test_that("gpu_fallback() restores pre-existing group_by() grouping", {
  skip_if_no_gpu()
  expect_dplyr_both(fallback_df, function(d) d |> dplyr::group_by(s) |> dplyr::count(), arrange_by = "s")
  expect_dplyr_both(fallback_df, function(d) d |> dplyr::group_by(g) |> dplyr::slice_min(x, n = 1),
                    arrange_by = "g")
})

test_that("fallback verbs materialize pending lazy ops and restore lazy exec_mode", {
  skip_if_no_gpu()
  lazy_gt <- tbl_gpu(fallback_df, lazy = TRUE) |> dplyr::filter(x > 10)
  expect_true(is_lazy(lazy_gt))
  expect_true(has_pending_ops(lazy_gt))

  result <- lazy_gt |> dplyr::reframe(z = unique(x), .by = g)
  expect_true(is_tbl_gpu(result))
  expect_true(is_lazy(result))
  expect_false(has_pending_ops(result))
  oracle <- dplyr::reframe(dplyr::filter(fallback_df, x > 10), z = unique(x), .by = g)
  expect_equal(dplyr::arrange(collect(result), z), dplyr::arrange(oracle, z))

  eager <- tbl_gpu(fallback_df, lazy = FALSE) |> dplyr::reframe(z = unique(x), .by = g)
  expect_true(is_tbl_gpu(eager))
  expect_false(is_lazy(eager))
})

test_dplyr_both("factor columns round-trip through a fallback verb",
                tibble::tibble(g = c(1, 1, 2), f = factor(c("lo", "hi", "lo"), levels = c("lo", "hi"))),
                function(d) dplyr::reframe(d, f, grp = g))

test_that("options(cuplyr.fallback = ): 'warn' warns, 'error' stops, the default is silent", {
  skip_if_no_gpu()
  gt <- tbl_gpu(fallback_df)
  y <- tibble::tibble(g = c(1, 2), extra = c("A", "B"))

  withr::local_options(cuplyr.fallback = "warn")
  expect_warning(dplyr::reframe(gt, z = unique(x), .by = g), "reframe.*fell back to CPU evaluation")
  expect_warning(dplyr::do(gt, head(., 1)), "fell back to CPU evaluation")
  expect_warning(
    gt |> dplyr::select(g) |> dplyr::distinct() |> dplyr::nest_join(y, by = "g", copy = TRUE),
    "fell back to CPU evaluation"
  )
  withr::local_options(cuplyr.fallback = "error")
  expect_error(dplyr::reframe(gt, z = unique(x), .by = g), "reframe.*fell back to CPU evaluation")
  withr::local_options(cuplyr.fallback = NULL)
  expect_no_warning(dplyr::reframe(gt, z = unique(x), .by = g))
})

# =============================================================================
# Verbs that never fall back
# =============================================================================

test_that("GPU-native verbs never trigger a fallback notification", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  gt <- tbl_gpu(fallback_df)
  grouped <- dplyr::group_by(gt, g)

  expect_no_warning(
    gt |>
      dplyr::filter(x > 10) |>
      dplyr::mutate(y = x * 2) |>
      dplyr::select(g, y) |>
      dplyr::arrange(g) |>
      dplyr::group_by(g) |>
      dplyr::summarise(total = sum(y), .groups = "drop") |>
      dplyr::ungroup() |>
      collect()
  )

  expect_no_error(gt |> dplyr::distinct())
  expect_no_error(gt |> dplyr::distinct(g))
  expect_no_error(gt |> dplyr::distinct(g, .keep_all = TRUE))
  expect_no_error(gt |> dplyr::distinct(z = x + 1))
  expect_no_error(grouped |> dplyr::distinct(x))

  expect_no_error(gt |> dplyr::rename(y2 = x))
  expect_no_error(gt |> dplyr::rename_with(toupper))
  expect_no_error(gt |> dplyr::relocate(s))
  expect_no_error(gt |> dplyr::select(renamed = x, g))
  expect_no_error(gt |> dplyr::pull(x))

  expect_no_error(gt |> dplyr::transmute(z = x * 2))
  expect_no_error(gt |> dplyr::transmute(z = x * 2, g))
  expect_no_error(gt |> dplyr::mutate(z = x * 2, .keep = "used"))
  expect_no_error(gt |> dplyr::mutate(z = x * 2, .after = g))
  expect_no_error(capture.output(dplyr::glimpse(gt)))

  expect_no_error(gt |> dplyr::count(g))
  expect_no_error(gt |> dplyr::count())
  expect_no_error(gt |> dplyr::count(g, wt = x, sort = TRUE))
  expect_no_error(grouped |> dplyr::tally())
  expect_no_error(gt |> dplyr::add_count(g))
  expect_no_error(grouped |> dplyr::add_tally())
})

test_that("semi_join(), anti_join() and cross_join() never trigger a fallback notification", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  gt <- tbl_gpu(fallback_df)
  y_small <- tbl_gpu(tibble::tibble(g = c(1, 3)))

  expect_no_error(gt |> dplyr::semi_join(y_small, by = "g"))
  expect_no_error(gt |> dplyr::anti_join(y_small, by = "g"))
  expect_no_error(gt |> dplyr::semi_join(y_small, by = "g", na_matches = "never"))
  expect_no_error(gt |> dplyr::anti_join(y_small, by = "g", na_matches = "never"))
  expect_no_error(gt |> dplyr::group_by(g) |> dplyr::semi_join(y_small, by = "g"))
  expect_no_error(gt |> as_lazy() |> dplyr::semi_join(y_small, by = "g") |> collect())

  k <- tibble::tibble(k = 1:2)
  expect_no_error(gt |> dplyr::cross_join(tbl_gpu(k)))
  expect_no_error(gt |> dplyr::group_by(g) |> dplyr::cross_join(tbl_gpu(k)))
  expect_no_error(gt |> as_lazy() |> dplyr::cross_join(tbl_gpu(k)) |> collect())
  expect_no_error(gt |> dplyr::cross_join(k, copy = TRUE))
})

test_that("the set operations never trigger a fallback notification", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  gt <- tbl_gpu(fallback_df) |> dplyr::select(g)
  y_df <- tibble::tibble(g = c(1, 9))
  y_small <- tbl_gpu(y_df)

  for (op in list(dplyr::union, dplyr::union_all, dplyr::intersect, dplyr::setdiff, dplyr::symdiff,
                  dplyr::setequal)) {
    expect_no_error(op(gt, y_small))
  }
  # a plain data frame `y` is uploaded (these generics have no `copy =`)
  expect_no_error(gt |> dplyr::union(y_df))
  expect_no_error(gt |> as_lazy() |> dplyr::intersect(y_small) |> collect())
})
