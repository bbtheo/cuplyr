# Parity tests for on-the-fly `.by=` grouping. In mutate()/filter() `.by=` acts
# exactly like `group_by(<cols>) |> <verb>(...) |> ungroup()`. The slice family's
# `by=` is covered in test-dplyr-slice.R; only its grouped-`.data` error, fallback
# and one parity check per verb are here.

# =============================================================================
# mutate(.by=): window aggregates, scan/shift, ranks
# =============================================================================

test_dplyr_both("mutate(.by=) aggregate broadcast (mean) matches group_by()|>mutate()|>ungroup()",
                data.frame(g = c("a", "a", "b", "b", "b"), x = c(1, 2, 3, 4, 5)),
                function(d) dplyr::mutate(d, y = mean(x), .by = g))

test_dplyr_both("mutate(.by=) scan family (cumsum) matches dplyr, row order preserved on shuffled data",
                data.frame(g = c("b", "a", "b", "a", "b"), x = c(10, 20, 30, 40, 50)),
                function(d) dplyr::mutate(d, cs = cumsum(x), .by = g))

test_dplyr_both("mutate(.by=) shift family (lag/lead) matches dplyr",
                data.frame(g = c("a", "a", "a", "b", "b"), x = c(1, 2, 3, 4, 5)),
                function(d) dplyr::mutate(d, l = dplyr::lag(x), .by = g))

test_dplyr_both("mutate(.by=) rank family (min_rank/row_number) matches dplyr",
                data.frame(g = c("a", "a", "a", "b", "b"), x = c(3, 1, 2, 20, 10)),
                function(d) dplyr::mutate(d, r = dplyr::min_rank(x), rn = dplyr::row_number(), .by = g))

test_dplyr_both("mutate(.by=) with multi-column tidyselect (c(g, h)) matches dplyr",
                data.frame(g = c("a", "a", "b", "b"), h = c(1, 1, 2, 2), x = c(1, 2, 3, 4)),
                function(d) dplyr::mutate(d, y = mean(x), .by = c(g, h)))

test_dplyr_both("mutate(.by=) with tidyselect selector (starts_with) matches dplyr",
                data.frame(grp = c("a", "a", "b", "b"), other = c(1, 1, 2, 2), x = c(1, 2, 3, 4)),
                function(d) dplyr::mutate(d, y = mean(x), .by = dplyr::starts_with("g")))

test_dplyr_both("mutate(.by=) with a window-free expression is accepted and grouping is irrelevant",
                data.frame(g = c("a", "a", "b", "b"), x = c(1, 2, 3, 4)),
                function(d) dplyr::mutate(d, y = x + 1, .by = g))

test_that("mutate(.by=) always keeps the by-column even under .keep='none'", {
  skip_if_no_gpu()
  df <- data.frame(g = c("a", "a", "b", "b"), x = c(1, 2, 3, 4))

  result <- expect_dplyr_both(df, function(d) dplyr::mutate(d, y = x + 1, .by = g, .keep = "none"))
  expect_true("g" %in% names(result$gpu))
})

test_that("mutate(.by=) narrow n()/sum() single-dot shape still works via the general window path", {
  skip_if_no_gpu()
  df <- data.frame(g = c("a", "a", "b", "b", "b"), x = c(1, 2, 3, 4, 5))

  expect_dplyr_both(df, function(d) dplyr::mutate(d, n = dplyr::n(), .by = g))
  expect_dplyr_both(df, function(d) dplyr::mutate(d, s = sum(x), .by = g))
})

# =============================================================================
# filter(.by=): window/aggregate predicates
# =============================================================================

test_dplyr_both("filter(.by=) aggregate predicate (x > mean(x)) matches group_by()|>filter()|>ungroup()",
                data.frame(g = c("a", "a", "b", "b", "b"), x = c(1, 5, 3, 4, 100)),
                function(d) dplyr::filter(d, x > mean(x), .by = g))

test_that("filter(.by=) row_number()/n() predicates match dplyr", {
  skip_if_no_gpu()
  df <- data.frame(g = c("a", "a", "a", "b", "b"), x = c(1, 2, 3, 4, 5))

  expect_dplyr_both(df, function(d) dplyr::filter(d, dplyr::row_number() == 1, .by = g))
  expect_dplyr_both(df, function(d) dplyr::filter(d, dplyr::n() > 2, .by = g))
})

test_that("filter(.by=) preserves original row order on shuffled data", {
  skip_if_no_gpu()
  df <- data.frame(
    id = 1:6,
    g = c("b", "a", "b", "a", "b", "a"),
    x = c(10, 1, 20, 2, 30, 3)
  )

  result <- expect_dplyr_both(df, function(d) dplyr::filter(d, x > mean(x), .by = g))
  expect_equal(result$gpu$id, result$oracle$id)
})

test_dplyr_both("filter(.by=) with a window-free predicate is accepted and grouping is irrelevant",
                data.frame(g = c("a", "a", "b", "b"), x = c(1, 2, 3, 4)),
                function(d) dplyr::filter(d, x > 1, .by = g))

test_dplyr_both("filter(.by=) with multi-column tidyselect matches dplyr",
                data.frame(g = c("a", "a", "b", "b"), h = c(1, 1, 2, 2), x = c(1, 2, 3, 4)),
                function(d) dplyr::filter(d, x > mean(x), .by = c(g, h)))

# =============================================================================
# summarise(.by=): first-appearance group order
# =============================================================================
#
# summarise(.by=) emits its groups in order of first appearance, so unlike
# group_by() |> summarise() these comparisons need no `arrange_by=`.

test_that("summarise(.by=) emits groups in first-appearance order, not sorted key order", {
  skip_if_no_gpu()
  # "b" appears before "a" in the data -- group_by()|>summarise() would sort
  # ("a" before "b"); .by= must NOT.
  df <- data.frame(g = c("b", "a", "b", "a", "b"), x = c(10, 20, 30, 40, 50))

  result <- expect_dplyr_both(df, function(d) dplyr::summarise(d, s = sum(x), .by = g))
  expect_identical(result$gpu$g, c("b", "a"))
})

test_dplyr_both("summarise(.by=) with multiple aggregations matches dplyr",
                data.frame(g = c("b", "a", "b", "a", "b"), x = c(10, 20, 30, 40, 50)),
                function(d) dplyr::summarise(d, m = mean(x), s = sum(x), n = dplyr::n(), .by = g))

test_that("summarise(.by=) with multi-column tidyselect matches dplyr, first-appearance order", {
  skip_if_no_gpu()
  df <- data.frame(
    g = c("b", "a", "b", "a"), h = c(1, 2, 1, 2), x = c(10, 20, 30, 40)
  )

  result <- expect_dplyr_both(df, function(d) dplyr::summarise(d, s = sum(x), .by = c(g, h)))
  expect_identical(result$gpu$g, c("b", "a"))
})

test_that("summarise(.by=) with a computed aggregation sub-expression matches dplyr", {
  skip_if_no_gpu()
  df <- data.frame(g = c("b", "a", "b", "a", "b"), x = c(10, 20, 30, 40, 50))

  result <- expect_dplyr_both(df, function(d) dplyr::summarise(d, s = sum(x > 25), .by = g))
  expect_identical(result$gpu$g, c("b", "a"))
})

test_dplyr_both("summarise(.by=) on a 0-row table matches dplyr",
                data.frame(g = character(0), x = numeric(0)),
                function(d) dplyr::summarise(d, s = sum(x), .by = g))

# =============================================================================
# .by = NULL (explicit) is identical to omitting .by
# =============================================================================

test_dplyr_both("mutate(.by = NULL) is identical to omitting .by (whole-table aggregate)",
                data.frame(g = c("a", "a", "b", "b"), x = c(1, 2, 3, 4)),
                function(d) dplyr::mutate(d, y = mean(x), .by = NULL))

test_dplyr_both("filter(.by = NULL) is identical to omitting .by (whole-table aggregate)",
                data.frame(g = c("a", "a", "b", "b"), x = c(1, 2, 3, 4)),
                function(d) dplyr::filter(d, x > mean(x), .by = NULL))

test_dplyr_both("summarise(.by = NULL) is identical to omitting .by (group_by()-driven)",
                data.frame(g = c("a", "a", "b", "b"), x = c(1, 2, 3, 4)),
                function(d) dplyr::group_by(d, g) |> dplyr::summarise(s = sum(x), .by = NULL),
                arrange_by = "g")

# =============================================================================
# The result is ungrouped; `.by=` on a grouped table and unknown columns are errors
# =============================================================================

by_verbs <- list(
  mutate = function(d, by) dplyr::mutate(d, y = mean(x), .by = {{ by }}),
  filter = function(d, by) dplyr::filter(d, x > mean(x), .by = {{ by }}),
  summarise = function(d, by) dplyr::summarise(d, s = sum(x), .by = {{ by }})
)

for (verb in names(by_verbs)) {
  test_that(paste0(verb, "(.by=) result is always ungrouped (group_vars empty)"), {
    skip_if_no_gpu()
    df <- data.frame(g = c("a", "a", "b", "b"), x = c(1, 2, 3, 4))
    result <- by_verbs[[verb]](tbl_gpu(df), g)
    expect_identical(result$groups, character())
    expect_identical(dplyr::group_vars(result), character())
  })

  test_that(paste0(verb, "(.by=) with a nonexistent column raises a tidyselect error"), {
    skip_if_no_gpu()
    df <- data.frame(g = c("a", "b"), x = c(1, 2))
    expect_error(by_verbs[[verb]](tbl_gpu(df), zzz), "doesn't exist")
  })
}

by_grouped_errors <- list(
  "mutate(.by=) on a grouped tbl_gpu errors, matching dplyr's exact message" =
    function(d) dplyr::mutate(d, y = mean(x), .by = g),
  "filter(.by=) on a grouped tbl_gpu errors, matching dplyr's exact message" =
    function(d) dplyr::filter(d, x > mean(x), .by = g),
  "summarise(.by=) on a grouped tbl_gpu errors, matching dplyr's exact message" =
    function(d) dplyr::summarise(d, s = sum(x), .by = g),
  "mutate(.by=) grouped-error fires even with zero dots" =
    function(d) dplyr::mutate(d, .by = g),
  "filter(.by=) grouped-error fires even with zero dots" =
    function(d) dplyr::filter(d, .by = g),
  "summarise(.by=) grouped-error fires even with zero dots" =
    function(d) dplyr::summarise(d, .by = g),
  "slice(.by=) on a grouped tbl_gpu errors, matching dplyr's exact message" =
    function(d) dplyr::slice(d, 1, .by = g),
  "slice_head(by=) on a grouped tbl_gpu errors, matching dplyr's exact message" =
    function(d) dplyr::slice_head(d, n = 1, by = g),
  "slice_min(by=) on a grouped tbl_gpu errors, matching dplyr's exact message" =
    function(d) dplyr::slice_min(d, x, n = 1, by = g)
)

for (name in names(by_grouped_errors)) {
  test_that(name, {
    skip_if_no_gpu()
    call_verb <- by_grouped_errors[[name]]
    df <- data.frame(g = c("a", "a", "b", "b"), x = c(1, 2, 3, 4))
    arg <- if (grepl("^slice_", name)) "by" else ".by"
    msg <- sprintf("Can't supply `%s` when `.data` is a grouped data frame.", arg)
    expect_error(call_verb(dplyr::group_by(dplyr::as_tibble(df), g)), msg, fixed = TRUE)
    expect_error(call_verb(dplyr::group_by(tbl_gpu(df), g)), msg, fixed = TRUE)
  })
}

# =============================================================================
# `.by=` never falls back to the CPU
# =============================================================================

by_native <- list(
  "mutate(.by=) with window/aggregate expressions never triggers a fallback notification" = list(
    function(d) dplyr::mutate(d, y = mean(x), .by = g),
    function(d) dplyr::mutate(d, cs = cumsum(x), .by = g),
    function(d) dplyr::mutate(d, rn = dplyr::row_number(), .by = g),
    function(d) dplyr::mutate(d, l = dplyr::lag(x), .by = g),
    function(d) dplyr::mutate(d, y = x + 1, .by = g),
    function(d) dplyr::mutate(d, n = dplyr::n(), .by = g)
  ),
  "filter(.by=) with window/aggregate predicates never triggers a fallback notification" = list(
    function(d) dplyr::filter(d, x > mean(x), .by = g),
    function(d) dplyr::filter(d, dplyr::row_number() == 1, .by = g),
    function(d) dplyr::filter(d, x > 1, .by = g)
  ),
  "summarise(.by=) never triggers a fallback notification" = list(
    function(d) dplyr::summarise(d, s = sum(x), .by = g)
  ),
  "slice_head(by=)/slice_min(by=) never trigger a fallback notification" = list(
    function(d) dplyr::slice_head(d, n = 1, by = g),
    function(d) dplyr::slice_min(d, x, n = 1, by = g)
  )
)

for (name in names(by_native)) {
  test_that(name, {
    skip_if_no_gpu()
    withr::local_options(cuplyr.fallback = "error")
    df <- data.frame(g = c("b", "a", "b", "a", "b"), x = c(1, 2, 3, 4, 5))
    for (pipeline in by_native[[name]]) {
      expect_no_error(collect(pipeline(tbl_gpu(df))))
    }
  })
}

# =============================================================================
# slice_head()/slice_min()(by=): parity, ungrouped result
# =============================================================================

test_dplyr_both("slice_head(by=) matches dplyr and comes back ungrouped",
                data.frame(g = c("b", "a", "b", "a", "b"), x = c(10, 20, 30, 40, 50)),
                function(d) dplyr::slice_head(d, n = 1, by = g))

test_dplyr_both("slice_min(by=) matches dplyr and comes back ungrouped",
                data.frame(g = c("b", "a", "b", "a", "b"), x = c(10, 5, 30, 2, 1)),
                function(d) dplyr::slice_min(d, x, n = 1, by = g))

# =============================================================================
# 0-row table
# =============================================================================

test_that("mutate(.by=)/filter(.by=) on a 0-row table match dplyr", {
  skip_if_no_gpu()
  df <- data.frame(g = character(0), x = numeric(0))

  expect_dplyr_both(df, function(d) dplyr::mutate(d, y = mean(x), .by = g))
  expect_dplyr_both(df, function(d) dplyr::filter(d, x > mean(x), .by = g))
})
