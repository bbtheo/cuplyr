# Window and aggregate functions inside filter(), compared with dplyr 1.2.1.
#
# Every dot is evaluated on the original rows and the results are combined with
# AND: a later dot's cumsum() still sees the rows an earlier dot drops. The kept
# rows stay in their original order, also on a grouped table.

by_g <- function(d) dplyr::group_by(d, g)

# rows not sorted by group
shuffled_df <- data.frame(
  id = 1:9,
  g = c("b", "a", "c", "a", "b", "c", "a", "b", "c"),
  x = c(10, 1, 100, 2, 20, 200, 3, 30, 300)
)
grouped_df <- data.frame(g = c("a", "a", "a", "b", "b", "b", "b"), x = c(1, 2, 3, 4, 5, 6, 7))

window_filter_cases <- list(
  "x > mean(x)" = list(grouped_df, function(d) dplyr::filter(d, x > mean(x))),
  "x > mean(x), one column" = list(
    data.frame(x = c(1, 2, 3, 4)), function(d) dplyr::filter(d, x > mean(x))
  ),
  "x > mean(x), grouped" = list(grouped_df, function(d) by_g(d) |> dplyr::filter(x > mean(x))),
  "n() > 2" = list(grouped_df, function(d) dplyr::filter(d, dplyr::n() > 2)),
  "n() > 2, grouped" = list(grouped_df, function(d) by_g(d) |> dplyr::filter(dplyr::n() > 2)),
  "row_number() == 1" = list(grouped_df, function(d) dplyr::filter(d, dplyr::row_number() == 1)),
  "row_number() == 1, grouped" = list(
    grouped_df, function(d) by_g(d) |> dplyr::filter(dplyr::row_number() == 1)
  ),
  "row_number() <= 3, grouped" = list(
    grouped_df, function(d) by_g(d) |> dplyr::filter(dplyr::row_number() <= 3)
  ),
  # lag() is NA in the first row (of each group), which filter() drops
  "lag(x) > 0" = list(
    data.frame(x = c(1, -1, 2, -2, 3)), function(d) dplyr::filter(d, dplyr::lag(x) > 0)
  ),
  "lag(x) > 0, grouped" = list(
    data.frame(g = c("a", "a", "a", "b", "b", "b"), x = c(1, -1, 2, 3, -3, 4)),
    function(d) by_g(d) |> dplyr::filter(dplyr::lag(x) > 0)
  ),
  "a window dot before a plain one" = list(
    data.frame(x = c(1, 5, 2, 8, 3, 9, 1, 2)), function(d) dplyr::filter(d, cumsum(x) < 10, x > 2)
  ),
  "two window dots, grouped" = list(
    grouped_df, function(d) by_g(d) |> dplyr::filter(x > mean(x) - 10, dplyr::n() > 2)
  ),
  "a window and a plain condition in one dot, grouped" = list(
    data.frame(g = c("a", "a", "a", "b", "b", "b"), x = c(1, 5, 3, 10, 2, 8),
               y = c(1, 10, 1, 10, 1, 10)),
    function(d) by_g(d) |> dplyr::filter(x > mean(x) & y < 5)
  ),
  "shuffled rows" = list(shuffled_df, function(d) dplyr::filter(d, x > mean(x))),
  "shuffled rows, grouped" = list(shuffled_df, function(d) by_g(d) |> dplyr::filter(x > mean(x))),
  "no rows" = list(grouped_df[0, ], function(d) dplyr::filter(d, x > mean(x))),
  "no rows, grouped" = list(grouped_df[0, ], function(d) by_g(d) |> dplyr::filter(x > mean(x))),
  "single-row groups" = list(
    data.frame(g = c("a", "b", "c"), x = c(5, 10, 15)),
    function(d) by_g(d) |> dplyr::filter(x > mean(x))
  ),
  "every group filtered out" = list(
    data.frame(g = c("a", "a", "b", "b"), x = c(100, 200, 1, 2)),
    function(d) by_g(d) |> dplyr::filter(x > mean(x) * 10)
  ),
  "one group filtered out" = list(
    data.frame(g = c("a", "a", "b", "b"), x = c(100, 200, 1, 30)),
    function(d) by_g(d) |> dplyr::filter(x < mean(x) * 0.5)
  )
)

for (case in names(window_filter_cases)) {
  test_that(paste0("window filter() matches dplyr: ", case), {
    skip_if_no_gpu()
    expect_same_both_modes(window_filter_cases[[case]][[1]], window_filter_cases[[case]][[2]])
  })
}

test_that("filter(x > 0, cumsum(x) < 10) evaluates every dot against the ORIGINAL data, then ANDs (not sequential)", {
  skip_if_no_gpu()
  # over the x > 0 rows alone cumsum() would be 3, 6, 9, 12 and drop the last
  # row; over all rows it stays below 10
  df <- data.frame(x = c(-5, 3, -5, 3, -5, 3, -5, 3))
  pipeline <- function(d) dplyr::filter(d, x > 0, cumsum(x) < 10)
  expect_equal(pipeline(df)$x, c(3, 3, 3, 3))
  expect_same_both_modes(df, pipeline)
})

test_that("filter(min_rank(desc(desc(x))) <= 2): a nested desc() falls back and works end-to-end", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn")
  # a single desc() is native, a nested one is not
  df <- data.frame(x = c(3, 1, 2))
  pipeline <- function(d) dplyr::filter(d, dplyr::min_rank(dplyr::desc(dplyr::desc(x))) <= 2)
  expect_warning(expect_same_as_dplyr(df, pipeline), "fell back to CPU evaluation")
})

# Every window kind in the registry can be lowered (window_spec_lowerable(),
# R/lower.R), so the fallback for one that can't needs a made-up op.
test_that("a window spec gpu_window() can't lower falls back to CPU evaluation with a notification, not a crash", {
  skip_if_no_gpu()
  # what the CPU re-run of the filter() call finds
  bogus_win <- function(x) x
  registry <- ir_call_registry
  registry[["bogus_win"]] <- list(
    arity = 1L, parse = NULL, type = type_arg1, lower = NULL,
    window = list(kind = "unsupported_kind_for_test")
  )
  testthat::local_mocked_bindings(ir_call_registry = registry, .package = "cuplyr")

  withr::local_options(cuplyr.fallback = "warn")
  expect_warning(
    result <- tbl_gpu(data.frame(x = c(1, 2, 3, 4, 5))) |>
      dplyr::filter(bogus_win(x) > 2) |>
      collect(),
    "fell back to CPU evaluation"
  )
  expect_equal(sort(result$x), c(3, 4, 5))
})
