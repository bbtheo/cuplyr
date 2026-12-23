# The rank family inside mutate() (min_rank(), dense_rank(), percent_rank(),
# cume_dist(), row_number(x)) against dplyr. All five are one sort, a groupby scan
# and a scatter back to the original row order (inst/binding/src/ops_window.cpp).
#
# percent_rank() is (min_rank - 1) / (n_non_NA - 1): a group with one non-NA value
# gives NaN, where cudf's own ONE_NORMALIZED rank gives 0. cume_dist() of such a
# group is 1. An NA value has rank NA. The oracle compares NaN positions.

rank_all <- function(d) {
  dplyr::mutate(
    d,
    mr = dplyr::min_rank(y), dr = dplyr::dense_rank(y), rn = dplyr::row_number(y),
    pr = dplyr::percent_rank(y), cd = dplyr::cume_dist(y)
  )
}

test_dplyr_both("rank family with ties + NAs matches dplyr, ungrouped",
  data.frame(y = c(3, 1, NA, 1, 5, NA, 2)), rank_all)

# every case below is grouped by g
rank_grouped_cases <- list(
  "ties + NAs" = data.frame(
    id = 1:9,
    g = c("a", "b", "a", "b", "a", "b", "a", "b", "a"),
    y = c(3, 1, 1, NA, 5, 2, NA, 6, 2)
  ),
  "groups with exactly one non-NA value" = data.frame(g = c("x", "y", "y"), y = c(5, 1, NA)),
  "an all-NA group" = data.frame(g = c("a", "a", "a", "b"), y = c(NA_real_, NA_real_, NA_real_, 1)),
  "shuffled rows" = data.frame(
    id = 1:9,
    g = c("b", "a", "c", "a", "b", "c", "a", "b", "c"),
    y = c(10, 1, 100, 2, 20, 200, 3, 30, 300)
  ),
  "single-row groups" = data.frame(g = c("a", "b", "b", "c", "c", "c"), y = c(1, 2, 3, 4, 5, 6)),
  "a 0-row table" = data.frame(g = character(0), y = numeric(0))
)
for (nm in names(rank_grouped_cases)) {
  test_dplyr_both(paste("rank family matches dplyr, grouped:", nm), rank_grouped_cases[[nm]],
                  function(d) rank_all(dplyr::group_by(d, g)))
}

# (NaN; no other rank function in the call)
test_dplyr_both("percent_rank() alone, in groups with one non-NA value",
  rank_grouped_cases[["groups with exactly one non-NA value"]],
  function(d) dplyr::mutate(dplyr::group_by(d, g), pr = dplyr::percent_rank(y)))

test_dplyr_both("rank family on an ungrouped 0-row table matches dplyr",
  data.frame(y = numeric(0)), rank_all)

test_dplyr_both("rank family combined with cumsum()/lag() in one mutate() call matches dplyr",
  data.frame(g = c("a", "a", "a", "b", "b", "b"), x = c(3, 1, 2, 6, 4, 5)),
  function(d) {
    d |> dplyr::group_by(g) |> dplyr::mutate(
      mr = dplyr::min_rank(x),
      cs = cumsum(x),
      lg = dplyr::lag(x),
      delta = mr - dplyr::min_rank(dplyr::lag(x, default = 0))
    )
  })
