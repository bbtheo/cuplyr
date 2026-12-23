# Window functions inside mutate(), compared with dplyr 1.2.1: the cumulative
# functions, lag()/lead(), row_number(), consecutive_id(), ntile() and the
# aggregates. The rank family is in test-dplyr-rank.R, order_by() and
# lag(order_by = ) in test-dplyr-order-by.R.
#
# An NA is sticky: every later cumulative value of its group is NA, and so is
# an aggregate over the group (na.rm = FALSE).

by_g <- function(d) dplyr::group_by(d, g)

na_df <- data.frame(
  id = 1:10,
  g = c("a", "a", "a", "b", "b", "b", "b", "c", "c", "c"),
  x = c(1, 2, NA, 4, 5, 6, NA, 8, 9, 10)
)
seq_df <- data.frame(id = 1:6, g = c("a", "a", "a", "b", "b", "b"), x = c(1, 2, 3, 4, 5, 6))
lgl_df <- data.frame(
  g = c("a", "a", "a", "a", "b", "b", "b", "b"),
  x = c(TRUE, TRUE, NA, TRUE, FALSE, NA, TRUE, FALSE)
)
runs_df <- data.frame(
  g = c("a", "a", "a", "a", "a", "b", "b", "b", "b"),
  x = c(1, NA, NA, 2, 2, 1, 2, 2, NA)
)
agg_df <- data.frame(g = c("a", "a", "a", "b", "b"), x = c(30, 10, 20, 5, 1))

# Each case runs on the ungrouped and on the grouped table, eager and lazy.
window_mutate_cases <- list(
  "cumsum()/cummax()/cummin()/cumprod() with NAs" = list(na_df, function(d) {
    dplyr::mutate(d, cs = cumsum(x), mx = cummax(x), mn = cummin(x), pr = cumprod(x))
  }),
  "cummean() with NAs" = list(na_df, function(d) dplyr::mutate(d, cm = dplyr::cummean(x))),
  "cumall()/cumany() with NAs" = list(lgl_df, function(d) {
    dplyr::mutate(d, ca = dplyr::cumall(x), cy = dplyr::cumany(x))
  }),
  "lag()/lead()" = list(na_df, function(d) {
    dplyr::mutate(d, lg = dplyr::lag(x), ld = dplyr::lead(x))
  }),
  "row_number()" = list(seq_df, function(d) dplyr::mutate(d, rn = dplyr::row_number())),
  "consecutive_id() with NA runs" = list(runs_df, function(d) {
    dplyr::mutate(d, cid = dplyr::consecutive_id(x))
  }),
  "ntile()" = list(seq_df, function(d) dplyr::mutate(d, y = dplyr::ntile(x, 2))),
  "ntile() with NAs, a group size that is no multiple of n, and no x" = list(
    data.frame(g = c("a", "a", "a", "a", "a", "b", "b", "b"),
               x = c(5, 3, NA, 1, 4, 10, 20, 30)),
    function(d) dplyr::mutate(d, nt = dplyr::ntile(x, 3), nt2 = dplyr::ntile(n = 2))
  ),
  "min_rank()" = list(agg_df, function(d) dplyr::mutate(d, r = dplyr::min_rank(x))),
  "sum()/min()/max()/n()" = list(agg_df, function(d) {
    dplyr::mutate(d, s = sum(x), mn = min(x), mx = max(x), cnt = dplyr::n())
  }),
  "mean()/sum()/min()/max() with NAs" = list(na_df, function(d) {
    dplyr::mutate(d, m = mean(x), s = sum(x), mn = min(x), mx = max(x))
  }),
  "sum(na.rm = )" = list(
    data.frame(g = c("a", "a", "b", "b", "c"), x = c(1, NA, NA, NA, 5)),
    function(d) dplyr::mutate(d, s = sum(x, na.rm = TRUE), s_na = sum(x, na.rm = FALSE))
  ),
  # NA for the single-row group
  "sd()/var()" = list(
    data.frame(g = c("a", "a", "a", "b", "b", "c"), x = c(1, 2, 3, 10, 20, 7)),
    function(d) dplyr::mutate(d, sdv = sd(x), vr = var(x))
  ),
  "first()/last()/nth()" = list(agg_df, function(d) {
    dplyr::mutate(d, f = dplyr::first(x), l = dplyr::last(x), n2 = dplyr::nth(x, 2))
  }),
  "nth() from the end and out of range" = list(agg_df, function(d) {
    dplyr::mutate(d, m1 = dplyr::nth(x, -1), m2 = dplyr::nth(x, -2),
                  big = dplyr::nth(x, 10), negbig = dplyr::nth(x, -10))
  }),
  "first()/last() with NA at the picked position" = list(
    data.frame(g = c("a", "a", "b", "b", "b"), x = c(NA, 2, 3, 5, NA)),
    function(d) dplyr::mutate(d, f = dplyr::first(x), l = dplyr::last(x))
  ),
  "a window function in arithmetic" = list(seq_df, function(d) {
    dplyr::mutate(d, delta = x - dplyr::lag(x), centered = x - mean(x))
  }),
  "nested window functions" = list(seq_df, function(d) {
    dplyr::mutate(d, z = dplyr::lag(cumsum(x)))
  }),
  "dots that use earlier window dots" = list(seq_df, function(d) {
    dplyr::mutate(d, rn = dplyr::row_number(), cs = cumsum(x), lg = dplyr::lag(cs),
                  delta = cs - lg)
  }),
  "cumsum() next to mean()" = list(seq_df, function(d) {
    dplyr::mutate(d, cs = cumsum(x), y = x - mean(x))
  }),
  "single-row groups" = list(
    data.frame(g = c("a", "b", "b", "c", "c", "c"), x = c(1, 2, 3, 4, 5, 6)),
    function(d) {
      dplyr::mutate(d, cs = cumsum(x), lg = dplyr::lag(x), ld = dplyr::lead(x),
                    rn = dplyr::row_number())
    }
  ),
  "no rows" = list(data.frame(g = character(0), x = numeric(0)), function(d) {
    dplyr::mutate(d, cs = cumsum(x), lg = dplyr::lag(x), rn = dplyr::row_number())
  })
)

for (case in names(window_mutate_cases)) {
  df <- window_mutate_cases[[case]][[1]]
  pipeline <- window_mutate_cases[[case]][[2]]

  test_that(paste0("mutate() matches dplyr, ungrouped: ", case), {
    skip_if_no_gpu()
    expect_same_both_modes(df, pipeline)
  })

  test_that(paste0("mutate() matches dplyr, grouped: ", case), {
    skip_if_no_gpu()
    expect_same_both_modes(df, function(d) pipeline(by_g(d)))
  })
}

test_that("window mutate() of a one-column table, with and without rows, matches dplyr", {
  skip_if_no_gpu()
  for (x in list(c(1, 2, NA, 4, 5), numeric(0))) {
    expect_same_both_modes(data.frame(x = x), function(d) {
      dplyr::mutate(d, cs = cumsum(x), lg = dplyr::lag(x), rn = dplyr::row_number())
    }, info = paste(length(x), "rows"))
  }
})

test_that("lag()/lead() with n=/default= preserve row order on shuffled grouped data", {
  skip_if_no_gpu()
  df <- data.frame(
    id = 1:9,
    g = c("b", "a", "c", "a", "b", "c", "a", "b", "c"),
    x = c(10, 1, 100, 2, 20, 200, 3, 30, 300)
  )
  expect_same_both_modes(df, function(d) {
    by_g(d) |>
      dplyr::mutate(
        lg1 = dplyr::lag(x),
        lg2 = dplyr::lag(x, n = 2, default = -1),
        ld1 = dplyr::lead(x),
        ld2 = dplyr::lead(x, n = 2, default = -1)
      )
  })
})

test_that(".keep='used'/'unused' with a window dot keeps dplyr's columns", {
  skip_if_no_gpu()
  used <- function(d) by_g(d) |> dplyr::mutate(cs = cumsum(x), .keep = "used")
  unused <- function(d) by_g(d) |> dplyr::mutate(cs = cumsum(x), .keep = "unused")
  expect_same_both_modes(seq_df, used)
  expect_same_both_modes(seq_df, unused)
  expect_setequal(names(used(seq_df)), c("g", "x", "cs"))
  expect_setequal(names(unused(seq_df)), c("g", "id", "cs"))
})
