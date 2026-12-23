# filter() against dplyr, eager and lazy, on columns that carry NAs.
# test-filter.R has the basic operators, constant masks and the fallback notifier.

oracle_filter_df <- function() {
  data.frame(
    x = c(5, NA, 3, 8, NA, 1, 9, 4, 6, 2),
    y = c(2, 4, NA, 1, 6, 3, 20, 4, NA, 5),
    z = c(1, 10, 2, 3, 20, 5, NA, 8, 4, 7),
    s = c("banana", "apple", NA, "cherry", "date", NA, "fig", "grape", "honeydew", "kiwi"),
    i = c(1L, 2L, 3L, NA, 5L, 6L, 7L, NA, 9L, 10L),
    flag = c(TRUE, FALSE, NA, TRUE, FALSE, TRUE, NA, FALSE, TRUE, FALSE),
    stringsAsFactors = FALSE
  )
}

test_dplyr_cases(oracle_filter_df(),
  # compound predicates
  "filter() compound & matches dplyr" = function(d) dplyr::filter(d, x > 2 & y < 5),
  "filter() compound | matches dplyr" = function(d) dplyr::filter(d, x > 6 | y > 6),
  "filter() ! (negation) matches dplyr" = function(d) dplyr::filter(d, !(x > 4)),
  "filter() nested x > 2 & (y < 5 | z == 1) matches dplyr" =
    function(d) dplyr::filter(d, x > 2 & (y < 5 | z == 1)),
  "filter() deeply nested compound predicate matches dplyr" =
    function(d) dplyr::filter(d, (x > 1 & x < 9) | (is.na(x) & (y > 2 | z == 1))),
  "filter() mixes column-vs-column and column-vs-scalar predicates" =
    function(d) dplyr::filter(d, x > y & z < 10),
  "filter() (x - y) > 0 style arithmetic-in-predicate matches dplyr" =
    function(d) dplyr::filter(d, (x - y) > 0),
  "filter() multiple dots (implicit AND) matches dplyr" =
    function(d) dplyr::filter(d, x > 1, y < 10),
  "filter() multiple dots mixed with a compound expression dot matches dplyr" =
    function(d) dplyr::filter(d, x > 1, y < 10 | is.na(y)),

  # NA: a row whose predicate is NA is dropped
  "filter() x > 5 drops NA rows like dplyr" = function(d) dplyr::filter(d, x > 5),
  "filter() is.na(x) matches dplyr" = function(d) dplyr::filter(d, is.na(x)),
  "filter() !is.na(x) matches dplyr" = function(d) dplyr::filter(d, !is.na(x)),
  "filter() x > 2 | is.na(x) matches dplyr (NA rescued by OR)" =
    function(d) dplyr::filter(d, x > 2 | is.na(x)),
  "filter() is.na() on a string column matches dplyr" = function(d) dplyr::filter(d, is.na(s)),
  "filter() is.na() on a logical column matches dplyr" = function(d) dplyr::filter(d, is.na(flag)),
  "filter() on a logical column directly (flag) matches dplyr" = function(d) dplyr::filter(d, flag),

  # %in% is never NA: an NA row matches a set with an NA in it, and no other set
  "filter() %in% numeric set matches dplyr" = function(d) dplyr::filter(d, x %in% c(3, 4, 9)),
  "filter() %in% set containing NA matches dplyr (NA row is kept)" =
    function(d) dplyr::filter(d, x %in% c(3, NA)),
  "filter() %in% set WITHOUT NA drops the column's NA rows (via dplyr oracle)" =
    function(d) dplyr::filter(d, x %in% c(3, 4, 9, 6)),
  "filter() %in% string set matches dplyr" =
    function(d) dplyr::filter(d, s %in% c("apple", "fig", "kiwi")),
  "filter() %in% string set containing NA matches dplyr" =
    function(d) dplyr::filter(d, s %in% c("apple", NA)),
  "filter() x %in% single_value matches dplyr" = function(d) dplyr::filter(d, x %in% 4),
  # two ways to write the empty set, a typed vector and a NULL literal
  "filter() %in% empty set (typed) matches dplyr" = function(d) dplyr::filter(d, x %in% numeric(0)),
  "filter() %in% empty set (c(), a NULL literal) matches dplyr" =
    function(d) dplyr::filter(d, x %in% c()),
  "filter() between() matches dplyr" = function(d) dplyr::filter(d, dplyr::between(x, 2, 6)),
  "filter() between() with NA in x propagates NA (row dropped) like dplyr" =
    function(d) dplyr::filter(d, dplyr::between(x, 1, 9)),

  # strings
  "filter() string == literal matches dplyr" = function(d) dplyr::filter(d, s == "fig"),
  "filter() string != literal matches dplyr" = function(d) dplyr::filter(d, s != "fig"),
  "filter() string < literal matches dplyr" = function(d) dplyr::filter(d, s < "fig"),
  "filter() string > literal matches dplyr" = function(d) dplyr::filter(d, s > "fig"),
  "filter() string <= / >= literal matches dplyr" =
    function(d) dplyr::filter(d, s <= "fig" | s >= "kiwi"),

  # env variables and pronouns
  "filter() with an env-variable threshold matches dplyr" = local({
    threshold <- 5
    function(d) dplyr::filter(d, x > threshold)
  }),
  "filter() %in% with an env-variable vector matches dplyr" = local({
    keep_set <- c(3, 6, 9)
    function(d) dplyr::filter(d, x %in% keep_set)
  }),
  "filter() .data pronoun matches dplyr" = function(d) dplyr::filter(d, .data$x > 2),
  "filter() .env pronoun with a name colliding with a column matches dplyr" = local({
    x <- 3
    function(d) dplyr::filter(d, x > .env$x)
  }),

  # constants
  "filter(TRUE) matches dplyr (no-op)" = function(d) dplyr::filter(d, TRUE),
  "filter(FALSE) matches dplyr (drops everything)" = function(d) dplyr::filter(d, FALSE),
  "filter(NA) matches dplyr (NA drops all rows)" = function(d) dplyr::filter(d, NA),

  # groups are kept (the oracle compares group_vars())
  "filter() on a grouped table preserves group_vars() like dplyr" =
    function(d) d |> dplyr::group_by(flag) |> dplyr::filter(x > 2),
  "filter() on a table grouped by multiple columns preserves group_vars()" =
    function(d) d |> dplyr::group_by(flag, i) |> dplyr::filter(x > 1 | is.na(x))
)

test_dplyr_cases(oracle_filter_df()[0, ],
  "filter() on a 0-row input matches dplyr" = function(d) dplyr::filter(d, x > 2 | is.na(x))
)

test_dplyr_cases(data.frame(x = c(1, 2, 3, 4), all_na = rep(NA_real_, 4)),
  "filter() with an all-NA column: is.na() matches dplyr" =
    function(d) dplyr::filter(d, is.na(all_na)),
  "filter() with an all-NA column: a comparison drops every row, matching dplyr" =
    function(d) dplyr::filter(d, all_na > 0),
  "filter() with an all-NA column: %in% never returns NA (always FALSE here)" =
    function(d) dplyr::filter(d, all_na %in% c(1, 2))
)

test_dplyr_cases(
  data.frame(
    a = c(TRUE, FALSE, NA, TRUE, FALSE, NA, TRUE),
    b = c(TRUE, TRUE, TRUE, FALSE, FALSE, NA, NA)
  ),
  "filter() xor() matches dplyr (logical columns with NA)" = function(d) dplyr::filter(d, xor(a, b))
)

test_dplyr_cases(
  data.frame(a = c("x", "y", "z", NA, "w"), b = c("y", "y", "a", "q", NA)),
  "filter() string column-vs-column == matches dplyr" = function(d) dplyr::filter(d, a == b),
  "filter() string column-vs-column < matches dplyr" = function(d) dplyr::filter(d, a < b)
)
