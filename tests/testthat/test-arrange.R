# arrange() compared with dplyr. NA sorts last in both directions.

arrange_cases <- list(
  "ascending" = list(data.frame(x = c(3, 1, 2)), function(d) arrange(d, x)),
  "desc()" = list(data.frame(x = c(1, 3, 2)), function(d) arrange(d, desc(x))),
  "a unary minus" = list(data.frame(x = c(1, 3, 2)), function(d) arrange(d, -x)),
  "no columns" = list(data.frame(x = c(3, 1, 2), y = c("c", "a", "b")), function(d) arrange(d)),
  "two keys" = list(
    data.frame(x = c(1, 1, 2, 2), y = c(2, 1, 2, 1)), function(d) arrange(d, x, y)
  ),
  "ascending, then descending" = list(
    data.frame(x = c(1, 1, 2, 2), y = c(1, 2, 1, 2)), function(d) arrange(d, x, desc(y))
  ),
  "three keys, two of them desc()" = list(
    data.frame(x = c(1, 1, 2, 2, 3), y = c(3, 1, 2, 4, 1), z = c("a", "b", "a", "b", "a")),
    function(d) arrange(d, desc(x), y, desc(z))
  ),
  "ties keep their order" = list(
    data.frame(x = c(2, 1, 1, 2, 1), order_marker = 1:5), function(d) arrange(d, x)
  ),
  "an expression" = list(data.frame(x = c(1, 3, 2)), function(d) arrange(d, x + 1)),
  "a negated expression" = list(data.frame(x = c(1, 3, 2)), function(d) arrange(d, -(x * 2))),
  "an expression in desc()" = list(data.frame(x = c(1, 3, 2)), function(d) arrange(d, desc(x + 1))),
  "pick() with an empty argument" = list(
    data.frame(a = c(2, 1, 3), b = 1:3), function(d) arrange(d, pick(a, ))
  ),
  "pick() of c() with an empty argument" = list(
    data.frame(a = c(2, 1, 3), b = 1:3), function(d) arrange(d, pick(c(a, ), b))
  ),

  "integer" = list(data.frame(x = c(3L, 1L, 2L)), function(d) arrange(d, x)),
  "character" = list(data.frame(x = c("banana", "apple", "cherry")), function(d) arrange(d, x)),
  "logical" = list(data.frame(x = c(TRUE, FALSE, TRUE, FALSE)), function(d) arrange(d, x)),
  "Date" = list(
    data.frame(x = as.Date(c("2024-03-01", "2024-01-01", "2024-02-01"))), function(d) arrange(d, x)
  ),

  "NA, ascending" = list(data.frame(x = c(2, NA, 1, 3, NA)), function(d) arrange(d, x)),
  "NA, desc()" = list(data.frame(x = c(2, NA, 1, 3, NA)), function(d) arrange(d, desc(x))),
  "NA, a unary minus" = list(data.frame(x = c(2, NA, 1, 3, NA)), function(d) arrange(d, -x)),
  "NA strings, desc()" = list(
    data.frame(x = c("b", NA, "a", "c", NA)), function(d) arrange(d, desc(x))
  ),
  "NA in a desc() second key" = list(
    data.frame(g = c(1, 1, 1, 2, 2, 2), x = c(NA, 1, 1, 2, NA, 1)),
    function(d) arrange(d, g, desc(x))
  ),
  "NA in a desc() first and an ascending second key" = list(
    data.frame(x = c(1, 1, NA, NA, 2, 2), y = c(NA, 1, 2, NA, 3, NA)),
    function(d) arrange(d, desc(x), y)
  ),
  "all NA, ascending" = list(data.frame(x = rep(NA_real_, 3)), function(d) arrange(d, x)),
  "all NA, desc()" = list(data.frame(x = rep(NA_real_, 3)), function(d) arrange(d, desc(x))),

  "no rows" = list(data.frame(x = numeric(0), y = character(0)), function(d) arrange(d, x)),
  "one row" = list(data.frame(x = 42, y = "only"), function(d) arrange(d, x)),
  "sorted input" = list(data.frame(x = c(1, 2, 3, 4, 5)), function(d) arrange(d, x)),
  "reverse sorted input" = list(data.frame(x = c(5, 4, 3, 2, 1)), function(d) arrange(d, x))
)

for (case in names(arrange_cases)) {
  test_that(paste0("arrange() matches dplyr: ", case), {
    skip_if_no_gpu()
    expect_same_both_modes(arrange_cases[[case]][[1]], arrange_cases[[case]][[2]])
  })
}

# expect_same_as_dplyr() compares the groups as well.
test_that("arrange() on a grouped table follows .by_group", {
  skip_if_no_gpu()
  df <- data.frame(g = c("b", "a", "b", "a"), x = c(2, 1, 1, 2))
  expect_same_both_modes(df, function(d) group_by(d, g) |> arrange(x))
  expect_same_both_modes(df, function(d) group_by(d, g) |> arrange(x, .by_group = FALSE))
  expect_same_both_modes(df, function(d) group_by(d, g) |> arrange(x, .by_group = TRUE))
  expect_same_both_modes(df, function(d) group_by(d, g) |> arrange(g, x, .by_group = TRUE))
  expect_same_both_modes(df, function(d) group_by(d, g) |> arrange(.by_group = TRUE))
  expect_same_both_modes(df, function(d) arrange(d, .by_group = TRUE))
  with_na <- data.frame(g = c(1, 1, 1, 2, 2, 2), x = c(2, NA, 1, NA, 3, 1))
  expect_same_both_modes(with_na, function(d) group_by(d, g) |> arrange(desc(x), .by_group = TRUE))
})

test_that("arrange(desc(g), x, .by_group = TRUE) sorts groups ascending", {
  skip_if_no_gpu()
  # dplyr puts the group keys first, ascending; the desc(g) after them is a
  # tiebreaker without effect
  df <- data.frame(g = c(2, 2, 1, 1), x = c(1, 2, 3, 4))
  expect_same_both_modes(df, function(d) group_by(d, g) |> arrange(desc(g), x, .by_group = TRUE))
})

test_that("arrange() errors on non-existent column", {
  skip_if_no_gpu()
  expect_error(arrange(tbl_gpu(data.frame(x = c(1, 2, 3))), nonexistent), "not found")
})

test_that("arrange() preserves schema", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(data.frame(int_col = c(3L, 1L, 2L), dbl_col = c(3, 1, 2),
                               chr_col = c("c", "a", "b")))
  result <- arrange(gpu_df, int_col)
  expect_equal(result$schema$names, gpu_df$schema$names)
  expect_equal(result$schema$types, gpu_df$schema$types)
})

test_that("arrange() handles larger datasets", {
  skip_if_no_gpu()
  n <- 10000
  df <- data.frame(x = sample(1:100, n, replace = TRUE), y = runif(n))
  expect_same_both_modes(df, function(d) arrange(d, x, y))
})

test_that("arrange() validates .locale even with no dots", {
  skip_if_no_gpu()
  g <- tbl_gpu(tibble::tibble(a = 1:3))
  expect_error(arrange(g, .locale = 1), "`.locale` must be a string or `NULL`")
  expect_error(arrange(g, .locale = c("en_US", "fr_BF")))
  expect_error(arrange(g, .locale = "x"), "stringi::stri_locale_list")
  expect_no_error(arrange(g, .locale = "C"))
})

test_that("dplyr.legacy_locale sorts strings in the system locale", {
  skip_if_no_gpu()
  df <- tibble::tibble(s = c("b", "B", "a", "A"), x = 1:4)
  withr::local_options(dplyr.legacy_locale = TRUE, lifecycle_verbosity = "quiet")
  expect_same_both_modes(df, function(d) d |> arrange(s))
  expect_same_both_modes(df, function(d) d |> arrange(s, .locale = "C"))
})
