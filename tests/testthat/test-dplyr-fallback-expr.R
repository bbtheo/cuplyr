# The expression-level CPU fallback. A dot whose shape the expression IR doesn't
# know (an unregistered or user function) sends the whole verb call to dplyr, with
# the notice; a dot that is a genuine error (an undefined column) is raised as it
# is and never falls back.

# =============================================================================
# Shapes that fall back
# =============================================================================

fallback_expr_num <- tibble::tibble(x = c(1, 2, 3, 4, 5), y = c(5, 3, 4, 2, 1))
fallback_expr_chr <- tibble::tibble(name = c("Alice", "Bob", "alice2", "Dan"))
fallback_expr_grp <- tibble::tibble(
  g = c(1, 1, 2, 2), name = c("Alice", "bob", "Carl", "dan"),
  x = c(1, 2, 3, 4), y = c(4, 3, 2, 1)
)
add_mult <- local({
  mult <- 3
  function(v) v * mult
})

fallback_expr_cases <- list(
  "mutate() falls back for a local closure referencing a column" =
    list(fallback_expr_num, function(d) dplyr::mutate(d, z = add_mult(x))),
  "mutate() falls back for identity()" =
    list(fallback_expr_num, function(d) dplyr::mutate(d, z = identity(x))),
  "mutate() falls back for base R's ifelse()" =
    list(fallback_expr_num, function(d) dplyr::mutate(d, z = ifelse(x > 2, "big", "small"))),
  "mutate() falls back for scale()" =
    list(fallback_expr_num, function(d) dplyr::mutate(d, z = scale(x)[, 1])),
  "mutate() falls back for lengths()" =
    list(fallback_expr_chr, function(d) dplyr::mutate(d, y = lengths(strsplit(name, "")))),
  "mutate() falls back for sprintf()" =
    list(fallback_expr_chr, function(d) dplyr::mutate(d, y = sprintf("%s!", name))),
  # (grepl() itself is native; cuDF's regex_flags has no case-insensitive flag)
  "filter() falls back for grepl(ignore.case = TRUE)" =
    list(fallback_expr_chr, function(d) dplyr::filter(d, grepl("LICE", name, ignore.case = TRUE))),
  "filter() with a window call mixed with an unknown function falls back cleanly (never half-lowers)" =
    list(fallback_expr_grp, function(d) {
      d |> dplyr::group_by(g) |>
        dplyr::filter(mean(nchar(name)) > 0 & sprintf("%s", name) != "") |>
        dplyr::ungroup()
    }),
  "summarise() falls back for an unknown reducer (cor())" =
    list(fallback_expr_num, function(d) dplyr::summarise(d, r = cor(x, y))),
  "summarise() of groups falls back for an unknown reducer (cor())" =
    list(fallback_expr_grp, function(d) d |> dplyr::group_by(g) |> dplyr::summarise(r = cor(x, y)))
)
for (nm in names(fallback_expr_cases)) {
  test_that(nm, {
    skip_if_no_gpu()
    expect_dplyr_fallback(fallback_expr_cases[[nm]][[1]], fallback_expr_cases[[nm]][[2]])
  })
}

test_that("filter()'s CPU fallback restores grouping metadata", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn")
  gdf <- tbl_gpu(fallback_expr_grp) |> dplyr::group_by(g)
  expect_warning(
    result <- dplyr::filter(gdf, grepl("a", name, ignore.case = TRUE)),
    "fell back to CPU evaluation"
  )
  expect_equal(result$groups, "g")
})

# rep(TRUE, n) names no column, so filter() evaluates the mask itself
# (dot_references_schema_col()), with the same notice
test_that("filter() with a constant/env-vector shape (rep(TRUE, n)) keeps every row", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "warn")
  expect_warning(
    result <- dplyr::filter(tbl_gpu(mtcars), rep(TRUE, nrow(mtcars))) |> collect(),
    "fell back to CPU evaluation"
  )
  expect_equal(nrow(result), nrow(mtcars))
})

# --- type mismatches that dplyr accepts ---

test_that("filter() compares a number with a string like dplyr (CPU fallback)", {
  skip_if_no_gpu()
  # as character: "21" > "2", but "10.4" < "2"
  want <- dplyr::filter(mtcars, mpg > "2")
  expect_gt(nrow(want), 0L)
  expect_lt(nrow(want), nrow(mtcars))
  expect_dplyr_both(mtcars, function(d) dplyr::filter(d, mpg > "2"))
})

test_dplyr_both("summarise() of median() of a string gives dplyr's result (CPU fallback)",
  tibble::tibble(name = c("a", "b", "c")), function(d) dplyr::summarise(d, m = median(name)))

# =============================================================================
# Shapes that never fall back
# =============================================================================

test_dplyr_native("dplyr::top_n() runs natively and matches dplyr",
  tibble::tibble(x = c(5, 3, 8, 1, 9, 2, 7)), function(d) dplyr::top_n(d, 3, x),
  arrange_by = "x")

test_dplyr_native("dplyr::top_frac() runs natively and matches dplyr",
  tibble::tibble(x = c(5, 3, 8, 1, 9, 2, 7, 4)), function(d) dplyr::top_frac(d, 0.5, x),
  arrange_by = "x")

native_expr_cases <- list(
  "mutate() with an expanded across()" =
    function(d) dplyr::mutate(d, dplyr::across(c(x, y), ~ .x * 2)),
  "mutate() with ordinary arithmetic" = function(d) dplyr::mutate(d, z = x + y * 2),
  "mutate() with a window function" =
    function(d) d |> dplyr::group_by(g) |> dplyr::mutate(r = cumsum(x)),
  "filter() with a plain comparison" = function(d) dplyr::filter(d, x > 2),
  "summarise() with known aggregations" =
    function(d) dplyr::summarise(d, m = mean(x), s = sum(x > 1)),
  "summarise() with a window call inside an aggregation" =
    function(d) d |> dplyr::group_by(g) |> dplyr::summarise(z = dplyr::last(cumsum(x)))
)
for (nm in names(native_expr_cases)) {
  test_dplyr_native(paste(nm, "never triggers the CPU fallback"), fallback_expr_grp,
                    native_expr_cases[[nm]])
}

test_that("mutate() and filter() propagate a genuine \"column not found\" error without attempting the CPU fallback", {
  skip_if_no_gpu()
  # a fallback would give its own error under this option
  withr::local_options(cuplyr.fallback = "error")
  gdf <- tbl_gpu(mtcars)
  expect_error(dplyr::mutate(gdf, y = made_up_col + 1), "not found")
  expect_error(dplyr::filter(gdf, made_up_col > 5), "not found")
})
