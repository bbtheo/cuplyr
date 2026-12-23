# if_else() and near() compared with dplyr 1.2.1.
#
# if_else(): integer, double and logical branches promote to a common type and
# only an incompatible mix (character with numeric) errors; an NA condition
# gives NA or `missing=`, never the `false` branch (cudf::copy_if_else() picks
# that one for a null mask, so the handler corrects it).
# near(): `abs(x - y) < tol`, NA propagating.

if_else_df <- data.frame(
  x = c(5, NA, 3, 8, -2, 1, 9, 4, 6, 2),
  y = c(2, 4, NA, 1, 6, 3, 20, 4, NA, 5),
  i = c(1L, 2L, 3L, NA, 5L, 6L, 7L, NA, 9L, 10L),
  flag = c(TRUE, FALSE, NA, TRUE, FALSE, TRUE, NA, FALSE, TRUE, FALSE),
  s = c("banana", "apple", NA, "cherry", "date", NA, "fig", "grape", "honeydew", "kiwi")
)

if_else_cases <- list(
  "column/column" = function(d) mutate(d, z = dplyr::if_else(x > 2, x, y)),
  "column/scalar" = function(d) mutate(d, z = dplyr::if_else(x > 2, 1, 0)),
  "scalar/scalar" = function(d) mutate(d, z = dplyr::if_else(x > 2, 100L, -100L)),
  "a nested arithmetic condition" = function(d) mutate(d, z = dplyr::if_else((x - y) > 0, x, y)),
  "a STRING column" = function(d) mutate(d, z = dplyr::if_else(is.na(s), "MISSING", s)),
  "logical branches" = function(d) mutate(d, z = dplyr::if_else(x > 2, TRUE, FALSE)),
  "missing= with column branches" = function(d) mutate(d, z = dplyr::if_else(x > 2, x, y, missing = 0)),
  "NA in the branch itself" = function(d) mutate(d, z = dplyr::if_else(x > 2, y, x)),
  "a bare NA branch" = function(d) mutate(d, z = dplyr::if_else(x > 2, x, NA)),
  "an integer and a double branch" = function(d) mutate(d, z = dplyr::if_else(x > 2, 1L, 2.5)),
  "inside filter()" = function(d) filter(d, dplyr::if_else(x > 2, TRUE, FALSE)),
  "with is.na() inside filter()" = function(d) filter(d, dplyr::if_else(is.na(x), FALSE, x > 2)),
  "a later dot that uses an earlier one" = function(d) {
    mutate(d, a = dplyr::if_else(x > 2, x, y), b = dplyr::if_else(a > 5, a, 0))
  }
)

for (case in names(if_else_cases)) {
  test_that(paste0("if_else() matches dplyr: ", case), {
    skip_if_no_gpu()
    expect_same_both_modes(if_else_df, if_else_cases[[case]])
  })
}

test_that("if_else() with a NA condition produces NA or `missing=`, matching dplyr", {
  skip_if_no_gpu()
  pipeline <- function(d) mutate(d, z = dplyr::if_else(x > 2, 1L, 2L))
  expect_true(anyNA(expect_same_as_dplyr(if_else_df, pipeline)$gpu$z))
  expect_same_as_dplyr_lazy(if_else_df, pipeline)

  pipeline <- function(d) mutate(d, z = dplyr::if_else(x > 2, 1L, 2L, missing = 99L))
  expect_false(anyNA(expect_same_as_dplyr(if_else_df, pipeline)$gpu$z))
  expect_same_as_dplyr_lazy(if_else_df, pipeline)
})

test_that("if_else() errors on incompatible branches or `missing=`, as dplyr does", {
  skip_if_no_gpu()
  gt <- tbl_gpu(if_else_df)
  expect_error(mutate(if_else_df, z = dplyr::if_else(x > 2, s, x)))
  expect_error(mutate(gt, z = dplyr::if_else(x > 2, s, x)), "if_else")
  expect_error(mutate(if_else_df, z = dplyr::if_else(x > 2, 1, 2, missing = "x")))
  expect_error(mutate(gt, z = dplyr::if_else(x > 2, 1, 2, missing = "x")), "if_else")
})

# row 5: sqrt(2)^2 == 2 is FALSE, near(sqrt(2)^2, 2) is TRUE
near_df <- data.frame(
  x = c(1, 2, NA, 4, sqrt(2)^2, 100, -5.5, 0, NA, 3.14159),
  y = c(1.0000000001, 2.5, 3, NA, 2, 100.0001, -5.5, 0.0000000001, 7, 3.14159000001)
)

near_cases <- list(
  "column/column" = function(d) mutate(d, z = dplyr::near(x, y)),
  "column/scalar" = function(d) mutate(d, z = dplyr::near(x, 2)),
  "a custom tol" = function(d) mutate(d, z = dplyr::near(x, y, tol = 0.001)),
  "a very tight tol" = function(d) mutate(d, z = dplyr::near(x, y, tol = 1e-12)),
  "inside filter()" = function(d) filter(d, dplyr::near(x, y, tol = 0.001)),
  "negated inside filter()" = function(d) filter(d, !dplyr::near(x, y, tol = 0.001)),
  "combined with &" = function(d) filter(d, dplyr::near(x, y, tol = 0.001) & x > 0)
)

for (case in names(near_cases)) {
  test_that(paste0("near() matches dplyr: ", case), {
    skip_if_no_gpu()
    expect_same_both_modes(near_df, near_cases[[case]])
  })
}

test_that("near() correctly handles the sqrt(2)^2 == 2 floating point trap, matching dplyr", {
  skip_if_no_gpu()
  pipeline <- function(d) mutate(d, exact = x == y, approx = dplyr::near(x, y))
  gpu <- expect_same_as_dplyr(near_df, pipeline)$gpu
  expect_false(gpu$exact[5])
  expect_true(gpu$approx[5])
  expect_identical(which(is.na(gpu$approx)), c(3L, 4L, 9L))
  expect_same_as_dplyr_lazy(near_df, pipeline)
})
