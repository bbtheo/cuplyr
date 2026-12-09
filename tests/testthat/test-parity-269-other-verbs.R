# #269 acceptance tests: a factor with no levels through the other verbs that
# combine factors of different level sets.
#
# bind_rows() and the set operations remap factor codes onto a level union
# (test-parity-269-bind.R, test-parity-269-sets.R). Joins on a factor key,
# rows_*(), group_trim(), coalesce()/if_else() and grouping by a factor can meet
# a zero-level factor next to one with levels too; each must give dplyr's
# result (natively or through the CPU fallback) and never read GPU memory out
# of bounds. This file holds only these cases and ends with a check that the
# session still works.

p269o_y <- function(t, y_df) {
  if (inherits(t, "tbl_gpu")) tbl_gpu(y_df, lazy = identical(t$exec_mode, "lazy")) else y_df
}

p269o_both <- function(df, pipeline, ...) {
  expect_same_as_dplyr(df, pipeline, ...)
  expect_same_as_dplyr_lazy(df, pipeline, ...)
}

p269o_x <- function() tibble::tibble(f = factor(c(NA, NA, NA)), v = 1:3)
p269o_k <- function() tibble::tibble(f = factor(c("a", NA)), w = c(10L, 20L))

test_that("grouping, counting and distinct on a zero-level factor", {
  skip_if_no_gpu()
  p269o_both(p269o_x(), function(t) summarise(group_by(t, f), n = n()))
  p269o_both(p269o_x(), function(t) summarise(group_by(t, f, .drop = FALSE), n = n()))
  p269o_both(p269o_x(), function(t) count(t, f))
  p269o_both(p269o_x(), function(t) count(t, f, .drop = FALSE))
  p269o_both(p269o_x(), function(t) distinct(t, f))
  p269o_both(p269o_x(), function(t) arrange(t, f, desc(v)))
  p269o_both(p269o_x(), function(t) mutate(t, s = as.character(f)))
})

test_that("group_trim() on a zero-level factor group", {
  skip_if_no_gpu()
  p269o_both(p269o_x(), function(t) group_trim(group_by(t, f)))
  p269o_both(p269o_x(), function(t) group_trim(group_by(t, f, .drop = FALSE)))
})

test_that("joins with a zero-level factor key against a factor key with levels", {
  skip_if_no_gpu()
  joins <- list(left_join = dplyr::left_join, inner_join = dplyr::inner_join,
                right_join = dplyr::right_join, full_join = dplyr::full_join,
                semi_join = dplyr::semi_join, anti_join = dplyr::anti_join)
  for (nm in names(joins)) {
    jn <- joins[[nm]]
    p269o_both(p269o_x(), function(t) jn(t, p269o_y(t, p269o_k()), by = "f"), info = nm)
    p269o_both(p269o_k(), function(t) jn(t, p269o_y(t, p269o_x()), by = "f"), info = nm)
    p269o_both(p269o_x(), function(t) jn(t, p269o_y(t, p269o_k()), by = "f", na_matches = "never"),
               info = paste(nm, "na_matches = 'never'"))
  }
})

test_that("rows_append() of a zero-level factor into a factor with levels", {
  skip_if_no_gpu()
  p269o_both(p269o_k(), function(t) rows_append(t, p269o_y(t, p269o_x()[, "f"])))
  p269o_both(p269o_x()[, "f"], function(t) rows_append(t, p269o_y(t, p269o_k()[, "f"])))
})

test_that("coalesce(), if_else() and case_when() across a zero-level factor and one with levels", {
  skip_if_no_gpu()
  df <- tibble::tibble(f = factor(c(NA, NA, NA)), h = factor(c("a", NA, "b")))
  p269o_both(df, function(t) mutate(t, g = dplyr::coalesce(f, h)))
  p269o_both(df, function(t) mutate(t, g = dplyr::coalesce(h, f)))
  p269o_both(df, function(t) mutate(t, g = dplyr::if_else(is.na(h), f, h)))
  p269o_both(df, function(t) mutate(t, g = dplyr::case_when(is.na(h) ~ f, .default = h)))
})

test_that("the GPU session still works after the verbs above", {
  skip_if_no_gpu()
  expect_equal(collect(tbl_gpu(data.frame(x = 1:3)))$x, 1:3)
})
