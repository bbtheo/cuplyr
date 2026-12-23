# suffix= and keep= compared with dplyr 1.2.1. build_join_output_info() and
# add_suffixes() (R/join.R) port dplyr:::join_cols() and dplyr:::add_suffixes().

test_that("add_suffixes() reproduces dplyr's own iterate-until-unique loop", {
  expect_identical(add_suffixes("val", "id", ".x"), "val")
  expect_identical(add_suffixes("val", c("id", "val"), ".x"), "val.x")
  expect_identical(add_suffixes(c("val", "val.y"), c("id", "val"), ".x"), c("val.x", "val.y"))
  # "" leaves the names alone, even when they collide
  expect_identical(add_suffixes("val", c("id", "val"), ""), "val")
  expect_identical(add_suffixes(character(0), c("a", "b"), ".x"), character(0))
})

test_that("join_output_would_collide() only fires for the suffix = '' degenerate case", {
  schema <- list(names = c("id", "val"), types = c("FLOAT64", "FLOAT64"))
  spec <- list(left = "id", right = "id", op = "==", filter = "none")
  collides <- function(suffix) join_output_would_collide(schema, schema, spec, suffix, FALSE)
  expect_false(collides(c(".x", ".y")))
  expect_false(collides(c("", ".y")))
  expect_true(collides(c("", "")))
})

# keep = TRUE and renamed keys

mutating_joins <- list(dplyr::left_join, dplyr::inner_join, dplyr::full_join, dplyr::right_join)

test_that("keep = TRUE suffixes the shared key on both sides for every join type", {
  skip_if_no_gpu()
  left_df <- data.frame(a = c(1, 2, 3, 4), val = c(10, 20, 30, 40))
  right_df <- data.frame(a = c(2, 3, 4, 5), val = c(200, 300, 400, 500))
  for (by in list("a", dplyr::join_by(a))) {
    for (join_fn in mutating_joins) {
      expected <- expect_join_same(left_df, right_df, join_fn, by = by, keep = TRUE,
                                   arrange_by = "val.x")
      expect_identical(names(expected), c("a.x", "val.x", "a.y", "val.y"))
    }
  }
})

test_that("by = c(a = 'c') keeps the left key's name, or both names with keep = TRUE", {
  skip_if_no_gpu()
  left_df <- data.frame(a = c(1, 2, 3), val = c(10, 20, 30))
  right_df <- data.frame(c = c(1, 2, 3), val = c(100, 200, 300))
  expect_join_same(left_df, right_df, dplyr::left_join, by = c(a = "c"), arrange_by = "a")
  expect_join_same(left_df, right_df, dplyr::left_join, by = c(a = "c"), keep = TRUE,
                   arrange_by = "a")
})

# Suffix collisions

val_x <- data.frame(id = c(1, 2, 3), val = c(10, 20, 30))
val_y <- data.frame(id = c(1, 2, 3), val = c(1, 2, 3))

test_that("a suffix collision with an already-taken name gets double-suffixed", {
  skip_if_no_gpu()
  with_val.y <- cbind(val_x, val.y = c(100, 200, 300))
  expected <- expect_join_same(with_val.y, val_y, dplyr::left_join, by = "id")
  expect_identical(names(expected), c("id", "val.x", "val.y", "val.y.y"))

  with_val.x <- cbind(val_x, val.x = c(-1, -2, -3))
  expected <- expect_join_same(with_val.x, val_y, dplyr::left_join, by = "id")
  expect_identical(names(expected), c("id", "val.x", "val.x.x", "val.y"))

  shifted_y <- data.frame(id = c(2, 3, 4), val = c(1, 2, 3))
  for (join_fn in list(dplyr::full_join, dplyr::right_join)) {
    expected <- expect_join_same(with_val.y, shifted_y, join_fn, by = "id")
    expect_identical(names(expected), c("id", "val.x", "val.y", "val.y.y"))
  }
})

test_that("an empty suffix on one side leaves that side's names alone", {
  skip_if_no_gpu()
  expect_join_same(val_x, val_y, dplyr::left_join, by = "id", suffix = c("", ".y"))
  expect_join_same(val_x, val_y, dplyr::left_join, by = "id", suffix = c(".x", ""))
})

# With suffix = c("", "") the right column overwrites the left one under the
# shared name, so the result has a column less. The native gather has a fixed
# column count: join_output_would_collide() sends this case to the CPU.
test_that("suffix = c('', '') on a genuine name collision matches dplyr via fallback", {
  skip_if_no_gpu()
  expected <- expect_join_same(val_x, val_y, dplyr::left_join, by = "id", suffix = c("", ""))
  expect_identical(expected, val_y)

  expected <- expect_join_same(data.frame(v = c(1, 2)), data.frame(v = c(10, 20)),
                               dplyr::cross_join, suffix = c("", ""))
  expect_identical(names(expected), "v")

  withr::local_options(cuplyr.fallback = "warn")
  expect_warning(
    collect(dplyr::left_join(tbl_gpu(val_x), tbl_gpu(val_y), by = "id", suffix = c("", ""))),
    "fell back to CPU evaluation"
  )
})

test_that("suffix = c('', '') with NO actual collision does NOT fall back", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  expect_join_same(data.frame(id = c(1, 2, 3), x = c(10, 20, 30)),
                   data.frame(id = c(1, 2, 3), y = c(1, 2, 3)),
                   dplyr::left_join, by = "id", suffix = c("", ""))
})

# Invalid suffix= values give dplyr's error text, at the verb

expect_same_suffix_error <- function(join_fn, ...) {
  message_of <- function(x, y) tryCatch(join_fn(x, y, ...), error = conditionMessage)
  expected <- message_of(val_x, val_y)
  expect_type(expected, "character")
  expect_identical(message_of(tbl_gpu(val_x), tbl_gpu(val_y)), expected)
}

test_that("an invalid suffix errors with dplyr's exact text", {
  skip_if_no_gpu()
  for (suffix in list(c(NA, ".y"), NA, character(0), ".x", c(".x", ".y", ".z"))) {
    expect_same_suffix_error(dplyr::left_join, by = "id", suffix = suffix)
  }
  for (join_fn in list(dplyr::inner_join, dplyr::full_join, dplyr::right_join)) {
    expect_same_suffix_error(join_fn, by = "id", suffix = NA)
  }
  expect_same_suffix_error(dplyr::cross_join, suffix = NA)
})
