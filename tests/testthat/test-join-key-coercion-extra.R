# Coerced join keys on the less common paths: a non-equi condition next to the
# cast key, multiple= with by = character(), column pruning of keyless joins,
# and a pending mutate() on the key.

test_that("non-equi join with a coerced equi key (merged and keep = TRUE)", {
  skip_if_no_gpu()
  x <- data.frame(id = 1:3, a = c(1, 5, 9))
  y <- data.frame(id = c(1, 2, 3), b = c(2L, 4L, 20L))
  for (join in list(inner_join, left_join, semi_join, anti_join)) {
    expect_same_both_modes(x, function(d) join(d, like_table(d, y), by = dplyr::join_by(id, a < b)))
  }
  expect_same_both_modes(x, function(d) {
    inner_join(d, like_table(d, y), by = dplyr::join_by(id, a < b), keep = TRUE)
  })
})

test_that("factor x character keys with a group on the key", {
  skip_if_no_gpu()
  fx <- data.frame(id = factor(c("a", "b", "c")), v = 1:3)
  cy <- data.frame(id = c("a", "c", "d"), w = c(10, 30, 40))
  expect_same_both_modes(fx, function(d) group_by(d, id) |> left_join(like_table(d, cy), by = "id"))
  expect_same_both_modes(fx, function(d) {
    left_join(d, like_table(d, cy), by = "id") |> filter(id == "a") |> select(id, w)
  })
})

test_that("by = character() with multiple= on right/full joins appends unmatched y", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  x <- data.frame(x = 1:2)
  y <- data.frame(y = c(10, 20, 30))
  for (join in list(right_join, full_join)) {
    for (m in c("first", "last", "any")) {
      expect_same_both_modes(x, function(d) join(d, like_table(d, y), by = character(), multiple = m))
    }
  }
})

test_that("keyless joins keep a column per side when only one side is selected", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  x <- data.frame(x = 1:3, s = c("a", "b", "c"))
  y <- data.frame(y = c(10, 20))
  expect_same_both_modes(x, function(d) cross_join(d, like_table(d, y)) |> select(x))
  expect_same_both_modes(x, function(d) left_join(d, like_table(d, y), by = character()) |> select(x))
  expect_same_both_modes(x, function(d) semi_join(d, like_table(d, y), by = character()) |> select(x))
})

test_that("an upstream mutate feeds a coerced key through the optimizer", {
  skip_if_no_gpu()
  x <- data.frame(id = 1:4, v = c(1, 2, 3, 4))
  y <- data.frame(id = c(2, 4), w = c("p", "q"))
  expect_same_both_modes(x, function(d) {
    d |> mutate(id = id + 0L) |> left_join(like_table(d, y), by = "id") |> select(id, w)
  })
})
