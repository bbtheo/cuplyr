# Tests for utility functions
#
# These tests verify internal utility functions

# =============================================================================
# gpu_type_from_r() Tests
# =============================================================================

test_that("gpu_type_from_r() handles logical", {
  expect_equal(gpu_type_from_r(c(TRUE, FALSE)), "BOOL8")
})

test_that("gpu_type_from_r() handles integer", {
  expect_equal(gpu_type_from_r(1:10), "INT32")
})

test_that("gpu_type_from_r() handles double", {
  expect_equal(gpu_type_from_r(c(1.5, 2.5)), "FLOAT64")
})

test_that("gpu_type_from_r() handles character", {
  expect_equal(gpu_type_from_r(c("a", "b")), "STRING")
})

test_that("gpu_type_from_r() handles Date", {
  expect_equal(gpu_type_from_r(as.Date("2024-01-01")), "TIMESTAMP_DAYS")
})

test_that("gpu_type_from_r() handles POSIXct", {
  expect_equal(gpu_type_from_r(as.POSIXct("2024-01-01")), "TIMESTAMP_MICROSECONDS")
})

test_that("gpu_type_from_r() handles factor", {
  expect_equal(gpu_type_from_r(factor(c("a", "b"))), "DICTIONARY32")
})
