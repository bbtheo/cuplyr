# Join column validation.
#
# 1. Duplicate join columns (dplyr 1.2.1 R/join-cols.R::check_join_vars()): a column may
#    repeat across non-equi conditions only. Raised when the verb is called, so a lazy
#    join errors before collect.
# 2. A non-equi Date x POSIXct condition is matched on cast copies named
#    `.cuplyr_key_x<k>`/`.cuplyr_key_y<k>`: a user column with that name must not matter.

f36v_x <- data.frame(a = 1:3, b = c(1L, 2L, 2L))
f36v_y <- data.frame(a = c(1L, 2L, 4L), b = c(2L, 2L, 3L), c = 1:3)

# dplyr's error for `call_fn(<tibbles>)` vs cuplyr's for `call_fn(<tbl_gpu>)`:
# same class vector and same message; lazy errors at verb time.
f36v_expect_same_error <- function(call_fn) {
  want <- tryCatch(call_fn(tibble::as_tibble(f36v_x), tibble::as_tibble(f36v_y)),
                   error = identity)
  expect_s3_class(want, "rlang_error")
  for (lazy in c(FALSE, TRUE)) {
    got <- tryCatch(
      call_fn(tbl_gpu(f36v_x, lazy = lazy), tbl_gpu(f36v_y, lazy = lazy)),
      error = identity
    )
    expect_s3_class(got, "error")
    if (inherits(got, "error")) {
      expect_identical(class(got), class(want))
      expect_identical(conditionMessage(got), conditionMessage(want))
    }
  }
}

test_that("by = c('a', 'a') errors: join columns in x must be unique", {
  skip_if_no_gpu()
  for (join in list(left_join, inner_join, right_join, full_join, semi_join, anti_join)) {
    f36v_expect_same_error(function(x, y) join(x, y, by = c("a", "a")))
  }
})

test_that("dplyr::join_by() repeating an equi column errors", {
  skip_if_no_gpu()
  for (join in list(left_join, inner_join, semi_join)) {
    f36v_expect_same_error(function(x, y) join(x, y, by = dplyr::join_by(a, a)))
    f36v_expect_same_error(function(x, y) join(x, y, by = dplyr::join_by(a, b, a)))
  }
})

test_that("a y column used twice errors on the y side", {
  skip_if_no_gpu()
  for (join in list(left_join, anti_join)) {
    f36v_expect_same_error(function(x, y) join(x, y, by = c(a = "a", b = "a")))
  }
})

test_that("a column in both an equi and a non-equi condition errors", {
  skip_if_no_gpu()
  for (join in list(left_join, inner_join, semi_join)) {
    f36v_expect_same_error(function(x, y) join(x, y, by = dplyr::join_by(a == a, a >= b)))
  }
})

test_that("a column repeated across non-equi conditions is allowed", {
  skip_if_no_gpu()
  y <- data.frame(lo = c(0L, 2L), hi = c(2L, 5L))
  for (join in list(inner_join, left_join, semi_join)) {
    expect_dplyr_both(f36v_x, function(d) {
      join(d, table_like(d, y), by = dplyr::join_by(a >= lo, a <= hi))
    })
  }
})

# --- temporary cast-key names ---

f36v_dx <- data.frame(
  d = as.Date(c("2024-01-01", "2024-01-03", "2024-01-05")),
  .cuplyr_key_x1 = as.POSIXct(rep("2030-01-01", 3), tz = "UTC"),
  .cuplyr_key_y1 = as.POSIXct(rep("1990-01-01", 3), tz = "UTC"),
  check.names = FALSE
)
f36v_dy <- data.frame(
  t = as.POSIXct(c("2024-01-02", "2024-01-04"), tz = "UTC"),
  .cuplyr_key_y1 = as.Date(c("1990-01-01", "1990-01-01")),
  .cuplyr_key_x1 = as.Date(c("2099-01-01", "2099-01-01")),
  check.names = FALSE
)

test_that("user columns named like the temporary cast keys don't change non-equi results", {
  skip_if_no_gpu()
  for (join in list(inner_join, left_join, right_join, full_join)) {
    pipe <- function(d) {
      join(d, table_like(d, f36v_dy), by = dplyr::join_by(d >= t), relationship = "many-to-many")
    }
    expect_dplyr_both(f36v_dx, pipe, arrange_by = c("d", "t"))
  }
  for (join in list(semi_join, anti_join)) {
    pipe <- function(d) join(d, table_like(d, f36v_dy), by = dplyr::join_by(d >= t))
    expect_dplyr_both(f36v_dx, pipe)
  }
})

test_that("cast-key name collisions: y-side cast, and lazy pushdown", {
  skip_if_no_gpu()
  # condition written y-first: the cast copy lands on the other side
  pipe <- function(d) {
    inner_join(table_like(d, f36v_dy), d, by = dplyr::join_by(t <= d), relationship = "many-to-many")
  }
  expect_dplyr_both(f36v_dx, pipe, arrange_by = c("t", "d"))

  pipe2 <- function(d) {
    d |>
      inner_join(table_like(d, f36v_dy), by = dplyr::join_by(d >= t), relationship = "many-to-many") |>
      filter(d > as.Date("2024-01-02"))
  }
  expect_same_as_dplyr_lazy(f36v_dx, pipe2, arrange_by = c("d", "t"))
})

test_that("cast-key name collisions with keep = TRUE equi keys", {
  skip_if_no_gpu()
  x <- data.frame(k = 1:3, .cuplyr_key_x1 = c(7, 8, 9), check.names = FALSE)
  y <- data.frame(k = c(1, 2, 2.5), .cuplyr_key_y1 = c("p", "q", "r"), check.names = FALSE)
  expect_dplyr_both(x, function(d) left_join(d, table_like(d, y), by = "k", keep = TRUE))
  expect_dplyr_both(x, function(d) semi_join(d, table_like(d, y), by = "k"))
})
