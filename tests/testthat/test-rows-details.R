# rows_*(): emptied groups, missing values and the errors' calls.

use_dplyr("rows_delete", "rows_insert", "rows_patch", "rows_update",
          "group_by", "group_data", "mutate", "summarise", "n")

test_that("rows_delete() on a .drop = FALSE x keeps emptied groups for a later summarise()", {
  skip_if_no_gpu()
  # summarise() on kept empty groups is a CPU step by design
  withr::local_options(cuplyr.fallback = "silent")
  x <- tibble::tibble(id = 1:3, g = c("a", "b", "a"))
  y <- tibble::tibble(id = 2L)
  want <- summarise(rows_delete(group_by(x, g, .drop = FALSE), y, by = "id"), n = n())
  for (lazy in c(FALSE, TRUE)) {
    out <- rows_delete(group_by(tbl_gpu(x, lazy = lazy), g, .drop = FALSE), tbl_gpu(y), by = "id")
    expect_equal(dplyr::n_groups(collect(out)), 2L)
    expect_equal(tibble::as_tibble(collect(summarise(out, n = n()))), want)
  }
})

test_that("a .drop = FALSE rows_delete() that empties no group keeps summarise() native", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  x <- tibble::tibble(id = 1:4, g = c("a", "b", "a", "b"), v = c(1, 2, 3, 4))
  y <- tibble::tibble(id = c(1L, 4L))
  want <- rows_delete(group_by(x, g, .drop = FALSE), y, by = "id")
  for (lazy in c(FALSE, TRUE)) {
    out <- rows_delete(group_by(tbl_gpu(x, lazy = lazy), g, .drop = FALSE), tbl_gpu(y), by = "id")
    # no group was lost, so no fixed keys: later verbs see a plain regroup
    expect_null(fixed_keys_of(as_eager(out)))
    expect_equal(group_data(out), group_data(want))
    expect_equal(tibble::as_tibble(collect(summarise(out, n = n(), v = sum(v)))),
                 summarise(want, n = n(), v = sum(v)))
  }
  # emptying a group still fixes the keys
  y <- tibble::tibble(id = c(2L, 4L))
  out <- rows_delete(group_by(tbl_gpu(x), g, .drop = FALSE), tbl_gpu(y), by = "id")
  expect_false(is.null(fixed_keys_of(out)))
  expect_equal(group_data(out), group_data(rows_delete(group_by(x, g, .drop = FALSE), y, by = "id")))
})

test_that("rows_patch() gives NA where x and a GPU-computed y value are both missing", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  x <- tibble::tibble(id = 1:3, v = c(NA, 0, 5))
  y <- tibble::tibble(id = 1:2, v = c(0, 0))
  want <- rows_patch(mutate(x, v = v / v), mutate(y, v = v / v), by = "id")
  for (lazy in c(FALSE, TRUE)) {
    got <- rows_patch(mutate(tbl_gpu(x, lazy = lazy), v = v / v),
                      mutate(tbl_gpu(y, lazy = lazy), v = v / v), by = "id")
    got <- tibble::as_tibble(collect(got))
    expect_identical(is.nan(got$v), is.nan(want$v))
    expect_identical(is.na(got$v), is.na(want$v))
    expect_equal(got, want)
  }
})

test_that("in_place = NA is accepted like dplyr and prints no stray message", {
  skip_if_no_gpu()
  x <- tibble::tibble(id = 1:3, v = c(1, 2, 3))
  y <- tibble::tibble(id = 2L, v = 20)
  expect_no_message(got <- rows_update(tbl_gpu(x), tbl_gpu(y), by = "id", in_place = NA))
  expect_equal(tibble::as_tibble(collect(got)), rows_update(x, y, by = "id", in_place = NA))
})

test_that("errors carry the verb's name and not the data", {
  skip_if_no_gpu()
  x <- tibble::tibble(id = 1:3, v = c(1, 2, 3))
  # a conflicting key, raised through the CPU fallback
  y <- tibble::tibble(id = 3L, v = 20)
  err <- tryCatch(rows_insert(tbl_gpu(x), tbl_gpu(y), by = "id"), error = identity)
  expect_s3_class(err, "error")
  expect_match(format(conditionCall(err)), "rows_insert", fixed = TRUE)
  expect_lt(nchar(paste(deparse(conditionCall(err)), collapse = "")), 200)
  # an error from dplyr's checks on the 0-row prototypes: a factor `v` can't be
  # cast to x's double
  y <- tibble::tibble(id = 3L, v = factor("a"))
  err <- tryCatch(rows_update(tbl_gpu(x), tbl_gpu(y), by = "id"), error = identity)
  expect_lt(nchar(paste(deparse(conditionCall(err)), collapse = "")), 200)
})
