# `vctrs::unspecified()` columns and joins (#6804), as in dplyr:
#   - filtering joins and row-only verbs return an unspecified() column of x verbatim;
#   - mutating joins take the common type of the keys, so an unspecified KEY is finalized
#     (logical with an unspecified/logical partner, double with a double partner).

f36u_x0 <- tibble::tibble(x = vctrs::unspecified())
f36u_x2 <- tibble::tibble(x = vctrs::unspecified(2), k = 1:2)

test_that("an unspecified column survives upload and collect", {
  skip_if_no_gpu()
  for (df in list(f36u_x0, f36u_x2)) {
    for (lazy in c(FALSE, TRUE)) {
      out <- collect(tbl_gpu(df, lazy = lazy))
      expect_identical(tibble::as_tibble(out), df)
    }
  }
})

test_that("semi_join keeps x's unspecified column (conformance #6804 case)", {
  skip_if_no_gpu()
  y <- tibble::tibble(x = NA)
  expect_dplyr_both(f36u_x0, function(d) semi_join(d, table_like(d, y), by = dplyr::join_by(x)))
  out <- collect(semi_join(tbl_gpu(f36u_x0), tbl_gpu(y), by = dplyr::join_by(x)))
  expect_identical(tibble::as_tibble(out), tibble::tibble(x = vctrs::unspecified()))
})

test_that("semi/anti keep the class when rows match (NA matches NA)", {
  skip_if_no_gpu()
  y <- tibble::tibble(x = NA)
  for (join in list(semi_join, anti_join)) {
    expect_dplyr_both(f36u_x2, function(d) join(d, table_like(d, y), by = "x"))
    expect_dplyr_both(f36u_x2, function(d) join(d, table_like(d, y), by = "x", na_matches = "never"))
  }
})

test_that("semi/anti keep the class against a double key", {
  skip_if_no_gpu()
  y <- tibble::tibble(x = c(1, NA))
  for (join in list(semi_join, anti_join)) {
    expect_dplyr_both(f36u_x2, function(d) join(d, table_like(d, y), by = "x"))
  }
})

test_that("semi/anti keep the class of a non-key unspecified column, grouped too", {
  skip_if_no_gpu()
  y <- tibble::tibble(k = 2L)
  for (join in list(semi_join, anti_join)) {
    expect_dplyr_both(f36u_x2, function(d) join(d, table_like(d, y), by = "k"))
    expect_dplyr_both(f36u_x2, function(d) join(group_by(d, k), table_like(d, y), by = "k"))
  }
})

test_that("a plain logical x stays logical when y's key is unspecified", {
  skip_if_no_gpu()
  x <- tibble::tibble(x = NA)
  y <- tibble::tibble(x = vctrs::unspecified(1))
  expect_dplyr_both(x, function(d) semi_join(d, table_like(d, y), by = "x"))
})

test_that("filter and arrange keep the class", {
  skip_if_no_gpu()
  expect_dplyr_both(f36u_x2, function(d) filter(d, k > 1L))
  expect_dplyr_both(f36u_x2, function(d) arrange(d, dplyr::desc(k)))
})

test_that("mutating joins finalize an unspecified key to the common type", {
  skip_if_no_gpu()
  # conformance "mutating joins finalize unspecified columns (#6804)"
  expect_dplyr_both(f36u_x0, function(d) {
    inner_join(d, table_like(d, tibble::tibble(x = vctrs::unspecified())), by = dplyr::join_by(x))
  })
  expect_dplyr_both(f36u_x2, function(d) {
    left_join(d, table_like(d, tibble::tibble(x = NA, w = 1)), by = "x")
  })
  expect_dplyr_both(f36u_x2, function(d) {
    inner_join(d, table_like(d, tibble::tibble(x = c(1, NA))), by = "x")
  })
})

# --- the marker follows its column ---

f36m_class <- function(x) vapply(x, function(col) class(col)[[1]], "")

test_that("vec_cast() to a logical target does not keep the unspecified class", {
  skip_if_no_gpu()
  u <- tibble::tibble(x = vctrs::unspecified(1))
  l <- tibble::tibble(x = NA)
  ref <- vctrs::vec_cast(u, l)
  expect_identical(class(ref$x), "logical")
  out <- collect(vctrs::vec_cast(tbl_gpu(u), tbl_gpu(l)))
  expect_identical(class(out$x), "logical")

  # A target that is itself unspecified keeps the class (dplyr does too).
  ref2 <- vctrs::vec_cast(u, u)
  out2 <- collect(vctrs::vec_cast(tbl_gpu(u), tbl_gpu(u)))
  expect_identical(class(out2$x), class(ref2$x))
})

test_that("join_cast_common() finalizes unspecified columns (#6804)", {
  skip_if_no_gpu()
  u <- tibble::tibble(x = vctrs::unspecified(1))
  vars <- dplyr:::join_cols("x", "x", by = dplyr::join_by(x))
  ref <- dplyr:::join_cast_common(u, u, vars)
  out <- dplyr:::join_cast_common(tbl_gpu(u), tbl_gpu(u), vars)
  expect_identical(class(collect(out$y)$x), class(ref$y$x))
  expect_identical(class(collect(out$y)$x), "logical")
})

test_that("names<- moves the unspecified class with its column", {
  skip_if_no_gpu()
  df <- tibble::tibble(u = vctrs::unspecified(2), flag = c(NA, NA))
  ref <- df
  names(ref) <- c("flag", "u")
  for (lazy in c(FALSE, TRUE)) {
    t <- tbl_gpu(df, lazy = lazy)
    names(t) <- c("flag", "u")
    out <- collect(t)
    expect_identical(f36m_class(out), f36m_class(ref))
    expect_identical(tibble::as_tibble(out), tibble::as_tibble(ref))
  }
})

test_that("names<- drops the marker for a name that ends up duplicated", {
  skip_if_no_gpu()
  df <- tibble::tibble(u = vctrs::unspecified(2), flag = c(NA, NA))
  t <- tbl_gpu(df)
  names(t) <- c("a", "a")
  out <- collect(t)
  expect_identical(unname(f36m_class(out)), c("logical", "logical"))
})

test_that("join_by() checks run in dplyr's order", {
  skip_if_no_gpu()
  x <- tibble::tibble(a = 1, b = 2)
  y <- tibble::tibble(a = 1, b = 2)
  msg <- function(expr) tryCatch({expr; ""}, error = function(e) conditionMessage(e))
  by <- dplyr::join_by(a == a, a >= b)
  expect_identical(
    msg(left_join(tbl_gpu(x), tbl_gpu(y), by = by, keep = FALSE)),
    msg(left_join(x, y, by = by, keep = FALSE))
  )
  # Missing column in x is reported before a duplicate in y.
  by2 <- dplyr::join_by(zz == a, b == a)
  expect_match(msg(left_join(x, y, by = by2)), "`x` must be present")
  expect_identical(
    msg(left_join(tbl_gpu(x), tbl_gpu(y), by = by2)) != "",
    TRUE
  )
  expect_match(msg(left_join(tbl_gpu(x), tbl_gpu(y), by = by2)), "zz")
  expect_no_match(msg(left_join(tbl_gpu(x), tbl_gpu(y), by = by2)), "must be unique")
})
