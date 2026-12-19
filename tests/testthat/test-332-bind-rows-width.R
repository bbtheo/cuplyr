# #332: bind_rows()'s incompatible-type message is vctrs' one line at any
# console width (vctrs does not opt into cli formatting, so it never wraps),
# while the set-operation errors wrap like dplyr's own (dplyr opts in).

test_that("bind_rows()'s incompatible-type message is not wrapped at a narrow console", {
  skip_if_no_gpu()
  withr::local_options(width = 40, cli.condition_width = 40)
  p <- tibble::tibble(x = as.POSIXct("2020-01-01 10:00:00", tz = "America/Argentina/Buenos_Aires"))
  i <- tibble::tibble(x = 1:2)
  want <- conditionMessage(tryCatch(dplyr::bind_rows(p, i), error = identity))
  expect_false(grepl("\n", want, fixed = TRUE))
  for (lazy in c(FALSE, TRUE)) {
    got <- tryCatch(bind_rows(tbl_gpu(p, lazy = lazy), tbl_gpu(i, lazy = lazy)),
                    error = identity)
    expect_identical(conditionMessage(got), want, info = paste("lazy =", lazy))
  }
})

test_that("set-operation errors lay out like dplyr's at a narrow console", {
  skip_if_no_gpu()
  withr::local_options(width = 40, cli.condition_width = 40)
  x <- tibble::tibble(customer_lifetime_value = 1)
  y <- tibble::tibble(customer_lifetime_value = "a")
  want <- conditionMessage(tryCatch(dplyr::union(x, y), error = identity))
  for (lazy in c(FALSE, TRUE)) {
    got <- tryCatch(dplyr::union(tbl_gpu(x, lazy = lazy), tbl_gpu(y, lazy = lazy)),
                    error = identity)
    expect_identical(conditionMessage(got), want, info = paste("lazy =", lazy))
  }
})

test_that("the error of a set operation with a non-data-frame y names the verb", {
  skip_if_no_gpu()
  x <- tibble::tibble(a = 1L)
  want <- tryCatch(dplyr::union(x, 1:3), error = identity)
  for (lazy in c(FALSE, TRUE)) {
    got <- tryCatch(dplyr::union(tbl_gpu(x, lazy = lazy), 1:3), error = identity)
    expect_identical(rlang::call_name(conditionCall(got)), rlang::call_name(conditionCall(want)))
  }
})
