# The incompatible-type errors for ordered factors name them as dplyr does
# (`ordered<hash>`), not as "factor".

test_that("bind_rows() labels ordered factors like vctrs", {
  skip_if_no_gpu()
  a <- tibble::tibble(f = factor("a", ordered = TRUE))
  b <- tibble::tibble(f = factor("b", ordered = TRUE))
  msg_cpu <- conditionMessage(tryCatch(dplyr::bind_rows(a, b), error = identity))
  msg_gpu <- conditionMessage(tryCatch(bind_rows(tbl_gpu(a), tbl_gpu(b)), error = identity))
  expect_match(msg_gpu, "<ordered<", fixed = TRUE)
  expect_equal(msg_gpu, msg_cpu)
})

test_that("set operations label ordered factors like vctrs", {
  skip_if_no_gpu()
  a <- tibble::tibble(f = factor("a", ordered = TRUE))
  b <- tibble::tibble(f = factor("b", ordered = TRUE))
  for (op in list(dplyr::union, dplyr::setdiff, dplyr::setequal)) {
    for (pair in list(list(a, b), list(b, a))) {
      msg_cpu <- conditionMessage(tryCatch(op(pair[[1]], pair[[2]]), error = identity))
      msg_gpu <- conditionMessage(tryCatch(op(tbl_gpu(pair[[1]]), tbl_gpu(pair[[2]])),
                                           error = identity))
      expect_match(msg_gpu, "ordered<", fixed = TRUE)
      expect_equal(msg_gpu, msg_cpu)
    }
  }
})
