# #139: paste0() has no `sep` argument. A named `sep =` (or any other named
# argument except `collapse` and `recycle0`) is one more value to paste, in
# argument order, exactly as in R: paste0("a", "b", sep = "-") is "ab-".
# paste() reads `sep` as its separator and `collapse` as the collapse string;
# any other named argument is a value. Verified in plain R before writing.
#
# p139_native(): dplyr's result eager and lazy, with no CPU fallback (all the
#   values are strings, so the GPU string kernel handles them).
# p139_parity(): dplyr's result eager and lazy; a CPU fallback is allowed.

p139_native <- function(df, pipeline, ...) {
  withr::local_options(cuplyr.fallback = "error")
  expect_same_as_dplyr(df, pipeline, ...)
  expect_same_as_dplyr_lazy(df, pipeline, ...)
}

p139_parity <- function(df, pipeline, ...) {
  withr::local_options(cuplyr.fallback = "silent")
  expect_same_as_dplyr(df, pipeline, ...)
  expect_same_as_dplyr_lazy(df, pipeline, ...)
}

p139_df <- function() {
  tibble::tibble(
    a = c("x", NA, "z", "w", ""),
    b = c("1", "2", NA, "4", "5"),
    s = c("-", "+", "-", NA, "*"),
    g = c(1L, 1L, 2L, 2L, 2L)
  )
}

test_that("plain R semantics the tests rely on", {
  expect_identical(paste0("a", "b", sep = "-"), "ab-")
  expect_identical(paste0("x", sep = "-"), "x-")
  expect_identical(paste0(sep = "-", "a", "b"), "-ab")
  expect_identical(paste0("a", x = "b"), "ab")
  expect_identical(paste("a", "b", sep = "-", x = "c"), "a-b-c")
  expect_identical(paste0(NA, sep = "-"), "NA-")
})

test_that("paste0(sep = ) pastes the value on the end, eager and lazy, on the GPU", {
  skip_if_no_gpu()
  p139_native(p139_df(), function(tbl) {
    dplyr::mutate(tbl, p = paste0(a, b, sep = "-"))
  })
})

test_that("paste0(sep = ) is a value wherever it sits among the arguments", {
  skip_if_no_gpu()
  p139_native(p139_df(), function(tbl) {
    dplyr::mutate(
      tbl,
      first = paste0(sep = "-", a, b),
      middle = paste0(a, sep = "-", b),
      only = paste0(a, sep = "|")
    )
  })
})

test_that("paste0(sep = <column>) pastes that column's values", {
  skip_if_no_gpu()
  p139_native(p139_df(), function(tbl) {
    dplyr::mutate(tbl, p = paste0(a, sep = s), q = paste0(a, b, sep = s))
  })
})

test_that("paste0(sep = ) resolves a value from the calling environment", {
  skip_if_no_gpu()
  dash <- "-"
  p139_native(p139_df(), function(tbl) {
    dplyr::mutate(tbl, p = paste0(a, b, sep = dash))
  })
  # paste() takes an environment separator as a constant, on the GPU
  p139_native(p139_df(), function(tbl) {
    dplyr::mutate(tbl, p = paste(a, b, sep = dash))
  })
})

test_that("paste0() keeps other named arguments as values, in order", {
  skip_if_no_gpu()
  p139_native(p139_df(), function(tbl) {
    dplyr::mutate(
      tbl,
      p = paste0(a, x = b),
      q = paste0(y = "<", a, z = ">"),
      r = paste0(a, sep = "-", sep2 = b)
    )
  })
})

test_that("paste0()/paste() of a single value give the value, NA as \"NA\"", {
  skip_if_no_gpu()
  # One value to paste: before the fix, paste0(a, sep = "-") reached the GPU
  # with one column and cuDF's concatenate() refused it.
  p139_parity(p139_df(), function(tbl) {
    dplyr::mutate(
      tbl,
      p = paste0(a),
      q = paste(a),
      r = paste(a, sep = "-"),
      t = paste0("k")
    )
  })
  p139_parity(p139_df(), function(tbl) {
    dplyr::filter(tbl, paste0(a) == "NA")
  })
  p139_parity(p139_df(), function(tbl) {
    dplyr::summarise(dplyr::group_by(tbl, g), p = paste0(dplyr::first(a)))
  }, arrange_by = "g")
})

test_that("paste0(sep = ) turns NA into the string \"NA\", like R", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = c(NA, "x", NA), b = c("1", NA, NA))
  p139_native(df, function(tbl) {
    dplyr::mutate(
      tbl,
      p = paste0(a, b, sep = "-"),
      q = paste0(a, sep = NA_character_),
      r = paste0(a, sep = b)
    )
  })
})

test_that("a column-free paste0(sep = ) gives the pasted constant on every row", {
  skip_if_no_gpu()
  p139_parity(p139_df(), function(tbl) {
    dplyr::mutate(tbl, p = paste0("x", sep = "-"), q = paste0("x", "y", sep = ""))
  })
})

test_that("paste0(sep = ) works in filter(), eager and lazy", {
  skip_if_no_gpu()
  p139_native(p139_df(), function(tbl) {
    dplyr::filter(tbl, paste0(a, sep = "-") == "x-")
  })
  p139_native(p139_df(), function(tbl) {
    dplyr::filter(tbl, paste0(a, b, sep = "!") %in% c("x1!", "w4!"))
  })
})

test_that("paste0(sep = ) works in summarise(), grouped and ungrouped", {
  skip_if_no_gpu()
  df <- p139_df()
  p139_parity(df, function(tbl) {
    dplyr::summarise(dplyr::group_by(tbl, g), p = paste0(dplyr::first(a), sep = "-"))
  }, arrange_by = "g")
  p139_parity(df, function(tbl) {
    dplyr::summarise(tbl, p = paste0(dplyr::last(a), sep = "-"))
  })
  p139_parity(df, function(tbl) {
    dplyr::summarise(dplyr::group_by(tbl, g), p = paste0(a, sep = "-", collapse = "+"))
  }, arrange_by = "g")
})

test_that("paste0(sep = ) works in grouped mutate()", {
  skip_if_no_gpu()
  p139_native(p139_df(), function(tbl) {
    dplyr::mutate(dplyr::group_by(tbl, g), p = paste0(a, b, sep = "-"))
  })
})

test_that("paste0(sep = ) on zero rows gives a zero-row character column", {
  skip_if_no_gpu()
  df <- p139_df()[0, ]
  p139_parity(df, function(tbl) {
    dplyr::mutate(tbl, p = paste0(a, b, sep = "-"))
  })
})

test_that("paste0(collapse = ) still collapses, with sep = as a value", {
  skip_if_no_gpu()
  p139_parity(p139_df(), function(tbl) {
    dplyr::mutate(tbl, p = paste0(a, b, sep = "-", collapse = ","))
  })
  p139_native(p139_df(), function(tbl) {
    dplyr::mutate(tbl, p = paste0(a, b, sep = "-", collapse = NULL))
  })
})

test_that("recycle0 = is never pasted as a value", {
  skip_if_no_gpu()
  p139_parity(p139_df(), function(tbl) {
    dplyr::mutate(tbl, p = paste0(a, b, recycle0 = TRUE))
  })
  p139_parity(p139_df()[0, ], function(tbl) {
    dplyr::mutate(tbl, p = paste0(a, b, recycle0 = TRUE))
  })
})

test_that("recycle0 = FALSE (the default) stays on the GPU", {
  skip_if_no_gpu()
  no <- FALSE
  p139_native(p139_df(), function(tbl) {
    dplyr::mutate(
      tbl,
      q = paste0(a, b, sep = "-", recycle0 = FALSE),
      r = paste(a, b, sep = "-", recycle0 = FALSE),
      t = paste0(a, recycle0 = no)
    )
  })
})

test_that("recycle0 = with a non-logical value errors like R", {
  skip_if_no_gpu()
  df <- p139_df()
  withr::local_options(cuplyr.fallback = "silent")
  msg <- "coercion to boolean"
  expect_error(dplyr::mutate(df, p = paste0(a, recycle0 = "x")), msg)
  expect_error(
    collect(dplyr::mutate(tbl_gpu(df, lazy = FALSE), p = paste0(a, recycle0 = "x"))),
    msg
  )
  expect_error(
    collect(dplyr::mutate(tbl_gpu(df, lazy = TRUE), p = paste0(a, recycle0 = "x"))),
    msg
  )
})

test_that("only the exact names collapse and recycle0 (and sep for paste()) are controls", {
  skip_if_no_gpu()
  # After `...`, R matches argument names exactly: `col =`, `rec =`, `se =`,
  # `collapsed =` and a second `sep =` given to paste0() are all values.
  p139_native(p139_df(), function(tbl) {
    dplyr::mutate(
      tbl,
      p1 = paste0(a, sep = "-", sep = "+"),
      p2 = paste0(a, col = ",", rec = "!"),
      p3 = paste(a, b, se = "-"),
      p4 = paste0(a, collapsed = ","),
      p5 = paste(a, sep = "-", sep2 = b)
    )
  })
})

test_that("paste(sep = ) reads a column before an environment variable of that name", {
  skip_if_no_gpu()
  # dplyr's data mask resolves `s` to the column; the GPU must not take the
  # environment's `s` as a constant separator.
  s <- "+"
  df <- tibble::tibble(a = c("x", "y"), b = c("1", "2"), s = c("-", "-"))
  p139_parity(df, function(tbl) {
    dplyr::mutate(tbl, p = paste(a, b, sep = s))
  })
  p139_parity(df, function(tbl) {
    dplyr::mutate(tbl, q = paste0(a, sep = s))
  })
  p139_parity(df, function(tbl) {
    dplyr::filter(tbl, paste(a, b, sep = s) == "x-1")
  })
})

test_that("paste() reads sep = as the separator and other names as values", {
  skip_if_no_gpu()
  p139_native(p139_df(), function(tbl) {
    dplyr::mutate(
      tbl,
      p = paste(a, b, sep = "-"),
      q = paste(sep = "-", a, b),
      r = paste(a, b, sep = "-", x = "c"),
      t = paste(a, b, sep = ""),
      u = paste(a, b, collapse = NULL, sep = "~")
    )
  })
})

test_that("paste(sep =, collapse = ) collapses with both, like R", {
  skip_if_no_gpu()
  p139_parity(p139_df(), function(tbl) {
    dplyr::mutate(tbl, p = paste(a, b, sep = "-", collapse = "+"))
  })
  p139_parity(p139_df(), function(tbl) {
    dplyr::summarise(dplyr::group_by(tbl, g), p = paste(a, b, sep = "-", collapse = "+"))
  }, arrange_by = "g")
})

test_that("paste(sep = <column>) uses the first separator, like R", {
  skip_if_no_gpu()
  # R's paste() takes sep[1] when sep is longer than one (verified: dplyr's
  # mutate(p = paste(a, b, sep = s)) pastes every row with s[1]); in a
  # grouped table that is each group's first value.
  p139_parity(p139_df(), function(tbl) {
    dplyr::mutate(tbl, p = paste(a, b, sep = s))
  })
  p139_parity(p139_df(), function(tbl) {
    dplyr::mutate(dplyr::group_by(tbl, g), p = paste(a, b, sep = s))
  })
})

test_that("the plan text of a lazy paste0(sep = ) means the same thing", {
  skip_if_no_gpu()
  df <- p139_df()
  q <- dplyr::mutate(tbl_gpu(df, lazy = TRUE), p = paste0(a, b, sep = "-"))
  txt <- paste(utils::capture.output(show_query(q)), collapse = "\n")
  expect_false(grepl("sep = \"-\"", txt, fixed = TRUE))
  expect_match(txt, "paste0(a, b, \"-\")", fixed = TRUE)
})
