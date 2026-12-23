# Common subexpression elimination in fused mutate() and filter().
#
# A subtree that the expression evaluator would materialize more than once in
# one evaluation (a handler such as round() or %in%, a checked integer chain,
# a whole dot) is computed once and its column reused. Cheap arithmetic that
# libcudf's AST inlines is left alone (hoisting it is slower). A repeated
# checked integer subtree is shared where some use evaluates it on its own
# anyway, where it doesn't fit the chain, or where its range can overflow; it
# is fused into every use otherwise.
#
# Results, warnings and errors are unchanged, so every case compares with
# dplyr; `gpu_cse_reuse_count()` (a cumulative session counter of reuses) shows
# whether the sharing happened.

cse_df <- function() {
  # (-0 is made at run time: R's byte compiler pools constants with
  # identical(), which treats -0 and 0 as equal)
  zeros <- c(0, 0)
  zeros[1] <- zeros[1] * -1
  data.frame(
    x = c(zeros, 1.234, NA, NaN, -2.5, 0.75, 0.31, 0.5, 0.06),
    y = c(1, 2, 3, 4, 5, 6, 7, 8, NA, 10),
    i = c(1L, -3L, NA, 7L, 100L, 5L, 1L, 77L, -2L, 0L),
    j = c(2L, 3L, 4L, NA, -5L, 6L, 7L, 8L, 9L, 10L),
    g = c("a", "b", "a", "b", "a", "b", "a", "b", "a", "b"),
    s = c("ab", "xyz", NA, "", "hello", "ab", "q", "zz", "abc", "x"),
    stringsAsFactors = FALSE
  )
}

# bi + bj overflows in rows 1 and 4 and has an NA operand in rows 3 and 5
big_df <- function() {
  data.frame(
    bi = c(2000000000L, 1L, NA, -2000000000L, 5L, 7L),
    bj = c(200000000L, 2L, 3L, -200000000L, NA, -9L)
  )
}

# Reuses counted while `expr` runs (lazy pipelines evaluate at collect()).
cse_reuses <- function(expr) {
  n0 <- gpu_cse_reuse_count()
  force(expr)
  gpu_cse_reuse_count() - n0
}

# `pipeline` gives dplyr's result, and the eager run (with `lazy = TRUE` the
# lazy run too) reuses `reuses` columns.
expect_cse <- function(df, pipeline, reuses, lazy = FALSE) {
  expect_same_both_modes(df, pipeline)
  for (mode in unique(c(FALSE, lazy))) {
    expect_equal(cse_reuses(collect(pipeline(tbl_gpu(df, lazy = mode)))), reuses)
  }
}

# The same for a pipeline whose integer overflow dplyr warns about: the GPU
# warns exactly once.
expect_cse_overflow <- function(df, pipeline, reuses) {
  want_warnings <- capture_warnings(want <- pipeline(df))
  expect_match(want_warnings, "NAs produced by integer overflow", fixed = TRUE, all = FALSE)
  for (lazy in c(FALSE, TRUE)) {
    warnings <- capture_warnings(
      n <- cse_reuses(got <- collect(pipeline(tbl_gpu(df, lazy = lazy))))
    )
    expect_equal(tibble::as_tibble(got), tibble::as_tibble(want), info = paste("lazy =", lazy))
    expect_length(warnings, 1)
    expect_match(warnings, "NAs produced by integer overflow", fixed = TRUE)
    expect_equal(n, reuses, info = paste("lazy =", lazy))
  }
}

test_that("a repeated subtree in one mutate() or filter() call is computed once", {
  skip_if_no_gpu()
  df <- cse_df()
  st <- c(1L, 5L, 77L)
  # across dots
  expect_cse(df, function(d) mutate(d, a = round(x, 2) + 1, b = round(x, 2) * 2), 1, lazy = TRUE)
  expect_cse(df, function(d) transmute(d, a = round(x, 2) + 1, b = round(x, 2) * 2), 1)
  expect_cse(df, function(d) {
    mutate(d, a = round(x, 1) + 1, b = round(x, 1) * y, c = round(x, 1) - y)
  }, 2)
  # inside one dot, and two identical dots
  expect_cse(df, function(d) mutate(d, a = round(x, 2) * round(x, 2) + round(x, 2)), 2)
  expect_cse(df, function(d) mutate(d, a = round(x, 2), b = round(x, 2)), 1)
  # other handlers
  expect_cse(df, function(d) {
    mutate(d, a = dplyr::if_else(i %in% st, x, y), b = dplyr::if_else(i %in% st, 1L, 0L))
  }, 1)
  expect_cse(df, function(d) mutate(d, a = nchar(s) + 1L, b = nchar(s) * 2L), 1)
  # filter() predicates
  expect_cse(df, function(d) filter(d, round(x, 1) > 0.2, round(x, 1) < 0.9), 1, lazy = TRUE)
  expect_cse(df, function(d) filter(d, dplyr::between(round(x, 1), 0.2, 0.8)), 1)
})

test_that("case_when() conditions and values share a repeated round()", {
  skip_if_no_gpu()
  expect_cse(cse_df(), function(d) {
    mutate(d, a = dplyr::case_when(
      round(x, 1) > 0.5 ~ round(x, 1),
      round(x, 1) < 0 ~ -round(x, 1),
      .default = round(x, 1) * 2
    ))
  }, 4)
})

test_that("case_when() releasing a clause's columns drops their memo entries", {
  skip_if_no_gpu()
  # a clause's scratch columns are freed after the clause (release_from()); a
  # memo entry that outlived its slot would hand `b` a freed column (input
  # column 0, `w`, sits in the freed slots)
  df <- data.frame(
    w = c(100, -100, 100, -100, 100, -100, 100),
    x = c(0.53, -0.04, 0.47, NA, NaN, 0.66, -0.31)
  )
  expect_cse(df, function(d) {
    mutate(d,
      a = dplyr::case_when(round(x, 1) > 0.5 ~ round(x, 1) * 10, round(x, 1) < 0 ~ -1, .default = 0),
      b = round(x, 1) + 1
    )
  }, 1)
  expect_cse(df, function(d) {
    mutate(d,
      b = round(x, 1) + 1,
      a = dplyr::case_when(round(x, 1) > 0.5 ~ round(x, 1) * 10, round(x, 1) < 0 ~ -1, .default = 0)
    )
  }, 3)
})

test_that("lazy mutate() calls fused into one block share a repeat", {
  skip_if_no_gpu()
  df <- cse_df()
  p <- function(d) d |> mutate(a = round(x, 2) + 1) |> mutate(b = round(x, 2) * 2)
  expect_same_both_modes(df, p)
  expect_equal(cse_reuses(collect(p(tbl_gpu(df, lazy = TRUE)))), 1)
})

test_that("a repeat is only shared within one mutate() call's rows", {
  skip_if_no_gpu()
  # each mutate() shares its own pair (the filter in between changes the rows,
  # so a memo that outlived the first call would hand back a 3-row column)
  df <- data.frame(x = c(0.123, 0.456, 0.789), k = c(1L, 2L, 3L))
  expect_cse(df, function(d) {
    d |>
      mutate(a = round(x, 2) + 1, b = round(x, 2) * 2) |>
      filter(k > 1L) |>
      mutate(c = round(x, 2) - 1, d = round(x, 2) / 2)
  }, 2)
})

test_that("grouped mutate() with a window shares the repeat", {
  skip_if_no_gpu()
  df <- cse_df()
  p <- function(d) {
    d |>
      group_by(g) |>
      mutate(
        a = round(x - sum(y, na.rm = TRUE), 2) + 1,
        b = round(x - sum(y, na.rm = TRUE), 2) * 2
      )
  }
  expect_same_both_modes(df, p)
  expect_gte(cse_reuses(collect(p(tbl_gpu(df, lazy = FALSE)))), 1)

  # a window aggregate that runs on the GPU
  df <- data.frame(
    x = c(1.234, -2.5, 0.75, 0.31, 0.5, 0.06),
    y = c(3, 4, 5, 6, 7, 8),
    g = c("a", "b", "a", "b", "a", "b")
  )
  p <- function(d) {
    d |>
      group_by(g) |>
      mutate(a = round(x - mean(y), 2) + 1, b = round(x - mean(y), 2) * 2)
  }
  expect_same_both_modes(df, p)
  expect_gte(cse_reuses(collect(p(tbl_gpu(df, lazy = FALSE)))), 1)
})

test_that("summarise() temp columns over a shared subtree give dplyr's result", {
  skip_if_no_gpu()
  expect_same_both_modes(cse_df(), function(d) {
    summarise(d, s = sum(round(x, 1) > 0.3, na.rm = TRUE), a = any(round(x, 1) > 0.3, na.rm = TRUE))
  })
})

test_that("zero-row inputs give dplyr's result", {
  skip_if_no_gpu()
  df <- cse_df()[0, ]
  expect_same_both_modes(df, function(d) {
    mutate(d, a = round(x, 2) + 1, b = round(x, 2) * 2, c = (i + j) * 2L, e = (i + j) - 1L)
  })
  expect_same_both_modes(df, function(d) filter(d, round(x, 1) > 0.2, round(x, 1) < 0.9))
})

test_that("subtrees that only look alike are not merged", {
  skip_if_no_gpu()
  df <- cse_df()
  # different digits, and a column overwritten between two uses
  expect_cse(df, function(d) mutate(d, a = round(x, 1) + 1, b = round(x, 2) + 1), 0)
  expect_cse(df, function(d) mutate(d, a = round(x, 2), x = x + 1, b = round(x, 2)), 0)

  # 0 and -0, as a literal and as an R variable
  mz <- 0
  mz <- mz * -1
  for (p in list(
    function(d) mutate(d, a = 1 / round(x + 0, 2), b = 1 / round(x + -0, 2)),
    function(d) mutate(d, a = 1 / round(x + 0, 2), b = 1 / round(x + mz, 2))
  )) {
    expect_cse(df, p, 0)
    got <- collect(p(tbl_gpu(df, lazy = FALSE)))
    expect_identical(got$a[1:2], c(Inf, Inf))
    expect_identical(got$b[1:2], c(-Inf, Inf))
  }

  # NA and NaN
  p <- function(d) mutate(d, a = round(y + NA_real_, 2), b = round(y + NaN, 2))
  expect_cse(df, p, 0)
  got <- collect(p(tbl_gpu(df, lazy = FALSE)))
  expect_true(all(is.na(got$a) & !is.nan(got$a)))
  expect_true(all(is.nan(got$b[!is.na(df$y)])))
})

test_that("calls that differ only in their metadata are not merged", {
  skip_if_no_gpu()
  df <- data.frame(x = c(1, 5, NA, 2), y = c(3, 2, 4, NA))
  expect_same_both_modes(df, function(d) {
    d |>
      rowwise() |>
      mutate(s = sum(x, y, na.rm = TRUE), m = max(x, y, na.rm = TRUE)) |>
      ungroup()
  })
})

test_that("cheap arithmetic that the AST inlines is not hoisted", {
  skip_if_no_gpu()
  expect_cse(cse_df(), function(d) mutate(d, a = (x + y) * 2, b = (x + y) / 3), 0)
})

test_that("gpu_cse_enable(FALSE) turns the memo off and gives the same answer", {
  skip_if_no_gpu()
  df <- data.frame(x = c(0.123, 0.456, NA, 0.789))
  p <- function(d) mutate(d, a = round(x, 2) + 1, b = round(x, 2) * 2)
  on <- collect(p(tbl_gpu(df, lazy = FALSE)))
  # the switch is process-wide
  previous <- gpu_cse_enable(FALSE)
  withr::defer(gpu_cse_enable(previous))
  expect_equal(cse_reuses(off <- collect(p(tbl_gpu(df, lazy = FALSE)))), 0)
  expect_equal(on, off)
})

# Checked integer subtrees

test_that("a repeated integer subtree is shared where a use evaluates it on its own", {
  skip_if_no_gpu()
  df <- cse_df()
  expect_cse(df, function(d) mutate(d, a = (i + j) * 2L, b = (i + j) / 3), 1)
  # past the fusion cap, at the root of the repeated chain
  expect_cse(df, function(d) {
    mutate(d, a = (i + j + i + j + i) * 2L, b = (i + j + i + j + i) - 1L)
  }, 1)
  # two nodes fit alone, but the chain (... - i) * 2L - j has used two of its four
  expect_cse(df, function(d) mutate(d, a = ((i * j + i) - i) * 2L - j, b = (i * j + i) + 1L), 1)
})

test_that("an integer subtree that every use fuses and that can't overflow stays fused", {
  skip_if_no_gpu()
  df <- cse_df()
  df$k <- c(5L, 6L, 7L, 8L, NA, 1L, 2L, 3L, 4L, 5L)
  # (each use is one fused kernel on the proven-range path; a shared column
  # would add a write and a read)
  expect_cse(df, function(d) filter(d, (i + j) * 2L > 0L, (i + j) - 5L < 100L), 0)
  expect_cse(df, function(d) mutate(d, s = (i + j) * 2L, t = (i + j) - i), 0)
  expect_cse(df, function(d) mutate(d, s = (i + j) * (i + j)), 0)
  expect_cse(df, function(d) mutate(d, s = (i + j) * k + (i + j)), 0)
  expect_cse(df, function(d) mutate(d, s = (i + j) * 2L, t = (i + j) - k), 0)
})

test_that("an integer subtree under a double operand is shared, typed as at run time", {
  skip_if_no_gpu()
  df <- data.frame(
    i = c(1L, -3L, NA, 7L, 100L), j = c(2L, 3L, 4L, NA, -5L), x = c(0.5, 1, 2, NA, -1)
  )
  # `* x` (a double) materializes i + j; the earlier `* 2L` use, which would
  # fuse it, reads that column instead of computing it a second time
  expect_cse(df, function(d) mutate(d, a = (i + j) * 2L, b = (i + j) * x), 1)
  # the same through a column made by an earlier dot: a double one ...
  expect_cse(df, function(d) mutate(d, z = x * 1, a = (i + j) * 2L, b = (i + j) * z), 1)
  # ... and an integer one, under which i + j fuses again
  expect_cse(df, function(d) mutate(d, z = i * 1L, a = (i + j) * 2L, b = (i + j) * z), 0)
  # an earlier dot that pushes scratch columns moves z's real slot away from
  # the index the IR binds (remap_virtual_col_indices()): z must still read as
  # the double it is
  expect_cse(df, function(d) {
    mutate(d,
      w = dplyr::if_else(i %in% c(1L, 7L), j, 0L), z = x * 1,
      a = (i + j) * 2L, b = (i + j) * z
    )
  }, 1)
})

test_that("a shared integer subtree that overflows warns once and gives every reader R's NA", {
  skip_if_no_gpu()
  df <- big_df()
  expect_cse_overflow(df, function(d) mutate(d, a = (bi + bj) * 1L, b = (bi + bj) - 0L), 1)
  expect_cse_overflow(df, function(d) mutate(d, a = (bi + bj) * 3L, c = (bi + bj) - bi), 1)
  # the chains that share bi + bj read its wrapped values and its range tests,
  # `/` reads the column with R's NA in it
  expect_cse_overflow(df, function(d) {
    mutate(d, a = (bi + bj) * 1L, b = (bi + bj) / 2, c = (bi + bj) - bi)
  }, 2)
  expect_cse_overflow(df, function(d) {
    mutate(d, b = (bi + bj) / 2, a = (bi + bj) * 1L, c = (bi + bj) - bi)
  }, 2)
  expect_cse_overflow(df, function(d) filter(d, (bi + bj) * 1L > 0L, (bi + bj) - 5L < 100L), 1)
  expect_cse_overflow(df, function(d) filter(d, (bi + bj) * 1L < 10L, (bi + bj) / 2 > -1), 1)
  # `s` is the shared, unproven bi + bj; `t` reads it by name, `u` as a shared
  # leaf
  expect_cse_overflow(df, function(d) {
    mutate(d, s = bi + bj, t = s * 1L, u = (bi + bj) - 0L, v = (bi + bj) * 2L)
  }, 2)
})

test_that("a shared subtree's proven range does not hide a later overflow", {
  skip_if_no_gpu()
  # a + b is proven in range from the columns' ranges and its interval is filed
  # under its slot; a later `* 1000000L` leaves the int range for the larger
  # rows and must take the exact path
  df <- data.frame(
    a = c(1L, 2L, 3L, NA, 3000L, 7L),
    b = c(4L, NA, 6L, 7L, 900L, 1L),
    c = c(1L, 1L, NA, 2L, 5L, 3L)
  )
  expect_cse_overflow(df, function(d) filter(d, (a + b) / 2 > 0, (a + b) * 1000000L > 0L), 1)
  expect_cse_overflow(df, function(d) {
    mutate(d, s = (a + b) / 2, t = (a + b) * 1000000L, u = t + 1L)
  }, 1)
  # through the column of an earlier dot
  expect_cse_overflow(df, function(d) {
    mutate(d, s = a + b, q = (a + b) * 2L - c, r = q * 1000000L)
  }, 1)
})

test_that("a shared subtree with NA operands but no overflow does not warn", {
  skip_if_no_gpu()
  # bi + bj's interval can leave the int range but no row does (a stale or
  # wrapped read would invent a warning)
  df <- data.frame(
    bi = c(2000000000L, 1L, NA, -2000000000L, 5L),
    bj = c(-200000000L, 2L, 3L, 200000000L, NA)
  )
  p <- function(d) mutate(d, a = (bi + bj) * 1L, c = (bi + bj) - 7L)
  for (lazy in c(FALSE, TRUE)) {
    expect_no_warning(n <- cse_reuses(got <- collect(p(tbl_gpu(df, lazy = lazy)))))
    expect_equal(tibble::as_tibble(got), tibble::as_tibble(p(df)))
    expect_equal(n, 1)
  }
})
