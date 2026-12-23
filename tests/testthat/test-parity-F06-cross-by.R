# `by = character()`, a named `character(0)` and `list(x = character(), y =
# character())` are a cross join with lifecycle's deprecation warning. dplyr runs
# the normal join machinery with a constant key, so it is not a plain cross_join():
# an empty side gives outer-join NA padding, semi/anti filter on whether y has rows,
# the default relationship is many-to-many (no warning), and multiple=,
# relationship= and unmatched= still apply.

f06c_x <- data.frame(x = 1:3, s = c("a", "b", "c"))
f06c_y <- data.frame(y = c(10, 20), t = c("u", "v"))

f06c_mutating <- list(left_join = left_join, inner_join = inner_join,
                      right_join = right_join, full_join = full_join)
f06c_all <- c(f06c_mutating, list(semi_join = semi_join, anti_join = anti_join))

f06c_cross_bys <- list(
  character(),
  stats::setNames(character(), character()),
  list(x = character(), y = character())
)

# --- Deprecation warning --------------------------------------------------------

# `join` of two tables on the GPU gives lifecycle's deprecation warning once, with
# the text of the one warning dplyr gives. Returns the joined tbl_gpu.
f06c_expect_deprecated <- function(join, x, y, lazy, ..., info = NULL) {
  want <- value_and_warnings(join(tibble::as_tibble(x), tibble::as_tibble(y), ...))$warnings
  expect_length(want, 1L)
  got <- suppressWarnings(conditions_of(
    out <- join(tbl_gpu(x, lazy = lazy), tbl_gpu(y, lazy = lazy), ...), "lifecycle_warning_deprecated"
  ))
  expect_identical(vapply(got, conditionMessage, ""), want, info = info)
  out
}

test_that("by = character() warns exactly once, with dplyr's class and text", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "warning")
  for (nm in names(f06c_all)) {
    for (by in f06c_cross_bys) {
      for (lazy in c(FALSE, TRUE)) {
        out <- f06c_expect_deprecated(f06c_all[[nm]], f06c_x, f06c_y, lazy, by = by, info = nm)
        # Warned by the verb call itself, not later at collect().
        expect_no_warning(collect(out))
      }
    }
  }
})

test_that("nest_join(by = character()) warns exactly once", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "warning")
  f06c_expect_deprecated(nest_join, f06c_x, f06c_y, lazy = TRUE, by = character())
})

# --- Results --------------------------------------------------------------------

test_that("mutating joins with by = character() return the cartesian product", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  for (join in f06c_mutating) {
    for (by in f06c_cross_bys) {
      expect_dplyr_both(f06c_x, function(d) join(d, table_like(d, f06c_y), by = by))
    }
  }
})

test_that("by = character() suffixes every common column name", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  y <- data.frame(x = c(7L, 8L), s = c("p", "q"), z = c(TRUE, FALSE))
  for (join in f06c_mutating) {
    expect_dplyr_both(f06c_x, function(d) join(d, table_like(d, y), by = character()))
    expect_dplyr_both(f06c_x, function(d) {
      join(d, table_like(d, y), by = character(), suffix = c("_l", "_r"))
    })
    expect_dplyr_both(f06c_x, function(d) join(d, table_like(d, y), by = character(), keep = TRUE))
    expect_dplyr_both(f06c_x, function(d) join(d, table_like(d, y), by = character(), keep = FALSE))
  }
})

test_that("by = character() with a 0-row side follows outer-join semantics", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  x0 <- f06c_x[0, , drop = FALSE]
  y0 <- f06c_y[0, , drop = FALSE]
  for (join in f06c_all) {
    expect_dplyr_both(f06c_x, function(d) join(d, table_like(d, y0), by = character()))
    expect_dplyr_both(x0, function(d) join(d, table_like(d, f06c_y), by = character()))
    expect_dplyr_both(x0, function(d) join(d, table_like(d, y0), by = character()))
  }
})

test_that("a side emptied by an upstream lazy filter is handled at execution time", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  for (join in f06c_all) {
    expect_dplyr_both(f06c_x, function(d) {
      join(d, table_like(d, f06c_y) |> filter(y > 100), by = character())
    })
    expect_dplyr_both(f06c_x, function(d) {
      d |> filter(x > 100) |> join(table_like(d, f06c_y), by = character())
    })
    expect_dplyr_both(f06c_x, function(d) {
      d |> filter(x >= 2) |> join(table_like(d, f06c_y) |> filter(y < 15), by = character())
    })
  }
})

test_that("semi_join()/anti_join() with by = character() filter on whether y has rows", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  for (join in list(semi_join, anti_join)) {
    for (by in f06c_cross_bys) {
      expect_dplyr_both(f06c_x, function(d) join(d, table_like(d, f06c_y), by = by))
    }
  }
})

test_that("by = character() ignores na_matches and NA values", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  x <- data.frame(x = c(NA, 1, NA))
  y <- data.frame(y = c(NA_character_, "b"))
  for (join in f06c_all) {
    expect_dplyr_both(x, function(d) join(d, table_like(d, y), by = character(), na_matches = "never"))
  }
})

test_that("by = character() keeps x's grouping like any other join", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  for (join in f06c_all) {
    expect_dplyr_both(f06c_x, function(d) group_by(d, s) |> join(table_like(d, f06c_y), by = character()))
  }
})

test_that("then a verb after the cross join works lazily", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  expect_dplyr_both(f06c_x, function(d) {
    d |>
      left_join(table_like(d, f06c_y), by = character()) |>
      filter(y > 10) |>
      mutate(xy = x * y) |>
      select(s, xy)
  })
})

# --- relationship= / multiple= / unmatched= still apply -------------------------

test_that("by = character() never warns about a many-to-many relationship", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  for (join in f06c_mutating) {
    for (lazy in c(FALSE, TRUE)) {
      expect_no_warning(
        join(tbl_gpu(f06c_x, lazy = lazy), tbl_gpu(f06c_y, lazy = lazy), by = character()) |>
          collect()
      )
    }
  }
})

test_that("multiple = 'first'/'last' pick y's first/last row for each x row", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  for (join in list(left_join, inner_join)) {
    for (m in c("first", "last")) {
      expect_dplyr_both(f06c_x, function(d) join(d, table_like(d, f06c_y), by = character(), multiple = m))
    }
  }
})

# A join by `character()` fails with dplyr's join error, eager and lazy.
f06c_expect_join_error <- function(join, x, y, ...) {
  want <- expect_error_both(x, function(d) join(d, table_like(d, y), by = character(), ...))
  expect_s3_class(want, "dplyr_error_join")
}

test_that("relationship = 'one-to-one'/'many-to-one' errors like dplyr", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  for (rel in c("one-to-one", "many-to-one")) {
    f06c_expect_join_error(left_join, f06c_x, f06c_y, relationship = rel)
  }
})

test_that("unmatched = 'error' errors only when a side is empty", {
  skip_if_no_gpu()
  withr::local_options(lifecycle_verbosity = "quiet")
  x0 <- f06c_x[0, , drop = FALSE]
  y0 <- f06c_y[0, , drop = FALSE]
  # unmatched= only checks the rows a join would drop: left_join() checks y,
  # right_join() checks x, inner_join() checks both
  f06c_expect_join_error(left_join, x0, f06c_y, unmatched = "error")
  f06c_expect_join_error(inner_join, f06c_x, y0, unmatched = "error")
  f06c_expect_join_error(inner_join, x0, f06c_y, unmatched = "error")
  f06c_expect_join_error(right_join, f06c_x, y0, unmatched = "error")
  # Both sides non-empty: everything matches, no error. An empty side whose
  # rows the join keeps (left_join() with empty y, right_join() with empty x)
  # is not an error either.
  expect_dplyr_both(f06c_x, function(d) {
    inner_join(d, table_like(d, f06c_y), by = character(), unmatched = "error")
  })
  expect_dplyr_both(f06c_x, function(d) {
    left_join(d, table_like(d, y0), by = character(), unmatched = "error")
  })
  expect_dplyr_both(x0, function(d) {
    right_join(d, table_like(d, f06c_y), by = character(), unmatched = "error")
  })
})

test_that("by = character() on the suffix-collision CPU fallback path warns once with dplyr's text", {
  skip_if_no_gpu()
  # suffix = c("", "") with a common name routes the join to the CPU fallback
  withr::local_options(lifecycle_verbosity = "warning")
  x <- data.frame(x = 1:2)
  y <- data.frame(x = 3:4)
  for (lazy in c(FALSE, TRUE)) {
    out <- f06c_expect_deprecated(left_join, x, y, lazy, by = character(), suffix = c("", ""))
    withr::with_options(list(lifecycle_verbosity = "quiet"), {
      expect_equal(
        tibble::as_tibble(collect(out)),
        left_join(tibble::as_tibble(x), tibble::as_tibble(y), by = character(), suffix = c("", ""))
      )
    })
  }
})
