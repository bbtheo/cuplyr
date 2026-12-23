# across()/if_any()/if_all() and the context functions (cur_column(),
# cur_group_id(), cur_group(), cur_group_rows(), n()) against dplyr, including the
# shapes that run on the CPU (pick() as a data frame, cur_group(),
# cur_group_rows(), across() nested in another call, `.unpack = TRUE`).
# test-parity-F08-across.R covers named across() dots, empty and missing `.cols`
# and renames inside `.cols`.

across_xy <- tibble::tibble(x = c(1, 2, 3), y = c(10, 20, 30))
across_gxy <- tibble::tibble(g = c(1, 1, 2), x = c(1, 2, 3), y = c(10, 20, 30))
across_gx <- tibble::tibble(g = c(1, 1, 2), x = 1:3)

# =============================================================================
# across()
# =============================================================================

across_mutate_cases <- list(
  "a formula (~ .x)" = function(d) dplyr::mutate(d, dplyr::across(c(x, y), ~ .x * 2)),
  "a `\\(x)` lambda" = function(d) dplyr::mutate(d, dplyr::across(c(x, y), \(v) v + 1)),
  "a `function(x)` lambda" = function(d) dplyr::mutate(d, dplyr::across(c(x, y), function(v) v * 10)),
  "a named list of functions: {.col}_{.name}" = function(d) {
    dplyr::mutate(d, dplyr::across(c(x, y), list(avg = mean, sdv = sd)))
  },
  "an unnamed list of functions: {.col}_{position}" = function(d) {
    dplyr::mutate(d, dplyr::across(c(x, y), list(mean, sd)))
  },
  "a `.names=` glue template" = function(d) {
    dplyr::mutate(d, dplyr::across(c(x, y), mean, .names = "mean_{.col}"))
  },
  "`.names=` with both {.col} and {.fn}" = function(d) {
    dplyr::mutate(d, dplyr::across(c(x, y), list(avg = mean), .names = "{.fn}_{.col}"))
  },
  "`.fns` omitted entirely (identity)" = function(d) dplyr::mutate(d, dplyr::across(c(x, y))),
  "everything() on an ungrouped table (every column)" = function(d) {
    dplyr::mutate(d, dplyr::across(dplyr::everything(), ~ .x + 100))
  },
  "zero matching columns (a silent no-op)" = function(d) {
    dplyr::mutate(d, dplyr::across(dplyr::starts_with("zzz"), mean))
  },
  "cur_column() inside its function" = function(d) {
    dplyr::mutate(d, dplyr::across(c(x, y), ~ dplyr::cur_column()))
  },
  "a later dot that reads an across()-generated column" = function(d) {
    dplyr::mutate(d, dplyr::across(c(x, y), ~ .x + 1), total = x + y)
  }
)
for (nm in names(across_mutate_cases)) {
  test_dplyr_both(paste("across() with", nm), across_xy, across_mutate_cases[[nm]])
}

test_dplyr_both("across() with a single bare function overwrites in place ({.col} default)",
                across_gxy, function(d) dplyr::mutate(d, dplyr::across(c(x, y), mean)))

test_dplyr_both("across() with the deprecated `...`-extra-args-to-a-bare-fn form",
                tibble::tibble(x = c(1.23, 4.56, 7.89)),
                function(d) suppressWarnings(dplyr::mutate(d, dplyr::across(x, round, 1))))

test_dplyr_both("across() with `where(is.numeric)`",
                tibble::tibble(x = c(1, 2, 3), y = c(10, 20, 30), s = c("a", "b", "c")),
                function(d) dplyr::mutate(d, dplyr::across(dplyr::where(is.numeric), ~ .x + 1)))

test_dplyr_both("across(everything()) excludes grouping columns (grouped mutate)",
                across_gxy,
                function(d) dplyr::group_by(d, g) |> dplyr::mutate(dplyr::across(dplyr::everything(), mean)))

test_dplyr_both("across(everything()) excludes grouping columns (grouped summarise)",
                across_gxy,
                function(d) dplyr::group_by(d, g) |> dplyr::summarise(dplyr::across(dplyr::everything(), mean)),
                arrange_by = "g")

test_dplyr_both("across() works inside summarise() with a named-list of fns",
                across_gxy,
                function(d) {
                  dplyr::group_by(d, g) |>
                    dplyr::summarise(dplyr::across(c(x, y), list(avg = mean, mx = max)))
                },
                arrange_by = "g")

test_that("across() and if_any() that name a group column are real tidyselect errors", {
  skip_if_no_gpu()
  gt <- tbl_gpu(across_gxy) |> dplyr::group_by(g)
  expect_error(dplyr::mutate(gt, dplyr::across(c(g, x), mean)))
  expect_error(dplyr::mutate(gt, z = dplyr::if_any(c(g, x), ~ .x > 1)))
})

test_that("across() is rejected inside filter() with a message pointing at if_any()/if_all()", {
  skip_if_no_gpu()
  expect_error(dplyr::filter(tbl_gpu(across_xy), dplyr::across(c(x, y), ~ .x > 1)), "if_any")
})

# =============================================================================
# if_any() / if_all()
# =============================================================================

if_any_df <- tibble::tibble(x = c(1, 5, 10), y = c(2, 6, 20))

test_dplyr_both("if_any() in filter()", if_any_df,
                function(d) dplyr::filter(d, dplyr::if_any(c(x, y), ~ .x > 5)))

test_dplyr_both("if_all() in filter()", if_any_df,
                function(d) dplyr::filter(d, dplyr::if_all(c(x, y), ~ .x > 1)))

test_dplyr_both("if_any()/if_all() in mutate() produce a logical column with NA propagation",
                tibble::tibble(x = c(1, NA, 3), y = c(NA, 5, 6)),
                function(d) {
                  dplyr::mutate(d, any = dplyr::if_any(c(x, y), ~ .x > 2),
                                all = dplyr::if_all(c(x, y), ~ .x > 2))
                })

test_dplyr_both("if_any() with everything() (grouped mutate)",
                tibble::tibble(g = c(1, 1, 2), x = c(1, 2, 3), y = c(4, 5, 6)),
                function(d) {
                  dplyr::group_by(d, g) |>
                    dplyr::mutate(z = dplyr::if_any(dplyr::everything(), ~ .x > 1))
                })

# =============================================================================
# cur_group_id() and n(): on the GPU in mutate() and filter()
# =============================================================================

test_dplyr_native("cur_group_id() in mutate() on an ungrouped table is always 1",
                  tibble::tibble(x = 1:3), function(d) dplyr::mutate(d, gid = dplyr::cur_group_id()))

test_dplyr_native("cur_group_id() in mutate() on a group_by()-grouped table",
                  tibble::tibble(g = c(1, 1, 2, 2, 3), x = 1:5),
                  function(d) dplyr::group_by(d, g) |> dplyr::mutate(gid = dplyr::cur_group_id()))

test_dplyr_native("cur_group_id() in mutate() with multi-key grouping",
                  tibble::tibble(g1 = c(1, 1, 2, 2), g2 = c("a", "b", "a", "b"), x = 1:4),
                  function(d) dplyr::group_by(d, g1, g2) |> dplyr::mutate(gid = dplyr::cur_group_id()))

test_dplyr_native("cur_group_id() in mutate() with `.by=`", across_gx,
                  function(d) dplyr::mutate(d, gid = dplyr::cur_group_id(), .by = g))

test_dplyr_native("cur_group_id() nested inside a comparison in filter()", across_gx,
                  function(d) dplyr::group_by(d, g) |> dplyr::filter(dplyr::cur_group_id() == 1))

test_dplyr_native("n() works (and never falls back) inside mutate()", across_gx,
                  function(d) dplyr::group_by(d, g) |> dplyr::mutate(cnt = dplyr::n()))

test_dplyr_native("n() works (and never falls back) inside filter()", across_gx,
                  function(d) dplyr::group_by(d, g) |> dplyr::filter(dplyr::row_number() <= dplyr::n()))

# =============================================================================
# Shapes that run on the CPU
# =============================================================================

across_fallback_cases <- list(
  "cur_group_id() inside a longer summarise() expression" = function(d) {
    dplyr::summarise(dplyr::group_by(d, g), gid = dplyr::cur_group_id() * 2L)
  },
  "pick()-as-data-frame (rowSums(pick(...)))" = function(d) {
    dplyr::mutate(d, total = rowSums(dplyr::pick(x, y)))
  },
  "cur_group()" = function(d) dplyr::group_by(d, g) |> dplyr::mutate(k = nrow(dplyr::cur_group())),
  "cur_group_rows()" = function(d) {
    dplyr::group_by(d, g) |> dplyr::mutate(k = sum(dplyr::cur_group_rows()))
  },
  "across() nested inside another call (not the whole dot)" = function(d) {
    dplyr::mutate(d, total = rowSums(dplyr::across(c(x, y))))
  }
)
for (nm in names(across_fallback_cases)) {
  test_that(paste(nm, "falls back with correct results"), {
    skip_if_no_gpu()
    expect_dplyr_fallback(across_gxy, across_fallback_cases[[nm]])
  })
}

test_that("across(.unpack = TRUE) falls back rather than erroring or silently ignoring it", {
  skip_if_no_gpu()
  expect_dplyr_fallback(tibble::tibble(x = c(1, 2), y = c(3, 4)), function(d) {
    dplyr::mutate(d, dplyr::across(c(x, y), ~ list(lo = min(.x), hi = max(.x)), .unpack = TRUE))
  })
})

# =============================================================================
# rowwise() and c_across(); the full coverage is in test-parity-F49-rowwise.R and
# test-parity-F49-rowwise-rewrites.R
# =============================================================================

test_that("rowwise() is a native rowwise tbl_gpu and c_across() composes with it", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  expect_no_error(rt <- dplyr::rowwise(tbl_gpu(across_xy)))
  expect_true(is_tbl_gpu(rt))
  expect_s3_class(collect(rt), "rowwise_df")

  row_sums <- function(d) dplyr::mutate(d, total = sum(dplyr::c_across(c(x, y))))
  result <- row_sums(rt)
  expect_true(is_tbl_gpu(result))
  expect_equal(dplyr::ungroup(collect(result)), dplyr::ungroup(row_sums(dplyr::rowwise(across_xy))))
})
