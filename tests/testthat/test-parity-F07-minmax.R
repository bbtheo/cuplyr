# min()/max() of an integer column with a group that is empty after na.rm, as in
# dplyr: the whole result column becomes double, with Inf / -Inf for the empty
# groups and base R's warning (double columns warn too). Without such a group the
# column stays integer, and na.rm = FALSE gives NA_integer_ with no warning.

f07m_df <- function() {
  data.frame(
    g = c("a", "a", "b", "b", "c"),
    x = c(1L, 2L, NA, NA, 5L),      # group b entirely NA
    z = c(7L, NA, 8L, NA, 6L),      # every group keeps a value
    y = c(1, 2, NA, NA, 5),         # double, group b entirely NA
    stringsAsFactors = FALSE
  )
}

test_that("F07: grouped min()/max(na.rm = TRUE) on an all-NA integer group promote to double Inf/-Inf", {
  skip_if_no_gpu()
  df <- f07m_df()

  expect_dplyr_muffled(df, function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(mn = min(x, na.rm = TRUE), mx = max(x, na.rm = TRUE))
  }, arrange_by = "g")
})

test_that("F07: integer min()/max(na.rm = TRUE) stay integer when no group is empty", {
  skip_if_no_gpu()
  df <- f07m_df()

  expect_dplyr_muffled(df, function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(mn = min(z, na.rm = TRUE), mx = max(z, na.rm = TRUE))
  }, arrange_by = "g")
})

test_that("F07: only the aggregation that needs the identity is promoted", {
  skip_if_no_gpu()
  df <- f07m_df()

  expect_dplyr_muffled(df, function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(
        mnx = min(x, na.rm = TRUE), mxz = max(z, na.rm = TRUE),
        mnz = min(z), n = dplyr::n()
      )
  }, arrange_by = "g")
})

test_that("F07: integer min()/max() without na.rm give NA_integer_ for groups with NA", {
  skip_if_no_gpu()
  df <- f07m_df()

  expect_dplyr_muffled(df, function(d) {
    d |> dplyr::group_by(g) |> dplyr::summarise(mn = min(x), mx = max(z))
  }, arrange_by = "g")
})

test_that("F07: ungrouped integer min()/max(na.rm = TRUE) over all-NA input give double Inf/-Inf", {
  skip_if_no_gpu()
  df <- data.frame(x = c(NA_integer_, NA_integer_, NA_integer_), w = c(1L, 2L, 3L))

  expect_dplyr_muffled(df, function(d) {
    dplyr::summarise(d, mn = min(x, na.rm = TRUE), mx = max(x, na.rm = TRUE), mw = max(w))
  })
})

test_that("F07: summarise(.by =) integer min()/max(na.rm = TRUE) on an all-NA group", {
  skip_if_no_gpu()
  df <- f07m_df()

  expect_dplyr_muffled(df, function(d) {
    dplyr::summarise(d, mn = min(x, na.rm = TRUE), mx = max(z, na.rm = TRUE), .by = g)
  })
})

test_that("F07: integer min()/max() on an all-NA group after pending lazy ops", {
  skip_if_no_gpu()
  df <- f07m_df()

  expect_dplyr_muffled(df, function(d) {
    d |>
      dplyr::filter(g != "c") |>
      dplyr::mutate(x2 = x * 2L) |>
      dplyr::group_by(g) |>
      dplyr::summarise(mn = min(x2, na.rm = TRUE))
  }, arrange_by = "g")
})

test_that("F07: verbs after a promoted min()/max() see a double column (lazy and eager)", {
  skip_if_no_gpu()
  df <- f07m_df()

  expect_dplyr_muffled(df, function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(mn = min(x, na.rm = TRUE), .groups = "drop") |>
      dplyr::mutate(k = mn + 1L) |>
      dplyr::arrange(dplyr::desc(mn))
  })
  expect_dplyr_muffled(df, function(d) {
    d |>
      dplyr::group_by(g) |>
      dplyr::summarise(mx = max(x, na.rm = TRUE), .groups = "drop") |>
      dplyr::filter(mx < 3)
  }, arrange_by = "g")
})

test_that("F07: an INT32 min()/max() with no empty group keeps INT32 in the schema (eager and lazy)", {
  skip_if_no_gpu()
  df <- data.frame(g = c("a", "a", "b"), x = c(1L, NA, 3L))

  for (lazy in c(FALSE, TRUE)) {
    gpu <- tbl_gpu(df, lazy = lazy)
    res <- gpu |> dplyr::group_by(g) |> dplyr::summarise(mn = min(x, na.rm = TRUE))
    expect_identical(unname(res$schema$types), c("STRING", "INT32"))
    expect_type(collect(res)$mn, "integer")
  }
})

test_that("F07: a promoted INT32 min()/max() updates the schema to FLOAT64 (eager and lazy)", {
  skip_if_no_gpu()
  df <- data.frame(g = c("a", "a", "b"), x = c(1L, NA, NA))

  for (lazy in c(FALSE, TRUE)) {
    gpu <- tbl_gpu(df, lazy = lazy)
    res <- suppressWarnings(
      gpu |> dplyr::group_by(g) |> dplyr::summarise(mx = max(x, na.rm = TRUE))
    )
    expect_identical(unname(res$schema$types), c("STRING", "FLOAT64"))
  }
})

# --- Warnings -------------------------------------------------------------------

test_that("F07: min()/max(na.rm = TRUE) on an empty group warn like dplyr (eager)", {
  skip_if_no_gpu()
  gpu <- tbl_gpu(f07m_df()) |> dplyr::group_by(g)

  expect_warning(
    collect(dplyr::summarise(gpu, mn = min(x, na.rm = TRUE))),
    "no non-missing arguments to min; returning Inf"
  )
  expect_warning(
    collect(dplyr::summarise(gpu, mx = max(x, na.rm = TRUE))),
    "no non-missing arguments to max; returning -Inf"
  )
})

test_that("F07: double-column min()/max(na.rm = TRUE) on an empty group also warn", {
  skip_if_no_gpu()
  gpu <- tbl_gpu(f07m_df()) |> dplyr::group_by(g)

  expect_warning(
    collect(dplyr::summarise(gpu, mn = min(y, na.rm = TRUE))),
    "no non-missing arguments to min; returning Inf"
  )
})

test_that("F07: lazy min()/max(na.rm = TRUE) on an empty group warn by collect()", {
  skip_if_no_gpu()
  gpu <- as_lazy(tbl_gpu(f07m_df())) |> dplyr::group_by(g)

  expect_warning(
    collect(dplyr::summarise(gpu, mn = min(x, na.rm = TRUE))),
    "no non-missing arguments to min; returning Inf"
  )
})

test_that("F07: no warning when no group needs the identity", {
  skip_if_no_gpu()
  df <- f07m_df()

  for (lazy in c(FALSE, TRUE)) {
    gpu <- tbl_gpu(df, lazy = lazy)
    gpu <- dplyr::group_by(gpu, g)
    expect_no_warning(collect(dplyr::summarise(gpu, mn = min(z, na.rm = TRUE), mx = max(y))))
    expect_no_warning(collect(dplyr::summarise(gpu, mn = min(x), m = mean(y, na.rm = TRUE))))
  }
})

test_that("F07: summarise(.by =) on 0 rows does not warn from its internal row-position min()", {
  skip_if_no_gpu()
  df <- data.frame(g = character(), v = double(), stringsAsFactors = FALSE)

  expect_no_warning(collect(dplyr::summarise(tbl_gpu(df), s = sum(v), .by = g)))
  expect_no_warning(collect(dplyr::summarise(as_lazy(tbl_gpu(df)), s = sum(v), .by = g)))
})

test_that("F07: a lazy summarise forced to run by an integer min()/max() notifies like other materializations", {
  skip_if_no_gpu()
  # a plan break runs on the GPU: cuplyr.plan_break governs it, not cuplyr.fallback
  withr::local_options(cuplyr.fallback = "error", cuplyr.plan_break = "warn")
  lazy <- as_lazy(tbl_gpu(data.frame(g = c("a", "b"), x = c(1L, 2L))))

  # pending ops: materialized, so the notification fires
  expect_warning(
    lazy |> dplyr::filter(x > 0L) |> dplyr::group_by(g) |> dplyr::summarise(m = min(x)),
    class = "cuplyr_warning_plan_break"
  )
  # nothing pending: nothing to materialize, no notification
  expect_no_warning(lazy |> dplyr::group_by(g) |> dplyr::summarise(m = min(x)))
})
