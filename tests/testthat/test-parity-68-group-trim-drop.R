# group_trim(.drop =) takes what dplyr takes (#68): dplyr regroups through
# `if (.drop)`, so any value `if` reads as TRUE or FALSE works, and anything
# else is base R's own error from `if`.

p68t_df <- function() {
  data.frame(
    g = factor(c("a", "b", "b", NA), levels = c("a", "b", "c", "d")),
    v = c(1, 2, 3, 4)
  )
}

# group_trim(), then a filter() that empties group "b": with .drop = FALSE
# the summary keeps a row for it
p68t_pipeline <- function(drop) {
  force(drop)
  function(d) {
    group_by(d, g) |>
      group_trim(.drop = drop) |>
      filter(v < 2) |>
      summarise(n = n(), s = sum(v))
  }
}

p68t_drop_values <- list(
  `TRUE` = TRUE, `FALSE` = FALSE, `1` = 1, `0` = 0, `2L` = 2L, `0L` = 0L,
  `-1` = -1, `1.5` = 1.5, `Inf` = Inf, `"TRUE"` = "TRUE", `"false"` = "false",
  `"T"` = "T"
)

test_that("group_trim() takes any .drop value `if` can read (#68)", {
  skip_if_no_gpu()
  for (nm in names(p68t_drop_values)) {
    drop <- p68t_drop_values[[nm]]
    expect_same_as_dplyr(p68t_df(), p68t_pipeline(drop), info = nm)
    expect_same_as_dplyr_lazy(p68t_df(), p68t_pipeline(drop), info = nm)

    trimmed <- function(d) group_trim(group_by(d, g), .drop = drop)
    want <- trimmed(tibble::as_tibble(p68t_df()))
    for (lazy in c(FALSE, TRUE)) {
      got <- trimmed(tbl_gpu(p68t_df(), lazy = lazy))
      info <- paste(nm, if (lazy) "lazy" else "eager")
      expect_identical(group_by_drop_default(got), group_by_drop_default(want), info = info)
      expect_identical(group_by_drop_default(collect(got)), group_by_drop_default(want), info = info)
      expect_identical(group_by_drop_default(compute(got)), group_by_drop_default(want), info = info)
      expect_identical(levels(collect(got)$g), levels(want$g), info = info)
    }
  }
})

test_that("group_trim() keeps a .drop = FALSE table's setting by default (#68)", {
  skip_if_no_gpu()
  pipeline <- function(d) {
    group_by(d, g, .drop = FALSE) |>
      group_trim() |>
      filter(v < 2) |>
      summarise(n = n())
  }
  expect_same_as_dplyr(p68t_df(), pipeline)
  expect_same_as_dplyr_lazy(p68t_df(), pipeline)
})

test_that("group_trim() raises base R's error for a .drop `if` can't read (#68)", {
  skip_if_no_gpu()
  bad <- list(
    `NA` = NA, `NA_integer_` = NA_integer_, `NaN` = NaN, `NULL` = NULL,
    `c(TRUE, FALSE)` = c(TRUE, FALSE), `"yes"` = "yes", `list(TRUE)` = list(TRUE),
    `logical(0)` = logical(0)
  )
  for (nm in names(bad)) {
    drop <- bad[[nm]]
    want <- tryCatch(group_trim(group_by(tibble::as_tibble(p68t_df()), g), .drop = drop),
                     error = identity)
    expect_s3_class(want, "error")
    for (lazy in c(FALSE, TRUE)) {
      gt <- group_by(tbl_gpu(p68t_df(), lazy = lazy), g)
      got <- tryCatch(group_trim(gt, .drop = drop), error = identity)
      info <- paste(nm, if (lazy) "lazy" else "eager")
      expect_s3_class(got, "error")
      expect_identical(class(got), class(want), info = info)
      expect_identical(conditionMessage(got), conditionMessage(want), info = info)
    }
  }
})

test_that("group_trim() of an ungrouped table ignores .drop (#68)", {
  skip_if_no_gpu()
  for (drop in list(NA, NULL, "yes", 1)) {
    pipeline <- function(d) group_trim(d, .drop = drop)
    expect_same_as_dplyr(p68t_df(), pipeline)
    expect_same_as_dplyr_lazy(p68t_df(), pipeline)
  }
})

test_that("group_trim() with a truthy .drop stays on the GPU (#68)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  for (lazy in c(FALSE, TRUE)) {
    for (drop in list(1, 0, "TRUE")) {
      gt <- group_by(tbl_gpu(p68t_df(), lazy = lazy), g)
      res <- tryCatch({
        collect(group_trim(gt, .drop = drop))
        "native"
      }, error = conditionMessage)
      expect_identical(res, "native", info = paste(deparse(drop), lazy))
    }
  }
})
