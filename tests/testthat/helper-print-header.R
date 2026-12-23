# print(tib, ...) as tibble writes it, with "A tbl_gpu" as the header's first
# name instead of "A tibble": the header print() of the same table on the GPU
# must show. pillar pads every header name to the longest one, so the rename
# has to happen in tbl_sum(), before pillar formats the header; a text
# substitution on tibble's output would get the "# Groups:" padding wrong.
tibble_print_as_tbl_gpu <- function(tib, ...) {
  renamed <- structure(tib, class = c("cuplyr_test_as_tbl_gpu", class(tib)))
  testthat::local_mocked_s3_method(
    "tbl_sum", "cuplyr_test_as_tbl_gpu",
    function(x, ...) {
      sum <- NextMethod()
      names(sum)[1] <- "A tbl_gpu"
      sum
    },
    frame = environment()
  )
  utils::capture.output(print(renamed, ...))
}

# expect_snapshot() skips itself unless NOT_CRAN is set, which the tools/ runners
# don't do.
local_snapshots_on <- function(env = parent.frame()) {
  withr::local_envvar(NOT_CRAN = "true", .local_envir = env)
}

# Every column type, with NA, quotes, a tab and a non-syntactic name.
preview_df <- function() {
  tibble::tibble(
    d = c(1.5, 2, NA, 3, NaN, -4.25, 10, 0.5, 7, 8, 9, 11),
    i = c(1:11, NA),
    s = c("a", NA, "NA", "say \"hi\"", "a\tb", strrep("long", 8), letters[1:6]),
    l = c(TRUE, NA, FALSE, rep(TRUE, 9)),
    dt = as.Date("2024-01-01") + c(0:10, NA),
    ts = as.POSIXct("2024-01-01 10:00:00", tz = "America/New_York") + 3600 * c(0:10, NA),
    f = factor(c("x", NA, "y", rep("x", 9)), levels = c("y", "x", "z")),
    o = factor(rep(c("lo", "hi"), 6), levels = c("lo", "hi"), ordered = TRUE),
    `a b` = 12:1
  )
}

preview_wide_df <- function() {
  tibble::as_tibble(stats::setNames(
    lapply(1:30, function(k) seq(k + 0.25, by = 1000.5, length.out = 12)),
    paste0("column_", 1:30)
  ))
}

# Tables with NA, empty and duplicated names. NA and empty names come back from
# collect() as "": the preview shows what collect() returns.
preview_odd_names <- function() {
  na <- data.frame(a = c(1.5, 2), b = 1:2)
  names(na) <- c(NA, "b")
  empty <- data.frame(a = c(1.5, 2), b = 1:2)
  names(empty) <- c("", "b")
  dup <- tibble::as_tibble(data.frame(a = c(1.5, 2), a = 1:2, check.names = FALSE),
                           .name_repair = "minimal")
  list(na = na, empty = empty, dup = dup)
}
