# #77: the group count print(), format(), glimpse() and n_groups() show.
#
# Contract (scratchpad/parity/features/77.md, ## Rounds, round 3):
# - The count is dplyr's n_groups() of the same data, eager and lazy, for
#   every `.drop` dplyr accepts: TRUE, FALSE, and NA (dplyr's compute_groups()
#   expands unused levels unless `.drop` is TRUE, so NA expands like FALSE).
# - NA and NaN keys count as dplyr counts them.
# - The observed-key count is the hash count (`gpu_distinct_key_count()`), as
#   glimpse()'s own count was before #77: the sorted groupby
#   (`gpu_group_count()`) is about 14x slower on 1e6 string keys, a cost no
#   perf case sees because nothing in the perf suite prints.

p77c_groups_line <- function(x) {
  out <- utils::capture.output(print(x))
  out[grepl("^# Groups:", out)]
}

p77c_glimpse_groups <- function(x) {
  out <- utils::capture.output(dplyr::glimpse(x))
  out[grepl("^Groups: ", out)]
}

# n_groups(), the print header's Groups line and glimpse()'s Groups line of
# `gpu` equal dplyr's for `tib`.
p77c_expect_count <- function(gpu, tib, label) {
  expect_identical(dplyr::n_groups(gpu), dplyr::n_groups(tib), info = label)
  want <- utils::capture.output(print(tib))
  want <- sub("^# Groups:\\s+", "", want[grepl("^# Groups:", want)])
  expect_identical(sub("^# Groups:\\s+", "", p77c_groups_line(gpu)), want, info = label)
  want_g <- utils::capture.output(dplyr::glimpse(tib))
  expect_identical(p77c_glimpse_groups(gpu), want_g[grepl("^Groups: ", want_g)], info = label)
}

test_that("`.drop = NA` counts unused levels as dplyr does", {
  skip_if_no_gpu()
  d <- tibble::tibble(f = factor(c("a", "a"), levels = c("a", "b")), x = 1:2)
  p77c_expect_count(dplyr::group_by(tbl_gpu(d, lazy = FALSE), f, .drop = NA),
                    dplyr::group_by(d, f, .drop = NA), "eager")
  lz <- dplyr::group_by(dplyr::mutate(tbl_gpu(d, lazy = TRUE), y = x + 1L), f, .drop = NA)
  expect_true(has_pending_ops(lz))
  p77c_expect_count(lz, dplyr::group_by(dplyr::mutate(d, y = x + 1L), f, .drop = NA), "lazy")
  # and the group data agrees with the count
  expect_identical(nrow(dplyr::group_data(dplyr::group_by(tbl_gpu(d, lazy = FALSE), f, .drop = NA))),
                   dplyr::n_groups(dplyr::group_by(d, f, .drop = NA)))
})

test_that("NA and NaN keys count as dplyr counts them", {
  skip_if_no_gpu()
  e <- tibble::tibble(
    k = c(NaN, NA, NaN, 1, 1, NA),
    s = c("a", NA, "a", NA, NA, NA),
    f = factor(c("u", NA, "u", "v", "v", NA), levels = c("u", "v", "w"))
  )
  for (keys in list("k", "s", c("k", "s"), c("s", "k"), "f", c("k", "f"))) {
    label <- paste(keys, collapse = ",")
    p77c_expect_count(dplyr::group_by(tbl_gpu(e, lazy = FALSE), !!!rlang::syms(keys)),
                      dplyr::group_by(e, !!!rlang::syms(keys)), label)
    p77c_expect_count(
      dplyr::group_by(tbl_gpu(e, lazy = FALSE), !!!rlang::syms(keys), .drop = FALSE),
      dplyr::group_by(e, !!!rlang::syms(keys), .drop = FALSE),
      paste(label, ".drop = FALSE")
    )
  }
})

test_that("zero-row tables count their groups as dplyr does", {
  skip_if_no_gpu()
  e <- tibble::tibble(
    f = factor(character(), levels = c("u", "v")),
    s = character(),
    x = integer()
  )
  for (drop in c(TRUE, FALSE)) {
    for (keys in list("f", c("f", "s"), "s")) {
      label <- paste(paste(keys, collapse = ","), ".drop =", drop)
      p77c_expect_count(
        dplyr::group_by(tbl_gpu(e, lazy = FALSE), !!!rlang::syms(keys), .drop = drop),
        dplyr::group_by(e, !!!rlang::syms(keys), .drop = drop),
        label
      )
    }
  }
})

test_that("the observed-key count is the hash count, not a sorted groupby", {
  skip_if_no_gpu()
  d <- tibble::tibble(s = paste0("key", rep(1:50, 4)), x = as.double(1:200))
  x <- dplyr::group_by(tbl_gpu(d, lazy = FALSE), s)
  testthat::local_mocked_bindings(
    gpu_group_count = function(...) stop("p77c: sorted groupby used to count groups"),
    .package = "cuplyr"
  )
  expect_identical(dplyr::n_groups(x), 50L)
  expect_true(any(grepl("^# Groups:\\s+s \\[50\\]$", utils::capture.output(print(x)))))
  expect_true("Groups: s [50]" %in% utils::capture.output(dplyr::glimpse(x)))
  expect_identical(format(x)[1:2], utils::capture.output(print(x))[1:2])
})
