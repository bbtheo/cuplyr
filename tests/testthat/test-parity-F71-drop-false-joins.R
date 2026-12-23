# F71: on a group_by(.drop = FALSE) table, the filtering joins
# (semi_join()/anti_join()) and the slice family keep every group of the
# input, including the groups they empty, as dplyr does.
#
# dplyr 1.2.1 (R/generics.R, dplyr_row_slice.grouped_df()): join_filter()
# (R/join.R) and slice() (R/slice.R, which slice_head/tail/min/max call with
# .preserve = FALSE) both end in dplyr_row_slice(), which keeps the input's
# group_data() and trims empty groups only when `.drop` is TRUE. So after
# semi_join() empties a group, n_groups() still counts it, and summarise()/
# count()/tally() give it a row (n = 0, sum = 0). Mutating joins and set
# operations regroup instead (dplyr_reconstruct()), so they lose the emptied
# groups: those are guards here.

f71_df <- data.frame(
  g = c("a", "a", "b", "c", "d", NA, "b"),
  f = factor(c("x", "x", "y", "z", "x", "y", "y"), levels = c("x", "y", "z", "w")),
  x = c(1L, 2L, 3L, 4L, 5L, 6L, 7L)
)
f71_y <- data.frame(g = c("a", "b"))

# y as the same kind of table as d: a tibble for the dplyr oracle, an eager
# tbl_gpu for the GPU side.
f71_as <- function(d, ydf) {
  if (is_tbl_gpu(d)) tbl_gpu(ydf) else tibble::as_tibble(ydf)
}

# `d` grouped by `...` with .drop = FALSE; then with the groups of g "a" and "b"
# kept, or emptied.
f71_grouped <- function(d, ...) group_by(d, ..., .drop = FALSE)
f71_semi <- function(d, ...) semi_join(f71_grouped(d, ...), f71_as(d, f71_y), by = "g")
f71_anti <- function(d, ...) anti_join(f71_grouped(d, ...), f71_as(d, f71_y), by = "g")

f71_group_struct <- function(gd) {
  keys <- tibble::as_tibble(gd[setdiff(names(gd), ".rows")])
  attr(keys, ".drop") <- NULL
  list(keys = keys, rows = lapply(gd$.rows, as.integer))
}

f71_drop_of <- function(x) isFALSE(attr(group_data(x), ".drop"))

# Checks the whole group structure of each pipeline's result against dplyr,
# eager and lazy: group_data() (keys and rows), n_groups(), group_keys(),
# group_size(), the .drop setting, the collected grouped_df's group_data() and
# the rows.
f71_check_groups <- function(..., df = f71_df, lazies = c(FALSE, TRUE), check_drop = TRUE) {
  for (pipeline in list(...)) {
    expected <- pipeline(tibble::as_tibble(df))
    for (lazy in lazies) {
      label <- paste(pipeline_text(pipeline), if (lazy) "(lazy)" else "(eager)")
      got <- pipeline(tbl_gpu(df, lazy = lazy))
      expect_true(is_tbl_gpu(got), info = label)
      expect_identical(group_vars(got), group_vars(expected), info = label)
      expect_equal(f71_group_struct(group_data(got)),
                   f71_group_struct(group_data(expected)),
                   info = paste(label, "group_data"))
      expect_identical(dplyr::n_groups(got), dplyr::n_groups(expected), info = label)
      expect_equal(tibble::as_tibble(dplyr::group_keys(got)),
                   tibble::as_tibble(dplyr::group_keys(expected)),
                   info = paste(label, "group_keys"))
      expect_identical(dplyr::group_size(got), dplyr::group_size(expected),
                       info = paste(label, "group_size"))
      collected <- collect(got)
      if (check_drop) {
        expect_identical(f71_drop_of(got), f71_drop_of(expected), info = paste(label, ".drop"))
        expect_identical(f71_drop_of(collected), f71_drop_of(expected),
                         info = paste(label, "collected .drop"))
      }
      expect_equal(f71_group_struct(dplyr::group_data(collected)),
                   f71_group_struct(dplyr::group_data(expected)),
                   info = paste(label, "collected group_data"))
      expect_equal(tibble::as_tibble(dplyr::ungroup(collected)),
                   tibble::as_tibble(dplyr::ungroup(expected)),
                   info = paste(label, "rows"))
    }
  }
}

# ---------------------------------------------------------------------------
# semi_join() / anti_join(): group structure
# ---------------------------------------------------------------------------

test_that("semi_join() and anti_join() keep the groups they empty on a .drop = FALSE table", {
  skip_if_no_gpu()
  # a character key; the NA-g row is emptied
  f71_check_groups(
    function(d) f71_semi(d, g),
    function(d) f71_anti(d, g),
    function(d) semi_join(f71_grouped(d, g), f71_as(d, data.frame(x = c(1L, 2L, 3L))), by = "x")
  )
  # a factor key: the "z" level row is emptied, "w" never had rows
  f71_check_groups(function(d) f71_semi(d, f), function(d) f71_anti(d, f))
  # two keys, without a factor in the last
  f71_check_groups(
    function(d) f71_semi(d, g, f),
    function(d) f71_anti(d, f, g),
    function(d) f71_semi(d, g, x)
  )
})

test_that("every by= form keeps the emptied groups", {
  skip_if_no_gpu()
  yk <- data.frame(k = c("a", "b"))
  ylo <- data.frame(lo = 4L)
  f71_check_groups(
    function(d) semi_join(f71_grouped(d, g), f71_as(d, f71_y), by = dplyr::join_by(g)),
    function(d) anti_join(f71_grouped(d, g), f71_as(d, yk), by = c("g" = "k")),
    function(d) semi_join(f71_grouped(d, g), f71_as(d, yk), by = dplyr::join_by(g == k)),
    function(d) suppressMessages(semi_join(f71_grouped(d, g), f71_as(d, f71_y))),
    function(d) suppressMessages(anti_join(f71_grouped(d, g), f71_as(d, f71_y), by = NULL)),
    # non-equi
    function(d) semi_join(f71_grouped(d, g), f71_as(d, ylo), by = dplyr::join_by(x >= lo)),
    function(d) anti_join(f71_grouped(d, g), f71_as(d, ylo), by = dplyr::join_by(x >= lo))
  )
})

test_that("a filtering join with a tibble y and copy = TRUE keeps the emptied groups", {
  skip_if_no_gpu()
  f71_check_groups(function(d) {
    semi_join(f71_grouped(d, g), tibble::as_tibble(f71_y), by = "g", copy = TRUE)
  })
})

test_that("a lazy y and a lazy x with pending ops keep the emptied groups", {
  skip_if_no_gpu()
  f71_check_groups(function(d) {
    yy <- if (is_tbl_gpu(d)) as_lazy(tbl_gpu(f71_y)) else tibble::as_tibble(f71_y)
    d |>
      mutate(x2 = x * 2L) |>
      filter(x < 7L) |>
      group_by(g, .drop = FALSE) |>
      semi_join(yy, by = "g")
  })
})

test_that("an empty y empties every group but keeps them all", {
  skip_if_no_gpu()
  f71_check_groups(
    function(d) semi_join(f71_grouped(d, g), f71_as(d, f71_y[0, , drop = FALSE]), by = "g"),
    function(d) anti_join(f71_grouped(d, g), f71_as(d, f71_df[, "g", drop = FALSE]), by = "g")
  )
})

test_that("zero-row inputs keep the right groups", {
  skip_if_no_gpu()
  f71_check_groups(function(d) f71_semi(d, g), function(d) f71_anti(d, f), df = f71_df[0, ])
})

test_that("chained filtering joins and other verbs around them keep the groups", {
  skip_if_no_gpu()
  f71_check_groups(
    function(d) f71_semi(d, g) |> anti_join(f71_as(d, data.frame(x = 3L)), by = "x"),
    function(d) f71_grouped(d, g) |> filter(x > 1L) |> anti_join(f71_as(d, f71_y), by = "g"),
    function(d) f71_semi(d, g) |> filter(x > 1L),
    function(d) f71_semi(d, g) |> mutate(z = x * 2L),
    function(d) f71_semi(d, g) |> arrange(desc(x)),
    function(d) f71_anti(d, g) |> select(g, x)
  )
})

test_that("lazy filtering joins stay lazy and keep the groups through compute()", {
  skip_if_no_gpu()
  expected <- f71_semi(tibble::as_tibble(f71_df), g)
  got <- f71_semi(tbl_gpu(f71_df, lazy = TRUE), g)
  expect_identical(got$exec_mode, "lazy")
  computed <- compute(got)
  expect_identical(dplyr::n_groups(computed), dplyr::n_groups(expected))
  expect_equal(f71_group_struct(group_data(computed)),
               f71_group_struct(group_data(expected)))
})

# ---------------------------------------------------------------------------
# semi_join() / anti_join(): what follows sees the emptied groups
# ---------------------------------------------------------------------------

test_that("summarise() after a filtering join gives the emptied groups a row", {
  skip_if_no_gpu()
  for (p in list(
    function(d) f71_semi(d, g) |> summarise(n = n(), s = sum(x)),
    function(d) f71_anti(d, g) |> summarise(n = n(), s = sum(x), m = mean(x), mx = max(x, na.rm = FALSE)),
    function(d) f71_semi(d, f) |> summarise(n = n(), s = sum(x)),
    function(d) f71_semi(d, g, f) |> summarise(n = n(), s = sum(x), .groups = "drop"),
    function(d) f71_anti(d, g, x) |> summarise(n = n(), .groups = "keep")
  )) {
    suppressWarnings(expect_dplyr_both(f71_df, p))
  }
})

test_that("summarise() with the default .groups after a two-key filtering join", {
  skip_if_no_gpu()
  p <- function(d) suppressMessages(summarise(f71_semi(d, g, f), n = n()))
  expect_dplyr_both(f71_df, p)
  # the remaining grouping keeps every g, emptied ones included
  f71_check_groups(p)
})

test_that("count() and tally() after a filtering join count the emptied groups as 0", {
  skip_if_no_gpu()
  for (p in list(
    function(d) f71_semi(d, g) |> count(),
    function(d) f71_anti(d, g) |> tally(),
    function(d) f71_semi(d, g) |> tally(x),
    function(d) f71_anti(d, f) |> count(),
    function(d) f71_semi(d, g) |> count(name = "rows")
  )) {
    expect_dplyr_both(f71_df, p)
  }
})

test_that("group_split() after a filtering join returns the emptied groups", {
  skip_if_no_gpu()
  rows <- function(pieces) lapply(pieces, function(p) tibble::as_tibble(dplyr::ungroup(collect(p))))
  expected <- group_split(f71_semi(tibble::as_tibble(f71_df), g))
  for (lazy in c(FALSE, TRUE)) {
    got <- group_split(f71_semi(tbl_gpu(f71_df, lazy = lazy), g))
    expect_equal(rows(got), rows(expected), info = paste("lazy", lazy))
  }
})

test_that("printing a filtering join result reports dplyr's group count", {
  skip_if_no_gpu()
  expected <- f71_anti(tibble::as_tibble(f71_df), g)
  header <- grep("^# Groups:", utils::capture.output(print(expected)), value = TRUE)
  expect_identical(header, "# Groups:   g [5]")
  for (lazy in c(FALSE, TRUE)) {
    out <- utils::capture.output(print(f71_anti(tbl_gpu(f71_df, lazy = lazy), g)))
    expect_true(any(grepl("# Groups:    g [5]", out, fixed = TRUE)),
                info = paste("lazy", lazy, paste(out, collapse = "\n")))
  }
})

test_that("with .drop = TRUE the filtering joins still drop the emptied groups", {
  skip_if_no_gpu()
  f71_check_groups(
    function(d) semi_join(group_by(d, g), f71_as(d, f71_y), by = "g"),
    function(d) anti_join(group_by(d, f), f71_as(d, f71_y), by = "g")
  )
  expect_dplyr_both(f71_df, function(d) {
    group_by(d, g) |> semi_join(f71_as(d, f71_y), by = "g") |> summarise(n = n(), s = sum(x))
  })
})

test_that("ungrouped filtering joins are unchanged", {
  skip_if_no_gpu()
  for (p in list(
    function(d) semi_join(d, f71_as(d, f71_y), by = "g"),
    function(d) anti_join(d, f71_as(d, f71_y), by = "g"),
    function(d) semi_join(d, f71_as(d, data.frame(lo = 4L)), by = dplyr::join_by(x >= lo))
  )) {
    expect_dplyr_both(f71_df, p)
  }
})

# ---------------------------------------------------------------------------
# Guards: verbs that regroup must keep dplyr's regrouping
# ---------------------------------------------------------------------------

test_that("mutating joins on a .drop = FALSE table still regroup like dplyr", {
  skip_if_no_gpu()
  yv <- data.frame(g = c("a", "b"), v = c(10L, 20L))
  f71_check_groups(
    function(d) inner_join(f71_grouped(d, g), f71_as(d, yv), by = "g"),
    function(d) right_join(f71_grouped(d, g), f71_as(d, yv), by = "g"),
    function(d) inner_join(f71_grouped(d, g), f71_as(d, yv), by = "g") |> filter(x > 1L)
  )
})

test_that("set operations on a .drop = FALSE table still regroup like dplyr", {
  skip_if_no_gpu()
  sub <- f71_df[c(1, 2, 7), ]
  for (op in list(dplyr::intersect, dplyr::setdiff, dplyr::union, dplyr::symdiff)) {
    # check_drop = FALSE: the set operations lose `.drop = FALSE` (a different
    # cause), not checked here.
    f71_check_groups(function(d) op(f71_grouped(d, g), f71_as(d, sub)), check_drop = FALSE)
  }
  for (op in list(dplyr::intersect, dplyr::setdiff, dplyr::symdiff)) {
    f71_check_groups(function(d) f71_grouped(d, g) |> filter(x < 7L) |> op(f71_as(d, sub)))
  }
})

test_that("head() and tail() on a .drop = FALSE table regroup like dplyr", {
  skip_if_no_gpu()
  f71_check_groups(function(d) head(f71_grouped(d, g), 2), function(d) tail(f71_grouped(d, g), 2))
})

# ---------------------------------------------------------------------------
# The slice family shares the cause (dplyr_row_slice() keeps .drop = FALSE
# groups whatever .preserve says)
# ---------------------------------------------------------------------------

test_that("the slice family keeps the groups it empties on a .drop = FALSE table", {
  skip_if_no_gpu()
  f71_check_groups(
    function(d) slice(f71_grouped(d, g), 2),
    function(d) slice(f71_grouped(d, g), -1),
    function(d) slice(f71_grouped(d, g), 0),
    function(d) slice(f71_grouped(d, g, f), 2),
    function(d) slice(f71_grouped(d, g), n() + 1L),
    function(d) slice_head(f71_grouped(d, g), n = -1),
    function(d) slice_head(f71_grouped(d, g), n = 0),
    function(d) slice_head(f71_grouped(d, f), n = -1),
    function(d) slice_tail(f71_grouped(d, g), n = 0),
    function(d) slice_tail(f71_grouped(d, g), prop = 0.5),
    function(d) slice_min(f71_grouped(d, g), x, n = 0),
    function(d) slice_max(f71_grouped(d, g), x, n = -1),
    function(d) slice_max(f71_grouped(d, g), x, prop = 0.5)
  )
})

test_that("slices after pending ops keep the emptied groups", {
  skip_if_no_gpu()
  f71_check_groups(
    function(d) d |> mutate(x2 = x + 1L) |> f71_grouped(g) |> slice(2),
    function(d) f71_grouped(d, g) |> filter(x > 1L) |> slice_head(n = -1),
    function(d) f71_grouped(d, g) |> mutate(x2 = x * 2L) |> slice_min(x2, n = 0)
  )
})

test_that("summarise() and count() after an emptying slice include the emptied groups", {
  skip_if_no_gpu()
  for (p in list(
    function(d) f71_grouped(d, g) |> slice(2) |> summarise(n = n(), s = sum(x)),
    function(d) f71_grouped(d, g) |> slice_head(n = -1) |> count(),
    function(d) f71_grouped(d, g) |> slice_max(x, n = -1) |> tally()
  )) {
    expect_dplyr_both(f71_df, p)
  }
})

test_that("with .drop = TRUE or .by, slices still lose the emptied groups", {
  skip_if_no_gpu()
  f71_check_groups(
    function(d) slice(group_by(d, g), 2),
    function(d) slice_head(group_by(d, g), n = -1),
    function(d) slice_min(group_by(d, g), x, n = 0)
  )
  expect_dplyr_both(f71_df, function(d) slice(d, 2, .by = g))
  expect_dplyr_both(f71_df, function(d) slice_head(d, n = -1, by = g))
})

test_that("dplyr_row_slice() keeps .drop = FALSE groups and honours preserve =", {
  skip_if_no_gpu()
  f71_check_groups(
    function(d) dplyr::dplyr_row_slice(f71_grouped(d, g), 1:2),
    function(d) dplyr::dplyr_row_slice(group_by(d, g), 1:2, preserve = TRUE),
    function(d) dplyr::dplyr_row_slice(group_by(d, g), 1:2),
    function(d) dplyr::dplyr_row_slice(f71_grouped(d, g), c(1:3, 7L)),
    lazies = FALSE
  )
})

test_that("an emptied NA factor group survives (factor keys with NA need the keys)", {
  skip_if_no_gpu()
  dna <- data.frame(
    f = factor(c("x", NA, "y", "x"), levels = c("x", "y", "z")),
    x = c(1L, 2L, 3L, 4L)
  )
  yf <- data.frame(f = factor(c("x", "y"), levels = c("x", "y", "z")))
  semi <- function(d) semi_join(f71_grouped(d, f), f71_as(d, yf), by = "f")
  f71_check_groups(semi, function(d) slice(f71_grouped(d, f), 2), df = dna)
  expect_dplyr_both(dna, function(d) summarise(semi(d), n = n(), s = sum(x)))
})

# ---------------------------------------------------------------------------
# The rule for fixed group keys of a row slice (row_slice_prepare()/
# row_slice_finish()/row_slice_keys(), R/slice.R) and the keys-only capture
# (slice_group_keys(), gpu_group_keys()): keys are fixed only when a group can
# have been lost, so a later summarise() stays on the GPU otherwise.
# ---------------------------------------------------------------------------

# `pipeline` gives dplyr's result, with no CPU fallback
f71_check_native <- function(pipeline, df, lazies = c(FALSE, TRUE)) {
  info <- pipeline_text(pipeline)
  if (FALSE %in% lazies) expect_same_as_dplyr(df, pipeline, info = info)
  if (TRUE %in% lazies) expect_same_as_dplyr_lazy(df, pipeline, info = info)
  for (lazy in lazies) {
    fell <- FALSE
    withCallingHandlers(
      collect(pipeline(tbl_gpu(df, lazy = lazy))),
      cuplyr_cpu_fallback = function(cnd) fell <<- TRUE
    )
    expect_false(fell, info = sprintf("lazy = %s: %s", lazy, info))
  }
}

f71_big <- data.frame(
  g = rep(c("a", "b", "c", "d"), times = 5),
  f = factor(rep(c("x", "y", "z", "x", "y"), times = 4), levels = c("x", "y", "z", "w")),
  x = as.double(1:20)
)

f71_keys <- data.frame(
  g = c("a", "a", "b", "c", "d", NA, "b", "d"),
  h = c(1L, 1L, 2L, NA, 2L, 3L, 3L, 1L),
  f = factor(c("x", "x", "y", "z", "x", NA, "y", "y"), levels = c("x", "y", "z", "w")),
  f2 = factor(c("u", "v", "u", "v", "u", "v", "u", "u"), levels = c("u", "v", "t")),
  d = as.Date("2024-01-01") + c(0, 0, 1, 2, 3, 3, 4, 4),
  x = as.double(1:8)
)

test_that("factor-only keys without NA: summarise() after an emptying semi_join() stays on the GPU", {
  skip_if_no_gpu()
  yf <- data.frame(f = factor(c("x", "y"), levels = c("x", "y", "z", "w")))
  f71_check_native(function(d) {
    f71_grouped(d, f) |> semi_join(f71_as(d, yf), by = "f") |> summarise(n = n(), s = sum(x))
  }, f71_big)
  f71_check_native(function(d) {
    f71_grouped(d, f) |> anti_join(f71_as(d, yf), by = "f") |> count()
  }, f71_big, lazies = FALSE)
})

test_that("eager: a filtering join or slice that empties no group keeps summarise() on the GPU", {
  skip_if_no_gpu()
  yall <- data.frame(g = c("a", "b", "c", "d"))
  for (p in list(
    function(d) f71_grouped(d, g) |> semi_join(f71_as(d, yall), by = "g") |> summarise(n = n(), s = sum(x)),
    function(d) f71_grouped(d, g) |> anti_join(f71_as(d, data.frame(x = 1)), by = "x") |>
      summarise(n = n(), s = sum(x)),
    function(d) f71_grouped(d, g) |> slice_head(n = 1) |> count(),
    function(d) f71_grouped(d, g, f) |> slice_max(x, n = 1) |> tally()
  )) {
    f71_check_native(p, f71_big, lazies = FALSE)
  }
})

test_that("lazy .drop = FALSE factor, no-NA filter() that empties a level keeps summarise() native", {
  skip_if_no_gpu()
  f71_check_native(function(d) f71_grouped(d, f) |> filter(x < 3) |> summarise(n = n(), s = sum(x)),
                   f71_big, lazies = TRUE)
})

test_that("slice_group_keys() equals the keys of compute_group_data()", {
  skip_if_no_gpu()
  shapes <- list(
    list("g"), list("g", drop = FALSE), list("h", drop = FALSE),
    list("f", drop = FALSE), list("f", drop = TRUE), list("f", "f2", drop = FALSE),
    list("g", "f", drop = FALSE), list("f", "g", "h", drop = FALSE),
    list("d", drop = FALSE), list("h", "d")
  )
  for (shape in shapes) {
    drop <- if (!is.null(shape$drop)) shape$drop else TRUE
    cols <- unlist(shape[names(shape) == ""])
    info <- paste(cols, collapse = ",")
    grouped <- function(d) group_by(d, across(dplyr::all_of(cols)), .drop = drop)
    gt <- grouped(tbl_gpu(f71_keys))
    want <- slice_group_keys_of(compute_group_data(gt))
    expect_identical(slice_group_keys(gt), want, info = info)
    lz <- grouped(mutate(tbl_gpu(f71_keys, lazy = TRUE), x = x + 1))
    expect_identical(slice_group_keys(lz), want, info = paste("lazy", info))
  }
  zero <- f71_grouped(tbl_gpu(f71_keys[0, ]), f)
  expect_identical(slice_group_keys(zero), slice_group_keys_of(compute_group_data(zero)))
})

test_that("gpu_null_counts() counts the NAs of each column", {
  skip_if_no_gpu()
  gt <- tbl_gpu(f71_keys)
  expect_identical(gpu_null_counts(gt$ptr, 0:5), c(1L, 1L, 1L, 0L, 0L, 0L))
})

test_that("eager: no group lost means no fixed keys (and summarise() stays native)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.exec_mode = "eager")  # about the eager path
  yall <- data.frame(g = c("a", "b", "c", "d", NA))
  gt <- f71_grouped(tbl_gpu(f71_keys), g)
  expect_null(fixed_keys_of(semi_join(gt, tbl_gpu(yall), by = "g")))
  # a lost group fixes them
  lost <- semi_join(gt, tbl_gpu(data.frame(g = "a")), by = "g")
  expect_identical(nrow(fixed_keys_of(lost)), 5L)
  # slices
  expect_null(fixed_keys_of(slice_head(gt, n = 1)))
  expect_false(is.null(fixed_keys_of(slice(gt, 2))))
  # and the values are dplyr's whichever way
  no_loss <- function(d) {
    f71_grouped(d, g) |> semi_join(f71_as(d, yall), by = "g") |> summarise(n = n(), s = sum(x))
  }
  f71_check_native(no_loss, f71_keys, lazies = FALSE)
  for (p in list(
    no_loss,
    function(d) f71_grouped(d, g) |> slice_head(n = 1) |> count(),
    function(d) f71_grouped(d, g) |> slice(2) |> count()
  )) {
    expect_dplyr_both(f71_keys, p)
  }
})

test_that("factor-only keys: none while no NA, kept when an NA group can be lost", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.exec_mode = "eager")  # about the eager path
  noNA <- f71_keys[!is.na(f71_keys$f), ]
  yf <- data.frame(f = factor("x", levels = c("x", "y", "z", "w")))
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(noNA, lazy = lazy)
    expect_null(fixed_keys_of(slice(f71_grouped(gt, f, f2), 1)))
    expect_null(fixed_keys_of(semi_join(f71_grouped(gt, f), tbl_gpu(yf), by = "f")))
    # with an NA in a key the NA group can go
    gna <- f71_grouped(tbl_gpu(f71_keys, lazy = lazy), f)
    expect_false(is.null(fixed_keys_of(semi_join(gna, tbl_gpu(yf), by = "f"))))
  }
  # .drop = TRUE (with preserve) has no level expansion to rely on
  gt <- group_by(tbl_gpu(noNA), f)
  expect_null(fixed_keys_of(slice(gt, 1:3, .preserve = TRUE)))
  expect_identical(nrow(fixed_keys_of(filter(gt, x < 3, .preserve = TRUE))), 3L)
})

test_that("an equal row count does not mean no group was lost (duplicated slice indices)", {
  skip_if_no_gpu()
  p <- function(d) slice(f71_grouped(d, g), rep(1L, 8))
  expect_dplyr_both(f71_keys, p)
  expect_identical(dplyr::n_groups(p(tbl_gpu(f71_keys))), 5L)
  expect_same_as_dplyr(f71_keys, function(d) group_by(d, g) |> slice(rep(1L, 8), .preserve = TRUE) |> count())
})

test_that("preserve = TRUE on a .drop = TRUE table: keys only when a group is lost", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.exec_mode = "eager")  # about the eager path
  gt <- group_by(tbl_gpu(f71_keys), g)
  expect_null(fixed_keys_of(filter(gt, x > 0, .preserve = TRUE)))
  kept <- filter(gt, x < 3, .preserve = TRUE)
  expect_identical(dplyr::n_groups(kept), dplyr::n_groups(gt))
  expect_identical(nrow(fixed_keys_of(kept)), 5L)
  # .drop = TRUE, preserve = FALSE: the lost groups go
  expect_identical(dplyr::n_groups(filter(gt, x < 3)), 1L)
  expect_null(fixed_keys_of(filter(gt, x < 3)))
  # dplyr_row_slice()
  expect_null(fixed_keys_of(dplyr::dplyr_row_slice(gt, 1:8, preserve = TRUE)))
  expect_identical(
    dplyr::n_groups(dplyr::dplyr_row_slice(gt, 1:2, preserve = TRUE)),
    dplyr::n_groups(dplyr::dplyr_row_slice(group_by(tibble::as_tibble(f71_keys), g), 1:2, preserve = TRUE))
  )
})

test_that("keys the input already has are carried through the slice verbs", {
  skip_if_no_gpu()
  expect_dplyr_both(f71_keys, function(d) {
    f71_grouped(d, g) |> filter(x < 3) |> slice_head(n = 1) |>
      semi_join(f71_as(d, data.frame(g = "a")), by = "g") |> summarise(n = n())
  })
  lz <- filter(f71_grouped(tbl_gpu(f71_keys, lazy = TRUE), g), x < 3)
  expect_identical(nrow(fixed_keys_of(slice_head(lz, n = 1))), 5L)
})

test_that("set operations run their join on ungrouped rows and keep groups and .drop", {
  skip_if_no_gpu()
  sub <- f71_keys[c(1, 2, 7), ]
  testthat::local_mocked_bindings(
    slice_group_keys = function(...) stop("captured group keys for a set operation"),
    .package = "cuplyr"
  )
  for (op in list(dplyr::intersect, dplyr::setdiff, dplyr::symdiff)) {
    ref <- op(f71_grouped(tibble::as_tibble(f71_keys), g), tibble::as_tibble(sub))
    for (lazy in c(FALSE, TRUE)) {
      res <- op(f71_grouped(tbl_gpu(f71_keys, lazy = lazy), g), tbl_gpu(sub))
      expect_identical(group_vars(res), "g")
      expect_null(fixed_keys_of(res))
      expect_identical(f71_drop_of(res), f71_drop_of(ref))
      expect_equal(tibble::as_tibble(dplyr::ungroup(collect(res))),
                   tibble::as_tibble(dplyr::ungroup(ref)))
    }
  }
})

test_that("a lazy table with fixed keys counts its groups without running the plan", {
  skip_if_no_gpu()
  lz <- slice(f71_grouped(tbl_gpu(f71_keys, lazy = TRUE), g), 2)
  expect_true(has_pending_ops(lz))
  expect_false(is.null(fixed_keys_of(lz)))
  testthat::local_mocked_bindings(
    compute = function(...) stop("ran the plan"),
    gpu_group_count = function(...) stop("counted on the GPU"),
    .package = "cuplyr"
  )
  expect_identical(dplyr::n_groups(lz), 5L)
  expect_match(paste(capture.output(print(lz)), collapse = "\n"), "Groups:\\s+g \\[5\\]")
})

# gpu_distinct_key_count() and gpu_group_count() of `cols` agree
f71_expect_same_count <- function(gt, cols) {
  idx <- as.integer(match(cols, gt$schema$names) - 1L)
  expect_identical(gpu_distinct_key_count(gt$ptr, idx), gpu_group_count(gt$ptr, idx),
                   info = paste(cols, collapse = ","))
}

test_that("gpu_distinct_key_count() agrees with gpu_group_count()", {
  skip_if_no_gpu()
  df <- data.frame(
    d = c(NaN, NA, 1, NaN, NA, -0, 0, Inf, -Inf, NaN),
    i = c(1L, NA, 1L, NA, 2L, 1L, 1L, 2L, NA, 2L),
    s = c("a", NA, "a", "b", NA, "", "", "a", "b", NA),
    f = factor(c("x", NA, "y", "x", NA, "y", "x", "x", "y", NA)),
    dt = as.Date("2020-01-01") + c(0, NA, 0, 1, 1, 2, 2, NA, 3, 3),
    b = c(TRUE, NA, FALSE, TRUE, NA, FALSE, TRUE, TRUE, NA, FALSE)
  )
  for (tbl in list(df, df[0, ])) {
    gt <- tbl_gpu(tbl)
    for (cols in list("d", "i", "s", "f", "dt", "b", c("d", "i"), c("s", "f"),
                      c("d", "s", "dt"), c("b", "f", "i"))) {
      f71_expect_same_count(gt, cols)
    }
  }
  # 0/0 is NaN on the GPU; an R NaN would upload as NA
  df <- data.frame(a = c(0, 0, 1, 1, 2, NA, 0), b = c(0, 0, 0, 1, 1, 1, 0))
  gt <- compute(mutate(tbl_gpu(df), k = a / b))
  f71_expect_same_count(gt, "k")
  f71_expect_same_count(gt, c("k", "b"))
})
