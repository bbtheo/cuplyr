# Window min()/max() in mutate()/filter() over an empty group (a
# zero-row table, or the empty groups of a `.drop = FALSE` grouping) give
# dplyr's type (an integer/logical min()/max() is a double there) and warning,
# eager and lazy. Helper: helper-parity-F124.R.

test_that("mutate() min()/max() of a zero-row table, every native type", {
  skip_if_no_gpu()
  withr::local_collate("C")
  cols <- list(int = integer(0), dbl = double(0), lgl = logical(0), chr = character(0),
               date = as.Date(character(0)))
  for (t in names(cols)) {
    df <- tibble::tibble(g = integer(0), x = cols[[t]])
    f124_check(df, function(d) mutate(d, m = min(x)))
    f124_check(df, function(d) mutate(group_by(d, g), m = max(x)))
    f124_check(df, function(d) mutate(d, m = max(x), .by = g))
  }
})

test_that("zero-row mutate(): expressions around min()/max(), several calls", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = integer(0), x = integer(0), y = double(0))
  f124_check(df, function(d) mutate(d, m = min(x) + 1L))
  f124_check(df, function(d) mutate(d, m = max(x) - min(x)))
  f124_check(df, function(d) mutate(group_by(d, g), a = max(x), b = x * 2L, c = min(y)))
  # a later dot reads the double
  f124_check(df, function(d) mutate(d, m = max(x), k = m + 1L))
})

test_that("mutate() over a table a lazy filter empties", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 2L, 2L), x = c(1L, 2L, 3L), y = c(1, 2, 3))
  # integer: the type is the data's to decide (a plan break is allowed)
  f124_check(df, function(d) mutate(group_by(filter(d, x > 10L), g), m = max(x)))
  # double: only the warning depends on the data, so the plan stays lazy and
  # warns when it runs
  f124_check(df, function(d) mutate(group_by(filter(d, x > 10L), g), m = max(y)),
             lazy_warns_at = "collect")
  f124_check(df, function(d) mutate(filter(d, y > 10), m = min(y)), lazy_warns_at = "collect")
})

test_that("the fuzz case seed 451 (count() |> filter() empties it, then min())", {
  skip_if_no_gpu()
  # (native = FALSE: the constant-only summarise() at the start is a CPU
  # route of its own)
  f124_check(tibble::tibble(k = character(0)), function(d) {
    mutate(filter(count(summarise(d, s1 = TRUE, s2 = TRUE)), n != n), m3 = min(n))
  }, native = FALSE)
  # the min() part on its own stays on the GPU
  f124_check(tibble::tibble(n = 1L), function(d) mutate(filter(d, n != n), m3 = min(n)))
})

test_that("mutate() over the empty groups of a .drop = FALSE grouping", {
  skip_if_no_gpu()
  withr::local_collate("C")
  fdf <- tibble::tibble(f = factor(c("a", "a", "c"), levels = c("a", "b", "c", "d")),
                        x = c(1L, 2L, 3L), y = c(1, 2, 3), s = c("p", "q", "r"))
  # two empty groups (b, d): an integer max() is a double, one warning per group
  f124_check(fdf, function(d) mutate(group_by(d, f, .drop = FALSE), m = max(x)))
  f124_check(fdf, function(d) mutate(group_by(d, f, .drop = FALSE), m = max(y), n = min(x)))
  f124_check(fdf, function(d) mutate(group_by(d, f, .drop = FALSE), m = min(s)))
  # every level observed: nothing changes
  full <- tibble::tibble(f = factor(c("a", "b"), levels = c("a", "b")), x = c(1L, 2L))
  f124_check(full, function(d) mutate(group_by(d, f, .drop = FALSE), m = max(x)),
             lazy_warns_at = "collect")
})

test_that("the fuzz case seed 2180 (a filter on a .drop = FALSE table keeps its empty groups)", {
  skip_if_no_gpu()
  y <- tibble::tibble(k = 1, j1 = NA_integer_, j2 = 5L)
  v1 <- "j1"
  f124_check(tibble::tibble(k = 4L, b = TRUE), function(d) {
    yy <- on_side_of(d, y)
    mutate(filter(full_join(group_by(d, b, .drop = FALSE), yy, by = "k"), j2 <= .data[[v1]]),
           m1 = max(k))
  })
  # the same with integer `k` (the type changes too)
  f124_check(tibble::tibble(k = c(4L, 5L), b = c(TRUE, FALSE)), function(d) {
    mutate(filter(group_by(d, b, .drop = FALSE), k > 10L), m1 = max(k))
  })
})

test_that("filter() with min()/max() over an empty group warns like dplyr", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = integer(0), x = integer(0), y = double(0))
  f124_check(df, function(d) filter(d, x == min(x)))
  f124_check(df, function(d) filter(group_by(d, g), x == min(x), y < max(y)))
  f124_check(df, function(d) filter(d, y < max(y)), lazy_warns_at = "collect")
  fdf <- tibble::tibble(f = factor(c("a", "a", "c"), levels = c("a", "b", "c")), x = c(1L, 2L, 3L))
  f124_check(fdf, function(d) filter(group_by(d, f, .drop = FALSE), x == max(x)))
})

test_that("non-empty input keeps its type, does not warn, and stays lazy", {
  skip_if_no_gpu()
  withr::local_collate("C")
  df <- tibble::tibble(g = c(1L, 2L, 1L), x = c(3L, NA, 5L), b = c(TRUE, FALSE, NA),
                       y = c(1, 2, 3), s = c("u", "v", "w"))
  f124_check(df, function(d) {
    mutate(group_by(d, g), a = max(x), c = min(b), e = max(y), h = min(s))
  }, lazy_warns_at = "collect")
  f124_check(df, function(d) filter(group_by(d, g), y == max(y)), lazy_warns_at = "collect")
  # row-preserving pending steps keep the row count known: no plan break
  f124_check(df, function(d) mutate(group_by(mutate(d, z = x + 1L), g), m = max(z)),
             lazy_warns_at = "collect")
  # a lazy filter before a double max() doesn't run the plan early
  f124_check(df, function(d) mutate(filter(d, y > 1), m = max(y)), lazy_warns_at = "collect")
})

# --- the type of a dot over an empty group -----------------------------------------

test_that("the integer type is decided from the parsed dots (across() function values, earlier dots)", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = 1:3, b = 4:6, y = c(1.5, 2.5, 3.5))
  f124_check(df, function(d) mutate(filter(d, a > 10L), across(c(a, b), max)))
  f124_check(df, function(d) mutate(filter(d, y > 10), y = y > 2, m = max(y)))
  f124_check(df, function(d) mutate(filter(d, y > 10), z = a + 1L, m = min(z)))
})

test_that("min()/max() of a one-value-per-group argument neither warns nor turns double", {
  skip_if_no_gpu()
  d0 <- tibble::tibble(x = integer(0))
  f124_check(d0, function(d) mutate(d, m = max(n())))
  f124_check(d0, function(d) filter(d, n() == max(n())))
  # the inner max() sees the empty group, the outer one its single value
  f124_check(d0, function(d) mutate(d, m = max(max(x))))
  fd <- tibble::tibble(f = factor(c("a", "a"), levels = c("a", "b")), x = 1:2)
  f124_check(fd, function(d) mutate(group_by(d, f, .drop = FALSE), m = max(n())))
  f124_check(fd, function(d) mutate(group_by(d, f, .drop = FALSE), m = max(sum(x))))
  f124_check(fd, function(d) mutate(group_by(d, f, .drop = FALSE), m = min(x), k = max(n())))
})

test_that("a Date shifted by an integer min()/max() over an empty group stays on the GPU", {
  skip_if_no_gpu()
  dd <- tibble::tibble(f = factor(c("a", "a", "c"), levels = c("a", "b", "c")), a = 1:3,
                       b = c(TRUE, FALSE, TRUE), d = as.Date("2020-01-01") + 0:2)
  f124_check(dd, function(d) mutate(filter(d, a > 10L), e = d + max(a)))
  f124_check(dd, function(d) mutate(mutate(group_by(d, f, .drop = FALSE), z = a + 1L), e = d + max(a)))
  f124_check(dd, function(d) mutate(group_by(d, f, .drop = FALSE), e = d + min(b)))
  # control: no empty group
  f124_check(dd, function(d) mutate(filter(d, a > 1L), e = d + max(a)), lazy_warns_at = "collect")
})

test_that("the type a dot has with every integer min()/max() call a double", {
  schema <- list(names = c("a", "d"), types = c("INT32", "TIMESTAMP_DAYS"))
  mx <- ir_call("max", list(ir_col("a")))
  one <- ir_lit(1L, "INT32")
  expect_identical(unname(ir_infer_type(mx, schema)), "INT32")
  expect_identical(unname(ir_infer_type_minmax_double(mx, schema)), "FLOAT64")
  expect_identical(unname(ir_infer_type_minmax_double(ir_call("+", list(mx, one)), schema)), "FLOAT64")
  # a comparison is logical either way
  expect_identical(unname(ir_infer_type_minmax_double(ir_call("==", list(ir_col("a"), mx)), schema)), "BOOL8")
  # a call over one value per group never meets an empty vector
  grp <- ir_call("max", list(ir_call("n", list())))
  expect_identical(unname(ir_infer_type_minmax_double(grp, schema)), "INT32")
  # the amount of a Date shift decides nothing
  shift <- ir_call("date_add_days", list(ir_col("d"), mx))
  expect_identical(unname(ir_infer_type_minmax_double(shift, schema)), "TIMESTAMP_DAYS")
})

test_that("a Date shifted by an integer amount of min()/max() calls stays on the GPU", {
  skip_if_no_gpu()
  dd <- tibble::tibble(f = factor(c("a", "a", "c"), levels = c("a", "b", "c")), a = 1:3,
                       b = c(TRUE, FALSE, TRUE), d = as.Date("2020-01-01") + 0:2)
  f124_check(dd, function(d) mutate(group_by(d, f, .drop = FALSE), e = d + max(a) * 2L))
  f124_check(dd, function(d) mutate(group_by(d, f, .drop = FALSE), e = d - (min(b) + 1L)))
  # unknown rows: the shift's calls decide no type, so the plan carries the warning
  f124_check(dd, function(d) mutate(filter(d, a > 10L), e = d + max(a) * 2L), lazy_warns_at = "collect")
})

# When a group is empty, dplyr computes the groups that have rows with integer
# arithmetic (NA on integer overflow, NA for `%/%`/`%%` by 0L) and only then makes
# the column a double (vctrs combines the empty group's double with the integer
# chunks). So an integer window min()/max() expression keeps its integer VALUES
# and gets dplyr's TYPE.
f124r_values <- function(df, pipeline, info) {
  want <- suppressWarnings(oracle_normalize(pipeline(tibble::as_tibble(df))))
  for (lazy in c(FALSE, TRUE)) {
    lbl <- paste(info, if (lazy) "[lazy]" else "[eager]")
    fb <- character()
    got <- withCallingHandlers(
      suppressWarnings(oracle_normalize(collect(pipeline(tbl_gpu(df, lazy = lazy))))),
      cuplyr_cpu_fallback = function(c) fb <<- c(fb, conditionMessage(c))
    )
    expect_identical(f124_col_types(got), f124_col_types(want), info = paste(lbl, "types"))
    expect_identical(got, want, info = paste(lbl, "values"))
    expect_identical(fb, character(), info = paste(lbl, "CPU fallback"))
  }
}

test_that("integer overflow in a group with rows stays NA when another group is empty", {
  skip_if_no_gpu()
  big <- .Machine$integer.max
  d1 <- tibble::tibble(f = factor(c("a", "a"), levels = c("a", "b")), x = c(1L, big))
  grp <- function(d) group_by(d, f, .drop = FALSE)
  f124r_values(d1, function(d) mutate(grp(d), m = max(x) + 1L), "max(x) + 1L")
  f124r_values(d1, function(d) mutate(grp(d), m = min(x) - 2L - big), "min(x) - 2L - big")
  d2 <- tibble::tibble(f = factor(c("a", "a", "a"), levels = c("a", "b")), x = c(1L, 2L, 1000000000L))
  f124r_values(d2, function(d) mutate(grp(d), m = max(x) * n()), "max(x) * n()")
  f124r_values(d2, function(d) mutate(grp(d), m = max(x) * 3L), "max(x) * 3L")
})

test_that("%/% and %% by 0L give NA in a group with rows when another group is empty", {
  skip_if_no_gpu()
  d <- tibble::tibble(f = factor(c("a", "a", "c"), levels = c("a", "b", "c")), x = c(1L, 4L, 7L))
  grp <- function(d) group_by(d, f, .drop = FALSE)
  f124r_values(d, function(d) mutate(grp(d), m = max(x) %/% 0L), "max(x) %/% 0L")
  f124r_values(d, function(d) mutate(grp(d), m = min(x) %% 0L), "min(x) %% 0L")
  f124r_values(d, function(d) mutate(grp(d), m = max(x) %/% 2L, r = min(x) %% 3L), "%/% and %% by non-zero")
})

test_that("a later dot reads the double column with double semantics", {
  skip_if_no_gpu()
  d <- tibble::tibble(f = factor(c("a", "a", "c"), levels = c("a", "b", "c")), x = c(1L, 4L, 7L))
  grp <- function(d) group_by(d, f, .drop = FALSE)
  # (m is a double in every group once the column is combined, so m %/% 0L is
  # Inf in dplyr, and m + 1L cannot overflow)
  f124r_values(d, function(d) mutate(grp(d), m = max(x), k = m %/% 0L), "k = m %/% 0L")
  f124r_values(d, function(d) mutate(grp(d), m = max(x), k = m + 1L), "k = m + 1L")
})

test_that("dplyr's type and warning for each root kind, with an empty group", {
  skip_if_no_gpu()
  d <- tibble::tibble(f = factor(c("a", "a", "c"), levels = c("a", "b", "c")),
                      x = c(1L, 4L, 7L), l = c(TRUE, FALSE, TRUE))
  grp <- function(d) group_by(d, f, .drop = FALSE)
  f124_check(d, function(d) mutate(grp(d), m = max(x) + 1L))
  f124_check(d, function(d) mutate(grp(d), m = -min(x)))
  f124_check(d, function(d) mutate(grp(d), m = abs(max(x) - 10L)))
  f124_check(d, function(d) mutate(grp(d), m = max(l) + 0L))
  f124_check(d, function(d) mutate(grp(d), m = x - min(x)))
  # roots whose type does not depend on the group: no double
  f124_check(d, function(d) mutate(grp(d), m = x == max(x)))
  f124_check(d, function(d) mutate(grp(d), m = max(x) > 2L))
  f124_check(d, function(d) mutate(grp(d), m = is.na(max(x))))
  # zero-row table, eager and lazy
  d0 <- d[0, ]
  f124_check(d0, function(d) mutate(d, m = max(x) %/% 0L))
  f124_check(d0, function(d) mutate(d, m = min(x) + 1L, k = m * 2L))
})

# --- what a lazy min()/max() runs, evaluates and labels ------------------------------

test_that("a double min()/max(), or a column called max, over unknown rows breaks no plan", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = 1:3, y = c(1.5, 2.5, 3.5), max = c(1, 2, 3))
  f124_check(df, function(d) mutate(filter(d, a > 10L), m = max(y)), lazy_warns_at = "collect")
  f124_check(df, function(d) mutate(filter(d, a > 10L), z = max + 1), lazy_warns_at = "collect")
  f124_check(df, function(d) filter(filter(d, a > 10L), y == max(y)), lazy_warns_at = "collect")
  # (a column named max inside a call that is not max())
  f124_check(df, function(d) mutate(filter(d, a > 10L), z = abs(max)), lazy_warns_at = "collect")
})

test_that("an integer min()/max() over unknown rows runs the plan once and keeps dplyr's type", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = 1:3, y = c(1.5, 2.5, 3.5))
  f124_check(df, function(d) mutate(filter(d, a > 10L), m = max(a)))
  f124_check(df, function(d) mutate(filter(d, a > 10L), m = max(a), n = min(y)))
  got <- f124_capture(mutate(filter(tbl_gpu(df, lazy = TRUE), a > 10L), m = max(a)))
  expect_length(got$plan_break, 1L)
  # nothing is empty: the type stays integer, the plan still runs once
  keep <- f124_capture(collect(mutate(filter(tbl_gpu(df, lazy = TRUE), a > 1L), m = max(a))))
  expect_length(keep$plan_break, 1L)
  expect_identical(keep$value$m, c(3L, 3L))
  expect_length(keep$warnings, 0L)
})

test_that("the helper join of cur_group_id() leaves no integer min()/max() typed wrongly", {
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L), a = 1:3)
  f124_check(df, function(d) mutate(group_by(filter(d, a > 10L), g), id = dplyr::cur_group_id(), m = max(a)))
  f124_check(df, function(d) mutate(group_by(filter(d, a > 1L), g), id = dplyr::cur_group_id(), m = max(a)),
             lazy_warns_at = "any")
})

test_that("a grouping that keeps empty groups after pending steps runs them once, for the warning", {
  skip_if_no_gpu()
  fdf <- tibble::tibble(f = factor(c("a", "a", "c"), levels = c("a", "b", "c")), x = c(1, 2, 3), i = 1:3)
  f124_check(fdf, function(d) mutate(mutate(group_by(d, f, .drop = FALSE), z = i + 1L), m = max(x)))
  f124_check(fdf, function(d) filter(mutate(group_by(d, f, .drop = FALSE), z = i + 1L), x == max(x)))
  got <- f124_capture(mutate(mutate(group_by(tbl_gpu(fdf, lazy = TRUE), f, .drop = FALSE), z = i + 1L), m = max(x)))
  expect_length(got$plan_break, 1L)
  expect_length(got$warnings, 1L)
  # nothing pending: read at the verb, no break
  none <- f124_capture(mutate(group_by(tbl_gpu(fdf, lazy = TRUE), f, .drop = FALSE), m = max(x)))
  expect_length(none$plan_break, 0L)
  expect_length(none$warnings, 1L)
})

test_that("a column-free call next to a lazy min()/max() is evaluated once", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = 1:3)
  n <- 0L
  bump <- function() {
    n <<- n + 1L
    1
  }
  res <- suppressWarnings(collect(mutate(filter(tbl_gpu(df, lazy = TRUE), a > 10L), m = max(a + bump()))))
  expect_identical(n, 1L)
  expect_identical(nrow(res), 0L)
  expect_type(res$m, "double")
})

test_that("a window min()/max() with nothing empty builds no group index at the verb", {
  skip_if_no_gpu()
  fdf <- tibble::tibble(f = factor(c("a", "b", "b"), levels = c("a", "b")), x = c(1, 2, 3))
  local_mocked_bindings(compute_group_data = function(...) stop("the group index was built"))
  for (lazy in c(TRUE, FALSE)) {
    g <- group_by(tbl_gpu(fdf, lazy = lazy), f, .drop = FALSE)
    expect_no_warning(m <- mutate(g, m = max(x)))
    expect_equal(collect(m)$m, c(1, 3, 3))
    expect_no_warning(k <- filter(g, x == max(x)))
    expect_equal(collect(k)$x, c(1, 3))
  }
})

test_that("a lazy mutate() stays lazy when it ran its pending steps for min()/max()", {
  skip_if_no_gpu()
  da <- tibble::tibble(a = 1:3)
  r <- suppressWarnings(mutate(filter(tbl_gpu(da, lazy = TRUE), a > 10L), m = max(a), r = runif(1), z = rev(a)))
  expect_identical(unclass(r)$exec_mode, "lazy")
  r2 <- suppressWarnings(mutate(filter(tbl_gpu(da, lazy = TRUE), a > 10L), m = max(a)))
  expect_identical(unclass(r2)$exec_mode, "lazy")
  dd <- tibble::tibble(a = 1:3, d = as.Date("2020-01-01") + 0:2)
  r3 <- suppressWarnings(mutate(filter(tbl_gpu(dd, lazy = TRUE), a > 10L), e = d + max(a)))
  expect_identical(unclass(r3)$exec_mode, "lazy")
})

test_that("an empty argument before a min()/max() call next to an impure call (lazy filter)", {
  skip_if_no_gpu()
  da <- tibble::tibble(a = 1:3)
  m <- matrix(1:4, 2)
  mode_val <- "low"
  # (runif(1) * 0 is 0 whatever the draw, so dplyr and the GPU agree)
  f124_check(da, function(d) mutate(filter(d, a > 1L), z = a + m[, 1][1], r = runif(1) * 0, k = max(a)))
  f124_check(da, function(d) {
    mutate(filter(d, a > 1L), z = a + switch(mode_val, low = , mid = 1L, 2L), r = runif(1) * 0, k = max(a))
  })
  f124_check(da, function(d) mutate(filter(d, a > 1L), r = runif(1) * 0, k = m[, 1][1] + max(a)))
  # the same over a table the filter empties: dplyr's double and warning
  f124_check(da, function(d) mutate(filter(d, a > 10L), z = a + m[, 1][1], r = runif(1) * 0, k = max(a)))
})

test_that("the verb head is read from the frame UseMethod() dispatched", {
  f <- function(x, ...) UseMethod("f")
  helper <- function() minmax_verb_head("f", sys.parent())
  f.default <- function(x, ...) helper()
  # (a helper that is not called by the method: looked for down the stack)
  deeper <- function() minmax_verb_head("f", sys.parent())
  f.character <- function(x, ...) (function() deeper())()
  alias <- f
  expect_identical(f(1), quote(f))
  expect_identical(alias(1), quote(alias))
  expect_identical(f("a"), quote(f))
  expect_identical(alias("a"), quote(alias))
  # (the method called directly: no generic call, the default name)
  expect_identical(f.default(1), quote(f))
})

test_that("a lazy call whose first parse leaves the GPU takes the CPU route and stays lazy", {
  skip_if_no_gpu()
  # (as.character() of a number has no GPU form, so this leaves at the first
  # parse, before any plan break: it does not reach the re-parse, whose exit to
  # the CPU no known input takes)
  dd <- tibble::tibble(f = factor(c("a", "a", "c"), levels = c("a", "b", "c")), a = 1:3)
  pipe <- function(d) mutate(mutate(group_by(d, f, .drop = FALSE), z = a + 1L), s = as.character(max(a)))
  expected <- suppressWarnings(pipe(dd))
  got <- f124_capture(pipe(tbl_gpu(dd, lazy = TRUE)))
  expect_identical(unclass(got$value)$exec_mode, "lazy")
  expect_length(got$warnings, 1L)
  expect_equal(tibble::as_tibble(collect(got$value)), tibble::as_tibble(expected))
})

test_that("the lazy re-parse warns once for a folded call that warns", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = 1:3)
  coercion <- function(got) {
    sum(grepl("NAs introduced by coercion", f124_msgs(got$warnings), fixed = TRUE))
  }
  for (lazy in c(FALSE, TRUE)) {
    got <- f124_capture(collect(mutate(filter(tbl_gpu(df, lazy = lazy), a > 10L), m = max(a + as.integer("x")))))
    expect_identical(coercion(got), 1L, info = if (lazy) "lazy" else "eager")
    expect_type(got$value$m, "double")
  }
})

test_that("a column called max next to an impure call runs no pending step", {
  skip_if_no_gpu()
  df <- tibble::tibble(a = 1:3, max = c(1, 2, 3))
  got <- f124_capture(mutate(filter(tbl_gpu(df, lazy = TRUE), a > 10L), z = max + runif(1)))
  expect_length(got$plan_break, 0L)
  expect_identical(unclass(got$value)$exec_mode, "lazy")
})

test_that("the min()/max() call walker skips an empty argument", {
  expect_true(minmax_dots_call(rlang::quos(z = a + m[, 1][1], k = max(a))))
  expect_true(minmax_dots_call(rlang::quos(z = switch(v, low = , mid = 1L, 2L), k = max(a))))
  expect_true(minmax_dots_call(rlang::quos(k = m[, 1][1] + max(a))))
  expect_false(minmax_dots_call(rlang::quos(z = a + m[, 1][1], s = switch(v, low = , 2L))))
})
