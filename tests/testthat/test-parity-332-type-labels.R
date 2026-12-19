# #332 acceptance tests: the type labels in the incompatible-type errors of
# bind_rows(), the set operations and the joins are dplyr's own.
#
# dplyr builds every label with vctrs::vec_ptype_full(): a plain factor reads
# `factor<hash>`, an ordered one `ordered<hash>` (the hash is taken from the
# level vector, an NA level and duplicated levels included), a POSIXct
# `datetime<zone>`. Each case compares the GPU error's whole message (and its
# first class) with dplyr's error on the same call, eager and lazy, and for
# bind_rows() and the set operations also with a plain data frame as the
# second input.

p332_inputs <- function(tables, mode) {
  lapply(seq_along(tables), function(k) {
    t <- tables[[k]]
    switch(mode,
      dplyr = t,
      eager = tbl_gpu(t, lazy = FALSE),
      lazy = tbl_gpu(t, lazy = TRUE),
      # only the first input is a GPU table
      mixed = if (k == 1L) tbl_gpu(t, lazy = TRUE) else t
    )
  })
}

p332_catch <- function(expr) {
  tryCatch({
    force(expr)
    NULL
  }, error = identity)
}

# `fn` is called with the tables as its arguments; the GPU result is collected
# so a lazy plan that only errors when run is caught too.
p332_same_error <- function(tables, fn, modes = c("eager", "lazy", "mixed"),
                            info = NULL) {
  want <- p332_catch(do.call(fn, p332_inputs(tables, "dplyr")))
  expect_s3_class(want, "error")
  if (is.null(want)) {
    return(invisible())
  }
  for (m in modes) {
    lbl <- paste(c(info, m), collapse = " / ")
    got <- p332_catch(collect(do.call(fn, p332_inputs(tables, m))))
    expect_true(inherits(got, "error"), info = paste(lbl, ": the GPU side does not error"))
    if (!inherits(got, "error")) next
    expect_identical(conditionMessage(got), conditionMessage(want), info = lbl)
    expect_true(inherits(got, class(want)[[1]]),
                info = sprintf("%s: class %s, got %s", lbl, class(want)[[1]],
                               paste(class(got), collapse = "/")))
  }
}

p332_set_ops <- list(
  union = dplyr::union, union_all = dplyr::union_all,
  intersect = dplyr::intersect, setdiff = dplyr::setdiff,
  symdiff = dplyr::symdiff, setequal = dplyr::setequal
)

p332_bind <- function(...) bind_rows(...)

plain_ab <- function() tibble::tibble(x = factor(c("a", "b")))
plain_c <- function() tibble::tibble(x = factor("c"))
ordered_ab <- function() tibble::tibble(x = factor(c("a", "b"), ordered = TRUE))
int_col <- function() tibble::tibble(x = 1:2)
# a plain factor with an NA level: factor() would drop that level
na_level <- function() tibble::tibble(x = factor(c("a", NA), exclude = NULL))
# a malformed ordered factor with a duplicated level: factor() refuses it
dup_ordered <- function() {
  tibble::tibble(x = structure(1:2, levels = c("a", "a"), class = c("ordered", "factor")))
}

# -----------------------------------------------------------------------------
# bind_rows()
# -----------------------------------------------------------------------------

test_that("bind_rows(): a plain factor next to an ordered one", {
  skip_if_no_gpu()
  p332_same_error(list(plain_ab(), ordered_ab()), p332_bind, info = "plain, ordered")
  p332_same_error(list(ordered_ab(), plain_ab()), p332_bind, info = "ordered, plain")
  # the plain side is the level union of the first two tables
  p332_same_error(list(plain_ab(), plain_c(), ordered_ab()), p332_bind,
                  info = "plain, plain, ordered")
  # a plain factor with no levels
  p332_same_error(list(tibble::tibble(x = factor(NA)), ordered_ab()), p332_bind,
                  info = "zero-level plain, ordered")
  # zero rows
  p332_same_error(list(plain_ab()[0, ], ordered_ab()[0, ]), p332_bind,
                  info = "zero rows")
})

test_that("bind_rows(): a factor next to another type", {
  skip_if_no_gpu()
  others <- list(
    integer = int_col(),
    double = tibble::tibble(x = c(1.5, 2)),
    logical = tibble::tibble(x = c(TRUE, NA)),
    date = tibble::tibble(x = as.Date("2020-01-01"))
  )
  for (nm in names(others)) {
    p332_same_error(list(plain_ab(), others[[nm]]), p332_bind, info = paste("factor,", nm))
    p332_same_error(list(others[[nm]], plain_ab()), p332_bind, info = paste(nm, ", factor"))
    p332_same_error(list(ordered_ab(), others[[nm]]), p332_bind, info = paste("ordered,", nm))
  }
})

test_that("bind_rows(): datetime labels carry the time zone", {
  skip_if_no_gpu()
  for (tz in c("UTC", "America/New_York")) {
    p <- tibble::tibble(x = as.POSIXct("2020-01-01 10:00:00", tz = tz))
    p332_same_error(list(p, int_col()), p332_bind, info = paste(tz, ", integer"))
    p332_same_error(list(int_col(), p), p332_bind, info = paste("integer,", tz))
    p332_same_error(list(p, plain_ab()), p332_bind, info = paste(tz, ", factor"))
  }
})

# -----------------------------------------------------------------------------
# Set operations
# -----------------------------------------------------------------------------

test_that("set operations: a plain factor next to an ordered one", {
  skip_if_no_gpu()
  for (op in names(p332_set_ops)) {
    fn <- p332_set_ops[[op]]
    p332_same_error(list(plain_ab(), ordered_ab()), fn, info = paste(op, "plain, ordered"))
    p332_same_error(list(ordered_ab(), plain_ab()), fn, info = paste(op, "ordered, plain"))
  }
})

test_that("set operations: a factor next to another type", {
  skip_if_no_gpu()
  others <- list(
    integer = int_col(),
    double = tibble::tibble(x = c(1.5, 2)),
    date = tibble::tibble(x = as.Date(c("2020-01-01", "2020-01-02")))
  )
  for (op in c("union", "intersect", "setequal")) {
    fn <- p332_set_ops[[op]]
    for (nm in names(others)) {
      p332_same_error(list(plain_ab(), others[[nm]]), fn, info = paste(op, "factor,", nm))
      p332_same_error(list(others[[nm]], plain_ab()), fn, info = paste(op, nm, ", factor"))
      p332_same_error(list(ordered_ab(), others[[nm]]), fn, info = paste(op, "ordered,", nm))
    }
  }
})

test_that("set operations: datetime labels carry the time zone", {
  skip_if_no_gpu()
  for (tz in c("UTC", "America/New_York")) {
    p <- tibble::tibble(x = as.POSIXct(c("2020-01-01 10:00:00", "2020-01-02"), tz = tz))
    p332_same_error(list(p, int_col()), dplyr::union, info = paste(tz, ", integer"))
    p332_same_error(list(int_col(), p), dplyr::setdiff, info = paste("integer,", tz))
  }
})

test_that("set operations name every incompatible column, as dplyr does", {
  skip_if_no_gpu()
  x <- tibble::tibble(a = factor("a"), b = 1L, c = 2.5)
  y <- tibble::tibble(a = 1L, b = "x", c = 3)
  for (op in c("union", "setdiff", "setequal")) {
    p332_same_error(list(x, y), p332_set_ops[[op]], info = op)
  }
})

# -----------------------------------------------------------------------------
# Unusual level sets: an NA level, a duplicated level
# -----------------------------------------------------------------------------

test_that("a factor with an NA level is labelled by its own levels", {
  skip_if_no_gpu()
  p332_same_error(list(na_level(), int_col()), p332_bind, info = "bind_rows")
  p332_same_error(list(na_level(), ordered_ab()), p332_bind, info = "bind_rows, ordered")
  p332_same_error(list(na_level(), int_col()), dplyr::union, info = "union")
  p332_same_error(list(ordered_ab(), na_level()), dplyr::intersect, info = "intersect, ordered")
  for (join in list(inner_join = dplyr::inner_join, left_join = dplyr::left_join,
                    semi_join = dplyr::semi_join)) {
    p332_same_error(list(na_level(), int_col()), function(x, y) join(x, y, by = "x"),
                    modes = c("eager", "lazy"), info = "join, integer")
    p332_same_error(list(ordered_ab(), na_level()), function(x, y) join(x, y, by = "x"),
                    modes = c("eager", "lazy"), info = "join, ordered")
  }
})

test_that("a malformed ordered factor with a duplicated level gets dplyr's error", {
  skip_if_no_gpu()
  p332_same_error(list(plain_ab(), dup_ordered()), p332_bind, info = "bind_rows, plain")
  p332_same_error(list(dup_ordered(), int_col()), p332_bind, info = "bind_rows, integer")
  p332_same_error(list(plain_ab(), dup_ordered()), dplyr::union, info = "union, plain")
  p332_same_error(list(dup_ordered(), int_col()), dplyr::setdiff, info = "setdiff, integer")
  for (join in list(inner_join = dplyr::inner_join, anti_join = dplyr::anti_join)) {
    p332_same_error(list(plain_ab(), dup_ordered()), function(x, y) join(x, y, by = "x"),
                    modes = c("eager", "lazy"), info = "join, plain")
    p332_same_error(list(dup_ordered(), int_col()), function(x, y) join(x, y, by = "x"),
                    modes = c("eager", "lazy"), info = "join, integer")
  }
})

# -----------------------------------------------------------------------------
# Joins: the factor labels were already dplyr's; keep them
# -----------------------------------------------------------------------------

test_that("joins label a plain factor next to an ordered key as dplyr does", {
  skip_if_no_gpu()
  for (join in list(dplyr::inner_join, dplyr::full_join, dplyr::anti_join)) {
    p332_same_error(list(plain_ab(), ordered_ab()), function(x, y) join(x, y, by = "x"),
                    modes = c("eager", "lazy"), info = "plain, ordered")
    p332_same_error(list(ordered_ab(), plain_ab()), function(x, y) join(x, y, by = "x"),
                    modes = c("eager", "lazy"), info = "ordered, plain")
  }
})

# -----------------------------------------------------------------------------
# The success path is unchanged
# -----------------------------------------------------------------------------

test_that("factors with different level sets still bind and combine natively", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.fallback = "error")
  x <- tibble::tibble(x = factor(c("a", "b", NA)), n = 1:3)
  y <- tibble::tibble(x = factor(c("c", "a")), n = 4:5)
  pipe_bind <- function(t) bind_rows(t, if (inherits(t, "tbl_gpu")) tbl_gpu(y, lazy = identical(t$exec_mode, "lazy")) else y)
  expect_same_as_dplyr(x, pipe_bind)
  expect_same_as_dplyr_lazy(x, pipe_bind)
  pipe_union <- function(t) dplyr::union(t, if (inherits(t, "tbl_gpu")) tbl_gpu(y, lazy = identical(t$exec_mode, "lazy")) else y)
  expect_same_as_dplyr(x, pipe_union)
  expect_same_as_dplyr_lazy(x, pipe_union)
  o <- tibble::tibble(x = factor(c("b", "a"), levels = c("b", "a"), ordered = TRUE), n = 1:2)
  pipe_ord <- function(t) bind_rows(t, if (inherits(t, "tbl_gpu")) tbl_gpu(o, lazy = identical(t$exec_mode, "lazy")) else o)
  expect_same_as_dplyr(o, pipe_ord)
  expect_same_as_dplyr_lazy(o, pipe_ord)
})

# -----------------------------------------------------------------------------
# Added after the first review: layout at a narrow console, the other set-op
# messages, the call the set-op error names, more zones
# -----------------------------------------------------------------------------

test_that("bind_rows() keeps vctrs' one-line message at a narrow console", {
  skip_if_no_gpu()
  # vctrs raises dplyr's error without cli formatting, so it never wraps;
  # testthat itself sets cli.condition_width = Inf, hence the options here
  withr::local_options(width = 40, cli.condition_width = 40)
  long <- tibble::tibble(customer_lifetime_value = factor(c("a", "b")))
  p332_same_error(list(long, tibble::tibble(customer_lifetime_value = 1:2)), p332_bind,
                  info = "long factor label")
  p <- tibble::tibble(x = as.POSIXct("2020-01-01 10:00:00", tz = "America/Argentina/Buenos_Aires"))
  p332_same_error(list(p, int_col()), p332_bind, info = "long zone")
  # the set operations raise through rlang/cli in dplyr too: same layout
  p332_same_error(list(long, tibble::tibble(customer_lifetime_value = 1:2)), dplyr::union,
                  info = "set operation at a narrow console")
})

test_that("the other set-operation messages are dplyr's", {
  skip_if_no_gpu()
  for (op in c("union", "union_all", "setdiff", "setequal")) {
    fn <- p332_set_ops[[op]]
    p332_same_error(list(tibble::tibble(a = 1L), tibble::tibble(a = 1L, b = 2L)), fn,
                    info = paste(op, "column count"))
    p332_same_error(list(tibble::tibble(a = 1L), tibble::tibble(b = 1L)), fn,
                    info = paste(op, "column names"))
    p332_same_error(list(tibble::tibble(a = 1L, c = 2L), tibble::tibble(b = 1L, c = 2L)), fn,
                    info = paste(op, "one name each side"))
  }
  want <- p332_catch(dplyr::union(tibble::tibble(a = 1L), 1:3))
  for (lazy in c(FALSE, TRUE)) {
    got <- p332_catch(dplyr::union(tbl_gpu(tibble::tibble(a = 1L), lazy = lazy), 1:3))
    expect_identical(conditionMessage(got), conditionMessage(want), info = paste("y not a data frame, lazy =", lazy))
  }
})

test_that("set-operation errors name the verb, as dplyr's do", {
  skip_if_no_gpu()
  x <- tibble::tibble(a = factor("a"))
  y <- tibble::tibble(a = 1L)
  calls <- list(
    union = function(x, y) dplyr::union(x, y),
    union_all = function(x, y) dplyr::union_all(x, y),
    intersect = function(x, y) dplyr::intersect(x, y),
    setdiff = function(x, y) dplyr::setdiff(x, y),
    symdiff = function(x, y) dplyr::symdiff(x, y),
    setequal = function(x, y) dplyr::setequal(x, y)
  )
  for (op in names(calls)) {
    want <- p332_catch(calls[[op]](x, y))
    for (lazy in c(FALSE, TRUE)) {
      got <- p332_catch(calls[[op]](tbl_gpu(x, lazy = lazy), tbl_gpu(y, lazy = lazy)))
      expect_identical(rlang::call_name(conditionCall(got)), rlang::call_name(conditionCall(want)),
                       info = paste(op, "lazy =", lazy))
    }
  }
})

test_that("datetime labels: local time, and the zone of the accumulated side", {
  skip_if_no_gpu()
  local_t <- tibble::tibble(x = as.POSIXct("2020-01-01 10:00:00", tz = ""))
  p332_same_error(list(local_t, int_col()), p332_bind, info = "local time, bind_rows")
  p332_same_error(list(local_t, int_col()), dplyr::union, info = "local time, union")
  ny <- tibble::tibble(x = as.POSIXct("2020-01-01 10:00:00", tz = "America/New_York"))
  utc <- tibble::tibble(x = as.POSIXct("2020-01-01 10:00:00", tz = "UTC"))
  p332_same_error(list(ny, utc, int_col()), p332_bind, info = "New York, UTC, integer")
  p332_same_error(list(local_t, ny, int_col()), p332_bind, info = "local, New York, integer")
})
