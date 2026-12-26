# #274, #363: the set operations treat a logical column that is all NA (vctrs'
# "unspecified", which dplyr's is_compatible() checks with vec_ptype2() on the
# columns themselves) as compatible with a character, factor, Date or POSIXct
# column, which gives the result its type. A logical column with a TRUE or FALSE,
# or with no rows, is still incompatible, with one bullet per such column.

p274s_na <- tibble::tibble(d = c(NA, NA), k = 1:2)
p274s_lgl <- tibble::tibble(d = c(NA, TRUE), k = 1:2)
p274s_lgl0 <- tibble::tibble(d = logical(), k = integer())
p274s_partners <- list(
  character = tibble::tibble(d = c("a", NA, "b"), k = c(1L, 2L, 3L)),
  Date = tibble::tibble(d = as.Date(c("2024-01-01", NA)), k = c(2L, 1L)),
  POSIXct = tibble::tibble(d = as.POSIXct(c("2024-01-01 10:00", NA), tz = "America/New_York"), k = 1:2),
  factor = tibble::tibble(d = factor(c("b", "a", NA)), k = c(1L, 1L, 2L)),
  ordered = tibble::tibble(d = factor(c("a", NA), levels = c("b", "a"), ordered = TRUE), k = 1:2)
)

p274s_verbs <- list(
  union = function(x, y) dplyr::union(x, y),
  union_all = function(x, y) dplyr::union_all(x, y),
  intersect = function(x, y) dplyr::intersect(x, y),
  setdiff = function(x, y) dplyr::setdiff(x, y),
  symdiff = function(x, y) dplyr::symdiff(x, y)
)

# verb(<the pipeline's table>, <y as the same kind of table>), eager and lazy,
# natively (a CPU fallback is an error).
p274s_same <- function(x, y, verb, info = NULL) {
  expect_dplyr_native(x, function(d) verb(d, table_like(d, y)), info = info)
}

p274s_catch <- function(expr) {
  tryCatch({
    force(expr)
    NULL
  }, error = identity)
}

# verb(x, y) raises dplyr's error at the call itself: the same message and first
# class, eager, lazy, and with `y` a plain data frame.
p274s_same_error <- function(x, y, verb, info = NULL) {
  want <- p274s_catch(verb(x, y))
  expect_s3_class(want, "error")
  if (is.null(want)) {
    return(invisible())
  }
  for (m in c("eager", "lazy", "mixed")) {
    lazy <- m != "eager"
    gx <- tbl_gpu(x, lazy = lazy)
    gy <- if (m == "mixed") y else tbl_gpu(y, lazy = lazy)
    lbl <- paste(c(info, m), collapse = " / ")
    got <- p274s_catch(verb(gx, gy))
    expect_true(inherits(got, "error"), info = paste(lbl, ": the GPU side does not error at the call"))
    if (!inherits(got, "error")) next
    expect_identical(conditionMessage(got), conditionMessage(want), info = lbl)
    expect_true(inherits(got, class(want)[[1]]), info = lbl)
  }
}

# --- an all-NA logical column takes its partner's type -------------------------

test_that("every set operation combines an all-NA column with a character, Date, POSIXct or factor one, in either order", {
  skip_if_no_gpu()
  for (vn in names(p274s_verbs)) {
    verb <- p274s_verbs[[vn]]
    for (pn in names(p274s_partners)) {
      partner <- p274s_partners[[pn]]
      p274s_same(partner, p274s_na, verb, info = paste(vn, pn, "vs NA"))
      p274s_same(p274s_na, partner, verb, info = paste(vn, "NA vs", pn))
    }
  }
})

test_that("a vctrs::unspecified() column works like an all-NA one, also with no rows", {
  skip_if_no_gpu()
  chr <- p274s_partners$character
  for (n in c(0L, 2L)) {
    u <- tibble::tibble(d = vctrs::unspecified(n), k = seq_len(n))
    for (vn in names(p274s_verbs)) {
      verb <- p274s_verbs[[vn]]
      p274s_same(chr, u, verb, info = sprintf("%s chr vs unspecified(%d)", vn, n))
      p274s_same(u, chr, verb, info = sprintf("%s unspecified(%d) vs chr", vn, n))
    }
  }
})

test_that("setequal() compares an all-NA column with a typed one", {
  skip_if_no_gpu()
  cases <- list(
    list(tibble::tibble(d = NA), tibble::tibble(d = NA_character_)),
    list(tibble::tibble(d = NA_character_), tibble::tibble(d = c(NA, NA))),
    list(p274s_partners$Date, p274s_na),
    list(p274s_na, p274s_partners$factor)
  )
  for (i in seq_along(cases)) {
    x <- cases[[i]][[1]]
    y <- cases[[i]][[2]]
    want <- dplyr::setequal(x, y)
    for (lazy in c(FALSE, TRUE)) {
      expect_identical(dplyr::setequal(tbl_gpu(x, lazy = lazy), tbl_gpu(y, lazy = lazy)), want,
                       info = paste("case", i, "lazy =", lazy))
    }
  }
})

test_that("factor levels, orderedness and the POSIXct zone come from the typed side", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    out <- collect(dplyr::union(tbl_gpu(p274s_na, lazy = lazy), tbl_gpu(p274s_partners$ordered, lazy = lazy)))
    expect_identical(levels(out$d), c("b", "a"))
    expect_true(is.ordered(out$d))
    tokyo <- tibble::tibble(d = as.POSIXct("2024-06-01 08:30", tz = "Asia/Tokyo"), k = 5L)
    out <- collect(dplyr::union_all(tbl_gpu(tokyo, lazy = lazy), tbl_gpu(p274s_na, lazy = lazy)))
    expect_identical(attr(out$d, "tzone"), "Asia/Tokyo")
  }
})

test_that("the column order of y may differ, and x's groups are kept", {
  skip_if_no_gpu()
  y_rev <- p274s_na[c("k", "d")]
  for (vn in names(p274s_verbs)) {
    verb <- p274s_verbs[[vn]]
    p274s_same(p274s_partners$character, y_rev, verb, info = paste(vn, "y reordered"))
    expect_dplyr_native(p274s_na, function(t) verb(group_by(t, d), table_like(t, p274s_partners$Date)),
                        info = paste(vn, "grouped on the all-NA column"))
    expect_dplyr_native(p274s_partners$factor, function(t) verb(group_by(t, k), table_like(t, p274s_na)),
                        info = paste(vn, "grouped x"))
  }
})

test_that("the values decide: a pending filter that leaves only NA rows makes the column compatible", {
  skip_if_no_gpu()
  df <- tibble::tibble(d = c(NA, TRUE, NA), k = 1:3)
  chr <- p274s_partners$character
  for (vn in names(p274s_verbs)) {
    verb <- p274s_verbs[[vn]]
    expect_dplyr_native(df, function(t) verb(filter(t, is.na(d)), table_like(t, chr)), info = vn)
    expect_dplyr_native(df, function(t) verb(table_like(t, chr), filter(t, k != 2L)), info = vn)
  }
})

test_that("y may be a plain data frame with an all-NA column", {
  skip_if_no_gpu()
  chr <- p274s_partners$character
  for (vn in names(p274s_verbs)) {
    verb <- p274s_verbs[[vn]]
    for (lazy in c(FALSE, TRUE)) {
      out <- collect(verb(tbl_gpu(chr, lazy = lazy), p274s_na))
      expect_identical(tibble::as_tibble(out), verb(chr, p274s_na), info = paste(vn, lazy))
    }
  }
})

# --- errors that stay ----------------------------------------------------------

test_that("a logical column with a TRUE or FALSE is still incompatible with those columns", {
  skip_if_no_gpu()
  for (vn in c(names(p274s_verbs), "setequal")) {
    verb <- p274s_verbs[[vn]] %||% function(x, y) dplyr::setequal(x, y)
    for (pn in names(p274s_partners)) {
      partner <- p274s_partners[[pn]]
      p274s_same_error(partner, p274s_lgl, verb, info = paste(vn, pn, "vs logical"))
      p274s_same_error(p274s_lgl, partner, verb, info = paste(vn, "logical vs", pn))
    }
  }
})

test_that("a logical column with no rows is still incompatible", {
  skip_if_no_gpu()
  for (vn in names(p274s_verbs)) {
    verb <- p274s_verbs[[vn]]
    p274s_same_error(p274s_lgl0, p274s_partners$character, verb, info = vn)
    p274s_same_error(p274s_partners$Date, p274s_lgl0, verb, info = vn)
  }
})

test_that("only the columns that stay incompatible are listed", {
  skip_if_no_gpu()
  x <- tibble::tibble(d = TRUE, e = NA, f = 1, g = NA)
  y <- tibble::tibble(d = "a", e = "b", f = "c", g = factor("z"))
  for (vn in names(p274s_verbs)) {
    p274s_same_error(x, y, p274s_verbs[[vn]], info = vn)
    p274s_same_error(y, x, p274s_verbs[[vn]], info = paste(vn, "swapped"))
  }
})

# --- no extra work when the types agree ----------------------------------------

test_that("a set operation whose column types already agree reads no null counts", {
  skip_if_no_gpu()
  local_mocked_bindings(gpu_null_counts = function(...) stop("gpu_null_counts() was called"),
                        .package = "cuplyr")
  chr <- p274s_partners$character
  for (vn in names(p274s_verbs)) {
    verb <- p274s_verbs[[vn]]
    for (lazy in c(FALSE, TRUE)) {
      expect_no_error(collect(verb(tbl_gpu(chr, lazy = lazy), tbl_gpu(chr, lazy = lazy))))
      # logical widens to a number without looking at the values
      expect_no_error(collect(verb(tbl_gpu(p274s_lgl, lazy = lazy),
                                   tbl_gpu(tibble::tibble(d = c(1.5, 2), k = 1:2), lazy = lazy))))
    }
  }
})

# --- when a lazy side is computed at the verb ----------------------------------

# The value of `expr` and the number of cuplyr_plan_break notices it signalled.
p274s_breaks <- function(expr) {
  n <- 0L
  value <- withCallingHandlers(expr, cuplyr_plan_break = function(c) n <<- n + 1L)
  list(value = value, n = n)
}

test_that("a lazy side is computed at the verb only when a plain logical column needs the all-NA check", {
  skip_if_no_gpu()
  chr <- p274s_partners$character
  lazy_side <- function(df) dplyr::filter(tbl_gpu(df, lazy = TRUE), k > 0L)
  for (vn in names(p274s_verbs)) {
    verb <- p274s_verbs[[vn]]
    # the types agree, or logical widens to a number: no plan break
    r <- p274s_breaks(verb(lazy_side(chr), lazy_side(chr)))
    expect_identical(r$n, 0L, info = paste(vn, "agreeing types"))
    r <- p274s_breaks(verb(lazy_side(p274s_lgl), lazy_side(tibble::tibble(d = c(1.5, 2), k = 1:2))))
    expect_identical(r$n, 0L, info = paste(vn, "logical vs double"))
    # a vctrs::unspecified() column is known to be all NA: no plan break
    u <- tibble::tibble(d = vctrs::unspecified(2), k = 1:2)
    r <- p274s_breaks(verb(lazy_side(u), tbl_gpu(chr, lazy = TRUE)))
    expect_identical(r$n, 0L, info = paste(vn, "unspecified() side"))
    expect_identical(tibble::as_tibble(collect(r$value)), verb(dplyr::filter(u, k > 0L), chr),
                     info = paste(vn, "unspecified() side"))
    # a plain all-NA logical column with pending steps: its side, once
    r <- p274s_breaks(verb(lazy_side(p274s_na), lazy_side(chr)))
    expect_identical(r$n, 1L, info = paste(vn, "all-NA x"))
    expect_identical(tibble::as_tibble(collect(r$value)), verb(p274s_na, chr), info = paste(vn, "all-NA x"))
  }
})

test_that("both sides can need the all-NA check at once, with y's columns in another order", {
  skip_if_no_gpu()
  x <- tibble::tibble(d = c(NA, NA), e = c("p", "q"), k = 1:2)
  y <- tibble::tibble(k = 2:3, e = c(NA, NA), d = as.Date(c("2024-01-01", NA)))
  for (vn in names(p274s_verbs)) {
    verb <- p274s_verbs[[vn]]
    expect_dplyr_native(x, function(t) verb(dplyr::filter(t, k > 0L), dplyr::filter(table_like(t, y), k > 0L)),
                        info = vn)
    expect_dplyr_native(y, function(t) verb(t, table_like(t, x)), info = paste(vn, "swapped"))
  }
  for (lazy in c(FALSE, TRUE)) {
    expect_identical(dplyr::setequal(tbl_gpu(x, lazy = lazy), tbl_gpu(y, lazy = lazy)), dplyr::setequal(x, y))
  }
})
