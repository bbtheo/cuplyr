# #274, #363: bind_rows() gives a logical column that is all NA (vctrs'
# "unspecified") the type of the same column in the other inputs: character,
# factor, Date or POSIXct. A `vctrs::unspecified()` column does the same, with or
# without rows. A logical column with a TRUE or FALSE in it, or with no rows, has
# no common type with those and raises dplyr's error. With `.id`, the error names
# the inputs as dplyr does.

p274b_na <- tibble::tibble(d = NA)
p274b_na2 <- tibble::tibble(d = c(NA, NA))
p274b_lgl <- tibble::tibble(d = c(NA, TRUE))
p274b_lgl0 <- tibble::tibble(d = logical())
p274b_chr <- tibble::tibble(d = c("a", NA))
p274b_date <- tibble::tibble(d = as.Date(c("2024-01-01", NA)))
p274b_ny <- tibble::tibble(d = as.POSIXct(c("2024-01-01 10:00", NA), tz = "America/New_York"))
p274b_fct <- tibble::tibble(d = factor(c("b", "a", NA)))
p274b_ord <- tibble::tibble(d = factor(c("a", "b"), levels = c("b", "a"), ordered = TRUE))
p274b_i64 <- tibble::tibble(d = bit64::as.integer64(c(1, NA)))

p274b_partners <- list(
  character = p274b_chr, Date = p274b_date, POSIXct = p274b_ny,
  factor = p274b_fct, ordered = p274b_ord
)

# bind_rows(<the pipeline's table>, <others as the same kind of table>), eager and
# lazy, natively (a CPU fallback is an error).
p274b_same <- function(first, others, info = NULL) {
  expect_dplyr_native(first, function(d) {
    rlang::inject(bind_rows(d, !!!lapply(others, function(o) table_like(d, o))))
  }, info = info)
}

# A data frame, or each data frame of a list of them, as a tbl_gpu.
p274b_upload <- function(x, lazy) {
  if (is.data.frame(x)) tbl_gpu(x, lazy = lazy) else lapply(x, p274b_upload, lazy = lazy)
}

p274b_catch <- function(expr) {
  tryCatch({
    force(expr)
    NULL
  }, error = identity)
}

# do.call(fn, tables) raises dplyr's error at the call itself (not only when the
# result is collected): the same message and first class, eager, lazy, and with
# the later inputs as plain data frames.
p274b_same_error <- function(tables, fn = function(...) bind_rows(...),
                             modes = c("eager", "lazy", "mixed"), info = NULL) {
  want <- p274b_catch(do.call(fn, tables))
  expect_s3_class(want, "error")
  if (is.null(want)) {
    return(invisible())
  }
  for (m in modes) {
    inputs <- tables
    for (k in seq_along(inputs)) {
      if (k > 1L && m == "mixed") next
      inputs[[k]] <- p274b_upload(inputs[[k]], lazy = m != "eager")
    }
    lbl <- paste(c(info, m), collapse = " / ")
    got <- p274b_catch(do.call(fn, inputs))
    expect_true(inherits(got, "error"), info = paste(lbl, ": the GPU side does not error at the call"))
    if (!inherits(got, "error")) next
    expect_identical(conditionMessage(got), conditionMessage(want), info = lbl)
    expect_true(inherits(got, class(want)[[1]]),
                info = sprintf("%s: class %s, got %s", lbl, class(want)[[1]],
                               paste(class(got), collapse = "/")))
  }
}

# --- an all-NA logical column takes its partner's type -------------------------

test_that("an all-NA logical column binds a character, Date, POSIXct or factor column, in either order", {
  skip_if_no_gpu()
  for (nm in names(p274b_partners)) {
    partner <- p274b_partners[[nm]]
    p274b_same(partner, list(p274b_na), info = paste(nm, "then NA"))
    p274b_same(p274b_na, list(partner), info = paste("NA then", nm))
    p274b_same(p274b_na2, list(partner), info = paste("two NA rows then", nm))
  }
})

test_that("a vctrs::unspecified() column binds like an all-NA one, with or without rows", {
  skip_if_no_gpu()
  for (n in c(0L, 2L)) {
    u <- tibble::tibble(d = vctrs::unspecified(n))
    for (nm in names(p274b_partners)) {
      partner <- p274b_partners[[nm]]
      p274b_same(partner, list(u), info = sprintf("%s then unspecified(%d)", nm, n))
      p274b_same(u, list(partner), info = sprintf("unspecified(%d) then %s", n, nm))
    }
  }
})

test_that("an all-NA column still widens to a number (integer, double, integer64)", {
  skip_if_no_gpu()
  p274b_same(p274b_na, list(tibble::tibble(d = 1:2)))
  p274b_same(tibble::tibble(d = c(1.5, NA)), list(p274b_na))
  p274b_same(p274b_i64, list(p274b_na))
  p274b_same(p274b_na, list(p274b_i64))
})

test_that("more than two inputs: several all-NA pieces before, between and after the typed ones", {
  skip_if_no_gpu()
  p274b_same(p274b_na, list(p274b_na2, p274b_date))
  p274b_same(p274b_na, list(p274b_na, p274b_date, p274b_na))
  p274b_same(p274b_fct, list(p274b_na, tibble::tibble(d = factor("c", levels = c("c", "z")))))
  p274b_same(p274b_chr, list(p274b_na, p274b_fct))
  p274b_same(p274b_na, list(p274b_fct, p274b_chr))
  # a numeric piece settles the type before the NA ones
  p274b_same(p274b_na, list(tibble::tibble(d = 1L), p274b_na2))
})

test_that("only all-NA pieces stay logical, unspecified() ones included", {
  skip_if_no_gpu()
  p274b_same(p274b_na, list(p274b_na2))
  p274b_same(tibble::tibble(d = vctrs::unspecified(1)), list(tibble::tibble(d = vctrs::unspecified(2))))
  p274b_same(tibble::tibble(d = vctrs::unspecified(1)), list(p274b_na))
})

test_that("POSIXct keeps its zone, factors keep their levels and orderedness", {
  skip_if_no_gpu()
  tokyo <- tibble::tibble(d = as.POSIXct("2024-06-01 08:30", tz = "Asia/Tokyo"))
  p274b_same(p274b_na, list(tokyo))
  p274b_same(tokyo, list(p274b_na2))
  out <- collect(bind_rows(tbl_gpu(p274b_na, lazy = FALSE), tbl_gpu(p274b_ord, lazy = FALSE)))
  expect_identical(levels(out$d), c("b", "a"))
  expect_true(is.ordered(out$d))
  expect_identical(attr(collect(bind_rows(tbl_gpu(tokyo), tbl_gpu(p274b_na)))$d, "tzone"), "Asia/Tokyo")
})

test_that("the other columns, a missing column and the column order are unaffected", {
  skip_if_no_gpu()
  a <- tibble::tibble(k = 1:2, d = as.Date(c("2024-01-01", "2024-02-01")), s = c("x", "y"))
  b <- tibble::tibble(d = c(NA, NA), k = 3:4)
  c <- tibble::tibble(s = NA, z = 0.5)
  p274b_same(a, list(b, c))
  p274b_same(b, list(c, a))
})

test_that("grouped inputs: the first input's groups are kept, also on the all-NA column", {
  skip_if_no_gpu()
  na_k <- tibble::tibble(d = c(NA, NA), k = 1:2)
  date_k <- tibble::tibble(d = as.Date("2024-01-01"), k = 3L)
  expect_dplyr_native(na_k, function(t) bind_rows(group_by(t, d), table_like(t, date_k)))
  expect_dplyr_native(date_k, function(t) bind_rows(group_by(t, k), table_like(t, na_k)))
})

test_that("the values decide: a lazy piece whose pending filter leaves only NA rows binds", {
  skip_if_no_gpu()
  df <- tibble::tibble(d = c(NA, TRUE, NA), k = 1:3)
  chr_k <- tibble::tibble(d = "a", k = 9L)
  expect_dplyr_native(df, function(t) bind_rows(filter(t, is.na(d)), table_like(t, chr_k)))
  expect_dplyr_native(df, function(t) bind_rows(table_like(t, chr_k), filter(t, k != 2L)))
})

test_that("a data frame input with an all-NA column binds to a tbl_gpu", {
  skip_if_no_gpu()
  for (lazy in c(FALSE, TRUE)) {
    out <- collect(bind_rows(tbl_gpu(p274b_date, lazy = lazy), p274b_na))
    expect_identical(tibble::as_tibble(out), dplyr::bind_rows(p274b_date, p274b_na))
    out <- collect(bind_rows(tbl_gpu(p274b_na, lazy = lazy), p274b_fct))
    expect_identical(tibble::as_tibble(out), dplyr::bind_rows(p274b_na, p274b_fct))
  }
})

test_that("with .id, an all-NA piece binds and the id column is dplyr's", {
  skip_if_no_gpu()
  expect_dplyr_native(p274b_date, function(t) bind_rows(a = t, b = table_like(t, p274b_na), .id = "id"))
  expect_dplyr_native(p274b_na, function(t) bind_rows(list(t, table_like(t, p274b_fct)), .id = "src"))
})

# --- errors that stay ----------------------------------------------------------

test_that("a logical column with a TRUE or FALSE still has no common type with those columns", {
  skip_if_no_gpu()
  for (nm in names(p274b_partners)) {
    partner <- p274b_partners[[nm]]
    p274b_same_error(list(partner, p274b_lgl), info = paste(nm, "then logical"))
    p274b_same_error(list(p274b_lgl, partner), info = paste("logical then", nm))
  }
  p274b_same_error(list(p274b_chr, tibble::tibble(d = FALSE)))
})

test_that("a logical column with no rows is not unspecified", {
  skip_if_no_gpu()
  p274b_same_error(list(p274b_lgl0, p274b_chr))
  p274b_same_error(list(p274b_chr, p274b_lgl0))
  p274b_same_error(list(p274b_date, p274b_lgl0))
})

test_that("the error names the pieces as vctrs accumulates them", {
  skip_if_no_gpu()
  # an all-NA piece between: the logical one is the third input
  p274b_same_error(list(p274b_chr, p274b_na, tibble::tibble(d = TRUE)))
  # an all-NA piece and a TRUE one before: the accumulated type is logical
  p274b_same_error(list(p274b_na, tibble::tibble(d = TRUE), p274b_chr))
  p274b_same_error(list(tibble::tibble(d = TRUE), p274b_na, p274b_fct))
  # an all-NA piece, then a number, then a character: double vs character
  p274b_same_error(list(p274b_na, tibble::tibble(d = 1), p274b_chr))
  # a factor next to a logical with values, after an all-NA piece
  p274b_same_error(list(p274b_na, p274b_fct, p274b_lgl))
})

test_that("with .id, the incompatible-type error names the inputs as dplyr does", {
  skip_if_no_gpu()
  with_id <- function(...) bind_rows(..., .id = "id")
  chr <- tibble::tibble(d = "a")
  lgl <- tibble::tibble(d = TRUE)
  # named inputs
  p274b_same_error(list(a = chr, b = lgl), with_id, info = "named")
  # unnamed inputs: their positions, without dots
  p274b_same_error(list(chr, lgl), with_id, info = "unnamed")
  # partly named: the unnamed ones by position
  p274b_same_error(list(a = chr, tibble::tibble(d = 1), lgl), with_id, info = "partly named")
  # the first label is the first input's, even when it lacks the column
  p274b_same_error(list(a = tibble::tibble(z = 1), b = chr, c = lgl), with_id,
                   info = "first input lacks the column")
  # an all-NA first piece: the accumulated type is the second's
  p274b_same_error(list(a = tibble::tibble(d = NA), b = chr, c = lgl), with_id,
                   info = "all-NA first piece")
  # a list of named tables
  p274b_same_error(list(list(a = chr, b = lgl)), with_id, modes = c("eager", "lazy"),
                   info = "a named list")
  # without .id, named inputs are still ..1, ..2
  p274b_same_error(list(a = chr, b = lgl), info = "named, no .id")
})

# --- no extra work when the types agree ----------------------------------------

test_that("a bind whose column types already agree reads no null counts", {
  skip_if_no_gpu()
  local_mocked_bindings(gpu_null_counts = function(...) stop("gpu_null_counts() was called"),
                        .package = "cuplyr")
  for (lazy in c(FALSE, TRUE)) {
    expect_no_error(collect(bind_rows(tbl_gpu(p274b_chr, lazy = lazy), tbl_gpu(p274b_chr, lazy = lazy))))
    # logical widens to a number without looking at the values
    expect_no_error(collect(bind_rows(tbl_gpu(p274b_lgl, lazy = lazy),
                                      tbl_gpu(tibble::tibble(d = 1:2), lazy = lazy))))
    expect_no_error(collect(bind_rows(tbl_gpu(p274b_fct, lazy = lazy),
                                      tbl_gpu(tibble::tibble(d = factor("q")), lazy = lazy))))
  }
})

test_that("a zero-column input between an all-NA piece and its partner, with .id", {
  skip_if_no_gpu()
  zero <- tibble::tibble(.rows = 2)
  expect_dplyr_native(p274b_na, function(t) {
    bind_rows(a = t, b = table_like(t, zero), c = table_like(t, p274b_date), .id = "id")
  })
  expect_dplyr_native(p274b_fct, function(t) {
    bind_rows(t, table_like(t, zero), table_like(t, p274b_na2), .id = "id")
  })
})
