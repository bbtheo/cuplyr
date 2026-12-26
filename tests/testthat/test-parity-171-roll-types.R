# #171: roll_min() and roll_max() return the input's type wherever they run: on the GPU,
# in the R function (a plain vector, dplyr on a data frame) and on the CPU route of a
# tbl_gpu mutate(). data.table's frollmin()/frollmax() return data.table's own type (a
# double) on the GPU as on the CPU. On the GPU frollmin()/frollmax() read NaN as missing,
# where data.table keeps it (documented in ?roll).
#
# expect_same_as_dplyr() compares column types exactly, so every oracle call below checks
# the type too.

p171_df <- function() {
  tibble::tibble(
    g = c(1L, 1L, 1L, 2L, 2L, 2L, 2L),
    i = c(3L, 1L, NA, 4L, 1L, 5L, 9L),
    x = c(3.5, 1, NA, 4, -1, 5, 9),
    l = c(TRUE, FALSE, NA, TRUE, TRUE, FALSE, TRUE),
    dte = as.Date("2020-01-01") + c(3, 1, NA, 4, 1, 5, 9),
    t = as.POSIXct("2020-01-01 12:00:00", tz = "America/New_York") + c(3, 1, NA, 4, 1, 5, 9) * 3600
  )
}

# eager (no CPU fallback allowed) and lazy
p171_native <- function(df, pipeline, ...) {
  withr::with_options(list(cuplyr.fallback = "error"), expect_same_as_dplyr(df, pipeline, ...))
  expect_same_as_dplyr_lazy(df, pipeline, ...)
}

# --- the R function -----------------------------------------------------------

test_that("#171: roll_min()/roll_max() on a plain vector keep the input's type", {
  i <- c(3L, 1L, NA, 4L, 2L)
  expect_identical(roll_min(i, 2), c(NA, 1L, NA, NA, 2L))
  expect_identical(roll_max(i, 2, na.rm = TRUE), c(NA, 3L, 1L, 4L, 4L))

  l <- c(TRUE, FALSE, NA, TRUE, TRUE)
  expect_identical(roll_min(l, 2), c(NA, FALSE, NA, NA, TRUE))
  expect_identical(roll_max(l, 2, na.rm = TRUE), c(NA, TRUE, FALSE, TRUE, TRUE))

  d <- c(3.5, 1, NA, 4, 2)
  expect_identical(roll_min(d, 2), c(NA, 1, NA, NA, 2))

  dte <- as.Date("2020-01-01") + c(3, 1, NA, 4, 2)
  expect_identical(roll_min(dte, 2), as.Date(c(NA, "2020-01-02", NA, NA, "2020-01-03")))
  expect_identical(roll_max(dte, 2, na.rm = TRUE),
                   as.Date(c(NA, "2020-01-04", "2020-01-02", "2020-01-05", "2020-01-05")))

  for (tz in c("UTC", "", "America/New_York")) {
    t <- as.POSIXct("2020-01-01 00:00:00", tz = tz) + c(3, 1, NA, 4, 2)
    got <- roll_max(t, 2)
    expect_s3_class(got, "POSIXct")
    # an absent zone comes back as "", as on the GPU and in grouped dplyr
    expect_identical(attr(got, "tzone"), attr(t, "tzone") %||% "", info = tz)
    expect_identical(as.numeric(got), as.numeric(t)[c(NA, 1L, NA, NA, 4L)], info = tz)
  }
})

test_that("#171: roll_min()/roll_max() give a typed NA or empty vector at the edges", {
  expect_identical(roll_min(integer(), 2), integer())
  expect_identical(roll_max(logical(), 1), logical())
  expect_identical(roll_min(as.Date(character()), 3), as.Date(character()))
  # a window longer than the data
  expect_identical(roll_max(1:3, 5), rep(NA_integer_, 3))
  expect_identical(roll_min(c(TRUE, FALSE), 3, na.rm = TRUE), c(NA, NA))
  expect_identical(roll_min(as.Date("2020-01-01") + 0:1, 4), as.Date(c(NA, NA)))
  # all-NA windows under na.rm = TRUE
  expect_identical(roll_min(c(NA, NA, NA, 2L), 2, na.rm = TRUE), c(NA, NA, NA, 2L))
  t <- as.POSIXct(c(NA, NA, NA), tz = "UTC")
  got <- roll_max(t, 2, na.rm = TRUE)
  expect_identical(got, as.POSIXct(c(NA, NA, NA), tz = "UTC"))
})

test_that("#171: roll_min()/roll_max() of an integer64 are an exact integer64", {
  skip_if_not_installed("bit64")
  x <- bit64::as.integer64(c("9007199254740993", "9007199254740995", NA, "9007199254740997"))
  got <- roll_max(x, 2)
  expect_s3_class(got, "integer64")
  expect_identical(as.character(got), c(NA, "9007199254740995", NA, NA))
  got <- roll_min(x, 2, na.rm = TRUE)
  expect_identical(as.character(got), c(NA, "9007199254740993", "9007199254740995", "9007199254740997"))
})

test_that("#171: the other roll_*() stay doubles, and NaN still reads as missing", {
  expect_type(roll_sum(1:4, 2), "double")
  expect_type(roll_mean(c(TRUE, FALSE, TRUE), 2), "double")
  expect_type(roll_sd(1:4, 2), "double")
  expect_identical(roll_min(c(3, NaN, 4, 1), 2), c(NA, NA, NA, 1))
  expect_identical(roll_max(c(3, NaN, 4, 1), 2, na.rm = TRUE), c(NA, 3, 4, 4))
})

# --- tbl_gpu: the GPU, against dplyr on a data frame ------------------------------

test_that("#171: roll_min()/roll_max() on the GPU have the type dplyr gives, eager and lazy", {
  skip_if_no_gpu()
  df <- p171_df()
  p171_native(df, function(d) {
    mutate(d, a = roll_min(i, 2), b = roll_max(l, 2), c = roll_min(dte, 3),
           e = roll_max(t, 2), f = roll_min(x, 2))
  })
  p171_native(df, function(d) {
    mutate(d, a = roll_max(i, 2, na.rm = TRUE), b = roll_min(l, 3, na.rm = TRUE),
           c = roll_max(dte, 2, na.rm = TRUE), e = roll_min(t, 3, na.rm = TRUE))
  })
})

test_that("#171: grouped, with .by, and through across()", {
  skip_if_no_gpu()
  df <- p171_df()
  p171_native(df, function(d) mutate(group_by(d, g), a = roll_min(i, 2), b = roll_max(dte, 2)))
  p171_native(df, function(d) mutate(d, a = roll_max(t, 2, na.rm = TRUE), b = roll_min(l, 2), .by = g))
  p171_native(df, function(d) mutate(d, across(c(i, l, dte, t), ~ roll_max(.x, 2))))
  p171_native(df, function(d) {
    mutate(d, across(c(i, l, dte, t), list(lo = ~ roll_min(.x, 2, na.rm = TRUE))), .by = g)
  })
  # a type-based selection after the result sees the input's type
  p171_native(df, function(d) mutate(d, r = roll_max(i, 2), across(where(is.integer), ~ .x + 1L)))
})

test_that("#171: 0 rows, a window longer than the data, and all-NA windows", {
  skip_if_no_gpu()
  df <- p171_df()
  p171_native(df[0, ], function(d) mutate(d, a = roll_min(i, 2), b = roll_max(l, 2),
                                         c = roll_min(dte, 2), e = roll_max(t, 2)))
  p171_native(df, function(d) mutate(d, a = roll_min(i, 20), b = roll_max(l, 8),
                                     c = roll_min(dte, 9), e = roll_max(t, 10)))
  na_df <- tibble::tibble(
    i = c(NA, NA, NA, 2L, 3L),
    l = c(NA, NA, NA, TRUE, FALSE),
    dte = as.Date(c(NA, NA, NA, "2020-01-01", "2020-01-02"))
  )
  p171_native(na_df, function(d) {
    mutate(d, a = roll_min(i, 2, na.rm = TRUE), b = roll_max(l, 2, na.rm = TRUE),
           c = roll_min(dte, 2, na.rm = TRUE))
  })
})

# --- tbl_gpu: the CPU route of a mutate() ------------------------------------------

test_that("#171: the type doesn't change when the mutate() runs on the CPU", {
  skip_if_no_gpu()
  df <- p171_df()
  # an R function of the user's sends the whole mutate() to the CPU
  ident <- function(v) v
  for (mode in c("eager", "lazy")) {
    lazy <- identical(mode, "lazy")
    gpu <- withr::with_options(list(cuplyr.fallback = "silent"), {
      tbl_gpu(df, lazy = lazy) |>
        mutate(a = roll_min(i, 2), b = roll_max(l, 2), c = roll_min(dte, 2),
               e = roll_max(t, 2), z = ident(x)) |>
        collect()
    })
    native <- tbl_gpu(df, lazy = lazy) |>
      mutate(a = roll_min(i, 2), b = roll_max(l, 2), c = roll_min(dte, 2), e = roll_max(t, 2)) |>
      collect()
    for (col in c("a", "b", "c", "e")) {
      expect_identical(gpu[[col]], native[[col]], info = paste(mode, col))
    }
  }
})

# --- data.table's frollmin()/frollmax() ----------------------------------------------

test_that("#171: frollmin()/frollmax() on the GPU are doubles, as data.table gives", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  df <- p171_df()
  pipe <- function(d) {
    mutate(d, a = data.table::frollmin(i, 2), b = data.table::frollmax(l, 2),
           c = data.table::frollmax(x, 2), e = data.table::frollmin(i, 3, na.rm = TRUE),
           f = data.table::frollmax(l, 2, na.rm = TRUE))
  }
  p171_native(df, pipe)
  p171_native(df, function(d) mutate(group_by(d, g), a = data.table::frollmax(i, 2)))
  # data.table returns a 0-length input as it is (an integer(0) here) and a double for any
  # other length; a plan can't know the row count, so only the 0-row type differs
  p171_native(df[0, ], function(d) mutate(d, a = data.table::frollmin(i, 2)),
              ignore_col_types = "data.table::frollmin() returns a 0-length input unchanged")
  # dates and date-times give data.table's day and second counts; the GPU may send them to
  # the CPU, so only the result is pinned here
  expect_same_as_dplyr(df, function(d) {
    mutate(d, a = data.table::frollmin(dte, 2), b = data.table::frollmax(t, 2, na.rm = TRUE))
  })
  expect_same_as_dplyr_lazy(df, function(d) {
    mutate(d, a = data.table::frollmax(dte, 2), b = data.table::frollmin(t, 2))
  })
})

test_that("#171: frollmin()/frollmax() on the GPU read NaN as missing (documented)", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  df <- tibble::tibble(x = c(3, NaN, 4, NA, 5, 9))
  withr::local_options(cuplyr.fallback = "error")
  got <- tbl_gpu(df) |>
    mutate(a = data.table::frollmin(x, 2), b = data.table::frollmax(x, 2, na.rm = TRUE)) |>
    collect()
  expect_identical(got$a, c(NA, NA, NA, NA, NA, 5))
  expect_identical(got$b, c(NA, 3, 4, 4, 5, 9))
  # the values agree with data.table's; only NaN vs NA differs
  expect_same_as_dplyr(df, function(d) mutate(d, a = data.table::frollmin(x, 2)),
                       ignore_nan = "documented (?roll): frollmin()/frollmax() read NaN as NA on the GPU")
})

test_that("#171: ?roll documents the result types and the NaN rule", {
  root <- cuplyr_source_root()
  skip_if(is.null(root), "not run from the package source tree")
  path <- file.path(root, "man", "roll.Rd")
  txt <- paste(readLines(path), collapse = " ")
  txt <- gsub("\\s+", " ", txt)
  # no more "types differ" paragraph
  expect_false(grepl("keep that type on the GPU", txt, fixed = TRUE))
  expect_true(grepl("frollmin", txt, fixed = TRUE))
  expect_true(grepl("NaN", txt, fixed = TRUE))
})

# --- added after the first review ------------------------------------------------------

test_that("#171: an integer64 column keeps its type through a tbl_gpu mutate()", {
  skip_if_no_gpu()
  skip_if_not_installed("bit64")
  df <- tibble::tibble(
    g = c(1L, 1L, 1L, 2L, 2L, 2L),
    v = bit64::as.integer64(c("9007199254740993", "-5", NA, "9007199254740995", "-9007199254740997", "7"))
  )
  for (lazy in c(FALSE, TRUE)) {
    got <- withr::with_options(list(cuplyr.fallback = "silent"), {
      tbl_gpu(df, lazy = lazy) |>
        mutate(a = roll_max(v, 2), b = roll_min(v, 2, na.rm = TRUE), .by = g) |>
        collect()
    })
    want <- mutate(df, a = roll_max(v, 2), b = roll_min(v, 2, na.rm = TRUE), .by = g)
    expect_s3_class(got$a, "integer64")
    expect_identical(as.character(got$a), c(NA, "9007199254740993", NA, NA, "9007199254740995", "7"))
    expect_identical(as.character(got$b), c(NA, "-5", "-5", NA, "-9007199254740997", "-9007199254740997"))
    expect_identical(as.character(got$a), as.character(want$a))
    expect_identical(as.character(got$b), as.character(want$b))
  }
})

test_that("#171: a date-time without a tzone attribute gives the same zone everywhere", {
  t0 <- .POSIXct(c(0, 3600, NA, 7200, 10800))
  expect_identical(attr(roll_max(t0, 2), "tzone"), "")
  expect_identical(attr(roll_min(t0[0], 2), "tzone"), "")
  skip_if_no_gpu()
  df <- tibble::tibble(g = c(1L, 1L, 2L, 2L, 2L), t = t0)
  p171_native(df, function(d) mutate(d, r = roll_max(t, 2)))
  p171_native(df, function(d) mutate(d, r = roll_min(t, 2, na.rm = TRUE), .by = g))
  ident <- function(v) v
  cpu <- withr::with_options(list(cuplyr.fallback = "silent"), {
    collect(mutate(tbl_gpu(df), r = roll_max(t, 2), z = ident(g)))
  })
  gpu <- collect(mutate(tbl_gpu(df), r = roll_max(t, 2)))
  expect_identical(cpu$r, gpu$r)
})

test_that("#171: frollmin()/frollmax() with na.rm = TRUE give data.table's Inf for an all-NA window", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  df <- tibble::tibble(
    g = c(1L, 1L, 1L, 1L, 1L, 2L, 2L, 2L),
    x = c(NA, NA, 1, NA, NA, NA, NA, 2.5),
    i = c(NA, NA, 1L, NA, NA, NA, NA, 3L),
    l = c(NA, NA, TRUE, NA, NA, NA, NA, FALSE)
  )
  pipe <- function(d) {
    mutate(d, a = data.table::frollmax(x, 2, na.rm = TRUE), b = data.table::frollmin(i, 2, na.rm = TRUE),
           e = data.table::frollmax(l, 2, na.rm = TRUE), f = data.table::frollmin(x, 3, na.rm = TRUE))
  }
  p171_native(df, pipe)
  p171_native(df, function(d) pipe(group_by(d, g)))
  # without na.rm an NA window stays NA; a window longer than the data stays NA
  p171_native(df, function(d) {
    mutate(d, a = data.table::frollmax(x, 2), b = data.table::frollmin(i, 20, na.rm = TRUE))
  })
  p171_native(df, function(d) filter(d, data.table::frollmax(x, 2, na.rm = TRUE) < 0))
  # cuplyr's own roll_min()/roll_max() keep NA for an all-NA window
  p171_native(df, function(d) mutate(d, a = roll_max(x, 2, na.rm = TRUE), b = roll_min(i, 2, na.rm = TRUE)))
})

test_that("#171: frollmin()/frollmax() with na.rm = TRUE under order_by(), across() and on 0 rows", {
  skip_if_no_gpu()
  skip_if_not_installed("data.table")
  df <- tibble::tibble(
    g = c(1L, 1L, 1L, 1L, 2L, 2L, 2L),
    o = c(4L, 2L, 3L, 1L, 3L, 1L, 2L),
    x = c(NA, 1, NA, NA, NA, NA, 2.5),
    i = c(NA, NA, 1L, NA, NA, 3L, NA)
  )
  p171_native(df, function(d) {
    mutate(d, a = dplyr::order_by(o, data.table::frollmax(x, 2, na.rm = TRUE)))
  })
  p171_native(df, function(d) {
    mutate(d, a = dplyr::order_by(dplyr::desc(o), data.table::frollmin(i, 2, na.rm = TRUE)), .by = g)
  })
  p171_native(df, function(d) {
    mutate(d, across(c(x, i), ~ data.table::frollmax(.x, 2, na.rm = TRUE), .names = "{.col}_hi"))
  })
  p171_native(df[0, ], function(d) mutate(d, a = data.table::frollmax(x, 2, na.rm = TRUE)))
})
