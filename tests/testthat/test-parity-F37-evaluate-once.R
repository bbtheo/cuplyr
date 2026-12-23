# A mutate()/transmute() dot that reads no column is evaluated as often as in
# dplyr (once), whatever its value: a fractional Date, a factor, a vector, NULL.
#
# A fractional Date (as.Date(19723.5)) can't be a TIMESTAMP_DAYS value. cuplyr
# stores the floored day with one `cuplyr_warning_fractional_date`: natively when
# nothing else in the call reads the value, or through the CPU route when a later
# dot does (`zz = as.numeric(dd)`), which must see the fraction and so gets the
# value already computed. A later across()/if_any() counts as a reader. On the
# CPU route dplyr resolves across() against the columns earlier dots made.

f37e_df <- function() tibble::tibble(x = 1:3, k = c(7L, 8L, 9L), g = c(1L, 1L, 2L))

f37e_floor <- function(v) as.Date(floor(unclass(v)))

# Calls of the functions f37e_counted() makes, since the last f37e_run()
f37e_calls <- new.env(parent = emptyenv())

# A function of no argument that counts its calls and returns `value`, or
# `value(<calls so far>)`.
f37e_counted <- function(value) {
  function() {
    f37e_calls$n <- f37e_calls$n + 1
    if (is.function(value)) value(f37e_calls$n) else value
  }
}

f37e_run <- function(tbl, pipeline) {
  f37e_calls$n <- 0
  set.seed(1)
  warned <- list()
  res <- withCallingHandlers(
    collect(pipeline(tbl)),
    warning = function(w) {
      warned[[length(warned) + 1L]] <<- w
      invokeRestart("muffleWarning")
    }
  )
  list(res = tibble::as_tibble(dplyr::ungroup(res)), groups = dplyr::group_vars(res),
       calls = f37e_calls$n, next_draw = runif(1), warned = warned)
}

# `pipeline` with dplyr and with cuplyr, eager and lazy: the same result (Dates
# floored), the same number of counted calls and of RNG draws. With `warns =
# TRUE` cuplyr gives one warning, the fractional-Date one, whose text has the
# string `columns`; otherwise none. Returns dplyr's run, before flooring.
f37e_check <- function(df, pipeline, warns = TRUE, columns = NULL) {
  dplyr_run <- f37e_run(df, pipeline)
  want <- dplyr_run$res
  for (nm in names(want)) {
    if (inherits(want[[nm]], "Date")) want[[nm]] <- f37e_floor(want[[nm]])
  }
  for (lazy in c(FALSE, TRUE)) {
    info <- paste0("lazy = ", lazy, ": ", deparse1(body(pipeline)))
    got <- f37e_run(tbl_gpu(df, lazy = lazy), pipeline)
    expect_equal(got$res, want, info = info)
    expect_identical(got$groups, dplyr_run$groups, info = info)
    expect_equal(got$calls, dplyr_run$calls, info = info)
    expect_equal(got$next_draw, dplyr_run$next_draw, info = info)
    expect_length(got$warned, if (warns) 1L else 0L)
    for (w in got$warned) {
      expect_s3_class(w, "cuplyr_warning_fractional_date")
      if (!is.null(columns)) expect_match(conditionMessage(w), columns, fixed = TRUE, info = info)
    }
  }
  invisible(dplyr_run)
}

# dplyr's own mutate() error, message included: it names the user's
# expression, not a deparsed value
f37e_same_error <- function(df, pipeline) oracle_same_error(df, pipeline, class = "dplyr:::mutate_error")

# --- one constant --------------------------------------------------------------

test_that("a column-free fractional-Date dot draws RNG once", {
  skip_if_no_gpu()
  f37e_check(f37e_df(), function(t) dplyr::mutate(t, y = as.Date(19723 + runif(1) * 10)))
  f37e_check(f37e_df(), function(t) dplyr::transmute(t, y = as.Date(19723 + runif(1) * 10)))
})

test_that("a side-effecting fractional-Date dot runs once", {
  skip_if_no_gpu()
  f <- f37e_counted(as.Date(19723.5))
  run <- f37e_check(f37e_df(), function(t) dplyr::mutate(t, y = f()))
  expect_equal(run$calls, 1)
  f37e_check(f37e_df(), function(t) dplyr::transmute(t, y = f()))
  # below 1970 the floor goes away from zero, like the upload's
  f <- f37e_counted(as.Date(-0.5))
  f37e_check(f37e_df(), function(t) dplyr::transmute(t, y = f()))
})

test_that("later dots see the fractional value of an evaluated-once dot", {
  skip_if_no_gpu()
  f <- f37e_counted(as.Date(19723.5))
  f37e_check(f37e_df(), function(t) dplyr::mutate(t, y = f(), z = as.numeric(y), w = x + 1L))
  # .keep/.before still behave like dplyr
  f37e_check(f37e_df(), function(t) dplyr::mutate(t, y = f(), .keep = "none", .before = 1))
})

test_that("a column-free factor-valued dot runs once", {
  skip_if_no_gpu()
  f <- f37e_counted(factor("b", levels = c("a", "b")))
  f37e_check(f37e_df(), function(t) dplyr::mutate(t, h = f()), warns = FALSE)
  f37e_check(f37e_df(), function(t) dplyr::transmute(t, h = f()), warns = FALSE)
})

test_that("whole-day Date constants and grouped constants are unchanged", {
  skip_if_no_gpu()
  f <- f37e_counted(as.Date("2024-01-05"))
  f37e_check(f37e_df(), function(t) dplyr::mutate(t, y = f(), z = y + 1L), warns = FALSE)
  # grouped: a deterministic fractional constant still floors with the warning
  f37e_check(f37e_df(), function(t) dplyr::mutate(dplyr::group_by(t, g), y = as.Date(19723.5)))
})

test_that("a grouped call with one group runs a fractional-Date dot once", {
  skip_if_no_gpu()
  d1 <- tibble::tibble(x = 1:3, one = 1L)
  f <- f37e_counted(function(n) as.Date(19723.5 + n))
  f37e_check(d1, function(t) dplyr::mutate(dplyr::group_by(t, one), y = f()))
  f37e_check(d1, function(t) dplyr::mutate(t, y = f(), .by = one))
})

test_that("a floored constant warns exactly once, native or CPU route, eager and lazy", {
  skip_if_no_gpu()
  for (pipeline in list(
    function(t) dplyr::mutate(t, dd = as.Date(19723.5)),
    function(t) dplyr::transmute(t, dd = as.Date(19723.5)),
    function(t) dplyr::mutate(dplyr::group_by(t, g), dd = as.Date(19723.5)),
    function(t) dplyr::mutate(t, dd = as.Date(19723.5), .by = g),
    function(t) dplyr::mutate(t, y = dplyr::n(), dd = as.Date(19723.5)),
    function(t) dplyr::mutate(t, dd = as.Date(19723.5), zz = as.numeric(dd)),
    function(t) dplyr::mutate(t, dd = as.Date(19723.5), s = toupper(letters[x]))
  )) {
    f37e_check(f37e_df(), pipeline, columns = "`dd`")
  }
})

test_that("a floored constant that a later dot drops or overwrites doesn't warn", {
  skip_if_no_gpu()
  df <- f37e_df()
  f37e_check(df, function(t) dplyr::mutate(t, dd = as.Date(19723.5), dd = NULL), warns = FALSE)
  f37e_check(df, function(t) dplyr::mutate(t, dd = as.Date(19723.5), dd = 5), warns = FALSE)
  # a call that errors after the parse doesn't warn either (dplyr errors)
  expect_error(dplyr::mutate(df, dd = as.Date(19723.5), .before = nope))
  for (lazy in c(FALSE, TRUE)) {
    expect_no_warning(
      expect_error(dplyr::mutate(tbl_gpu(df, lazy = lazy), dd = as.Date(19723.5), .before = nope))
    )
  }
})

test_that("a bare copy of a floored constant stays native and is floored too", {
  skip_if_no_gpu()
  f37e_check(f37e_df(), function(t) dplyr::mutate(t, dd = as.Date(19723 + runif(1) * 10), ee = dd),
             columns = "`dd`, `ee`")
})

test_that("a dot reading a floored constant by string sees the fraction", {
  skip_if_no_gpu()
  for (pipeline in list(
    function(t) dplyr::mutate(t, dd = as.Date(19723.5), zz = as.numeric(.data$dd)),
    function(t) dplyr::mutate(t, dd = as.Date(19723.5), zz = as.numeric(.data[["dd"]])),
    function(t) dplyr::mutate(t, dd = as.Date(19723.5), zz = as.numeric(get("dd"))),
    function(t) dplyr::mutate(t, dd = as.Date(19723.5), ee = dd, zz = as.numeric(ee))
  )) {
    run <- f37e_check(f37e_df(), pipeline)
    expect_equal(run$res$zz, rep(19723.5, 3))
  }
})

test_that("a fractional-Date dot doesn't re-run sub-calls folded in other dots", {
  skip_if_no_gpu()
  f37e_check(f37e_df(), function(t) dplyr::mutate(t, y = runif(1) + dplyr::n(), dd = as.Date(19723.5)))
  f37e_check(f37e_df(), function(t) dplyr::mutate(t, b = x + runif(1), dd = as.Date(19723.5)))
})

# --- which dot a value belongs to, and its name ---------------------------------

test_that("an evaluated constant is never given to a different, identical dot", {
  skip_if_no_gpu()
  k <- 100L
  # `a = k` reads the column; `b = k` (after k = NULL) reads the env value
  f37e_check(f37e_df(), function(t) {
    dplyr::mutate(t, a = k, k = NULL, b = k, dd = as.Date(19723.5), zz = as.numeric(dd))
  })
  f37e_check(f37e_df(), function(t) {
    dplyr::transmute(t, a = k, k = NULL, b = k, dd = as.Date(19723.5), zz = as.numeric(dd))
  })
})

test_that("a name removed by `col = NULL` is not read from the environment", {
  skip_if_no_gpu()
  k <- 100L
  f37e_check(f37e_df(), function(t) {
    dplyr::mutate(t, k = NULL, b = k, dd = as.Date(19723.5), zz = as.numeric(dd))
  })
})

test_that("an unnamed evaluated constant keeps dplyr's column name", {
  skip_if_no_gpu()
  aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa <- 0.25
  bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb <- 0.5
  for (verb in list(dplyr::mutate, dplyr::transmute)) {
    f37e_check(f37e_df(), function(t) {
      verb(t, aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa + bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb,
           dd = as.Date(19723.5), zz = as.numeric(dd))
    })
  }
  # also when short
  a <- 0.25
  b <- 0.5
  f37e_check(f37e_df(), function(t) dplyr::transmute(t, a + b, dd = as.Date(19723.5)))
})

test_that("a mask-dependent column-free dot is evaluated by dplyr on the CPU route", {
  skip_if_no_gpu()
  run <- f37e_check(f37e_df(), function(t) {
    dplyr::mutate(t, y = exists("x"), dd = as.Date(19723.5), zz = as.numeric(dd))
  })
  expect_true(all(run$res$y))
})

# --- across() and if_any() ---------------------------------------------------------

test_that("a column-free fractional-Date across() value draws RNG once per column", {
  skip_if_no_gpu()
  f <- f37e_counted(function(n) as.Date(19723.5 + n))
  for (verb in list(dplyr::mutate, dplyr::transmute)) {
    f37e_check(f37e_df(), function(t) verb(t, dplyr::across(x, ~ as.Date(19723 + runif(1) * 10))))
    f37e_check(f37e_df(), function(t) verb(t, dplyr::across(c(x, k), ~ as.Date(19723 + runif(1) * 10))))
    run <- f37e_check(f37e_df(), function(t) verb(t, dplyr::across(c(x, k), ~ f())))
    expect_equal(run$calls, 2)
  }
})

test_that("across() constants run as often as in dplyr next to a fractional-Date dot", {
  skip_if_no_gpu()
  f37e_check(f37e_df(), function(t) dplyr::mutate(t, dplyr::across(x, ~ runif(1)), dd = as.Date(19723.5)))
  # one call per across() column, plus one for the direct dot
  f <- f37e_counted(identity)
  run <- f37e_check(f37e_df(), function(t) {
    dplyr::mutate(t, dplyr::across(c(x, k), ~ f()), y = f(), dd = as.Date(19723.5))
  })
  expect_equal(run$res$y, rep(3, 3))
  f37e_check(f37e_df(), function(t) dplyr::transmute(t, dplyr::across(x, ~ f()), y = f(), dd = as.Date(19723.5)))
})

test_that("on the CPU route an across() is left to dplyr and a direct dot runs once", {
  skip_if_no_gpu()
  f <- f37e_counted(function(n) n * 10)
  run <- f37e_check(f37e_df(), function(t) {
    dplyr::mutate(t, dplyr::across(c(x, k), ~ .x * 2L), y = f(), dd = as.Date(19723.5), zz = as.numeric(dd))
  })
  expect_equal(run$calls, 1)
})

test_that("across() mixing a fractional-Date constant with other shapes draws like dplyr", {
  skip_if_no_gpu()
  for (pipeline in list(
    function(t) dplyr::mutate(t, dplyr::across(x, list(d = ~ as.Date(19723 + runif(1) * 10), v = ~ .x))),
    function(t) dplyr::mutate(t, dplyr::across(x, list(r = ~ runif(1), v = ~ .x)), dd = as.Date(19723.5)),
    function(t) dplyr::mutate(t, dplyr::across(c(k = x, x = k), ~ as.Date(19723 + runif(1) * 10))),
    function(t) dplyr::mutate(t, dplyr::across(x, list(d = ~ as.Date(19723 + runif(1) * 10), r = ~ runif(3)))),
    function(t) dplyr::transmute(t, dplyr::across(x, list(d = ~ as.Date(19723 + runif(1) * 10), v = ~ .x)))
  )) {
    f37e_check(f37e_df(), pipeline)
  }
})

test_that("a staged across() of a fractional constant is native, temps don't warn", {
  skip_if_no_gpu()
  f <- f37e_counted(function(n) as.Date(19723.5 + n))
  pipeline <- function(t) dplyr::mutate(t, dplyr::across(c(k = x, x = k), ~ f()))
  f37e_check(f37e_df(), pipeline)
  for (lazy in c(FALSE, TRUE)) {
    got <- f37e_run(tbl_gpu(f37e_df(), lazy = lazy), pipeline)
    expect_no_match(conditionMessage(got$warned[[1L]]), "across")
  }
})

test_that("across() on the CPU route sees the columns earlier dots made", {
  skip_if_no_gpu()
  for (pipeline in list(
    function(t) dplyr::mutate(t, z = 1L, dplyr::across(everything(), ~ sqrt(4)),
                              dd = as.Date(19723.5), zz = as.numeric(dd)),
    function(t) dplyr::transmute(t, z = 1L, dplyr::across(everything(), ~ sqrt(4)),
                                 dd = as.Date(19723.5), zz = as.numeric(dd)),
    function(t) dplyr::mutate(t, k = NULL, dplyr::across(everything(), ~ sqrt(4)),
                              dd = as.Date(19723.5), zz = as.numeric(dd)),
    function(t) dplyr::mutate(t, x = x > 1L, dplyr::across(where(is.numeric), ~ sqrt(4)),
                              dd = as.Date(19723.5), zz = as.numeric(dd))
  )) {
    f37e_check(f37e_df(), pipeline)
  }
})

test_that("a later across()/if_any() over the fractional-Date column sees dplyr's value", {
  skip_if_no_gpu()
  for (pipeline in list(
    function(t) dplyr::mutate(t, dd = as.Date(19723.5), dplyr::across(everything(), ~ .x + 1L)),
    function(t) dplyr::mutate(t, dd = as.Date(19723.5), dplyr::across(everything(), ~ .x + 1L, .names = "{.col}_p")),
    function(t) dplyr::transmute(t, dd = as.Date(19723.5), dplyr::across(everything(), ~ .x + 1L)),
    function(t) dplyr::mutate(t, dd = as.Date(19723.5), flag = dplyr::if_any(everything(), ~ .x > 19723.2)),
    function(t) dplyr::mutate(t, dd = as.Date(19723.5), flag = dplyr::if_all(everything(), ~ .x != 19723)),
    # also when its .cols skips the floored column, and over groups
    function(t) dplyr::mutate(t, dd = as.Date(19723.5), dplyr::across(x, ~ .x + 1L)),
    function(t) {
      dplyr::group_by(t, g) |>
        dplyr::mutate(dd = as.Date(19723.5), dplyr::across(everything(), ~ .x + 1L)) |>
        dplyr::ungroup()
    }
  )) {
    f37e_check(f37e_df(), pipeline)
  }
})

# --- vector constants, NULL and wrong sizes ------------------------------------------

test_that("a fractional-Date vector constant read by a later dot draws RNG once", {
  skip_if_no_gpu()
  f37e_check(f37e_df(), function(t) {
    dplyr::mutate(t, dd = as.Date(19723 + runif(3) * 10), z = dd > as.Date(19727))
  })
  f37e_check(f37e_df(), function(t) {
    dplyr::transmute(t, dd = as.Date(19723 + runif(3) * 10), z = dd > as.Date(19727))
  })
})

test_that("a side-effecting fractional-Date vector dot read by a later dot runs once", {
  skip_if_no_gpu()
  f <- f37e_counted(as.Date(c(19723.5, 19724.5, 19725.5)))
  run <- f37e_check(f37e_df(), function(t) {
    dplyr::mutate(t, dd = f(), z = as.numeric(dd), w = dd > as.Date(19724))
  })
  expect_equal(run$calls, 1)
  f37e_check(f37e_df(), function(t) dplyr::transmute(t, dd = f(), z = as.numeric(dd)))
  # .keep / .before still behave like dplyr
  f37e_check(f37e_df(), function(t) {
    dplyr::mutate(t, dd = f(), z = as.numeric(dd), .keep = "none", .before = 1)
  })
})

test_that("an unread fractional Date vector constant and its bare copy stay native", {
  skip_if_no_gpu()
  # (a vector isn't inlined on the CPU route: one evaluation means native)
  f <- f37e_counted(as.Date(c(19723.5, 19724.5, 19725.5)))
  run <- f37e_check(f37e_df(), function(t) dplyr::mutate(t, dd = f(), b = dd))
  expect_equal(run$calls, 1)
})

test_that("an unnamed vector constant on the CPU route runs once and keeps dplyr's name", {
  skip_if_no_gpu()
  f_vec <- f37e_counted(c(0.25, 0.5, 0.75))
  g_vec <- function() as.Date(c(19723.5, 19724.5, 19725.5))
  run <- f37e_check(f37e_df(), function(t) dplyr::transmute(t, f_vec(), dd = g_vec(), z = as.numeric(dd)))
  expect_equal(run$calls, 1)
})

test_that("a numeric vector constant next to a read fractional-Date dot draws RNG once", {
  skip_if_no_gpu()
  f37e_check(f37e_df(), function(t) {
    dplyr::mutate(t, v = runif(3), dd = as.Date(19723.5), zz = as.numeric(dd))
  })
})

test_that("an inlined vector constant keeps its element names for later dots", {
  skip_if_no_gpu()
  for (verb in list(dplyr::mutate, dplyr::transmute)) {
    run <- f37e_check(f37e_df(), function(t) verb(t, v = c(a = 1.5, b = 2.5, c = 3.5), w = names(v)),
                      warns = FALSE)
    expect_equal(run$res$w, c("a", "b", "c"))
  }
})

test_that("a character vector constant doesn't warn", {
  skip_if_no_gpu()
  f37e_check(f37e_df(), function(t) dplyr::mutate(t, lab = paste0("s", 1:3)), warns = FALSE)
  f37e_check(f37e_df(), function(t) dplyr::transmute(t, lab = paste0("s", 1:3)), warns = FALSE)
})

test_that("a column-free dot evaluating to NULL runs once on the CPU route (B16)", {
  skip_if_no_gpu()
  f_null <- f37e_counted(NULL)
  run <- f37e_check(f37e_df(), function(t) dplyr::mutate(t, y = f_null(), zz = rev(x)), warns = FALSE)
  expect_equal(run$calls, 1)
  f37e_check(f37e_df(), function(t) dplyr::transmute(t, x, y = f_null(), zz = rev(x)), warns = FALSE)
  # next to a fractional-Date dot read by a later dot
  f37e_check(f37e_df(), function(t) dplyr::mutate(t, y = f_null(), dd = as.Date(19723.5), zz = as.numeric(dd)))
})

test_that("a wrong-size vector or matrix constant keeps dplyr's error", {
  skip_if_no_gpu()
  f37e_same_error(f37e_df(), function(t) {
    dplyr::mutate(t, dd = as.Date(c(19723.5, 19724.5)), z = as.numeric(dd))
  })
  f37e_same_error(f37e_df(), function(t) {
    dplyr::transmute(t, dd = as.Date(c(19723.5, 19724.5)), z = as.numeric(dd))
  })
  f37e_same_error(tibble::tibble(x = 1:4), function(t) dplyr::mutate(t, m = matrix(1:4, 2)))
  f37e_same_error(tibble::tibble(x = 1:4), function(t) dplyr::transmute(t, m = matrix(1:4, 2)))
})
