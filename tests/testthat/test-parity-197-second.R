# #197: lubridate::second() on the GPU gives lubridate's value and type: a
# double that keeps the fractional seconds (`as.POSIXlt(x)$sec`), not the
# whole second as an integer.
#
# p74_native() (helper-parity-74.R -> f124_check()) runs each pipeline on a
# tibble (the oracle) and on a tbl_gpu, eager and lazy, and checks the
# collected column types exactly, the values, the group vars, the lazy schema
# before collect() and that nothing fell back to the CPU.
# p197_exact() adds a bit-for-bit comparison of the values (expect_identical,
# no tolerance), eager and lazy.
#
# The inputs are built from whole microsecond counts (`.POSIXct(us / 1e6)`):
# that double is exactly what collect() gives back for the column the GPU
# holds, so lubridate's value on the input is the value to reproduce exactly.

p197_t <- function(us, tz = "UTC") .POSIXct(us / 1e6, tz)

# 2024-03-01 12:30:59 UTC in microseconds
p197_base <- 1709296259 * 1e6

p197_df <- function() {
  us <- c(
    p197_base + 250000,          # 59.25, the issue's example
    p197_base + 100000,          # 59.1 (not a binary fraction)
    p197_base + 500000,
    p197_base + 750000,
    p197_base + 123456,
    p197_base + 1,               # one microsecond past the second
    p197_base + 999999,          # one microsecond before the next second
    p197_base - 59e6,            # 12:30:00 exactly
    p197_base - 59e6 + 999999,   # 12:30:00.999999
    NA,
    -250000,                     # 1969-12-31 23:59:59.75
    -1,                          # 1969-12-31 23:59:59.999999
    -999999,                     # 1969-12-31 23:59:59.000001
    -1e6,                        # 1969-12-31 23:59:59
    0,                           # the epoch
    -315619199.5e6,              # 1960-01-01 00:00:00.5
    -2208988800e6 - 1,           # 1899-12-31 23:59:59.999999
    4102444799e6 + 999999,       # 2099-12-31 23:59:59.999999
    p197_base + 30.5e6           # 12:31:29.5
  )
  tibble::tibble(
    t = p197_t(us),
    g = rep(c(1L, 2L, 3L), length.out = length(us)),
    v = seq_along(us)
  )
}

p197_exact <- function(df, pipeline) {
  oracle <- dplyr::ungroup(tibble::as_tibble(pipeline(tibble::as_tibble(df))))
  for (lazy in c(FALSE, TRUE)) {
    gpu <- dplyr::ungroup(tibble::as_tibble(collect(pipeline(tbl_gpu(df, lazy = lazy)))))
    expect_identical(gpu, oracle, info = if (lazy) "lazy" else "eager")
  }
}

# -----------------------------------------------------------------------------
# The issue's example
# -----------------------------------------------------------------------------

test_that("#197: second() keeps the fraction of the issue's example", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- data.frame(t = as.POSIXct("2024-03-01 12:30:59.25", tz = "UTC"))
  pipeline <- function(d) mutate(d, s = lubridate::second(t))

  for (lazy in c(FALSE, TRUE)) {
    out <- collect(pipeline(tbl_gpu(df, lazy = lazy)))
    expect_type(out$s, "double")
    expect_identical(out$s, 59.25)
  }
  expect_same_as_dplyr(df, pipeline)
  expect_same_as_dplyr_lazy(df, pipeline)
})

# -----------------------------------------------------------------------------
# Values: fractions, NA, before 1970, far dates
# -----------------------------------------------------------------------------

test_that("#197: second() matches lubridate on sub-second POSIXct values and NA", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- p197_df()
  pipeline <- function(d) mutate(d, s = lubridate::second(t))

  expect_same_as_dplyr(df, pipeline)
  expect_same_as_dplyr_lazy(df, pipeline)
  p74_native(df, pipeline)
  p197_exact(df, pipeline)

  for (lazy in c(FALSE, TRUE)) {
    out <- collect(pipeline(tbl_gpu(df, lazy = lazy)))
    expect_type(out$s, "double")
    expect_identical(out$s, lubridate::second(df$t))
    expect_identical(is.na(out$s), is.na(df$t))
  }
})

test_that("#197: second() without the lubridate:: prefix, and the unqualified accessors beside it", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- p197_df()
  second <- lubridate::second
  minute <- lubridate::minute
  hour <- lubridate::hour
  pipeline <- function(d) mutate(d, s = second(t), mi = minute(t), h = hour(t))
  p74_native(df, pipeline)
  p197_exact(df, pipeline)
})

test_that("#197: second() of an all-NA and of an empty POSIXct column", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  all_na <- tibble::tibble(t = p197_t(c(NA_real_, NA_real_)))
  empty <- tibble::tibble(t = p197_t(numeric(0)))
  pipeline <- function(d) mutate(d, s = lubridate::second(t))
  for (df in list(all_na, empty)) {
    expect_same_as_dplyr(df, pipeline)
    expect_same_as_dplyr_lazy(df, pipeline)
    p74_native(df, pipeline)
    p197_exact(df, pipeline)
  }
})

test_that("#197: second() of a Date is a double 0", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- tibble::tibble(d = as.Date(c("2024-03-01", NA, "1965-07-04", "2100-01-01")))
  pipeline <- function(x) mutate(x, s = lubridate::second(d))
  expect_same_as_dplyr(df, pipeline)
  expect_same_as_dplyr_lazy(df, pipeline)
  p74_native(df, pipeline)
  p197_exact(df, pipeline)
})

# -----------------------------------------------------------------------------
# second() inside expressions and other verbs
# -----------------------------------------------------------------------------

test_that("#197: second() in arithmetic and with the other accessors", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- p197_df()
  p74_native(df, function(d) {
    mutate(d,
      s2 = lubridate::second(t) * 2,
      tod = lubridate::hour(t) * 3600 + lubridate::minute(t) * 60 + lubridate::second(t),
      whole = floor(lubridate::second(t)),
      frac = lubridate::second(t) %% 1
    )
  })
  p197_exact(df, function(d) {
    mutate(d,
      s2 = lubridate::second(t) * 2,
      whole = floor(lubridate::second(t)),
      frac = lubridate::second(t) - floor(lubridate::second(t))
    )
  })
})

test_that("#197: filter() on a fractional second", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- p197_df()
  p74_native(df, function(d) filter(d, lubridate::second(t) > 59.2))
  p74_native(df, function(d) filter(d, lubridate::second(t) == 59.25))
  p74_native(df, function(d) filter(d, lubridate::second(t) %% 1 != 0))
  p74_native(df, function(d) filter(d, lubridate::second(t) >= 59.5 | is.na(t)))
})

test_that("#197: grouped and .by mutate() and summarise() over second()", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- p197_df()
  p74_native(df, function(d) mutate(group_by(d, g), s = lubridate::second(t), m = max(s, na.rm = TRUE)))
  p74_native(df, function(d) mutate(d, s = lubridate::second(t), .by = g))
  p74_native(df, function(d) {
    summarise(d, s = sum(lubridate::second(t), na.rm = TRUE),
              n = sum(lubridate::second(t) > 30, na.rm = TRUE), .by = g)
  }, arrange_by = "g")
  p74_native(df, function(d) {
    summarise(group_by(d, g), s = mean(lubridate::second(t), na.rm = TRUE))
  })
})

test_that("#197: second() through across()", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- p197_df()
  df$u <- rev(df$t)
  p74_native(df, function(d) mutate(d, across(c(t, u), lubridate::second, .names = "{.col}_s")))
  p74_native(df, function(d) mutate(d, across(c(t, u), ~ lubridate::second(.x) + 1)))
})

test_that("#197: where() after second() sees a double column", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- p197_df()
  p74_native(df, function(d) select(mutate(d, s = lubridate::second(t)), where(is.double)))
  p74_native(df, function(d) select(mutate(d, s = lubridate::second(t)), where(is.integer)))
  p74_native(df, function(d) mutate(d, s = lubridate::second(t), across(where(is.integer), ~ .x + 1L)))
})

test_that("#197: second() in a lazy plan with other steps", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- p197_df()
  pipeline <- function(d) {
    d |>
      mutate(s = lubridate::second(t)) |>
      filter(!is.na(s)) |>
      mutate(s10 = s * 10) |>
      arrange(desc(s), v) |>
      select(v, s, s10)
  }
  expect_same_as_dplyr_lazy(df, pipeline)
  p74_native(df, pipeline)
  p197_exact(df, pipeline)
})

# -----------------------------------------------------------------------------
# Time zones: a POSIXct in another zone has the same second as in UTC for
# whole-minute offsets; whatever path it takes, the value is lubridate's.
# -----------------------------------------------------------------------------

test_that("#197: second() of a sub-second POSIXct in other time zones", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  pipeline <- function(d) mutate(d, s = lubridate::second(t))
  for (tz in c("America/New_York", "Asia/Kolkata", "Etc/GMT+5")) {
    df <- p197_df()
    attr(df$t, "tzone") <- tz
    expect_same_as_dplyr(df, pipeline)
    expect_same_as_dplyr_lazy(df, pipeline)
    p197_exact(df, pipeline)
  }
})

# -----------------------------------------------------------------------------
# Other parse sites: around a reducer in summarise(), on a summarise() output,
# on a rowwise table
# -----------------------------------------------------------------------------

test_that("#197: second() around a reducer and on a summarise() output", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- p197_df()
  p74_native(df, function(d) {
    summarise(d, s = lubridate::second(max(t, na.rm = TRUE)),
              s0 = lubridate::second(min(t, na.rm = TRUE)), .by = g)
  }, arrange_by = "g")
  p74_native(df, function(d) {
    d |>
      summarise(m = max(t, na.rm = TRUE), .by = g) |>
      mutate(s = lubridate::second(m))
  }, arrange_by = "g")
  p197_exact(df, function(d) {
    d |>
      summarise(m = max(t, na.rm = TRUE), .by = g) |>
      mutate(s = lubridate::second(m)) |>
      arrange(g)
  })
})

test_that("#197: second() on a rowwise table", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- p197_df()
  p74_native(df, function(d) mutate(rowwise(d), s = lubridate::second(t)))
  p74_native(df, function(d) mutate(rowwise(d, v), s = lubridate::second(t) + v))
})
