# F48: a number compared with a string, and a lubridate Period/Duration (or
# difftime) used outside date arithmetic. dplyr compares a number with a string as character, and gives
# lubridate's result or error for a Period/Duration; neither may be a cuplyr
# type error, a raw cuDF error, or a silently wrong number.

use_dplyr("if_else", "lag", "lead", "ntile", "nth")

f48_cmp_df <- data.frame(
  g = c(1, 1, 2, 2, 2),
  x = c(1.5, 2, NA, 4, 10),
  i = c(1L, 5L, 3L, NA, 10L),
  l = c(TRUE, FALSE, NA, TRUE, FALSE),
  s = c("a", "2", "10", NA, "TRUE")
)

# --- number vs string -------------------------------------------------------

test_that("filter() comparing a number with a string literal matches dplyr", {
  skip_if_no_gpu()
  f48_check(f48_cmp_df, function(d) filter(d, x != "a"))
  f48_check(f48_cmp_df, function(d) filter(d, x == "2"))
  f48_check(f48_cmp_df, function(d) filter(d, i == "10"))
  f48_check(f48_cmp_df, function(d) filter(d, l == "TRUE"))
  f48_check(f48_cmp_df, function(d) filter(group_by(d, g), i != "1"))
})

test_that("a string column compared with a number matches dplyr", {
  skip_if_no_gpu()
  f48_check(f48_cmp_df, function(d) filter(d, s == 2))
  f48_check(f48_cmp_df, function(d) filter(d, s != 10L))
  f48_check(f48_cmp_df, function(d) filter(d, s == x))
  f48_check(f48_cmp_df, function(d) mutate(d, m = s == i, n = l != s))
})

test_that("mutate() comparing a number with a string matches dplyr", {
  skip_if_no_gpu()
  f48_check(f48_cmp_df, function(d) mutate(d, m = x == "2", n = i != "5"))
  f48_check(f48_cmp_df, function(d) mutate(group_by(d, g), m = if_else(x == "10", "ten", "other")))
  f48_check(f48_cmp_df, function(d) summarise(group_by(d, g), n = sum(i == "10", na.rm = TRUE)))
})

test_that("%in% mixing numbers and strings matches dplyr", {
  skip_if_no_gpu()
  f48_check(f48_cmp_df, function(d) filter(d, x %in% c("2", "a")))
  f48_check(f48_cmp_df, function(d) filter(d, i %in% c("1", "10")))
  f48_check(f48_cmp_df, function(d) filter(d, s %in% c(2, 10)))
  f48_check(f48_cmp_df, function(d) mutate(d, m = s %in% c(1, 2)))
})

test_that("number-vs-number and string-vs-string comparisons stay native", {
  skip_if_no_gpu()
  f48_native(f48_cmp_df, function(d) filter(d, x > 2, i != 3L))
  f48_native(f48_cmp_df, function(d) filter(d, s == "2" | s != "a"))
  f48_native(f48_cmp_df, function(d) mutate(d, m = x %in% c(2, 10), n = s %in% c("a", "2")))
})

# --- Period/Duration/difftime values outside date arithmetic ----------------

test_that("a Period added to or multiplied by a number gives dplyr's error", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- data.frame(x = c(1.5, 2, 3))
  f48_same_error(df, function(d) mutate(d, m = x + lubridate::days(1)),
                 class = "dplyr:::mutate_error")
  f48_same_error(df, function(d) mutate(d, m = x * lubridate::days(1)),
                 "periods must have integer values")
  p <- lubridate::days(1)
  f48_same_error(df, function(d) mutate(d, m = x + p), class = "dplyr:::mutate_error")
})

test_that("a Period/Duration used as a parameter gives dplyr's error, not its raw number", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- data.frame(g = c(1, 1, 2, 2, 2), x = c(3, NA, 1, 2, 5))
  bad_n <- list(
    function(d) mutate(d, m = lag(x, lubridate::days(1))),
    function(d) mutate(d, m = lead(x, lubridate::days(1))),
    function(d) mutate(d, a = ntile(x, lubridate::dseconds(2))),
    function(d) mutate(d, a = nth(x, lubridate::dseconds(2))),
    function(d) mutate(group_by(d, g), a = nth(x, lubridate::seconds(2))),
    function(d) summarise(d, a = nth(x, lubridate::dseconds(2))),
    function(d) summarise(group_by(d, g), a = nth(x, lubridate::seconds(2)))
  )
  for (pipe in bad_n) f48_same_error(df, pipe, "Can't convert `n` <(Period|Duration)>")
  f48_same_error(df, function(d) slice(d, lubridate::dseconds(2)), "must be numeric")
  f48_same_error(df, function(d) slice(d, lubridate::seconds(2)), "must be numeric")
  # a plain whole number still runs natively
  f48_native(df, function(d) mutate(d, a = ntile(x, 2L), b = nth(x, 2L)))
  f48_native(df, function(d) summarise(group_by(d, g), a = nth(x, 2L)))
  f48_native(df, function(d) slice(d, 2L))
})

test_that("a number compared with a Period/Duration matches dplyr", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- data.frame(g = c(1, 1, 2), x = c(1.5, 2e6, 3))
  f48_check(df, function(d) filter(d, x < lubridate::days(1)))
  f48_check(df, function(d) filter(group_by(d, g), x < lubridate::ddays(1)))
  f48_check(df, function(d) mutate(d, m = x >= lubridate::hours(2)))
})

test_that("a Duration/Period/difftime result is not returned as a plain number", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- data.frame(x = c(1.5, 2, 3))
  # dplyr returns a <Duration>/<Period>/<difftime> column, which has no GPU
  # representation: the CPU route raises the upload error rather than dropping
  # the class, and doesn't leak the internal `cuplyr_type_needs_cpu` signal.
  pipes <- list(
    function(d) mutate(d, m = x + lubridate::ddays(1)),
    function(d) mutate(d, m = x * lubridate::dhours(1)),
    function(d) mutate(d, m = x + as.difftime(1, units = "days")),
    # (column-free)
    function(d) mutate(d, m = lubridate::ddays(1)),
    function(d) mutate(d, m = lubridate::days(1)),
    function(d) mutate(d, m = as.difftime(7, units = "days")),
    function(d) summarise(d, m = lubridate::ddays(1)),
    function(d) transmute(d, m = lubridate::ddays(1))
  )
  for (pipe in pipes) {
    m <- pipe(tibble::as_tibble(df))$m
    expect_true(isS4(m) || inherits(m, "difftime"))
    for (lazy in c(FALSE, TRUE)) {
      err <- expect_error(collect(pipe(tbl_gpu(df, lazy = lazy))), class = "cuplyr_error_unsupported_class")
      expect_false(inherits(err, "cuplyr_type_needs_cpu"))
      expect_no_match(conditionMessage(err), "needs_cpu", fixed = TRUE)
    }
  }
})

test_that("a column-free difftime/Period constant that only feeds Date arithmetic matches dplyr", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- data.frame(date = as.Date("2024-01-01") + 0:4)
  f48_check(df, function(d) mutate(d, gap = as.difftime(7, units = "days"), due = date + gap, gap = NULL))
  f48_check(df, function(d) mutate(d, step = lubridate::days(1), nxt = date + step, step = NULL))
  f48_check(df, function(d) transmute(d, due = date + as.difftime(2, units = "days")))
})

test_that("Date and POSIXct shifted by a Period still match dplyr", {
  skip_if_no_gpu()
  skip_if_not_installed("lubridate")
  df <- data.frame(d = as.Date("2024-01-30") + 0:2,
                   t = as.POSIXct("2024-03-01 10:00:00", tz = "UTC") + 3600 * (0:2))
  f48_check(df, function(d) mutate(d, a = d + lubridate::days(1), b = d - lubridate::days(31)))
  f48_check(df, function(d) mutate(d, a = t + lubridate::hours(1), b = t - lubridate::ddays(1)))
})
