# Tests for mutate.tbl_gpu(): arithmetic, column replacement, result types,
# data residency and errors. test-dplyr-mutate.R has the wider parity tables.

# --- arithmetic with a scalar and with a column --------------------------------

test_dplyr_cases(mtcars,
  "mutate() with + operator works" = function(d) dplyr::mutate(d, new_col = mpg + 10),
  "mutate() with - operator works" = function(d) dplyr::mutate(d, new_col = mpg - 5),
  "mutate() with * operator works" = function(d) dplyr::mutate(d, kpl = mpg * 0.425),
  "mutate() with / operator works" = function(d) dplyr::mutate(d, new_col = mpg / 2),
  "mutate() with ^ operator (power) works" = function(d) dplyr::mutate(d, new_col = mpg ^ 2),
  "mutate() with zero scalar works" = function(d) dplyr::mutate(d, zeros = mpg * 0),
  "mutate() with one scalar works" = function(d) dplyr::mutate(d, same = mpg * 1),
  "mutate() with negative scalar works" = function(d) dplyr::mutate(d, negated = mpg * -1),
  "mutate() with decimal scalar works" = function(d) dplyr::mutate(d, fractional = mpg * 0.123),
  "mutate() %% works" = function(d) dplyr::mutate(d, new_col = mpg %% 5),
  "mutate() with column-to-column addition works" =
    function(d) dplyr::mutate(d, sum_col = mpg + cyl),
  "mutate() with column-to-column division works" =
    function(d) dplyr::mutate(d, power_weight = hp / wt),
  "mutate() can replace an existing column" = function(d) dplyr::mutate(d, mpg = mpg + 5),
  "chained mutate() operations work" = function(d) {
    d |>
      dplyr::mutate(power_weight = hp / wt) |>
      dplyr::mutate(efficiency = mpg * power_weight)
  },
  "mutate() matches dplyr in eager and lazy modes" = function(d) {
    d |> dplyr::mutate(kpl = mpg * 0.425) |> dplyr::mutate(ratio = hp / wt)
  },
  "mutate() can use previously created column" = function(d) {
    d |> dplyr::mutate(kpl = mpg * 0.425) |> dplyr::mutate(kpl_rounded = kpl * 10)
  },
  "mutate() with multiple expressions in single call works" =
    function(d) dplyr::mutate(d, col1 = mpg + 10, col2 = cyl * 2),
  "mutate() can copy a column with a new name" = function(d) dplyr::mutate(d, am_2 = am),
  "mutate() can copy multiple columns with new names" =
    function(d) dplyr::mutate(d, mpg_copy = mpg, cyl_copy = cyl)
)

test_dplyr_cases(cars,
  "mutate() with column-to-column multiplication works" =
    function(d) dplyr::mutate(d, product = speed * dist)
)

test_dplyr_cases(data.frame(a = c(10, 20, 30), b = c(1, 2, 3)),
  "mutate() with column-to-column subtraction works" = function(d) dplyr::mutate(d, diff = a - b)
)

test_dplyr_cases(
  data.frame(fare_amount = c(10, 20, 40), tip_amount = c(1, 2, 8), tolls_amount = c(0, 1, 2)),
  "mutate() handles nested arithmetic with parentheses" =
    function(d) dplyr::mutate(d, tip_pct = (tip_amount / fare_amount) * 100)
)

test_dplyr_cases(data.frame(a = 1:3, b = 4:6, c = 7:9),
  "mutate() column replacement preserves column order" =
    list(function(d) dplyr::mutate(d, b = b * 2), names = c("a", "b", "c"))
)

test_dplyr_cases(data.frame(a = c(1, 2, 3), b = c(10, 20, 30), c = c(100, 200, 300)),
  "mutate() supports chained addition of multiple columns" =
    function(d) dplyr::mutate(d, total = a + b + c)
)

test_dplyr_cases(data.frame(x = c(1, 2, 3, 4, 5)),
  "single-expression replace-in-place mutate matches dplyr" =
    function(d) dplyr::mutate(d, x = x * 2)
)

test_dplyr_cases(data.frame(x = c(1, 2, 0)),
  "mutate() handles division by zero" = function(d) dplyr::mutate(d, y = x / x)
)

test_dplyr_cases(data.frame(x = c(1, 2, 3), y = c(10, 20, 30), z = c(2, 3, 4)),
  "mutate() chained expression in a single call matches dplyr" =
    function(d) dplyr::mutate(d, a = x + y, b = a * 2),
  "mutate() nested arithmetic ((x+y)*z-1) matches dplyr" =
    function(d) dplyr::mutate(d, w = (x + y) * z - 1)
)

test_dplyr_cases(data.frame(x = c(-7, 7, 10, -10), y = c(3, 3, 4, 4)),
  "mutate() %% and %/% match dplyr" = function(d) dplyr::mutate(d, m = x %% y, fd = x %/% y)
)

test_dplyr_cases(data.frame(x = c(1, 4, 9, 16), y = c(-2, -1, 1, 2)),
  "mutate() sqrt/log/abs match dplyr" =
    function(d) dplyr::mutate(d, s = sqrt(x), l = log(x), a = abs(y)),
  "mutate() scalar-on-left (10 - x) matches dplyr" = function(d) dplyr::mutate(d, y = 10 - x)
)

test_that("mutate() with no expressions returns unchanged table", {
  skip_if_no_gpu()

  gpu_df <- tbl_gpu(mtcars)
  mutated <- dplyr::mutate(gpu_df)

  expect_equal(dim(mutated), dim(gpu_df))
  expect_equal(names(mutated), names(gpu_df))
})

test_that("mutate() works with large datasets", {
  skip_if_no_gpu()
  skip_if_insufficient_gpu_memory(500 * 1024 * 1024)

  df <- create_large_test_data(nrow = 100000, ncol = 10)
  mutated <- dplyr::mutate(tbl_gpu(df), new_col = col1 + col2)

  expect_data_on_gpu(mutated)
  expect_equal(dim(mutated), c(100000, 11))
  expect_equal(collect(mutated)$new_col, df$col1 + df$col2, tolerance = 1e-10)
})

# --- data residency ------------------------------------------------------------

test_that("mutate() result stays on GPU", {
  skip_if_no_gpu()

  mutated <- dplyr::mutate(tbl_gpu(mtcars), new_col = mpg + 10)

  expect_data_on_gpu(mutated)
  expect_true(verify_no_r_copy(mutated))
  expect_lightweight_r_object(mutated)
  expect_equal(dim(mutated)[1], nrow(mtcars))
})

test_that("mutate() creates new GPU allocation (immutable)", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.exec_mode = "eager")  # about the eager path

  gpu_df <- tbl_gpu(mtcars)
  mutated <- dplyr::mutate(gpu_df, new_col = mpg + 10)

  expect_false(identical(gpu_df$ptr, mutated$ptr))
  expect_equal(ncol(gpu_df), 11)
  expect_data_on_gpu(gpu_df)
})

test_that("chained mutations all stay on GPU", {
  skip_if_no_gpu()

  step1 <- dplyr::mutate(tbl_gpu(mtcars), col1 = mpg + 10)
  step2 <- dplyr::mutate(step1, col2 = cyl * 2)
  step3 <- dplyr::mutate(step2, col3 = hp / wt)

  expect_data_on_gpu(step1)
  expect_data_on_gpu(step2)
  expect_data_on_gpu(step3)
})

# --- errors, fallbacks and warnings --------------------------------------------

test_that("mutate() errors on non-existent column", {
  skip_if_no_gpu()
  # with fallback = "error", a call sent to the CPU would fail with another
  # message: a missing name is a direct error, never a fallback
  withr::local_options(cuplyr.fallback = "error")
  expect_error(dplyr::mutate(tbl_gpu(mtcars), new_col = nonexistent + 5), "not found")
})

test_that("mutate() errors on non-numeric scalar", {
  skip_if_no_gpu()
  # arithmetic on a string goes to the CPU, so the error is R's own
  expect_error(
    dplyr::mutate(tbl_gpu(mtcars), new_col = mpg + "ten"),
    "non-numeric argument to binary operator"
  )
})

test_that("mutate() with a nested vector literal follows dplyr (CPU fallback, R recycling warning)", {
  skip_if_no_gpu()
  expect_warning(
    dplyr::mutate(tbl_gpu(mtcars), new_col = mpg + c(1, 2, 3)),
    "longer object length"
  )
})

test_that("mutate() falls back (rather than erroring) on an unsupported operation", {
  skip_if_no_gpu()
  expect_dplyr_fallback(
    mtcars,
    function(d) dplyr::mutate(d, new_col = strsplit(as.character(mpg), "")),
    "fell back to CPU evaluation"
  )
})

for (mode in c("eager", "lazy")) {
  test_that(paste0("mutate() warns and auto-names an unnamed expression (", mode, ")"), {
    skip_if_no_gpu()

    expect_warning(
      mutated <- dplyr::mutate(tbl_gpu(mtcars, lazy = mode == "lazy"), mpg * 2),
      "Unnamed mutate expression 'mpg \\* 2' will use expression as column name"
    )
    expect_equal(collect(mutated)[["mpg * 2"]], mtcars$mpg * 2)
  })
}

# --- result types --------------------------------------------------------------

# The type is in the schema before collect(): R's own promotion rules
int_results <- list(
  "mutate() result type is FLOAT64" =
    list(function(d) dplyr::mutate(d, new_col = int_col + 1), "FLOAT64"),
  "mutate() preserves INT32 for int_col + 1L (integer literal scalar)" =
    list(function(d) dplyr::mutate(d, new_col = int_col + 1L), "INT32"),
  "mutate() with int_col / 2L is FLOAT64 (division always promotes)" =
    list(function(d) dplyr::mutate(d, new_col = int_col / 2L), "FLOAT64"),
  "mutate() with int_col ^ 2L is FLOAT64 (power always promotes)" =
    list(function(d) dplyr::mutate(d, new_col = int_col ^ 2L), "FLOAT64")
)
for (name in names(int_results)) {
  test_that(name, {
    skip_if_no_gpu()
    df <- data.frame(int_col = 1:10)
    case <- int_results[[name]]
    expect_equal(unname(case[[1]](tbl_gpu(df))$schema$types[2]), case[[2]])
    expect_dplyr_both(df, case[[1]])
  })
}

test_dplyr_cases(data.frame(flag = c(TRUE, FALSE, TRUE, TRUE)),
  # TRUE + TRUE is 2L
  "mutate() logical arithmetic type parity with dplyr" =
    function(d) dplyr::mutate(d, s = flag + flag)
)

# --- factor columns ------------------------------------------------------------

test_that("mutate(h = f) copies a factor column with its levels", {
  skip_if_no_gpu()
  fd <- tibble::tibble(f = factor(c("a", "b", "a"), levels = c("b", "a", "z")), x = 1:3)
  expect_dplyr_both(fd, function(d) dplyr::mutate(d, h = f))
  expect_dplyr_both(fd, function(d) dplyr::transmute(d, h = f, x))
  expect_dplyr_both(fd, function(d) dplyr::mutate(d, f = x))
  expect_dplyr_both(fd, function(d) dplyr::mutate(d, h = f, f = x + 1L))
})

# Only a bare copy keeps a factor on the GPU; any other factor-valued
# expression runs the whole call on the CPU instead of computing on codes.
test_that("factor-valued window and transmute expressions match dplyr", {
  skip_if_no_gpu()
  fd <- tibble::tibble(f = factor(c("a", NA, "b")), f2 = factor(c("x", "y", "z")),
                       g = c(1, 1, 2), x = 1:3)
  pipelines <- list(
    function(d) dplyr::mutate(d, h = dplyr::lag(f)),
    function(d) dplyr::mutate(dplyr::group_by(d, g), h = dplyr::first(f)),
    function(d) dplyr::transmute(d, h = dplyr::coalesce(f, f2), x),
    function(d) dplyr::mutate(d, h = f, k = dplyr::if_else(x > 1L, h, f))
  )
  for (p in pipelines) expect_dplyr_both(fd, p)
})
