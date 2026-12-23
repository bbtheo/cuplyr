# Whole pipelines against dplyr on the same data frame, and where their data
# lives while they run.

integration_pipelines <- list(
  "complete filter-mutate-select-collect pipeline works" = list(
    mtcars,
    function(d) d |> filter(mpg > 20) |> mutate(kpl = mpg * 0.425) |> select(mpg, kpl, cyl, hp)
  ),
  "pipeline results match dplyr on data.frame" = list(
    mtcars,
    function(d) d |> filter(mpg > 20) |> mutate(power_weight = hp / wt) |> select(mpg, hp, wt, power_weight)
  ),
  "multiple filter operations produce correct results" = list(
    mtcars,
    function(d) d |> filter(mpg > 15) |> filter(cyl == 4) |> filter(hp < 100)
  ),
  "multiple mutate operations produce correct results" = list(
    mtcars,
    function(d) d |> mutate(col1 = mpg + 10) |> mutate(col2 = hp / wt) |> mutate(col3 = col1 * 2)
  ),
  "data analysis workflow pattern works" = list(
    withr::with_seed(42, data.frame(
      customer_id = 1:100,
      revenue = runif(100, 100, 1000),
      cost = runif(100, 50, 500),
      region_code = sample(1:5, 100, replace = TRUE)
    )),
    function(d) {
      d |>
        filter(revenue > 500) |>
        mutate(profit = revenue - cost) |>
        mutate(margin = profit / revenue) |>
        filter(margin > 0.3) |>
        select(customer_id, revenue, profit, margin)
    }
  ),
  "cars dataset analysis works" = list(
    cars,
    function(d) d |> filter(speed > 10) |> mutate(stopping_ratio = dist / speed) |> filter(stopping_ratio < 5)
  ),
  "iris dataset analysis works" = list(
    iris[, 1:4],
    function(d) {
      d |>
        filter(Sepal.Length > 5) |>
        mutate(Sepal.Area = Sepal.Length * Sepal.Width) |>
        select(Sepal.Length, Sepal.Width, Sepal.Area)
    }
  ),
  "column order is preserved through operations" = list(
    data.frame(z = 1:5, y = 6:10, x = 11:15),
    function(d) filter(d, z > 2)
  ),
  "select reorders columns correctly" = list(mtcars, function(d) select(d, hp, mpg, wt, cyl)),
  "mutate adds columns at correct position" = list(mtcars[, 1:3], function(d) mutate(d, new_col = mpg + 1)),
  "mutate replaces column in correct position" = list(mtcars[, 1:3], function(d) mutate(d, cyl = cyl * 2)),
  "pipeline with filtering to zero rows works" = list(
    mtcars,
    function(d) d |> filter(mpg > 1000) |> mutate(new_col = mpg + 1) |> select(mpg, new_col)
  ),
  "pipeline preserves NA values correctly" = list(
    data.frame(x = c(1, NA, 3, NA, 5), y = c(10, 20, NA, 40, 50)),
    function(d) d |> filter(x > 0) |> mutate(sum = x + y)
  ),
  "single-row pipeline works" = list(
    data.frame(x = 42, y = 100),
    function(d) d |> mutate(z = x + y) |> select(x, z)
  ),
  "all arithmetic operators work in pipeline" = list(
    data.frame(x = c(10, 20, 30), y = c(2, 4, 5)),
    function(d) {
      d |>
        mutate(add = x + 5) |>
        mutate(sub = x - 3) |>
        mutate(mul = x * 2) |>
        mutate(div = x / 2) |>
        mutate(pow = y^2)
    }
  ),
  "pipeline works with mixed column types" = list(
    data.frame(int_col = 1:10, dbl_col = seq(0.1, 1.0, by = 0.1), chr_col = letters[1:10]),
    function(d) {
      d |>
        filter(int_col > 5) |>
        mutate(product = int_col * dbl_col) |>
        select(int_col, dbl_col, product)
    }
  )
)

for (name in names(integration_pipelines)) {
  test_that(name, {
    skip_if_no_gpu()
    expect_same_as_dplyr_lazy(integration_pipelines[[name]][[1]], integration_pipelines[[name]][[2]])
  })
}

test_that("all comparison operators work in pipeline", {
  skip_if_no_gpu()
  df <- data.frame(x = 1:10)
  expect_same_as_dplyr_lazy(df, function(d) filter(d, x > 5))
  expect_same_as_dplyr_lazy(df, function(d) filter(d, x >= 5))
  expect_same_as_dplyr_lazy(df, function(d) filter(d, x < 5))
  expect_same_as_dplyr_lazy(df, function(d) filter(d, x <= 5))
  expect_same_as_dplyr_lazy(df, function(d) filter(d, x == 5))
  expect_same_as_dplyr_lazy(df, function(d) filter(d, x != 5))
})

test_that("complete pipeline works with large data", {
  skip_if_no_gpu()
  skip_if_insufficient_gpu_memory(500 * 1024 * 1024)
  expect_same_as_dplyr_lazy(create_large_test_data(nrow = 100000, ncol = 10), function(d) {
    d |>
      filter(col1 > 0.5) |>
      filter(col2 < 0.8) |>
      mutate(sum = col1 + col2) |>
      mutate(diff = col1 - col2) |>
      select(col1, col2, sum, diff)
  })
})

test_that("branching pipelines work correctly", {
  skip_if_no_gpu()
  gpu_df <- tbl_gpu(mtcars)
  branch4 <- collect(filter(gpu_df, cyl == 4))
  branch8 <- collect(filter(gpu_df, cyl == 8))
  expect_equal(tibble::as_tibble(branch4), tibble::as_tibble(filter(mtcars, cyl == 4)))
  expect_equal(tibble::as_tibble(branch8), tibble::as_tibble(filter(mtcars, cyl == 8)))
})

test_that("same pipeline produces same results", {
  skip_if_no_gpu()
  run <- function() {
    mtcars |> tbl_gpu() |> filter(mpg > 20) |> mutate(kpl = mpg * 0.425) |> select(mpg, kpl, cyl) |> collect()
  }
  first <- run()
  expect_equal(run(), first)
  expect_equal(run(), first)
})

test_that("data stays on GPU throughout entire pipeline", {
  skip_if_no_gpu()
  step1 <- filter(tbl_gpu(mtcars), mpg > 20)
  step2 <- mutate(step1, kpl = mpg * 0.425)
  step3 <- select(step2, mpg, kpl)
  for (step in list(step1, step2, step3)) {
    expect_data_on_gpu(step)
    expect_lightweight_r_object(step)
  }
  expect_equal(dim(step1)[2], 11)
  expect_equal(dim(step2)[2], 12)
  expect_equal(dim(step3)[2], 2)
  expect_identical(class(collect(step3)), "data.frame")
})

test_that("workflow: filter -> mutate -> select -> arrange matches dplyr", {
  skip_if_no_gpu()
  expect_same_both_modes(mtcars, function(d) {
    d |>
      filter(mpg > 15) |>
      filter(cyl != 8) |>
      mutate(kpl = mpg * 0.425) |>
      mutate(ratio = hp / wt) |>
      select(mpg, kpl, ratio, cyl) |>
      arrange(desc(kpl), mpg)
  })
})

test_that("workflow: group_by -> summarise -> arrange matches dplyr", {
  skip_if_no_gpu()
  expect_same_both_modes(mtcars, function(d) {
    d |>
      group_by(cyl, gear) |>
      summarise(avg_mpg = mean(mpg), total_hp = sum(hp)) |>
      arrange(cyl, desc(avg_mpg))
  })
})
