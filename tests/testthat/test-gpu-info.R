# has_gpu(), gpu_details() and show_gpu().

test_that("has_gpu() returns a logical value", {
  result <- has_gpu()
  expect_type(result, "logical")
  expect_length(result, 1)
  expect_false(is.na(result))
})

test_that("has_gpu() returns TRUE on systems with GPU", {
  skip_if_no_gpu()
  expect_true(has_gpu())
})

test_that("gpu_details() returns expected fields when GPU available", {
  skip_if_no_gpu()

  info <- gpu_details()

  expect_true(info$available)
  types <- c(device_count = "integer", device_id = "integer", name = "character",
             compute_capability = "character", total_memory = "double",
             free_memory = "double", multiprocessors = "integer")
  for (field in names(types)) {
    expect_type(info[[field]], types[[field]])
  }

  expect_gte(info$device_count, 1)
  expect_gte(info$device_id, 0)
  expect_gt(nchar(info$name), 0)
  expect_match(info$compute_capability, "^\\d+\\.\\d+$")
  expect_gt(info$total_memory, 0)
  expect_gte(info$free_memory, 0)
  expect_lte(info$free_memory, info$total_memory)
  expect_gt(info$multiprocessors, 0)
})

test_that("gpu_details() returns minimal info when no GPU", {
  skip_if(has_gpu(), "GPU is available, skipping no-GPU test")

  info <- gpu_details()
  expect_type(info, "list")
  expect_false(isTRUE(info$available))
})

test_that("gpu_details() handles errors gracefully", {
  expect_no_error(info <- gpu_details())
  expect_type(info, "list")
})

test_that("show_gpu() returns invisibly and produces output", {
  skip_if_no_gpu()

  output <- capture.output(result <- show_gpu())

  expect_type(result, "list")
  expect_true(result$available)
  expect_match(paste(output, collapse = "\n"), "GPU Information|Device:", ignore.case = TRUE)
})

test_that("show_gpu() displays informative message when no GPU", {
  skip_if(has_gpu(), "GPU is available, skipping no-GPU test")

  output <- capture.output(result <- show_gpu())
  output_text <- paste(output, collapse = "\n")

  expect_match(output_text, "No GPU available", ignore.case = TRUE)
})

test_that("GPU compute capability meets minimum requirements", {
  skip_if_no_gpu()

  info <- gpu_details()
  cc <- info$compute_capability

  parts <- as.numeric(strsplit(cc, "\\.")[[1]])
  major <- parts[1]
  minor <- parts[2]

  # Package requires compute capability >= 7.5 (Turing)
  expect_true(major > 7 || (major == 7 && minor >= 5),
              info = paste("Compute capability", cc, "is below 7.5"))
})

test_that("GPU memory values are sensible", {
  skip_if_no_gpu()

  info <- gpu_details()

  expect_gte(info$total_memory, 1e9)
  expect_gt(info$free_memory, 0)
  expect_lte(info$free_memory, info$total_memory)
})

test_that("Multiple calls to gpu_details() return consistent info", {
  skip_if_no_gpu()

  info1 <- gpu_details()
  info2 <- gpu_details()

  static <- c("device_count", "device_id", "name", "compute_capability", "total_memory",
              "multiprocessors")
  expect_identical(info1[static], info2[static])

  # Free memory may vary slightly but should be close
  diff_pct <- abs(info1$free_memory - info2$free_memory) / info1$total_memory
  expect_true(diff_pct < 0.1, info = "Free memory varied by more than 10%")
})

test_that("GPU detection is fast", {
  skip_timing_under_check()
  # has_gpu() should be quick (under 1 second)
  time <- system.time(result <- has_gpu())
  expect_true(time["elapsed"] < 1,
              info = sprintf("has_gpu() took %.2f seconds", time["elapsed"]))
})
