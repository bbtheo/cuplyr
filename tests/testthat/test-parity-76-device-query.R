# #76: a device whose memory can't be queried is no GPU.
#
# cudaGetDeviceCount() can succeed while every later query fails (the device is
# in exclusive use by another process, busy, or out of memory for a new
# context). cuplyr then reported a GPU with 0 bytes: has_gpu() was TRUE,
# gpu_details() said available with total_memory = 0, and the out-of-memory
# error advised freeing tables and calling gpu_gc(), which can't help.
#
# Such a failure can't be produced from the environment (CUDA_VISIBLE_DEVICES=
# makes the device count fail, which was already handled), so the internal
# test hook gpu_query_error_inject(code) makes the device-memory query report
# the CUDA error `code` instead of calling cudaMemGetInfo(); 0 switches it off.
# It returns the previous code.

# cudaErrorDevicesUnavailable and cudaErrorMemoryAllocation (driver_types.h).
p76_err_unavailable <- 46L
p76_err_memory <- 2L

p76_local_query_error <- function(code = p76_err_unavailable, envir = parent.frame()) {
  gpu_query_error_inject(code)
  withr::defer(gpu_query_error_inject(0L), envir = envir)
  invisible(code)
}

test_that("the test hook sets and reports the injected error code", {
  skip_if_no_gpu()
  withr::defer(gpu_query_error_inject(0L))
  expect_identical(gpu_query_error_inject(p76_err_unavailable), 0L)
  expect_identical(gpu_query_error_inject(p76_err_memory), p76_err_unavailable)
  expect_identical(gpu_query_error_inject(0L), p76_err_memory)
  expect_identical(gpu_query_error_inject(0L), 0L)
})

test_that("has_gpu() is FALSE while the device memory can't be queried, TRUE again after", {
  skip_if_no_gpu()
  expect_true(has_gpu())
  local({
    p76_local_query_error()
    expect_false(has_gpu())
  })
  local({
    p76_local_query_error(p76_err_memory)
    expect_false(has_gpu())
  })
  expect_true(has_gpu())
})

test_that("gpu_details() reports no GPU and the CUDA error, not a 0-byte device", {
  skip_if_no_gpu()
  local({
    p76_local_query_error()
    info <- gpu_details()
    expect_false(info$available)
    expect_type(info$error, "character")
    expect_length(info$error, 1L)
    expect_match(info$error, "cudaErrorDevicesUnavailable", fixed = TRUE)
    # the device was found; only its memory query failed
    expect_gte(info$device_count, 1L)
    # no made-up sizes
    expect_true(is.null(info$total_memory) || is.na(info$total_memory))
    expect_true(is.null(info$free_memory) || is.na(info$free_memory))
  })
  local({
    p76_local_query_error(p76_err_memory)
    info <- gpu_details()
    expect_false(info$available)
    expect_match(info$error, "cudaErrorMemoryAllocation", fixed = TRUE)
  })
  # and back to normal
  info <- gpu_details()
  expect_true(info$available)
  expect_null(info$error)
  expect_gt(info$total_memory, 0)
})

test_that("show_gpu() says there is no usable GPU and why", {
  skip_if_no_gpu()
  local({
    p76_local_query_error()
    out <- paste(utils::capture.output(res <- show_gpu()), collapse = "\n")
    expect_false(res$available)
    expect_match(out, "No GPU available", fixed = TRUE)
    expect_match(out, "cudaErrorDevicesUnavailable", fixed = TRUE)
    expect_no_match(out, "GB total", fixed = TRUE)
  })
})

test_that("gpu_memory_state() reports no memory figures while the query fails", {
  skip_if_no_gpu()
  local({
    p76_local_query_error()
    st <- gpu_memory_state()
    expect_false(st$available)
    expect_true(is.na(st$total_bytes))
    expect_true(is.na(st$free_bytes))
  })
  expect_true(gpu_memory_state()$available)
})

test_that("the backend set-up with a device that can't be queried records no GPU", {
  skip_if_no_gpu()
  withr::local_options(cuplyr.gpu_available = NULL)
  installs <- 0L
  local({
    local_mocked_bindings(memory_resource_install = function() {
      installs <<- installs + 1L
      invisible("async")
    })
    p76_local_query_error()
    # what the first native call runs after the binding is loaded (it used to be
    # .onLoad)
    cuplyr:::cuplyr_backend_setup()
  })
  expect_false(getOption("cuplyr.gpu_available"))
  # no memory resource set-up for a device that can't be used
  expect_identical(installs, 0L)
})

test_that("the attach message names the failed query instead of a 0 GB GPU", {
  skip_if_no_gpu()
  withr::local_envvar(CUPLYR_DISABLE_GPU = NA)
  msgs <- local({
    p76_local_query_error()
    m <- character()
    withCallingHandlers(
      cuplyr:::.onAttach(NULL, "cuplyr"),
      message = function(cnd) {
        m <<- c(m, conditionMessage(cnd))
        invokeRestart("muffleMessage")
      }
    )
    paste(m, collapse = "\n")
  })
  expect_match(msgs, "cudaErrorDevicesUnavailable", fixed = TRUE)
  expect_no_match(msgs, "0 GB", fixed = TRUE)
})

test_that("an out-of-memory error while the device can't be queried does not advise gpu_gc()", {
  skip_if_no_gpu()
  d <- tbl_gpu(data.frame(x = c(0.25, 0.75, 1.5)), lazy = FALSE)
  err <- local({
    p76_local_query_error()
    gpu_oom_inject(100000L)
    withr::defer(gpu_oom_inject(0L))
    tryCatch(filter(d, x > 0.5), error = function(e) e)
  })
  expect_s3_class(err, "cuplyr_error_gpu_oom")
  expect_false(isTRUE(err$memory$available))
  msg <- conditionMessage(err)
  expect_match(msg, "cudaErrorDevicesUnavailable", fixed = TRUE)
  expect_no_match(msg, "call `gpu_gc()`", fixed = TRUE)
  expect_no_match(msg, "\\bNA\\b")
  # the device is usable again afterwards
  expect_identical(collect(filter(d, x > 0.5))$x, c(0.75, 1.5))
})

test_that("an out-of-memory error on a device that can be queried still advises gpu_gc()", {
  skip_if_no_gpu()
  d <- tbl_gpu(data.frame(x = c(0.25, 0.75, 1.5)), lazy = FALSE)
  err <- local({
    gpu_oom_inject(100000L)
    withr::defer(gpu_oom_inject(0L))
    tryCatch(filter(d, x > 0.5), error = function(e) e)
  })
  expect_s3_class(err, "cuplyr_error_gpu_oom")
  expect_match(conditionMessage(err), "call `gpu_gc()`", fixed = TRUE)
})
