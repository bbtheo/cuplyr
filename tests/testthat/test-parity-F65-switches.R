# memory_resource_install()'s decisions with the C++ side mocked (no hardware here
# lacks cudaMallocAsync, so the fallback can't run for real), and edges of the memory
# switches.

# Clear the switches; a fixed initial size keeps memory_resource_config() off
# the device.
f65s_local_switches <- function(..., env = parent.frame()) {
  local_memory_switches_unset(env)
  withr::local_options(cuplyr.pool_initial = 0, ..., .local_envir = env)
}

test_that("a default async that can't be created falls back to the pool, with a warning", {
  f65s_local_switches()
  calls <- local_mock_mr_install("async")
  expect_warning(kind <- memory_resource_install(), "default \"async\".*using \"pool\" instead")
  expect_identical(kind, "pool")
  expect_identical(calls$kinds, c("async", "pool"))
})

test_that("an unknown kind (which means async) falls back like the default", {
  f65s_local_switches(cuplyr.memory_resource = "bogus-r3")
  calls <- local_mock_mr_install("async")
  got <- value_and_warnings(memory_resource_install())
  expect_identical(got$value, "pool")
  expect_identical(calls$kinds, c("async", "pool"))
  expect_length(got$warnings, 2)
})

test_that("an explicit async that can't be created leaves plain cudaMalloc", {
  f65s_local_switches(cuplyr.memory_resource = "async")
  calls <- local_mock_mr_install("async")
  expect_warning(kind <- memory_resource_install(), "plain cudaMalloc")
  expect_identical(kind, "cuda")
  expect_identical(calls$kinds, "async")

  withr::local_options(cuplyr.memory_resource = NULL)
  withr::local_envvar(CUPLYR_MEMORY_RESOURCE = " ASYNC ")
  calls <- local_mock_mr_install("async")
  expect_warning(kind <- memory_resource_install(), "plain cudaMalloc")
  expect_identical(kind, "cuda")
  expect_identical(calls$kinds, "async")
})

test_that("a pool that can't be created leaves plain cudaMalloc, explicit or as the fallback", {
  f65s_local_switches(cuplyr.memory_resource = "pool")
  calls <- local_mock_mr_install("pool")
  expect_warning(kind <- memory_resource_install(), "plain cudaMalloc")
  expect_identical(kind, "cuda")
  expect_identical(calls$kinds, "pool")

  withr::local_options(cuplyr.memory_resource = NULL)
  calls <- local_mock_mr_install(c("async", "pool"))
  expect_warning(kind <- memory_resource_install(), "plain cudaMalloc")
  expect_identical(kind, "cuda")
  expect_identical(calls$kinds, c("async", "pool"))
})

test_that("when the default async and then the pool fail, the warning names both errors", {
  f65s_local_switches()
  calls <- local_mock_mr_install(c("async", "pool"))
  got <- value_and_warnings(memory_resource_install())
  expect_identical(got$value, "cuda")
  expect_length(got$warnings, 1)
  expect_match(got$warnings, "async memory resource: not supported", fixed = TRUE)
  expect_match(got$warnings, "pool memory resource: not supported", fixed = TRUE)
  # The wrapper doesn't repeat what the errors already say.
  expect_identical(
    lengths(regmatches(got$warnings, gregexpr("could not create", got$warnings))), 2L
  )
})

test_that("the fallback-to-pool warning carries the async error once", {
  f65s_local_switches()
  calls <- local_mock_mr_install("async")
  got <- value_and_warnings(memory_resource_install())
  expect_identical(got$value, "pool")
  expect_length(got$warnings, 1)
  expect_match(got$warnings, "async memory resource: not supported", fixed = TRUE)
  expect_identical(
    lengths(regmatches(got$warnings, gregexpr("could not create", got$warnings))), 1L
  )
})

test_that("an error reading the switches warns and still pins this copy, creating nothing", {
  # gpu_mr_install() pins the library copy; the failure path must still call it,
  # switched off so it creates nothing.
  f65s_local_switches()
  calls <- local_mock_mr_install("async")
  local_mocked_bindings(memory_resource_config = function() stop("unreadable switch"))
  expect_warning(kind <- memory_resource_install(), "plain cudaMalloc.*unreadable switch")
  expect_identical(kind, "cuda")
  expect_identical(calls$enabled, FALSE)
})

test_that("an option memory_resource_config() can't read is invalid: the default is used, not a failed load", {
  f65s_local_switches(cuplyr.memory_resource = function() "pool")
  rm(list = ls(cuplyr_opt_state, all.names = TRUE), envir = cuplyr_opt_state)
  expect_warning(cfg <- memory_resource_config(), class = "cuplyr_warning_invalid_option")
  expect_identical(cfg$kind, "async")
  expect_true(cfg$enabled)
  calls <- local_mock_mr_install()
  expect_identical(memory_resource_install(), "async")
  expect_identical(calls$kinds, "async")
  expect_identical(calls$enabled, TRUE)
})

test_that("an error after gpu_mr_install() was called does not call it again", {
  # An explicit async that fails was pinned by that call already.
  f65s_local_switches(cuplyr.memory_resource = "async")
  calls <- local_mock_mr_install("async")
  expect_warning(memory_resource_install(), "plain cudaMalloc")
  expect_identical(calls$enabled, TRUE)
})

test_that("with the off switch, nothing is created and no fallback is tried", {
  f65s_local_switches(cuplyr.memory_pool = FALSE)
  calls <- local_mock_mr_install("async")
  expect_no_warning(kind <- memory_resource_install())
  expect_identical(kind, "cuda")
  expect_identical(calls$enabled, FALSE)
})

test_that("when the process already has a resource, the switches are not read", {
  f65s_local_switches(cuplyr.memory_resource = "bogus", cuplyr.release_threshold = "1GB")
  calls <- new.env()
  calls$args <- list()
  local_mocked_bindings(
    gpu_mr_exists = function() TRUE,
    gpu_mr_install = function(enabled, kind, initial, release_threshold) {
      calls$args <- c(calls$args, list(list(enabled = enabled)))
      "pool"
    },
    memory_resource_config = function() stop("the switches must not be read")
  )
  expect_no_warning(kind <- memory_resource_install())
  expect_identical(kind, "pool")
  # Reuse only: enabled = FALSE never creates a resource.
  expect_identical(calls$args, list(list(enabled = FALSE)))
})

test_that("gpu_gc() warns instead of failing when returning memory raises a CUDA error", {
  skip_if_no_gpu()
  local_mocked_bindings(gpu_mr_release = function() stop("CUDA error (gpu_mr_release): boom"))
  expect_warning(res <- gpu_gc(aggressive = FALSE), "could not return memory")
  expect_true(is.list(res))
  expect_true(all(c("freed_bytes", "released_bytes") %in% names(res)))
})

test_that("a logical or non-numeric cuplyr.release_threshold warns and means none; NA is unset", {
  local_memory_switches_unset()
  # NA (of any type) counts as unset, like the other switches: no warning.
  withr::with_options(list(cuplyr.release_threshold = NA_real_), {
    expect_no_warning(cfg <- memory_resource_config())
    expect_true(is.na(cfg$release_threshold))
  })
  withr::with_options(list(cuplyr.release_threshold = TRUE), {
    expect_warning(cfg <- memory_resource_config(), "cuplyr.release_threshold", fixed = TRUE)
    expect_true(is.na(cfg$release_threshold))
  })
  withr::with_envvar(c(CUPLYR_RELEASE_THRESHOLD = "1GB"), {
    expect_warning(cfg <- memory_resource_config(), "1GB", fixed = TRUE)
    expect_true(is.na(cfg$release_threshold))
  })
  # A zero-length option falls through to the env var.
  withr::with_envvar(c(CUPLYR_RELEASE_THRESHOLD = "1024"),
    withr::with_options(list(cuplyr.release_threshold = numeric(0)),
                        expect_identical(memory_resource_config()$release_threshold, 1024)))
})

test_that("cuplyr.memory_resource = 'cuda' switches off even when cuplyr.memory_pool is TRUE", {
  local_memory_switches_unset()
  withr::local_options(cuplyr.memory_resource = " CUDA ", cuplyr.memory_pool = TRUE)
  expect_no_warning(cfg <- memory_resource_config())
  expect_false(cfg$enabled)
})
