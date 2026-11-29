# #32: the memory-resource benchmark's helpers (bench/memory-resource-lib.R)
# that need no GPU: which environment a child gets, the alternating run order,
# and the summaries the report is built from.
#
# bench/ is .Rbuildignore'd, so these skip outside a source checkout.

mr32_lib <- function() {
  root <- testthat::test_path("..", "..")
  if (!file.exists(file.path(root, "DESCRIPTION"))) {
    testthat::skip("not in a source checkout; bench/ is not shipped")
  }
  path <- file.path(root, "bench", "memory-resource-lib.R")
  testthat::expect_true(file.exists(path), label = "bench/memory-resource-lib.R exists")
  if (!file.exists(path)) testthat::skip("bench/memory-resource-lib.R missing (failure recorded)")
  e <- new.env(parent = globalenv())
  sys.source(path, envir = e)
  e
}

test_that("sourcing the lib defines functions and changes nothing else", {
  search_before <- search()
  opts_before <- options()
  libs_before <- .libPaths()
  env_before <- Sys.getenv()
  mr <- mr32_lib()
  expect_identical(search(), search_before)
  expect_identical(options(), opts_before)
  expect_identical(.libPaths(), libs_before)
  expect_identical(Sys.getenv(), env_before)
  fns <- c("mr_configs", "mr_child_env", "mr_schedule", "mr_sizes",
           "mr_run_child", "mr_summary", "mr_ratios")
  for (f in fns) expect_true(is.function(mr[[f]]), label = f)
  # nothing but functions at the top level
  objs <- mget(ls(mr, all.names = TRUE), envir = mr)
  expect_true(all(vapply(objs, is.function, logical(1))))
})

test_that("mr_configs() lists the three resources", {
  mr <- mr32_lib()
  expect_identical(mr$mr_configs(), c("async", "pool", "cuda"))
})

test_that("mr_child_env() names the resource and clears every other switch", {
  mr <- mr32_lib()
  switches <- c("CUPLYR_MEMORY_RESOURCE", "CUPLYR_MEMORY_POOL",
                "CUPLYR_POOL_INITIAL", "CUPLYR_RELEASE_THRESHOLD")
  for (cfg in c("async", "pool", "cuda")) {
    env <- mr$mr_child_env(cfg)
    expect_type(env, "character")
    expect_true(all(switches %in% names(env)), label = cfg)
    expect_identical(env[["CUPLYR_MEMORY_RESOURCE"]], cfg)
    expect_identical(unname(env[setdiff(switches, "CUPLYR_MEMORY_RESOURCE")]),
                     c("", "", ""))
  }
  expect_error(mr$mr_child_env("managed"))
  expect_error(mr$mr_child_env(c("async", "pool")))
})

test_that("mr_schedule() alternates the order of the configs from pair to pair", {
  mr <- mr32_lib()
  s <- mr$mr_schedule(c("async", "pool"), reps = 3)
  expect_s3_class(s, "data.frame")
  expect_true(all(c("run", "pair", "config") %in% names(s)))
  expect_identical(as.integer(s$run), 1:6)
  expect_identical(as.integer(s$pair), c(1L, 1L, 2L, 2L, 3L, 3L))
  expect_identical(as.character(s$config),
                   c("async", "pool", "pool", "async", "async", "pool"))

  s3 <- mr$mr_schedule(c("async", "pool", "cuda"), reps = 2)
  expect_identical(as.character(s3$config),
                   c("async", "pool", "cuda", "cuda", "pool", "async"))
  expect_identical(as.integer(table(factor(s3$config, c("async", "pool", "cuda")))),
                   c(2L, 2L, 2L))

  one <- mr$mr_schedule("pool", reps = 2)
  expect_identical(as.character(one$config), c("pool", "pool"))

  expect_error(mr$mr_schedule(c("async", "pool"), reps = 0))
  expect_error(mr$mr_schedule(c("async", "async"), reps = 2))
  expect_error(mr$mr_schedule(c("async", "managed"), reps = 2))
})

test_that("mr_sizes() has the documented defaults and refuses unknown names", {
  mr <- mr32_lib()
  s <- mr$mr_sizes()
  expected <- list(verb_rows = 1e3, io_rows = 1e6, pipeline_rows = 1e6,
                   join_rows = 1e7, join_keys = 1e6, group_rows = 1e7,
                   group_keys = 1e5, arrange_rows = 1e7, readme_rows = 2.5e7,
                   parquet_rows = 1e7, frag_mb = 64, batches = 15, warmup = 3)
  expect_true(all(names(expected) %in% names(s)))
  for (nm in names(expected)) {
    expect_equal(s[[nm]], expected[[nm]], label = nm)
  }
  small <- mr$mr_sizes(verb_rows = 100, batches = 2)
  expect_equal(small$verb_rows, 100)
  expect_equal(small$batches, 2)
  expect_equal(small$join_rows, 1e7)
  expect_error(mr$mr_sizes(rows = 10))
})

test_that("mr_summary() gives median, min, max and n per group", {
  mr <- mr32_lib()
  d <- data.frame(
    config = rep(c("async", "pool"), each = 4),
    workload = rep(c("filter", "filter", "mutate", "mutate"), 2),
    process = rep(1:2, 4),
    value = c(1, 3, 10, 20, 2, 4, 30, 50)
  )
  s <- mr$mr_summary(d, by = c("config", "workload"))
  expect_true(all(c("config", "workload", "median", "min", "max", "n") %in% names(s)))
  expect_equal(nrow(s), 4L)
  row <- function(cfg, wl) s[s$config == cfg & s$workload == wl, , drop = FALSE]
  expect_equal(row("async", "filter")$median, 2)
  expect_equal(row("async", "filter")$min, 1)
  expect_equal(row("async", "filter")$max, 3)
  expect_equal(as.integer(row("async", "filter")$n), 2L)
  expect_equal(row("pool", "mutate")$median, 40)
  # odd count: the middle value
  d3 <- data.frame(config = "pool", workload = "x", process = 1:3, value = c(5, 1, 9))
  s3 <- mr$mr_summary(d3, by = c("config", "workload"))
  expect_equal(s3$median, 5)
  expect_equal(as.integer(s3$n), 3L)
})

test_that("mr_ratios() compares two configs within each pair", {
  mr <- mr32_lib()
  d <- data.frame(
    config = c("async", "pool", "pool", "async", "async", "pool", "async"),
    pair = c(1, 1, 2, 2, 3, 3, 4),
    workload = "filter",
    value = c(1.1, 1.0, 2.0, 2.4, 0.9, 1.0, 5.0)
  )
  r <- mr$mr_ratios(d, num = "async", den = "pool", by = "workload")
  expect_true(all(c("workload", "median", "min", "max", "n_pairs") %in% names(r)))
  expect_equal(nrow(r), 1L)
  # pairs 1-3 have both configs (1.1, 1.2, 0.9); pair 4 has only async
  expect_equal(as.integer(r$n_pairs), 3L)
  expect_equal(r$median, 1.1)
  expect_equal(r$min, 0.9)
  expect_equal(r$max, 1.2)

  two <- rbind(d, transform(d, workload = "mutate", value = value * 2))
  r2 <- mr$mr_ratios(two, num = "async", den = "pool", by = "workload")
  expect_equal(nrow(r2), 2L)
  expect_equal(r2$median[r2$workload == "mutate"], 1.1)
})
