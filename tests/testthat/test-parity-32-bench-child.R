# #32: the memory-resource benchmark's child processes and driver
# (bench/memory-resource-lib.R, bench/memory-resource.R), run at tiny sizes.
#
# What matters most: every child really runs under the resource it is named
# for (a benchmark that silently measures async twice would be worthless), the
# "forked" stream setting really reaches the first parquet call without
# libcudf's debug stream pool, and the driver writes what the report needs.
#
# bench/ is .Rbuildignore'd, so these skip outside a source checkout.

mr32c_root <- function() {
  root <- testthat::test_path("..", "..")
  if (!file.exists(file.path(root, "DESCRIPTION"))) {
    testthat::skip("not in a source checkout; bench/ is not shipped")
  }
  normalizePath(root, mustWork = TRUE)
}

mr32c_lib <- function() {
  root <- mr32c_root()
  path <- file.path(root, "bench", "memory-resource-lib.R")
  testthat::expect_true(file.exists(path), label = "bench/memory-resource-lib.R exists")
  if (!file.exists(path)) testthat::skip("bench/memory-resource-lib.R missing (failure recorded)")
  e <- new.env(parent = globalenv())
  sys.source(path, envir = e)
  e
}

# The children allocate from the device, not from this process's resource,
# which caches what earlier tests freed: hand it back first
# (gpu_free_for_child(), helper-memory.R, returns the device's free bytes then).
# A child needs its CUDA context and the resource's initial reservation (up to
# 1 GiB). The message starts like skip_if_insufficient_gpu_memory()'s, so a skip
# next to the suite's parallel shards counts as an error rather than vanishing.
mr32c_skip_unless_child_fits <- function(bytes = 2e9) {
  skip_if_no_gpu()
  skip_if_not_installed("callr")
  free <- gpu_free_for_child()
  if (is.na(free) || free < bytes) {
    skip(sprintf("Insufficient GPU memory: need %.1f GB free on the device for a child, have %.1f GB",
                 bytes / 1e9, free / 1e9))
  }
}

mr32c_tiny <- function(mr) {
  mr$mr_sizes(verb_rows = 100, io_rows = 1e4, pipeline_rows = 1e4,
              join_rows = 1e4, join_keys = 100, group_rows = 1e4,
              group_keys = 100, arrange_rows = 1e4, readme_rows = 1e4,
              parquet_rows = 1e4, frag_mb = 8, batches = 2, warmup = 1)
}

mr32c_verbs <- c("filter", "mutate", "arrange", "summarise", "select", "join")
mr32c_workloads <- c("pipeline", "join", "group_by", "arrange", "readme",
                     "parquet_write", "parquet_read")
mr32c_metrics <- c("reserved_before_bytes", "peak_bytes", "reserved_bytes",
                   "held_after_gc_bytes", "released_bytes",
                   "reserved_after_gpu_gc_bytes")

mr32c_check_timings <- function(t, task, workloads, phases) {
  expect_s3_class(t, "data.frame")
  expect_true(all(c("task", "workload", "phase", "batch", "seconds") %in% names(t)))
  expect_true(all(t$task == task))
  for (ph in phases) {
    got <- unique(t$workload[t$phase == ph])
    expect_setequal(got, workloads)
    # every workload has the requested number of timed batches
    n <- table(t$workload[t$phase == ph])
    expect_true(all(n == 2L), label = paste("2 batches per workload in phase", ph))
  }
  expect_setequal(unique(t$phase), phases)
  expect_true(all(is.finite(t$seconds) & t$seconds > 0))
}

test_that("a verbs child under pool runs the pool, with the debug stream pool, fresh and after IO", {
  mr32c_skip_unless_child_fits()
  mr <- mr32c_lib()
  res <- mr$mr_run_child("verbs", "pool", streams = "debug",
                         sizes = mr32c_tiny(mr), root = mr32c_root())
  expect_identical(res$resource, "pool")
  expect_true(isTRUE(res$debug_stream))
  mr32c_check_timings(res$timings, "verbs", mr32c_verbs, c("fresh", "after_io"))
})

test_that("a verbs child under async with forked streams runs async, without the debug stream pool", {
  mr32c_skip_unless_child_fits()
  mr <- mr32c_lib()
  res <- mr$mr_run_child("verbs", "async", streams = "forked",
                         sizes = mr32c_tiny(mr), root = mr32c_root())
  expect_identical(res$resource, "async")
  expect_false(isTRUE(res$debug_stream))
  expect_false(is.na(res$debug_stream))
  mr32c_check_timings(res$timings, "verbs", mr32c_verbs, c("fresh", "after_io"))
})

test_that("a child ignores the parent's memory-resource switches", {
  mr32c_skip_unless_child_fits()
  mr <- mr32c_lib()
  withr::local_envvar(CUPLYR_MEMORY_RESOURCE = "pool", CUPLYR_MEMORY_POOL = "0",
                      CUPLYR_RELEASE_THRESHOLD = "0")
  res <- mr$mr_run_child("verbs", "async", sizes = mr32c_tiny(mr), root = mr32c_root())
  expect_identical(res$resource, "async")
  res_cuda <- mr$mr_run_child("verbs", "cuda", sizes = mr32c_tiny(mr), root = mr32c_root())
  expect_identical(res_cuda$resource, "cuda")
  expect_error(mr$mr_run_child("verbs", "async", streams = "both",
                               sizes = mr32c_tiny(mr), root = mr32c_root()))
  expect_error(mr$mr_run_child("nothing", "async",
                               sizes = mr32c_tiny(mr), root = mr32c_root()))
})

test_that("a workloads child times every real workload", {
  mr32c_skip_unless_child_fits()
  mr <- mr32c_lib()
  res <- mr$mr_run_child("workloads", "async", sizes = mr32c_tiny(mr), root = mr32c_root())
  expect_identical(res$resource, "async")
  expect_true(isTRUE(res$debug_stream))
  phases <- unique(res$timings$phase)
  expect_length(phases, 1L)
  mr32c_check_timings(res$timings, "workloads", mr32c_workloads, phases)
})

test_that("a memory child reports peak, reservation and what gpu_gc() gives back", {
  mr32c_skip_unless_child_fits()
  mr <- mr32c_lib()
  sizes <- mr32c_tiny(mr)
  root <- mr32c_root()
  for (cfg in c("async", "pool")) {
    res <- mr$mr_run_child("memory", cfg, sizes = sizes, root = root)
    expect_identical(res$resource, cfg)
    m <- res$memory
    expect_s3_class(m, "data.frame")
    expect_true(all(c("workload", "metric", "bytes") %in% names(m)))
    expect_setequal(unique(m$workload), c(mr32c_workloads, "fragment"))
    for (wl in unique(m$workload)) {
      expect_setequal(m$metric[m$workload == wl], mr32c_metrics)
    }
    get <- function(wl, metric) m$bytes[m$workload == wl & m$metric == metric]
    expect_true(all(is.finite(m$bytes)))
    for (wl in unique(m$workload)) {
      expect_gt(get(wl, "peak_bytes"), 0)
      # the resource holds at least what was in use at the peak
      expect_gte(get(wl, "reserved_bytes"), get(wl, "peak_bytes"))
    }
    if (cfg == "async") {
      # gpu_gc() trims the async pool: something comes back for every workload
      for (wl in unique(m$workload)) {
        expect_gt(get(wl, "released_bytes"), 0)
        expect_lt(get(wl, "reserved_after_gpu_gc_bytes"), get(wl, "reserved_bytes"))
      }
    } else {
      # the pool never shrinks
      for (wl in unique(m$workload)) {
        expect_equal(get(wl, "released_bytes"), 0)
        expect_equal(get(wl, "reserved_after_gpu_gc_bytes"), get(wl, "reserved_bytes"))
      }
    }
  }
  # one workload per child, as the driver's memory step runs them
  one <- mr$mr_run_child("memory", "pool", sizes = sizes, root = root,
                         workloads = "fragment")
  expect_identical(unique(one$memory$workload), "fragment")
  expect_setequal(one$memory$metric, mr32c_metrics)
  expect_error(mr$mr_run_child("memory", "pool", sizes = sizes, root = root,
                               workloads = "nothing"))
})

test_that("the driver runs the configs in alternating order and writes runs, timings and summaries", {
  mr32c_skip_unless_child_fits()
  mr <- mr32c_lib()
  root <- mr32c_root()
  out <- withr::local_tempdir()
  driver <- file.path(root, "bench", "memory-resource.R")
  expect_true(file.exists(driver), label = "bench/memory-resource.R exists")
  skip_if_not(file.exists(driver))

  sizes <- as.list(mr32c_tiny(mr))
  run_driver <- function(steps, streams = c("debug", "forked"), reps = 2L) {
    assign("MR", list(steps = steps, configs = c("async", "pool"),
                      streams = streams, reps = reps,
                      sizes = sizes, out_dir = out, root = root,
                      min_free_bytes = 0),
           envir = globalenv())
    on.exit(rm("MR", envir = globalenv()), add = TRUE)
    # the driver prints its progress and tables; keep them out of the suite log
    utils::capture.output(suppressMessages(
      source(driver, local = new.env(parent = globalenv()))
    ))
    invisible()
  }
  run_driver("verbs")

  # mr_read_csv() reads every byte column as double (#219): read.csv() alone
  # types a column from its values, so one appended row above 2^31 - 1 bytes
  # would change the type of the rows read before it
  runs <- mr$mr_read_csv(file.path(out, "runs.csv"))
  expect_true(all(c("run", "pair", "config", "streams", "task", "resource",
                    "git_head", "load1",
                    "host_used_bytes_before", "host_used_bytes_after",
                    "gpu_used_bytes_before", "gpu_used_bytes_after") %in% names(runs)))
  expect_equal(nrow(runs), 8L)  # 2 configs x 2 stream settings x 2 reps
  expect_true(all(runs$task == "verbs"))
  # every child ran under the resource it was scheduled for
  expect_identical(runs$resource, runs$config)
  expect_identical(as.integer(table(paste(runs$config, runs$streams))), rep(2L, 4))
  # within one stream setting, pair 1 runs async first and pair 2 pool first
  for (st in c("debug", "forked")) {
    r <- runs[runs$streams == st, , drop = FALSE]
    r <- r[order(r$run), , drop = FALSE]
    expect_identical(r$config, c("async", "pool", "pool", "async"))
    expect_identical(as.integer(r$pair), c(1L, 1L, 2L, 2L))
  }
  expect_true(all(nzchar(runs$git_head)))
  expect_true(all(is.finite(runs$host_used_bytes_before) & runs$host_used_bytes_before > 0))
  expect_true(all(is.finite(runs$gpu_used_bytes_after) & runs$gpu_used_bytes_after > 0))
  for (col in c("host_used_bytes_before", "host_used_bytes_after",
                "gpu_used_bytes_before", "gpu_used_bytes_after")) {
    expect_type(runs[[col]], "double")
  }

  tim <- utils::read.csv(file.path(out, "timings.csv"), stringsAsFactors = FALSE)
  expect_true(all(c("run", "config", "streams", "task", "workload", "phase",
                    "batch", "seconds") %in% names(tim)))
  expect_setequal(unique(tim$run), runs$run)
  expect_setequal(unique(tim$workload), mr32c_verbs)

  run_driver("summary")
  s <- utils::read.csv(file.path(out, "summary.csv"), stringsAsFactors = FALSE)
  expect_true(all(c("config", "streams", "task", "workload", "phase",
                    "median", "min", "max", "n") %in% names(s)))
  # one row per config x streams x workload x phase, each from 2 processes
  expect_equal(nrow(s), 2L * 2L * length(mr32c_verbs) * 2L)
  expect_true(all(s$n == 2L))
  r <- utils::read.csv(file.path(out, "ratios.csv"), stringsAsFactors = FALSE)
  expect_true(all(c("streams", "task", "workload", "phase",
                    "median", "min", "max", "n_pairs") %in% names(r)))
  expect_equal(nrow(r), 2L * length(mr32c_verbs) * 2L)
  expect_true(all(r$n_pairs == 2L))
  expect_true(all(is.finite(r$median) & r$median > 0))

  # a second verbs run appends, never overwrites, and numbers its runs on
  run_driver("verbs", streams = "debug", reps = 1L)
  runs2 <- mr$mr_read_csv(file.path(out, "runs.csv"))
  expect_equal(nrow(runs2), 10L)
  expect_false(anyDuplicated(runs2$run) > 0)
  expect_identical(runs2[seq_len(8), names(runs)], runs)
  # pairs continue too, so a later call's runs never pair with an earlier one's
  expect_true(all(runs2$pair[9:10] > max(runs$pair)))
  expect_identical(runs2$pair[9], runs2$pair[10])
  tim2 <- utils::read.csv(file.path(out, "timings.csv"), stringsAsFactors = FALSE)
  expect_setequal(unique(tim2$run), runs2$run)
})

test_that("the driver refuses to start a child when the device has too little free memory", {
  mr32c_skip_unless_child_fits()
  root <- mr32c_root()
  out <- withr::local_tempdir()
  driver <- file.path(root, "bench", "memory-resource.R")
  expect_true(file.exists(driver), label = "bench/memory-resource.R exists")
  skip_if_not(file.exists(driver))
  assign("MR", list(steps = "verbs", configs = c("async", "pool"), reps = 1L,
                    out_dir = out, root = root, min_free_bytes = 1e15),
         envir = globalenv())
  on.exit(rm("MR", envir = globalenv()), add = TRUE)
  expect_error(suppressMessages(source(driver, local = new.env(parent = globalenv()))), "free")
  expect_false(file.exists(file.path(out, "timings.csv")))
})
