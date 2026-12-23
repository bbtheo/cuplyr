# The memory-resource benchmark's helpers (bench/memory-resource-lib.R) that need
# no GPU: which environment a child gets, the alternating run order, the
# summaries the report is built from, the timing loop (with gpu_sync() and gc()
# shadowed in the sourced environment), the IO-effect table, and the checks the
# driver makes before it starts a child.

test_that("sourcing the lib defines functions and changes nothing else", {
  search_before <- search()
  opts_before <- options()
  libs_before <- .libPaths()
  env_before <- Sys.getenv()
  mr <- memory_bench_lib()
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
  mr <- memory_bench_lib()
  expect_identical(mr$mr_configs(), c("async", "pool", "cuda"))
})

test_that("mr_child_env() names the resource and clears every other switch", {
  mr <- memory_bench_lib()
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
  mr <- memory_bench_lib()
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
  mr <- memory_bench_lib()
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
  mr <- memory_bench_lib()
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
  mr <- memory_bench_lib()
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

# Shadow gc() and gpu_sync() in `mr` so that they write to `log`, which the
# closures under test write to as well.
mr32x_logged <- function(mr) {
  log <- new.env()
  log$events <- character()
  add <- function(x) log$events <- c(log$events, x)
  mr$gc <- function(...) add("gc")
  mr$gpu_sync <- function() add("sync")
  list(log = log, add = add)
}

test_that("mr_time() leaves the warm-up out of the batches and syncs once per batch", {
  mr <- memory_bench_lib()
  l <- mr32x_logged(mr)
  fn <- function() l$add("fn")
  d <- mr$mr_time(fn, warmup = 2, batches = 3, k = 4)
  expect_named(d, c("batch", "seconds", "calls"))
  expect_equal(d$batch, 1:3)
  # the given k for every batch
  expect_equal(d$calls, rep(4L, 3))
  expect_true(all(is.finite(d$seconds) & d$seconds >= 0))
  warm <- c("fn", "sync")
  batch <- c("gc", rep("fn", 4), "sync")
  # each warm-up call is followed by a sync; each batch is gc, k calls, one sync
  expect_equal(l$log$events, c(rep(warm, 2), rep(batch, 3)))
  # gc() never runs inside a batch: it is always directly before the first call
  ev <- l$log$events
  expect_true(all(ev[which(ev == "gc") + 1L] == "fn"))
  expect_equal(sum(ev == "fn"), 2 + 3 * 4)
})

test_that("mr_time() picks one k from the warm-up and keeps it for every batch", {
  mr <- memory_bench_lib()
  l <- mr32x_logged(mr)
  d <- mr$mr_time(function() Sys.sleep(0.01), warmup = 2, batches = 4,
                  min_batch = 0.05, max_calls = 100L)
  expect_length(unique(d$calls), 1L)
  # a call takes at least 10 ms, so a batch of >= 50 ms needs at most 5 calls
  expect_gte(d$calls[[1]], 1L)
  expect_lte(d$calls[[1]], 5L)
  capped <- mr$mr_time(function() NULL, warmup = 1, batches = 2, max_calls = 7L)
  expect_equal(capped$calls, c(7L, 7L))
})

test_that("mr_time_interleaved() runs batch b of every closure before batch b + 1, rotating the order", {
  mr <- memory_bench_lib()
  l <- mr32x_logged(mr)
  fns <- list(a = function() l$add("a"), b = function() l$add("b"), c = function() l$add("c"))
  d <- mr$mr_time_interleaved(fns, warmup = 1, batches = 4, ks = list(a = 1, b = 2, c = 3))
  ev <- l$log$events
  # each closure warms up on its own, in the order given
  expect_equal(ev[1:6], c("a", "sync", "b", "sync", "c", "sync"))
  timed <- ev[-(1:6)]
  one <- function(nm, k) c("gc", rep(nm, k), "sync")
  expect_equal(timed, c(
    one("a", 1), one("b", 2), one("c", 3),   # batch 1: a b c
    one("b", 2), one("c", 3), one("a", 1),   # batch 2: b c a
    one("c", 3), one("a", 1), one("b", 2),   # batch 3: c a b
    one("a", 1), one("b", 2), one("c", 3)))  # batch 4: a b c again
  # the result is per closure, in the order given, with that closure's k
  expect_equal(d$workload, rep(c("a", "b", "c"), each = 4))
  expect_equal(d$batch, rep(1:4, 3))
  expect_equal(d$calls, rep(c(1L, 2L, 3L), each = 4))
  expect_true(all(is.finite(d$seconds) & d$seconds >= 0))
})

test_that("mr_time_interleaved() sizes k from each closure's own warm-up unless it is given", {
  mr <- memory_bench_lib()
  l <- mr32x_logged(mr)
  fns <- list(slow = function() Sys.sleep(0.02), fast = function() NULL)
  d <- mr$mr_time_interleaved(fns, warmup = 2, batches = 2, ks = list(fast = 9),
                              min_batch = 0.04, max_calls = 50L)
  expect_equal(unique(d$calls[d$workload == "fast"]), 9L)
  k_slow <- unique(d$calls[d$workload == "slow"])
  expect_length(k_slow, 1L)
  expect_lte(k_slow, 2L)
})

test_that("mr_io_effect() divides the forked after/fresh ratio by the debug one", {
  mr <- memory_bench_lib()
  # two pairs; per process the verb takes `fresh`, then `after` seconds
  proc <- function(run, pair, config, streams, fresh, after) {
    data.frame(run = run, pair = pair, config = config, streams = streams, io = "light",
               workload = "filter", phase = c("fresh", "after_io"), value = c(fresh, after),
               stringsAsFactors = FALSE)
  }
  d <- rbind(
    proc(1, 1, "async", "debug", 100, 98),    # 0.98
    proc(2, 1, "async", "forked", 100, 103),  # 1.03
    proc(3, 2, "async", "debug", 200, 200),   # 1.00
    proc(4, 2, "async", "forked", 200, 220),  # 1.10
    proc(5, 1, "pool", "debug", 50, 50),
    proc(6, 1, "pool", "forked", 50, 50))
  e <- mr$mr_io_effect(d)
  expect_equal(nrow(e$processes), 6L)
  expect_equal(e$processes$ratio[e$processes$run == 2], 1.03)
  eff <- e$effect[e$effect$config == "async", ]
  expect_equal(nrow(eff), 1L)
  expect_equal(eff$forked_median, mean(c(1.03, 1.10)))
  expect_equal(eff$debug_median, mean(c(0.98, 1.00)))
  expect_equal(eff$effect, mean(c(1.03, 1.10)) / mean(c(0.98, 1.00)))
  expect_equal(eff$forked_n, 2L)
  expect_equal(eff$debug_n, 2L)
  # within the pairs: 1.03 / 0.98 and 1.10 / 1.00
  expect_equal(eff$min, 1.03 / 0.98)
  expect_equal(eff$max, 1.10)
  expect_equal(eff$n_pairs, 2L)
  expect_equal(e$effect$effect[e$effect$config == "pool"], 1)
})

test_that("mr_check_driver() names what it does not accept before anything runs", {
  mr <- memory_bench_lib()
  ok <- list(steps = c("verbs", "summary"), configs = c("async", "pool"),
             streams = c("debug", "forked"), io = "light",
             reps = c(verbs = 6L, workloads = 6L, memory = 2L), sizes = list(batches = 3),
             out_dir = NULL, root = ".", min_free_bytes = 7e9, timeout = 3600)
  expect_no_error(mr$mr_check_driver(ok))
  with <- function(...) utils::modifyList(ok, list(...), keep.null = TRUE)
  expect_error(mr$mr_check_driver(with(steps = c("verbs", "verb"))), "verb")
  expect_error(mr$mr_check_driver(with(configs = "managed")), "managed")
  expect_error(mr$mr_check_driver(with(configs = c("async", "async"))), "async")
  expect_error(mr$mr_check_driver(with(streams = "both")), "both")
  expect_error(mr$mr_check_driver(with(io = "heavy")), "heavy")
  expect_error(mr$mr_check_driver(with(io = c("light", "suite"))), "io")
  expect_error(mr$mr_check_driver(with(reps = 0)), "reps")
  expect_error(mr$mr_check_driver(with(reps = 1.5)), "1.5")
  expect_error(mr$mr_check_driver(with(reps = c(vrbs = 2L))), "vrbs")
  expect_error(mr$mr_check_driver(with(sizes = list(rows = 10))), "rows")
  expect_error(mr$mr_check_driver(with(min_free_bytes = -1)), "min_free_bytes")
  expect_error(mr$mr_check_driver(with(timeout = "long")), "timeout")
  # a field the driver does not know, given by the user
  expect_error(mr$mr_check_driver(ok, given = c("steps", "step")), "step")
  expect_no_error(mr$mr_check_driver(ok, given = c("steps", "io")))
  expect_identical(mr$mr_ios(), c("light", "suite"))
})

test_that("mr_run_child() refuses an unknown io before it starts a process", {
  mr <- memory_bench_lib()
  expect_error(mr$mr_run_child("verbs", "async", io = "heavy", root = "."), "io")
})

test_that("the parquet test files of io = \"suite\" are cuplyr's own, without the switch test", {
  mr <- memory_bench_lib()
  files <- basename(mr$mr_parquet_test_files(bench_source_root()))
  expect_true("test-io-parquet.R" %in% files)
  expect_true(any(grepl("^test-parity-F85-", files)))
  expect_true(any(grepl("^test-parquet-", files)))
  expect_false("test-parity-F85-a2-streams.R" %in% files)
  expect_identical(files, sort(files))
  expect_length(mr$mr_parquet_test_files(withr::local_tempdir()), 0L)
})

test_that("mr_threads() reads this process's thread count", {
  mr <- memory_bench_lib()
  n <- mr$mr_threads()
  expect_true(is.integer(n))
  if (file.exists("/proc/self/status")) expect_gte(n, 1L) else expect_true(is.na(n))
})

# mr_child_verbs() with everything that touches the GPU shadowed in the sourced
# environment: the uploads, the parquet calls and the timing loop. The shadowed
# mr_time_interleaved() hands out a distinct k per verb when it is asked to size
# them (`ks = NULL`) and otherwise uses the `ks` it was given, as the real one
# does; what is under test is that the after-IO phase is given the fresh phase's
# k per verb, and that the IO runs between the two phases.
mr32x_verbs_child <- function(io, workloads = NULL) {
  mr <- memory_bench_lib()
  l <- mr32x_logged(mr)
  mr$tbl_gpu <- function(x, lazy) {
    l$add("upload")
    x
  }
  mr$write_parquet_gpu <- function(x, path) l$add("write")
  mr$read_parquet_gpu <- function(path, lazy) {
    l$add("read")
    NULL
  }
  mr$mr_run_io_suite <- function(root, state) l$add("suite")
  mr$mr_threads <- function() 7L
  mr$mr_verb_calls <- function(tbl, dim) {
    stats::setNames(lapply(mr$mr_verbs(), function(v) function() NULL), mr$mr_verbs())
  }
  fresh_k <- c(filter = 3L, mutate = 5L, arrange = 7L, summarise = 11L, select = 13L, join = 17L)
  seen <- list()
  mr$mr_time_interleaved <- function(fns, warmup, batches, ks = NULL, ...) {
    seen[[length(seen) + 1L]] <<- list(names = names(fns), ks = ks)
    l$add(if (is.null(ks)) "time_fresh" else "time_after")
    k <- if (is.null(ks)) fresh_k[names(fns)] else vapply(names(fns), function(v) as.integer(ks[[v]]), 1L)
    data.frame(workload = rep(names(fns), each = batches),
               batch = rep(seq_len(batches), times = length(fns)),
               seconds = 1e-4, calls = rep(unname(k), each = batches),
               stringsAsFactors = FALSE)
  }
  state <- new.env()
  out <- mr$mr_child_verbs(mr$mr_sizes(verb_rows = 10, io_rows = 10, batches = 2, warmup = 1),
                           tmp = withr::local_tempdir(), workloads = workloads, io = io,
                           root = ".", state = state)
  list(out = out, seen = seen, events = l$log$events, state = state, fresh_k = fresh_k)
}

test_that("mr_child_verbs() times the after-IO phase with the fresh phase's k for every verb", {
  r <- mr32x_verbs_child("light")
  expect_length(r$seen, 2L)
  expect_null(r$seen[[1]]$ks)
  # the second phase is given the k the first one picked, verb by verb
  expect_identical(lapply(r$seen[[2]]$ks, as.integer), as.list(r$fresh_k))
  out <- r$out
  expect_setequal(unique(out$phase), c("fresh", "after_io"))
  for (v in names(r$fresh_k)) {
    expect_identical(unique(out$calls[out$workload == v & out$phase == "fresh"]), r$fresh_k[[v]])
    expect_identical(unique(out$calls[out$workload == v & out$phase == "after_io"]), r$fresh_k[[v]])
  }
  # a subset of the verbs gets the k of exactly those verbs
  sub <- mr32x_verbs_child("light", workloads = c("join", "filter"))
  expect_identical(sub$seen[[1]]$names, c("filter", "join"))
  expect_identical(lapply(sub$seen[[2]]$ks, as.integer), as.list(r$fresh_k[c("filter", "join")]))
})

test_that("mr_child_verbs() runs the parquet IO between the two phases, the test files only with io = \"suite\"", {
  ev_of <- function(r) r$events[r$events %in% c("time_fresh", "write", "read", "suite", "time_after")]
  light <- mr32x_verbs_child("light")
  expect_identical(ev_of(light), c("time_fresh", "write", "read", "time_after"))
  suite <- mr32x_verbs_child("suite")
  expect_identical(ev_of(suite), c("time_fresh", "write", "read", "suite", "time_after"))
  # the stream reading is taken at the first parquet call, the thread counts around the IO
  expect_false(is.null(suite$state$debug_stream))
  expect_identical(suite$state$threads_before_io, 7L)
  expect_identical(suite$state$threads_after_io, 7L)
  expect_true(is.finite(suite$state$io_seconds))
})
