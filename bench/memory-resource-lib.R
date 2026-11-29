# Helpers of the memory-resource benchmark (#32): which environment a child
# process gets, the alternating run order, the child's workloads and timing
# loop, machine snapshots, and the summaries the report is built from. The driver
# is bench/memory-resource.R.
#
# cuplyr picks its memory resource once per R process, when it loads, so every
# configuration is measured in fresh child processes (callr); a child loads the
# checkout with pkgload::load_all() and never installs anything.
#
# Sourcing this file defines functions and nothing else: no library() call, no
# option, environment or .libPaths() change, no object that is not a function.
# Packages are used as pkg::fn, so the caller decides which library they come
# from.

# ---- configurations, order, sizes ----------------------------------------------

mr_configs <- function() c("async", "pool", "cuda")

mr_tasks <- function() c("verbs", "workloads", "memory")

mr_streams <- function() c("debug", "forked")

# The six small verbs of the `verbs` task.
mr_verbs <- function() c("filter", "mutate", "arrange", "summarise", "select", "join")

# The workloads of the `workloads` task; `memory` adds "fragment".
mr_workloads <- function() {
  c("pipeline", "join", "group_by", "arrange", "readme", "parquet_write", "parquet_read")
}

# The units of a task that `workloads` of mr_run_child() may pick from.
mr_task_units <- function(task) {
  switch(task,
    verbs = mr_verbs(),
    workloads = mr_workloads(),
    memory = c(mr_workloads(), "fragment"))
}

# The environment variables of a child running `config`. The other memory
# switches are set to "" (unset for cuplyr), so a parent's settings never leak in.
mr_child_env <- function(config) {
  if (!is.character(config) || length(config) != 1L || is.na(config) || !config %in% mr_configs()) {
    stop("`config` must be one of ", paste(dQuote(mr_configs(), FALSE), collapse = ", "), call. = FALSE)
  }
  c(CUPLYR_MEMORY_RESOURCE = config, CUPLYR_MEMORY_POOL = "",
    CUPLYR_POOL_INITIAL = "", CUPLYR_RELEASE_THRESHOLD = "")
}

# `reps` pairs: pair k runs `configs` in order for odd k and reversed for even k
# (ABBA...), so drift is not confounded with the configuration.
mr_schedule <- function(configs, reps) {
  if (!is.character(configs) || !length(configs) || anyNA(configs) || anyDuplicated(configs) ||
      !all(configs %in% mr_configs())) {
    stop("`configs` must be unique names from ", paste(dQuote(mr_configs(), FALSE), collapse = ", "),
         call. = FALSE)
  }
  if (!is.numeric(reps) || length(reps) != 1L || is.na(reps) || reps < 1 || reps != round(reps)) {
    stop("`reps` must be a whole number of at least 1", call. = FALSE)
  }
  pair <- rep(seq_len(reps), each = length(configs))
  config <- unlist(lapply(seq_len(reps), function(k) if (k %% 2L == 1L) configs else rev(configs)))
  data.frame(run = seq_along(pair), pair = as.integer(pair), config = config,
             stringsAsFactors = FALSE)
}

# Sizes (rows, MB) and counts of the workloads. The defaults keep every
# workload's peak under about 4 GB of the 12 GB card.
mr_sizes <- function(...) {
  sizes <- list(verb_rows = 1e3, io_rows = 1e6, pipeline_rows = 1e6,
                join_rows = 1e7, join_keys = 1e6, group_rows = 1e7,
                group_keys = 1e5, arrange_rows = 1e7, readme_rows = 2.5e7,
                parquet_rows = 1e7, frag_mb = 64, batches = 15, warmup = 3)
  over <- list(...)
  if (length(over) && (is.null(names(over)) || any(!nzchar(names(over))))) {
    stop("mr_sizes() takes named values", call. = FALSE)
  }
  bad <- setdiff(names(over), names(sizes))
  if (length(bad)) {
    stop("unknown size: ", paste(bad, collapse = ", "), "; known: ",
         paste(names(sizes), collapse = ", "), call. = FALSE)
  }
  for (nm in names(over)) {
    v <- over[[nm]]
    if (!is.numeric(v) || length(v) != 1L || is.na(v) || v < 1) {
      stop("size `", nm, "` must be a single number of at least 1", call. = FALSE)
    }
    sizes[[nm]] <- v
  }
  sizes
}

# ---- summaries -------------------------------------------------------------------

# One row per `by` group of d$value (NA ignored): median, min, max and n, the
# number of values.
mr_summary <- function(d, by) {
  stopifnot(is.data.frame(d), all(by %in% names(d)), "value" %in% names(d))
  if (!nrow(d)) {
    return(data.frame(d[0, by, drop = FALSE], median = numeric(), min = numeric(),
                      max = numeric(), n = integer()))
  }
  key <- do.call(paste, c(unname(as.list(d[by])), sep = "\r"))
  first <- !duplicated(key)
  out <- d[first, by, drop = FALSE]
  vals <- split(d$value, factor(key, levels = key[first]))
  stat <- function(f) {
    unname(vapply(vals, function(v) {
      v <- v[!is.na(v)]
      if (length(v)) f(v) else NA_real_
    }, numeric(1)))
  }
  out$median <- stat(stats::median)
  out$min <- stat(min)
  out$max <- stat(max)
  out$n <- unname(vapply(vals, function(v) sum(!is.na(v)), integer(1)))
  out <- out[do.call(order, unname(as.list(out[by]))), , drop = FALSE]
  rownames(out) <- NULL
  out
}

# One value per `keys` group of d$value: the median of the group.
mr_collapse <- function(d, keys) {
  key <- do.call(paste, c(unname(as.list(d[keys])), sep = "\r"))
  first <- !duplicated(key)
  out <- d[first, keys, drop = FALSE]
  vals <- split(d$value, factor(key, levels = key[first]))
  out$value <- unname(vapply(vals, stats::median, numeric(1), na.rm = TRUE))
  out
}

# num/den within each `pair` that has both, per `by` group: the median, min and
# max of those ratios and how many pairs they come from. d has `config`, `pair`
# and `value`.
mr_ratios <- function(d, num, den, by) {
  keys <- c(by, "pair")
  top <- mr_collapse(d[d$config == num, , drop = FALSE], keys)
  bottom <- mr_collapse(d[d$config == den, , drop = FALSE], keys)
  both <- merge(top, bottom, by = keys, suffixes = c(".num", ".den"))
  both$value <- both$value.num / both$value.den
  out <- mr_summary(both, by)
  names(out)[names(out) == "n"] <- "n_pairs"
  out
}

# ---- machine snapshots -----------------------------------------------------------

# Host memory in use (bytes), from `free -b`.
mr_host_used_bytes <- function() {
  lines <- suppressWarnings(system2("free", "-b", stdout = TRUE, stderr = FALSE))
  mem <- lines[grepl("^Mem:", lines)]
  if (!length(mem)) return(NA_real_)
  as.numeric(strsplit(trimws(mem[[1L]]), "[[:space:]]+")[[1L]][[3L]])
}

# Device memory (bytes) as the driver sees it, used and total, from nvidia-smi
# (MiB there): c(used, total, free). It counts every process on the card.
mr_gpu_memory <- function() {
  out <- suppressWarnings(system2(
    "nvidia-smi", c("--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"),
    stdout = TRUE, stderr = FALSE))
  v <- suppressWarnings(as.numeric(strsplit(out[[1L]], ",")[[1L]])) * 1048576
  if (length(v) != 2L || anyNA(v)) return(c(used = NA_real_, total = NA_real_, free = NA_real_))
  c(used = v[[1L]], total = v[[2L]], free = v[[2L]] - v[[1L]])
}

# The 1-minute load average.
mr_load1 <- function() {
  as.numeric(strsplit(readLines("/proc/loadavg", n = 1L), " ", fixed = TRUE)[[1L]][[1L]])
}

mr_git_head <- function(root) {
  out <- suppressWarnings(tryCatch(
    system2("git", c("-C", shQuote(root), "rev-parse", "HEAD"), stdout = TRUE, stderr = FALSE),
    error = function(e) character()))
  if (length(out) == 1L && nzchar(out) && is.null(attr(out, "status"))) out else "unknown"
}

# Stop, naming the free memory, when the device has less than `min_free_bytes`.
mr_check_free <- function(min_free_bytes) {
  free <- mr_gpu_memory()[["free"]]
  if (is.na(free)) stop("could not read the device's free memory from nvidia-smi", call. = FALSE)
  if (free < min_free_bytes) {
    stop(sprintf("the device has %.2f GB free, under the %.2f GB the benchmark needs before a child starts (`min_free_bytes`); other processes are using the GPU",
                 free / 1e9, min_free_bytes / 1e9), call. = FALSE)
  }
  invisible(free)
}

# ---- one child process -------------------------------------------------------------

# Run `task` ("verbs", "workloads" or "memory") for `config` in a fresh R process
# that loads the checkout `root` and returns
#   list(resource, debug_stream, timings, memory, info)
# `resource` is gpu_memory_state()$resource in the child; `debug_stream` whether
# LIBCUDF_USE_DEBUG_STREAM_POOL was set when the first parquet call ran.
# `streams`: "debug" keeps libcudf's debug stream pool (the package default);
# "forked" unsets it right after loading, before any parquet call (the documented
# opt-out), so parquet IO forks libcudf streams. `workloads` picks some of the
# task's units (NULL: all). `timings` is for verbs and workloads, `memory` for
# memory; the other is NULL.
mr_run_child <- function(task, config, streams = "debug", sizes = mr_sizes(), root,
                         timeout = 3600, workloads = NULL) {
  if (!is.character(task) || length(task) != 1L || !task %in% mr_tasks()) {
    stop("`task` must be one of ", paste(dQuote(mr_tasks(), FALSE), collapse = ", "), call. = FALSE)
  }
  if (!is.character(streams) || length(streams) != 1L || !streams %in% mr_streams()) {
    stop("`streams` must be one of ", paste(dQuote(mr_streams(), FALSE), collapse = ", "), call. = FALSE)
  }
  env <- mr_child_env(config)
  sizes <- do.call(mr_sizes, as.list(sizes))
  if (!is.null(workloads)) {
    bad <- setdiff(workloads, mr_task_units(task))
    if (!is.character(workloads) || !length(workloads) || length(bad)) {
      stop("unknown workload for task ", task, ": ", paste(bad, collapse = ", "),
           "; known: ", paste(mr_task_units(task), collapse = ", "), call. = FALSE)
    }
  }
  root <- normalizePath(root, mustWork = TRUE)
  if (!requireNamespace("callr", quietly = TRUE)) stop("callr is needed to run a child", call. = FALSE)

  # The child gets this file's functions as data, re-homed to the global
  # environment: a closure that reaches a namespace through its environment chain
  # would make the child load that namespace before load_all() runs.
  lib_env <- environment(mr_run_child)
  fns <- mget(ls(lib_env, pattern = "^mr_"), envir = lib_env)
  fns <- fns[vapply(fns, is.function, logical(1))]
  fns <- lapply(fns, function(f) {
    environment(f) <- globalenv()
    f
  })
  runner <- function(fns, root, task, streams, sizes, workloads) {
    e <- new.env(parent = globalenv())
    for (nm in names(fns)) {
      f <- fns[[nm]]
      environment(f) <- e
      assign(nm, f, envir = e)
    }
    e$mr_child_main(root, task, streams, sizes, workloads)
  }
  environment(runner) <- globalenv()

  callr::r(runner,
           args = list(fns = fns, root = root, task = task, streams = streams,
                       sizes = sizes, workloads = workloads),
           env = c(callr::rcmd_safe_env(), env), timeout = timeout)
}

# What runs inside the child (see mr_run_child()).
mr_child_main <- function(root, task, streams, sizes, workloads) {
  now <- function() proc.time()[["elapsed"]]
  t_start <- now()
  suppressMessages(pkgload::load_all(root, quiet = TRUE, debug = FALSE, compile = FALSE))
  load_seconds <- now() - t_start
  if (identical(streams, "forked")) Sys.unsetenv("LIBCUDF_USE_DEBUG_STREAM_POOL")
  # nothing has called libcudf's parquet code yet: this is what its first call sees
  debug_stream <- !is.na(Sys.getenv("LIBCUDF_USE_DEBUG_STREAM_POOL", NA_character_))
  resource <- gpu_memory_state()$resource
  set.seed(32L)
  tmp <- tempfile("mr-child-")
  dir.create(tmp)
  on.exit(unlink(tmp, recursive = TRUE), add = TRUE)

  t_task <- now()
  timings <- NULL
  memory <- NULL
  if (identical(task, "verbs")) {
    timings <- mr_child_verbs(sizes, tmp, workloads)
  } else if (identical(task, "workloads")) {
    timings <- mr_child_workloads(sizes, tmp, workloads)
  } else {
    memory <- mr_child_memory(sizes, tmp, workloads)
  }
  list(resource = resource, debug_stream = debug_stream, timings = timings, memory = memory,
       info = list(pid = Sys.getpid(), load_seconds = load_seconds,
                   task_seconds = now() - t_task, total_seconds = now() - t_start))
}

# ---- timing loop -------------------------------------------------------------------

# Time `fn` over `batches` batches of k calls: `warmup` untimed calls first, gc()
# before each batch (not inside it), each batch ended by gpu_sync(); seconds is
# per call. k comes from the warm-up so that a batch lasts at least ~40 ms, unless
# the caller fixes it (the same k for every batch of a process and workload).
# Returns data.frame(batch, seconds, calls).
mr_time <- function(fn, warmup, batches, k = NULL, min_batch = 0.04, max_calls = 1000L) {
  now <- function() as.numeric(Sys.time())   # microseconds; proc.time() ticks in whole milliseconds
  warm <- numeric()
  for (i in seq_len(warmup)) {
    t0 <- now()
    fn()
    gpu_sync()
    warm <- c(warm, now() - t0)
  }
  if (is.null(k)) k <- max(1L, min(max_calls, as.integer(ceiling(min_batch / max(min(warm), 1e-6)))))
  seconds <- vapply(seq_len(batches), function(b) {
    gc(verbose = FALSE)
    t0 <- now()
    for (j in seq_len(k)) fn()
    gpu_sync()
    (now() - t0) / k
  }, numeric(1))
  data.frame(batch = seq_len(batches), seconds = seconds, calls = k)
}

# ---- workloads -----------------------------------------------------------------------

# A table of `n` rows: key `k` (`keys` values), doubles `x` and `y`.
mr_data <- function(n, keys) {
  n <- as.integer(n)
  data.frame(k = sample.int(as.integer(keys), n, replace = TRUE), x = stats::runif(n),
             y = stats::runif(n))
}

# Build the inputs of one workload (uploads included) and return list(run), where
# run() does the work once and returns what it produced. `tmp`: the child's scratch
# directory for the parquet files.
mr_workload <- function(name, sizes, tmp) {
  switch(name,
    pipeline = {
      n <- as.integer(sizes$pipeline_rows)
      big <- data.frame(x = stats::runif(n), y = stats::runif(n), k = sample.int(100L, n, TRUE))
      lz <- tbl_gpu(big, lazy = TRUE)
      rm(big)
      list(run = function() {
        lz |>
          dplyr::filter(x > 0.1) |>
          dplyr::mutate(z = x * y) |>
          dplyr::group_by(k) |>
          dplyr::summarise(s = sum(z)) |>
          dplyr::collect()
      })
    },
    join = {
      left <- tbl_gpu(mr_data(sizes$join_rows, sizes$join_keys), lazy = FALSE)
      right <- tbl_gpu(data.frame(k = seq_len(as.integer(sizes$join_keys)),
                                  w = stats::runif(as.integer(sizes$join_keys))), lazy = FALSE)
      list(run = function() dplyr::inner_join(left, right, by = "k"))
    },
    group_by = {
      grouped <- dplyr::group_by(tbl_gpu(mr_data(sizes$group_rows, sizes$group_keys), lazy = FALSE), k)
      list(run = function() dplyr::summarise(grouped, s = sum(x), m = mean(y)))
    },
    arrange = {
      tbl <- tbl_gpu(mr_data(sizes$arrange_rows, 1e3), lazy = FALSE)
      list(run = function() dplyr::arrange(tbl, x))
    },
    readme = {
      # the README's taxi workflow: 6 columns, about 1 GB at 25M rows
      n <- as.integer(sizes$readme_rows)
      taxi <- data.frame(
        VendorID = sample(1:4, n, replace = TRUE),
        payment_type = sample(1:5, n, replace = TRUE),
        fare_amount = pmax(2.5, stats::rnorm(n, mean = 13, sd = 10)),
        tip_amount = pmax(0, stats::rnorm(n, mean = 2.5, sd = 3)),
        tolls_amount = stats::runif(n, 0, 15),
        trip_distance = pmax(0.1, stats::rexp(n, rate = 0.3)))
      tg <- tbl_gpu(taxi, lazy = TRUE)
      rm(taxi)
      gc(verbose = FALSE)
      list(run = function() {
        tg |>
          dplyr::filter(fare_amount > 0, trip_distance > 0) |>
          dplyr::mutate(fare_per_mile = fare_amount / trip_distance) |>
          dplyr::group_by(VendorID, payment_type) |>
          dplyr::summarise(avg_fare_per_mile = mean(fare_per_mile),
                           avg_tip = mean(tip_amount), .groups = "drop") |>
          dplyr::collect()
      })
    },
    parquet_write = {
      tbl <- tbl_gpu(mr_data(sizes$parquet_rows, 1e3), lazy = FALSE)
      path <- file.path(tmp, "write.parquet")
      list(run = function() write_parquet_gpu(tbl, path))
    },
    parquet_read = {
      path <- file.path(tmp, "read.parquet")
      tbl <- tbl_gpu(mr_data(sizes$parquet_rows, 1e3), lazy = FALSE)
      write_parquet_gpu(tbl, path)
      rm(tbl)
      gc(verbose = FALSE)
      gpu_sync()
      invisible(readBin(path, "raw", file.size(path)))   # the file is in the page cache
      list(run = function() read_parquet_gpu(path, lazy = FALSE))
    },
    fragment = {
      # Tables of alternating size (frag_mb and 3 * frag_mb), every other one
      # dropped, then one table larger than any hole it left.
      doubles <- function(mb) numeric(as.integer(mb * 1e6 / 8))
      host <- list(small = data.frame(x = doubles(sizes$frag_mb)),
                   large = data.frame(x = doubles(3 * sizes$frag_mb)),
                   big = data.frame(x = doubles(3 * sizes$frag_mb)))
      list(run = function() {
        kept <- vector("list", 12L)
        for (i in seq_along(kept)) {
          kept[[i]] <- tbl_gpu(if (i %% 2L == 1L) host$small else host$large, lazy = FALSE)
        }
        gpu_sync()
        kept[seq(1L, 12L, by = 2L)] <- list(NULL)
        gc(verbose = FALSE)
        gpu_sync()
        kept$big <- tbl_gpu(host$big, lazy = FALSE)
        gpu_sync()
        kept
      })
    },
    stop("unknown workload: ", name, call. = FALSE))
}

# The six verbs of the `verbs` task on the eager table `tbl` and the small
# table `dim`.
mr_verb_calls <- function(tbl, dim) {
  grouped <- dplyr::group_by(tbl, k)
  list(
    filter = function() dplyr::filter(tbl, x > 0.5),
    mutate = function() dplyr::mutate(tbl, z = x * 2 + y),
    arrange = function() dplyr::arrange(tbl, x),
    summarise = function() dplyr::summarise(grouped, s = sum(x)),
    select = function() dplyr::select(tbl, x, k),
    join = function() dplyr::left_join(tbl, dim, by = "k"))
}

mr_child_verbs <- function(sizes, tmp, workloads) {
  verbs <- if (is.null(workloads)) mr_verbs() else intersect(mr_verbs(), workloads)
  n <- as.integer(sizes$verb_rows)
  tbl <- tbl_gpu(mr_data(n, 10L), lazy = FALSE)
  dim <- tbl_gpu(data.frame(k = 1:10, w = stats::runif(10)), lazy = FALSE)
  calls <- mr_verb_calls(tbl, dim)[verbs]
  gpu_sync()

  collect <- function(phase, ks) {
    out <- lapply(verbs, function(v) {
      t <- mr_time(calls[[v]], sizes$warmup, sizes$batches, k = ks[[v]])
      cbind(data.frame(task = "verbs", workload = v, phase = phase), t)
    })
    do.call(rbind, out)
  }
  fresh <- collect("fresh", list())
  ks <- stats::setNames(lapply(verbs, function(v) fresh$calls[fresh$workload == v][[1L]]), verbs)

  # parquet IO: under forked streams this is where libcudf forks its streams
  path <- file.path(tmp, "io.parquet")
  io <- tbl_gpu(mr_data(sizes$io_rows, 1e3), lazy = FALSE)
  write_parquet_gpu(io, path)
  back <- read_parquet_gpu(path, lazy = FALSE)
  gpu_sync()
  rm(io, back)
  gc(verbose = FALSE)
  gpu_sync()

  after <- collect("after_io", ks)
  out <- rbind(fresh, after)
  rownames(out) <- NULL
  out
}

mr_child_workloads <- function(sizes, tmp, workloads) {
  names <- if (is.null(workloads)) mr_workloads() else intersect(mr_workloads(), workloads)
  out <- lapply(names, function(name) {
    w <- mr_workload(name, sizes, tmp)
    gpu_sync()
    t <- mr_time(w$run, sizes$warmup, sizes$batches)
    rm(w)
    gc(verbose = FALSE)
    gpu_sync()
    cbind(data.frame(task = "workloads", workload = name, phase = "run"), t)
  })
  out <- do.call(rbind, out)
  rownames(out) <- NULL
  out
}

# For each workload: what the resource reserved, what the workload peaked at, what
# is still taken after the tables are dropped and what gpu_gc() hands back.
mr_child_memory <- function(sizes, tmp, workloads) {
  names <- if (is.null(workloads)) mr_task_units("memory") else workloads
  out <- lapply(names, function(name) {
    gpu_gc(aggressive = FALSE)
    before <- gpu_memory_state()
    # the inputs are built inside the window, so the peak counts them
    tracked <- gpu_alloc_tracking({
      w <- mr_workload(name, sizes, tmp)
      held <- w$run()
      gpu_sync()
      NULL
    })
    reserved <- gpu_memory_state()$pool_bytes
    rm(w, held)
    gc(verbose = FALSE)
    gc(verbose = FALSE)
    gpu_sync()
    held_after_gc <- before$free_bytes - gpu_memory_state()$free_bytes
    g <- gpu_gc(aggressive = FALSE)
    data.frame(workload = name,
               metric = c("reserved_before_bytes", "peak_bytes", "reserved_bytes",
                          "held_after_gc_bytes", "released_bytes", "reserved_after_gpu_gc_bytes"),
               bytes = c(before$pool_bytes, tracked$peak_bytes, reserved, held_after_gc,
                         g$released_bytes, g$after$pool_bytes),
               stringsAsFactors = FALSE)
  })
  out <- do.call(rbind, out)
  rownames(out) <- NULL
  out
}
