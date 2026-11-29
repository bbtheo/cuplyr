# Driver of the memory-resource benchmark (#32): cuplyr's "async" memory
# resource against "pool" (and "cuda"), measured in fresh child processes under
# one GPU lock hold. Run from the checkout through tools/r (the parent loads the
# package and holds the lock; it never allocates on the device itself):
#
#   tools/r 'MR <- list(steps = "verbs"); source("bench/memory-resource.R")'
#
# `MR` (a list in the global environment) overrides the defaults below:
#   steps          any of "verbs", "workloads", "memory", "summary"; they run in that
#                  order whatever the order given
#     verbs        six small verbs on an eager table (verb_rows rows), timed fresh,
#                  then after a parquet write and read (io_rows rows), for each value
#                  of `streams`: the 7%-per-small-verb question and the multi-stream
#                  question (does async slow down once libcudf has forked streams)
#     workloads    pipeline, join, group_by, arrange, readme, parquet_write and
#                  parquet_read at the sizes of mr_sizes(), one child per config and rep
#     memory       per workload (and a "fragment" test) and config, one child: reserved
#                  bytes before, peak, reserved after, still held after gc(), released by
#                  gpu_gc() and reserved after gpu_gc(). Not run under "cuda" by default
#                  (it has no pool to read)
#     summary      reads timings.csv, runs.csv and memory.csv and writes summary.csv
#                  (per-process medians over batches, summarised across processes:
#                  median, min, max, n), ratios.csv (num/den per pair), memory-summary.csv
#                  and memory-ratios.csv, and prints them as markdown tables
#   configs        resources to compare, from "async", "pool", "cuda" (default async, pool).
#                  Adding "cuda" works for verbs and workloads; its memory metrics are NA
#   streams        "debug" (libcudf's debug stream pool, the package default) and/or
#                  "forked" (unset after loading, before any parquet call); the verbs
#                  step runs every value, workloads and memory run "debug"
#   reps           processes (pairs) per config: one number, or named by step (default
#                  verbs 6, workloads 6, memory 2). A pair runs the configs in order for
#                  odd pairs and reversed for even ones (ABBA), and for the verbs step
#                  its configs once per `streams` value
#   sizes          a list of mr_sizes() overrides (verb_rows, io_rows, pipeline_rows,
#                  join_rows, join_keys, group_rows, group_keys, arrange_rows, readme_rows,
#                  parquet_rows, frag_mb, batches, warmup)
#   out_dir        the CSVs (default bench/out/memory-resource/); runs.csv, timings.csv and
#                  memory.csv are only ever appended to, and the run and pair numbers
#                  continue from what is there
#   root           the checkout the children load (default the working directory)
#   min_free_bytes before each child the device must have this much free memory
#                  (nvidia-smi, every process counted), else the driver stops and names
#                  the free memory (default 7e9)
#   timeout        seconds a child may run (default 3600)
# runs.csv has one row per child: its run and pair, config, streams, task, workload,
# the `resource` the child reported, git HEAD of root, start and end, the 1-minute load
# average, and host and device memory used before and after the child. Keep to one GPU
# job at a time: a long step holds the lock for everyone.

local({
  defaults <- list(
    steps = c("verbs", "workloads", "memory", "summary"),
    configs = c("async", "pool"), streams = c("debug", "forked"),
    reps = c(verbs = 6L, workloads = 6L, memory = 2L), sizes = list(),
    out_dir = NULL, root = normalizePath(getwd()), min_free_bytes = 7e9, timeout = 3600
  )
  user <- get0("MR", envir = globalenv(), inherits = FALSE)
  cfg <- defaults
  for (nm in names(user)) cfg[nm] <- list(user[[nm]])
  cfg$root <- normalizePath(cfg$root, mustWork = TRUE)
  if (is.null(cfg$out_dir)) cfg$out_dir <- file.path(cfg$root, "bench", "out", "memory-resource")
  dir.create(cfg$out_dir, recursive = TRUE, showWarnings = FALSE)
  cfg$steps <- intersect(defaults$steps, cfg$steps)

  env <- environment()
  source(file.path(cfg$root, "bench", "memory-resource-lib.R"), local = env)

  out <- function(f) file.path(cfg$out_dir, f)
  say <- function(...) message(format(Sys.time(), "%H:%M:%S"), "  ", ...)
  stamp <- function() format(Sys.time(), "%Y-%m-%dT%H:%M:%S")
  sizes <- do.call(mr_sizes, as.list(cfg$sizes))
  reps_for <- function(step) {
    r <- cfg$reps
    if (is.null(names(r))) return(as.integer(r[[1L]]))
    as.integer(if (step %in% names(r)) r[[step]] else defaults$reps[[step]])
  }
  read_csv <- function(f) {
    if (file.exists(out(f))) utils::read.csv(out(f), stringsAsFactors = FALSE) else NULL
  }
  # Rows are only ever appended; the columns must match what is there.
  append_csv <- function(d, f) {
    old <- file.exists(out(f))
    if (old) {
      have <- names(utils::read.csv(out(f), nrows = 1L))
      if (!identical(have, names(d))) stop(f, " has other columns than this version writes", call. = FALSE)
    }
    utils::write.table(d, out(f), sep = ",", row.names = FALSE, col.names = !old, append = old)
  }
  last <- function(col) {
    r <- read_csv("runs.csv")
    if (is.null(r) || !nrow(r)) 0L else as.integer(max(r[[col]]))
  }

  # Hand back what this process's own resource cached, so the free-memory check
  # sees the card, not our reservation.
  if (exists("gpu_gc", mode = "function")) try(gpu_gc(aggressive = FALSE), silent = TRUE)
  git_head <- mr_git_head(cfg$root)

  # One child: check the device, snapshot the machine, run, append what it measured.
  run_child <- function(run, pair, rep, task, config, streams, workload = NULL) {
    mr_check_free(cfg$min_free_bytes)
    gpu0 <- mr_gpu_memory()[["used"]]
    host0 <- mr_host_used_bytes()
    load1 <- mr_load1()
    start <- stamp()
    say(sprintf("run %d (pair %d): %s %s streams=%s%s", run, pair, task, config, streams,
                if (is.null(workload)) "" else paste0(" workload=", workload)))
    res <- mr_run_child(task, config, streams = streams, sizes = sizes, root = cfg$root,
                        timeout = cfg$timeout, workloads = workload)
    if (!identical(res$resource, config)) {
      stop("child ", run, " ran under the resource ", res$resource, ", not ", config, call. = FALSE)
    }
    end <- stamp()
    if (!is.null(res$timings)) {
      t <- res$timings
      append_csv(cbind(data.frame(run = run, config = config, streams = streams, stringsAsFactors = FALSE),
                       t[c("task", "workload", "phase", "batch", "seconds", "calls")]), "timings.csv")
    }
    if (!is.null(res$memory)) {
      m <- res$memory
      append_csv(data.frame(run = run, pair = pair, config = config, task = task,
                            workload = m$workload, metric = m$metric, bytes = m$bytes,
                            stringsAsFactors = FALSE), "memory.csv")
    }
    append_csv(data.frame(
      run = run, pair = pair, rep = rep, config = config, streams = streams, task = task,
      workload = if (is.null(workload)) "all" else workload, resource = res$resource,
      debug_stream = res$debug_stream, git_head = git_head, start = start, end = end,
      load1 = load1,
      host_used_bytes_before = host0, host_used_bytes_after = mr_host_used_bytes(),
      gpu_used_bytes_before = gpu0, gpu_used_bytes_after = mr_gpu_memory()[["used"]],
      load_seconds = res$info$load_seconds, task_seconds = res$info$task_seconds,
      stringsAsFactors = FALSE), "runs.csv")
    invisible(res)
  }

  # Run `streams` x the schedule's configs for each pair, one child at a time.
  run_pairs <- function(task, streams, workloads = list(NULL)) {
    sched <- mr_schedule(cfg$configs, reps_for(task))
    run <- last("run")
    pair0 <- last("pair")
    for (wl in workloads) {
      for (p in unique(sched$pair)) {
        pair0 <- pair0 + 1L
        for (st in streams) {
          for (config in sched$config[sched$pair == p]) {
            run <- run + 1L
            run_child(run, pair0, p, task, config, st, wl)
          }
        }
      }
    }
  }

  if ("verbs" %in% cfg$steps) run_pairs("verbs", cfg$streams)
  if ("workloads" %in% cfg$steps) run_pairs("workloads", "debug")
  if ("memory" %in% cfg$steps) {
    run_pairs("memory", "debug", as.list(mr_task_units("memory")))
  }

  # ---- summary ----------------------------------------------------------------------

  # "median [min-max]" cells, one column per config
  md_wide <- function(s, rows, scale, digits, n_col = "n") {
    cell <- function(i) {
      sprintf("%s [%s-%s] (n=%d)", signif(s$median[i] * scale, digits), signif(s$min[i] * scale, digits),
              signif(s$max[i] * scale, digits), as.integer(s[[n_col]][i]))
    }
    s$cell <- vapply(seq_len(nrow(s)), cell, character(1))
    cols <- unique(s$config)
    key <- do.call(paste, c(unname(as.list(s[rows])), sep = "\r"))
    first <- !duplicated(key)
    tab <- s[first, rows, drop = FALSE]
    for (cf in cols) {
      tab[[cf]] <- vapply(key[first], function(k) {
        v <- s$cell[key == k & s$config == cf]
        if (length(v)) v else ""
      }, character(1))
    }
    md_print(tab)
  }
  md_print <- function(tab) {
    cat("| ", paste(names(tab), collapse = " | "), " |\n", sep = "")
    cat("|", paste(rep("---", ncol(tab)), collapse = "|"), "|\n", sep = "")
    for (i in seq_len(nrow(tab))) cat("| ", paste(unlist(tab[i, ]), collapse = " | "), " |\n", sep = "")
    cat("\n")
  }

  if ("summary" %in% cfg$steps) {
    runs <- read_csv("runs.csv")
    tim <- read_csv("timings.csv")
    mem <- read_csv("memory.csv")
    if (!is.null(tim)) {
      key <- c("run", "config", "streams", "task", "workload", "phase")
      proc <- mr_collapse(transform(tim, value = seconds), key)   # per process: median over batches
      proc$pair <- runs$pair[match(proc$run, runs$run)]
      by <- c("config", "streams", "task", "workload", "phase")
      s <- mr_summary(proc, by)
      utils::write.csv(s, out("summary.csv"), row.names = FALSE)
      cat("\nSeconds per call in ms, median [min-max] over processes\n\n")
      md_wide(s, setdiff(by, "config"), 1e3, 3)
      if (all(c("async", "pool") %in% proc$config)) {
        r <- mr_ratios(proc, "async", "pool", c("streams", "task", "workload", "phase"))
        utils::write.csv(r, out("ratios.csv"), row.names = FALSE)
        cat("async / pool per pair, median [min-max]\n\n")
        r$config <- "async/pool"
        md_wide(r, c("streams", "task", "workload", "phase"), 1, 3, n_col = "n_pairs")
      }
    }
    if (!is.null(mem)) {
      s <- mr_summary(transform(mem, value = bytes), c("config", "workload", "metric"))
      utils::write.csv(s, out("memory-summary.csv"), row.names = FALSE)
      cat("\nMemory in MB, median [min-max] over processes\n\n")
      md_wide(s, c("workload", "metric"), 1e-6, 4)
      if (all(c("async", "pool") %in% mem$config)) {
        r <- mr_ratios(transform(mem, value = bytes), "async", "pool", c("workload", "metric"))
        utils::write.csv(r, out("memory-ratios.csv"), row.names = FALSE)
      }
    }
  }
  invisible(NULL)
})
