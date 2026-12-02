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

# What the verbs task does between its two timing phases: "light" writes and reads
# one parquet file; "suite" does that and then runs cuplyr's own parquet test files
# in the child, which fork far more libcudf streams.
mr_ios <- function() c("light", "suite")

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

# The fields of the driver's `MR` list (bench/memory-resource.R) and the steps it knows.
mr_driver_fields <- function() {
  c("steps", "configs", "streams", "io", "reps", "sizes", "out_dir", "root",
    "min_free_bytes", "timeout")
}

mr_driver_steps <- function() c("verbs", "workloads", "memory", "summary")

# Stop, naming the bad value, when the driver's settings `cfg` (the merged list)
# or the fields the user gave (`given`) are not usable. Nothing has run yet.
mr_check_driver <- function(cfg, given = names(cfg)) {
  bad_set <- function(what, got, known) {
    stop("unknown ", what, ": ", paste(dQuote(got, FALSE), collapse = ", "), "; known: ",
         paste(dQuote(known, FALSE), collapse = ", "), call. = FALSE)
  }
  one_of <- function(what, got, known) {
    if (!is.character(got) || !length(got) || anyNA(got)) {
      stop("`", what, "` must be character values from ", paste(dQuote(known, FALSE), collapse = ", "),
           call. = FALSE)
    }
    if (length(unknown <- setdiff(got, known))) bad_set(what, unknown, known)
  }
  if (length(unknown <- setdiff(given, mr_driver_fields()))) bad_set("field in MR", unknown, mr_driver_fields())
  one_of("step", cfg$steps, mr_driver_steps())
  one_of("config", cfg$configs, mr_configs())
  if (anyDuplicated(cfg$configs)) stop("`configs` has a value twice: ", cfg$configs[duplicated(cfg$configs)][[1L]], call. = FALSE)
  one_of("streams value", cfg$streams, mr_streams())
  if (!is.character(cfg$io) || length(cfg$io) != 1L || is.na(cfg$io) || !cfg$io %in% mr_ios()) {
    stop("`io` must be one of ", paste(dQuote(mr_ios(), FALSE), collapse = ", "), ", not ",
         paste(dQuote(format(cfg$io), FALSE), collapse = ", "), call. = FALSE)
  }
  reps <- cfg$reps
  if (!is.numeric(reps) || !length(reps) || anyNA(reps) || any(reps < 1) || any(reps != round(reps))) {
    stop("`reps` must be whole numbers of at least 1, not ", paste(format(reps), collapse = ", "), call. = FALSE)
  }
  if (!is.null(names(reps))) {
    if (any(!nzchar(names(reps)))) stop("`reps` is partly named: name every value or none", call. = FALSE)
    if (length(unknown <- setdiff(names(reps), setdiff(mr_driver_steps(), "summary")))) {
      bad_set("step in `reps`", unknown, setdiff(mr_driver_steps(), "summary"))
    }
  } else if (length(reps) != 1L) {
    stop("`reps` must be one number or named by step", call. = FALSE)
  }
  if (!is.list(cfg$sizes)) stop("`sizes` must be a list of mr_sizes() overrides", call. = FALSE)
  do.call(mr_sizes, cfg$sizes)
  num1 <- function(what, v, min) {
    if (!is.numeric(v) || length(v) != 1L || is.na(v) || v < min) {
      stop("`", what, "` must be a single number of at least ", min, ", not ",
           paste(format(v), collapse = ", "), call. = FALSE)
    }
  }
  num1("min_free_bytes", cfg$min_free_bytes, 0)
  num1("timeout", cfg$timeout, 1)
  if (!is.null(cfg$out_dir) && (!is.character(cfg$out_dir) || length(cfg$out_dir) != 1L || is.na(cfg$out_dir))) {
    stop("`out_dir` must be a single path", call. = FALSE)
  }
  invisible(cfg)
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

# The cost of parquet IO on the small verbs, with the drift taken out. `proc` has
# one row per process, task "verbs", workload (the verb) and phase ("fresh" or
# "after_io"), with columns run, pair, config, streams, io, workload, phase and
# `value`, the process's median seconds per call. Within a process the ratio
# after_io / fresh carries the machine's drift between the two phases as well as
# any effect of the IO; the drift is the same whether libcudf forks streams or not.
# So per config, io and verb the effect of the stream setting is the median of that
# ratio over the "forked" processes divided by the median over the "debug" ones.
# Returns list(processes, effect): `processes` is the ratio per process and verb,
# `effect` one row per config, io and verb:
#   forked_*, debug_*  median, min, max and n of the per-process ratios
#   effect             forked_median / debug_median
#   min, max, n_pairs  range and number of the same quotient taken within each pair
#                      (the forked and the debug process of one pair and config)
mr_io_effect <- function(proc) {
  keys <- c("run", "pair", "config", "streams", "io", "workload")
  after <- proc[proc$phase == "after_io", c(keys, "value"), drop = FALSE]
  fresh <- proc[proc$phase == "fresh", c(keys, "value"), drop = FALSE]
  both <- merge(after, fresh, by = keys, suffixes = c(".after", ".fresh"))
  processes <- both[keys]
  processes$ratio <- both$value.after / both$value.fresh
  processes <- processes[do.call(order, unname(as.list(processes[keys]))), , drop = FALSE]
  rownames(processes) <- NULL

  by <- c("config", "io", "workload")
  part <- function(st) {
    d <- processes[processes$streams == st, , drop = FALSE]
    d$value <- d$ratio
    mr_summary(d, by)
  }
  forked <- part("forked")
  debug <- part("debug")
  eff <- merge(forked, debug, by = by, suffixes = c("_forked", "_debug"))
  names(eff) <- sub("^(median|min|max|n)_(forked|debug)$", "\\2_\\1", names(eff))
  eff$effect <- eff$forked_median / eff$debug_median
  paired <- merge(processes[processes$streams == "forked", c("pair", by, "ratio")],
                  processes[processes$streams == "debug", c("pair", by, "ratio")],
                  by = c("pair", by), suffixes = c(".forked", ".debug"))
  paired$value <- paired$ratio.forked / paired$ratio.debug
  if (nrow(paired)) {
    range <- mr_summary(paired, by)[c(by, "min", "max", "n")]
    names(range)[names(range) == "n"] <- "n_pairs"
    eff <- merge(eff, range, by = by)
  } else {
    eff$min <- numeric(nrow(eff))
    eff$max <- numeric(nrow(eff))
    eff$n_pairs <- integer(nrow(eff))
  }
  eff <- eff[do.call(order, unname(as.list(eff[by]))), , drop = FALSE]
  rownames(eff) <- NULL
  list(processes = processes, effect = eff)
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

# ---- CSV files ---------------------------------------------------------------------

# The type each CSV column the driver writes is read back as, by column name.
# read.csv types a column from its values, so the same column read as integer
# while every value was whole and as double after one was not (#219, #241).
mr_csv_types <- function() {
  c(
    # integer: identifiers and counts
    run = "integer", pair = "integer", rep = "integer", batch = "integer",
    calls = "integer", n_warnings = "integer",
    threads_before_io = "integer", threads_after_io = "integer",
    io_tests_run = "integer", io_tests_skipped = "integer", io_tests_failed = "integer",
    # double: measured quantities
    load1 = "double", seconds = "double", bytes = "double",
    load_seconds = "double", task_seconds = "double", io_seconds = "double",
    host_used_bytes_before = "double", host_used_bytes_after = "double",
    gpu_used_bytes_before = "double", gpu_used_bytes_after = "double",
    # character: labels and stamps
    config = "character", streams = "character", io = "character", task = "character",
    workload = "character", phase = "character", metric = "character",
    message = "character", resource = "character", git_head = "character",
    start = "character", end = "character",
    # logical
    debug_stream = "logical")
}

# Stop, naming the columns of `cols` that mr_csv_types() has no type for.
mr_check_csv_cols <- function(cols, what) {
  bad <- setdiff(cols, names(mr_csv_types()))
  if (length(bad)) {
    stop(what, " has columns with no declared type: ", paste0("`", bad, "`", collapse = ", "),
         "; add them to mr_csv_types()", call. = FALSE)
  }
}

# The CSV at `path`, or NULL when it does not exist. Every column is read as text
# and converted to its mr_csv_types() type, so the types depend on the column
# names only: an all-NA column is NA of its type, and in an integer column a whole
# double written as `1e+05` is a whole integer. A column with no declared type, or
# a value that does not parse as its column's type (a non-whole number in an
# integer column, say), is an error.
mr_read_csv <- function(path) {
  if (!file.exists(path)) return(NULL)
  d <- utils::read.csv(path, colClasses = "character", stringsAsFactors = FALSE)
  mr_check_csv_cols(names(d), basename(path))
  types <- mr_csv_types()
  for (col in names(d)) {
    x <- d[[col]]
    d[[col]] <- switch(types[[col]],
      character = x,
      double = suppressWarnings(as.double(x)),
      logical = as.logical(x),
      integer = {
        v <- suppressWarnings(as.double(x))
        if (any(is.na(v) != is.na(x)) || any(v != round(v), na.rm = TRUE) ||
            any(abs(v) > .Machine$integer.max, na.rm = TRUE)) {
          stop(basename(path), ": column `", col, "` has a value that is not a whole integer",
               call. = FALSE)
        }
        as.integer(v)
      },
      stop(basename(path), ": column `", col, "` has the unknown type `", types[[col]], "`",
           call. = FALSE))
    if (types[[col]] %in% c("double", "logical") && any(is.na(d[[col]]) != is.na(x))) {
      stop(basename(path), ": column `", col, "` has a value that is not ", types[[col]],
           call. = FALSE)
    }
  }
  d
}

# Append the rows of `d` to the CSV at `path` (header written when it is new). The
# columns must match what is there and each needs a declared type (mr_csv_types());
# nothing is written otherwise.
mr_append_csv <- function(d, path) {
  mr_check_csv_cols(names(d), basename(path))
  old <- file.exists(path)
  if (old) {
    have <- names(utils::read.csv(path, nrows = 1L))
    if (!identical(have, names(d))) {
      stop(basename(path), " has other columns than this version writes", call. = FALSE)
    }
  }
  # qmethod = "double": read.csv() undoes a doubled quote, not write.table()'s default `\"`
  utils::write.table(d, path, sep = ",", row.names = FALSE, col.names = !old, append = old,
                     qmethod = "double")
}

# ---- one child process -------------------------------------------------------------

# Run `task` ("verbs", "workloads" or "memory") for `config` in a fresh R process
# that loads the checkout `root` and returns
#   list(resource, debug_stream, timings, memory, fragment, info)
# `resource` is gpu_memory_state()$resource in the child; `debug_stream` whether
# LIBCUDF_USE_DEBUG_STREAM_POOL was set when the task's first parquet call ran.
# `streams`: "debug" keeps libcudf's debug stream pool (the package default);
# "forked" unsets it right after loading, before any parquet call (the documented
# opt-out), so parquet IO forks libcudf streams. `workloads` picks some of the
# task's units (NULL: all). `io` ("light" or "suite") is what the verbs task does
# between its two phases, see mr_ios(). `timings` is for verbs and workloads,
# `memory` for memory; the other is NULL. `fragment` (memory task, when the
# "fragment" unit ran) is data.frame(metric, bytes): the reservation just before
# and after one large request, see mr_workload(). `info` has the process id, the
# seconds spent loading and in the task, the process's thread count before and
# after the IO phase, what the suite's test files did (`io = "suite"`) and the
# child's warnings (`warnings`, muffled, so none reaches a log).
mr_run_child <- function(task, config, streams = "debug", sizes = mr_sizes(), root,
                         timeout = 3600, workloads = NULL, io = "light") {
  if (!is.character(task) || length(task) != 1L || !task %in% mr_tasks()) {
    stop("`task` must be one of ", paste(dQuote(mr_tasks(), FALSE), collapse = ", "), call. = FALSE)
  }
  if (!is.character(streams) || length(streams) != 1L || !streams %in% mr_streams()) {
    stop("`streams` must be one of ", paste(dQuote(mr_streams(), FALSE), collapse = ", "), call. = FALSE)
  }
  if (!is.character(io) || length(io) != 1L || !io %in% mr_ios()) {
    stop("`io` must be one of ", paste(dQuote(mr_ios(), FALSE), collapse = ", "), call. = FALSE)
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
  runner <- function(fns, root, task, streams, sizes, workloads, io) {
    e <- new.env(parent = globalenv())
    for (nm in names(fns)) {
      f <- fns[[nm]]
      environment(f) <- e
      assign(nm, f, envir = e)
    }
    e$mr_child_main(root, task, streams, sizes, workloads, io)
  }
  environment(runner) <- globalenv()

  callr::r(runner,
           args = list(fns = fns, root = root, task = task, streams = streams,
                       sizes = sizes, workloads = workloads, io = io),
           env = c(callr::rcmd_safe_env(), env), timeout = timeout)
}

# What runs inside the child (see mr_run_child()). `state` is where the task's
# units leave what is not a table of numbers: the debug-stream reading, the
# thread counts around the IO phase, the fragmentation readings.
mr_child_main <- function(root, task, streams, sizes, workloads, io = "light") {
  now <- function() proc.time()[["elapsed"]]
  t_start <- now()
  state <- new.env(parent = emptyenv())
  warnings <- character()
  tmp <- tempfile("mr-child-")
  dir.create(tmp)
  on.exit(unlink(tmp, recursive = TRUE), add = TRUE)
  out <- withCallingHandlers({
    suppressMessages(pkgload::load_all(root, quiet = TRUE, debug = FALSE, compile = FALSE))
    load_seconds <- now() - t_start
    if (identical(streams, "forked")) Sys.unsetenv("LIBCUDF_USE_DEBUG_STREAM_POOL")
    resource <- gpu_memory_state()$resource
    set.seed(32L)

    t_task <- now()
    timings <- NULL
    memory <- NULL
    if (identical(task, "verbs")) {
      timings <- mr_child_verbs(sizes, tmp, workloads, io, root, state)
    } else if (identical(task, "workloads")) {
      timings <- mr_child_workloads(sizes, tmp, workloads, state)
    } else {
      memory <- mr_child_memory(sizes, tmp, workloads, state)
    }
    # a task without a parquet call: nothing has changed the variable since the load
    mr_note_stream(state)
    list(resource = resource, debug_stream = state$debug_stream, timings = timings, memory = memory,
         fragment = state$fragment, task_seconds = now() - t_task, load_seconds = load_seconds)
  }, warning = function(w) {
    warnings <<- c(warnings, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  na <- function(x) if (is.null(x)) NA_real_ else x
  list(resource = out$resource, debug_stream = out$debug_stream, timings = out$timings,
       memory = out$memory, fragment = out$fragment,
       info = list(pid = Sys.getpid(), load_seconds = out$load_seconds,
                   task_seconds = out$task_seconds, total_seconds = now() - t_start,
                   threads_before_io = na(state$threads_before_io),
                   threads_after_io = na(state$threads_after_io),
                   io_seconds = na(state$io_seconds), io_tests_run = na(state$io_tests_run),
                   io_tests_skipped = na(state$io_tests_skipped),
                   io_tests_failed = na(state$io_tests_failed), warnings = warnings))
}

# Record, once, whether libcudf's debug stream pool is switched on. Called right
# before a task's first parquet call (libcudf reads the variable when it first
# needs a stream), so it is what that call sees.
mr_note_stream <- function(state) {
  if (is.null(state$debug_stream)) {
    state$debug_stream <- !is.na(Sys.getenv("LIBCUDF_USE_DEBUG_STREAM_POOL", NA_character_))
  }
  invisible(NULL)
}

# The process's thread count (Linux), NA elsewhere.
mr_threads <- function() {
  lines <- tryCatch(readLines("/proc/self/status", warn = FALSE), error = function(e) character())
  line <- grep("^Threads:", lines, value = TRUE)
  if (length(line)) as.integer(sub("^Threads:[[:space:]]*", "", line[[1L]])) else NA_integer_
}

# cuplyr's own parquet test files under `root`, the heavy IO of io = "suite". Not
# the test that only checks the switch is on: with streams = "forked" it fails by
# design.
mr_parquet_test_files <- function(root) {
  dir <- file.path(root, "tests", "testthat")
  files <- unlist(lapply(c("test-io-parquet.R", "test-parity-F85-*.R", "test-parquet-*.R"),
                         function(p) Sys.glob(file.path(dir, p))))
  files <- sort(unique(files))
  files[basename(files) != "test-parity-F85-a2-streams.R"]
}

# Run those files in this process and record what they did in `state`.
mr_run_io_suite <- function(root, state) {
  files <- mr_parquet_test_files(root)
  if (!length(files)) {
    stop("io = \"suite\" needs cuplyr's parquet test files, none found under ",
         file.path(root, "tests", "testthat"), call. = FALSE)
  }
  t0 <- proc.time()[["elapsed"]]
  res <- lapply(files, function(f) {
    d <- as.data.frame(testthat::test_file(f, reporter = "silent", stop_on_failure = FALSE,
                                           package = "cuplyr"))
    data.frame(tests = nrow(d), skipped = sum(d$skipped), failed = sum(d$failed) + sum(d$error))
  })
  res <- do.call(rbind, res)
  state$io_seconds <- proc.time()[["elapsed"]] - t0
  state$io_tests_run <- sum(res$tests)
  state$io_tests_skipped <- sum(res$skipped)
  state$io_tests_failed <- sum(res$failed)
  invisible(NULL)
}

# ---- timing loop -------------------------------------------------------------------

# Time the closures `fns` (a named list) over `batches` batches of k calls each.
# Per closure: `warmup` untimed calls first, each ended by gpu_sync(). Then batch b
# of every closure comes before batch b + 1 of any, and the order of the closures
# is rotated from batch to batch (a, b, c; b, c, a; c, a, b; ...), so a drift of
# the machine over the run is spread over all of them instead of landing on the
# last. Every batch is preceded by gc() (never inside it) and ended by one
# gpu_sync(); seconds is per call. k, the calls per batch, comes from the closure's
# own warm-up so that a batch lasts at least ~40 ms, unless `ks` (a named list)
# fixes it: then the same k is used for every batch of that closure.
# Returns data.frame(workload, batch, seconds, calls), the closures in the order given.
mr_time_interleaved <- function(fns, warmup, batches, ks = NULL, min_batch = 0.04, max_calls = 1000L) {
  now <- function() as.numeric(Sys.time())   # microseconds; proc.time() ticks in whole milliseconds
  nms <- names(fns)
  ks <- as.list(ks)
  k <- list()
  for (nm in nms) {
    warm <- numeric()
    for (i in seq_len(warmup)) {
      t0 <- now()
      fns[[nm]]()
      gpu_sync()
      warm <- c(warm, now() - t0)
    }
    k[[nm]] <- if (!is.null(ks[[nm]])) {
      ks[[nm]]
    } else {
      max(1L, min(max_calls, as.integer(ceiling(min_batch / max(min(warm), 1e-6)))))
    }
  }
  n <- length(nms)
  rows <- list()
  for (b in seq_len(batches)) {
    for (j in ((seq_len(n) + b - 2L) %% n) + 1L) {
      nm <- nms[[j]]
      gc(verbose = FALSE)
      t0 <- now()
      for (i in seq_len(k[[nm]])) fns[[nm]]()
      gpu_sync()
      rows[[length(rows) + 1L]] <- data.frame(workload = nm, batch = b,
                                              seconds = (now() - t0) / k[[nm]],
                                              calls = as.integer(k[[nm]]))
    }
  }
  out <- do.call(rbind, rows)
  out <- out[order(match(out$workload, nms), out$batch), , drop = FALSE]
  rownames(out) <- NULL
  out
}

# One closure: mr_time_interleaved() of a single one. Returns
# data.frame(batch, seconds, calls).
mr_time <- function(fn, warmup, batches, k = NULL, min_batch = 0.04, max_calls = 1000L) {
  out <- mr_time_interleaved(list(fn = fn), warmup, batches, ks = if (!is.null(k)) list(fn = k),
                             min_batch = min_batch, max_calls = max_calls)
  out[c("batch", "seconds", "calls")]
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
# directory for the parquet files. `state`: see mr_child_main().
mr_workload <- function(name, sizes, tmp, state) {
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
      list(run = function() {
        mr_note_stream(state)
        write_parquet_gpu(tbl, path)
      })
    },
    parquet_read = {
      path <- file.path(tmp, "read.parquet")
      tbl <- tbl_gpu(mr_data(sizes$parquet_rows, 1e3), lazy = FALSE)
      mr_note_stream(state)
      write_parquet_gpu(tbl, path)
      rm(tbl)
      gc(verbose = FALSE)
      gpu_sync()
      invisible(readBin(path, "raw", file.size(path)))   # the file is in the page cache
      list(run = function() read_parquet_gpu(path, lazy = FALSE))
    },
    fragment = {
      # Does a request that no hole can serve make the resource grow? Tables of
      # alternating size (frag_mb = S and 3 * S) fill the reservation, then enough
      # filler that what was never handed out is smaller than the request. Every
      # other table (the six S ones) is dropped: the holes add up to twice the
      # request but each is a third of it, and live L tables sit between them. One
      # table of 3 * S, the request, follows. The reservation is read just before
      # and just after it: unchanged means the freed memory was reused, larger
      # that the resource took more from the device although 6 * S were free.
      # The readings go to state$fragment (bytes; NA under "cuda", which has no
      # reservation to read).
      doubles <- function(mb) numeric(as.integer(mb * 1e6 / 8))
      host <- list(small = data.frame(x = doubles(sizes$frag_mb)),
                   large = data.frame(x = doubles(3 * sizes$frag_mb)))
      list(run = function() {
        snap <- function() {
          gpu_sync()
          gpu_memory_state()
        }
        unused <- function(m) m$pool_bytes - m$pool_used_bytes
        request <- 3 * sizes$frag_mb * 1e6
        s0 <- snap()
        kept <- vector("list", 12L)
        for (i in seq_along(kept)) {
          kept[[i]] <- tbl_gpu(if (i %% 2L == 1L) host$small else host$large, lazy = FALSE)
        }
        s1 <- snap()
        filler <- list()
        u <- unused(s1)
        cap <- if (is.na(u)) 0L else as.integer(u / (sizes$frag_mb * 1e6)) + 4L
        while (!is.na(u) && u >= request && length(filler) < cap) {
          filler[[length(filler) + 1L]] <- tbl_gpu(host$small, lazy = FALSE)
          s2 <- snap()
          u <- unused(s2)
        }
        s2 <- snap()
        kept[seq(1L, 12L, by = 2L)] <- list(NULL)
        gc(verbose = FALSE)
        gc(verbose = FALSE)
        s3 <- snap()
        kept$request <- tbl_gpu(host$large, lazy = FALSE)
        s4 <- snap()
        kept$filler <- filler
        state$fragment <- data.frame(
          metric = c("reserved_start_bytes", "reserved_after_tables_bytes", "filler_bytes",
                     "never_used_bytes", "holes_bytes", "each_hole_bytes", "request_bytes",
                     "request_reserved_before_bytes", "request_reserved_after_bytes"),
          bytes = c(s0$pool_bytes, s1$pool_bytes, s2$pool_used_bytes - s1$pool_used_bytes,
                    unused(s2), s2$pool_used_bytes - s3$pool_used_bytes,
                    (s2$pool_used_bytes - s3$pool_used_bytes) / 6,
                    s4$pool_used_bytes - s3$pool_used_bytes, s3$pool_bytes, s4$pool_bytes),
          stringsAsFactors = FALSE)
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

mr_child_verbs <- function(sizes, tmp, workloads, io, root, state) {
  verbs <- if (is.null(workloads)) mr_verbs() else intersect(mr_verbs(), workloads)
  n <- as.integer(sizes$verb_rows)
  tbl <- tbl_gpu(mr_data(n, 10L), lazy = FALSE)
  dim <- tbl_gpu(data.frame(k = 1:10, w = stats::runif(10)), lazy = FALSE)
  calls <- mr_verb_calls(tbl, dim)[verbs]
  gpu_sync()

  # the six verbs interleaved: batch b of every verb before batch b + 1
  collect <- function(phase, ks) {
    t <- mr_time_interleaved(calls, sizes$warmup, sizes$batches, ks = ks)
    data.frame(task = "verbs", workload = t$workload, phase = phase, batch = t$batch,
               seconds = t$seconds, calls = t$calls)
  }
  fresh <- collect("fresh", NULL)
  ks <- stats::setNames(lapply(verbs, function(v) fresh$calls[fresh$workload == v][[1L]]), verbs)

  # parquet IO: under forked streams this is where libcudf forks its streams
  state$threads_before_io <- mr_threads()
  path <- file.path(tmp, "io.parquet")
  io_tbl <- tbl_gpu(mr_data(sizes$io_rows, 1e3), lazy = FALSE)
  mr_note_stream(state)
  t_io <- proc.time()[["elapsed"]]
  write_parquet_gpu(io_tbl, path)
  back <- read_parquet_gpu(path, lazy = FALSE)
  gpu_sync()
  rm(io_tbl, back)
  gc(verbose = FALSE)
  gpu_sync()
  state$io_seconds <- proc.time()[["elapsed"]] - t_io
  if (identical(io, "suite")) {
    mr_run_io_suite(root, state)
    state$io_seconds <- proc.time()[["elapsed"]] - t_io
    gc(verbose = FALSE)
    gpu_sync()
  }
  state$threads_after_io <- mr_threads()

  after <- collect("after_io", ks)
  out <- rbind(fresh, after)
  rownames(out) <- NULL
  out
}

mr_child_workloads <- function(sizes, tmp, workloads, state) {
  names <- if (is.null(workloads)) mr_workloads() else intersect(mr_workloads(), workloads)
  out <- lapply(names, function(name) {
    w <- mr_workload(name, sizes, tmp, state)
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
# `reserved_before_bytes` is read after a gpu_gc(), which trims async's initial
# reservation (cuplyr.pool_initial) and leaves the pool's alone: under async it is
# 0, under pool the 1 GiB it reserved at load. `held_after_gc_bytes` is the fall in
# the device's free memory, so it is device-wide: a few MB that neither resource owns
# (the CUDA context, other processes) are in it. The "fragment" unit also leaves
# state$fragment, see mr_workload().
mr_child_memory <- function(sizes, tmp, workloads, state) {
  names <- if (is.null(workloads)) mr_task_units("memory") else workloads
  out <- lapply(names, function(name) {
    gpu_gc(aggressive = FALSE)
    before <- gpu_memory_state()
    # the inputs are built inside the window, so the peak counts them
    tracked <- gpu_alloc_tracking({
      w <- mr_workload(name, sizes, tmp, state)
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
