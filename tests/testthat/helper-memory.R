# Memory measurement helpers (F57).
#
# cuplyr installs an RMM resource at load time (async by default, since F65;
# or the pool), which hides device-level free memory (cudaMemGetInfo): the
# resource keeps freed pages for reuse (the pool until the process exits; async
# until gpu_gc() or an opt-in release threshold hands them back), so freeing a
# table need not move `used_bytes`, and an allocation is served from pages
# already reserved.
# Tests that check how much a table occupies, or that memory comes back, measure
# the allocator instead: `pool_used_bytes`, the bytes currently allocated from
# cuplyr's resource. With no resource (`resource == "cuda"`, the resource switched
# off) the same helpers fall back to the device-level number, which is then the
# allocator's own.

# Bytes in use: allocator level under a resource, device level without one.
gpu_alloc_used_bytes <- function() {
  st <- gpu_memory_state()
  if (is.na(st$pool_used_bytes)) st$used_bytes else st$pool_used_bytes
}

# A snapshot list of the shape the memory tests compare (`used_memory`,
# `available`), with `used_memory` measured by gpu_alloc_used_bytes(). NA and
# `available = FALSE` without a GPU.
gpu_alloc_snapshot <- function() {
  if (!has_gpu()) {
    return(list(used_memory = NA_real_, available = FALSE))
  }
  list(used_memory = gpu_alloc_used_bytes(), available = TRUE)
}

# This process's own device memory in bytes, with attribute `level` "process".
# Claims about the device itself (driver pages, a second pool, memory handed back
# to the device) can't read the allocator's counters, and the device-wide reading
# (`used_bytes`) also moves when any other process uses the GPU (a compositor, a
# browser). nvidia-smi reports the memory of each compute process, so this
# process's figure is not moved by the others. It has MiB resolution: coarse, but
# fine for the bounds that use it (the smallest, 4 MiB in the F57 probe, checks a
# delta that should be 0). When nvidia-smi is missing, fails, or doesn't list
# this PID, the device-wide reading is returned instead, with level "device".
# Two readings may differ in level (one nvidia-smi call can fail), so take their
# difference with gpu_own_delta(). Self-contained on purpose: it also runs in
# child processes, where only base/utils and gpu_memory_state() exist.
gpu_own_device_used_bytes <- function() {
  smi <- Sys.which("nvidia-smi")
  if (nzchar(smi)) {
    lines <- tryCatch(
      suppressWarnings(system2(
        smi, c("--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"),
        stdout = TRUE, stderr = FALSE
      )),
      error = function(e) character()
    )
    if (is.character(lines) && length(lines)) {
      parts <- strsplit(lines, ",", fixed = TRUE)
      pid <- vapply(parts, function(p) trimws(p[[1]]), character(1))
      mib <- vapply(parts, function(p) {
        if (length(p) < 2L) NA_real_ else suppressWarnings(as.numeric(trimws(p[[2]])))
      }, numeric(1))
      mine <- pid == as.character(Sys.getpid()) & !is.na(mib)
      if (any(mine)) {
        out <- sum(mib[mine]) * 2^20
        attr(out, "level") <- "process"
        return(out)
      }
    }
  }
  out <- as.numeric(gpu_memory_state()$used_bytes)
  attr(out, "level") <- "device"
  out
}

# `b - a` for two readings of gpu_own_device_used_bytes(), as a plain number.
# A process-level and a device-level reading can't be subtracted (the device
# figure includes other processes and the driver's own pages), so readings at
# different levels are an error, not a wrong delta. Self-contained, like the
# reader: it is shipped to child processes with it.
gpu_own_delta <- function(a, b) {
  level <- function(x) if (is.null(attr(x, "level"))) "unlabelled" else attr(x, "level")
  if (!identical(level(a), level(b))) {
    stop("own-memory readings at different levels: ", level(a), " vs ", level(b),
         call. = FALSE)
  }
  as.numeric(b) - as.numeric(a)
}

# Hand this process's cached GPU memory back to the device before a child R
# process starts. The async resource keeps freed pages for reuse (a pool never
# gives them back), and a test that ran out of memory can leave it holding most
# of the card, leaving the child no room for its CUDA context. Returns, invisibly,
# the device's free bytes afterwards (NA without a GPU), for failure messages.
gpu_free_for_child <- function() {
  if (!has_gpu()) return(invisible(NA_real_))
  gpu_gc(aggressive = FALSE)
  invisible(gpu_memory_state()$free_bytes)
}

# What the last gpu_child_r() saw before it started its child: `free_before`, the
# device's free bytes after this process handed its cache back (NA without a
# GPU). A record in an environment, so the child's value is returned as is; a
# test reads it for its failure messages.
gpu_child_state <- new.env(parent = emptyenv())

# Run `func(...)` (the elements of `args`) in a fresh R process and return its
# value. Every callr child in tests/testthat starts here (children that bench/
# code or quarto start call gpu_free_for_child() themselves): this process first
# frees its cached GPU memory (once, gpu_free_for_child(); the bytes free
# afterwards are kept in gpu_child_state$free_before), and the child's global
# environment has gpu_own_device_used_bytes() and gpu_own_delta() before `func`
# runs. `func` is re-homed to the child's global environment, so it can't rely
# on its defining environment (functions inside `args` travel with a serialized
# copy of theirs, except those whose environment reaches a namespace: see
# child_defer_closures()); `env` adds environment variables for the child.
gpu_child_r <- function(func, args = list(), env = character(), timeout = 600) {
  skip_if_not_installed("callr")
  gpu_child_state$free_before <- gpu_free_for_child()
  environment(func) <- globalenv()
  args <- child_defer_closures(args)
  readers <- list(gpu_own_device_used_bytes = gpu_own_device_used_bytes,
                  gpu_own_delta = gpu_own_delta)
  readers <- lapply(readers, function(f) {
    environment(f) <- globalenv()
    f
  })
  callr::r(
    function(func, args, readers) {
      list2env(readers, envir = globalenv())
      do.call(func, args)
    },
    args = list(func = func, args = args, readers = readers),
    env = c(callr::rcmd_safe_env(), env),
    timeout = timeout
  )
}

# Does the environment chain of `f` reach a namespace (other than base) before
# the global environment? The tests' environment is rooted at
# asNamespace("cuplyr") when the package's own test runner (test_check()) runs
# them, so a function made in a test does.
child_chain_has_namespace <- function(f) {
  e <- environment(f)
  while (!is.null(e) && !identical(e, emptyenv())) {
    if (identical(e, globalenv()) || identical(e, baseenv()) || identical(e, .BaseNamespaceEnv)) {
      return(FALSE)
    }
    if (isNamespace(e)) return(TRUE)
    e <- parent.env(e)
  }
  FALSE
}

# A function that reaches the child through `args` is serialized with its
# environment chain, and R writes a namespace in that chain as a reference: the
# child reads the payload by running loadNamespace("cuplyr"), before the child
# function has set its options or loaded the package under test. .onLoad then
# installs the memory resource from the environment variables alone and its
# warnings fire outside the child's handlers. Under tools/test the tests'
# environment descends from the global environment, so nothing shows there;
# under test_check() it does. So a function with a namespace in its chain
# travels as its serialized bytes inside a stub that reads them on first call,
# when the child has loaded the package and the namespace is found, not loaded.
# Plain lists are searched for such functions; the chain still travels by value.
child_defer_closures <- function(x) {
  if (is.function(x)) {
    if (is.primitive(x) || !child_chain_has_namespace(x)) return(x)
    payload <- serialize(x, NULL)
    stub <- function(...) {
      if (is.null(fn)) {
        fn <<- unserialize(payload)
        payload <<- NULL
      }
      fn(...)
    }
    environment(stub) <- list2env(list(payload = payload, fn = NULL), parent = globalenv())
    return(stub)
  }
  if (is.list(x) && !is.object(x)) {
    for (i in seq_along(x)) x[i] <- list(child_defer_closures(x[[i]]))
  }
  x
}

# The root of the package source tree these tests run in, or NULL when they run
# elsewhere (the check runs them from <pkg>.Rcheck/tests/testthat, with the
# package installed and no R/, man/, inst/binding/ or vignettes/ around).
cuplyr_source_root <- function() {
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
  if (file.exists(file.path(root, "DESCRIPTION")) && dir.exists(file.path(root, "R")) &&
      dir.exists(file.path(root, "man")) && dir.exists(file.path(root, "inst", "binding"))) {
    root
  } else {
    NULL
  }
}

# Skip a test that reads the source tree (man/, vignettes/, NEWS.md) or reloads
# the package with pkgload, which only exist in a checkout.
skip_if_no_source_tree <- function() {
  skip_if(is.null(cuplyr_source_root()), "package source tree not available in this test context")
}

# The loader a callr child runs first: load_all() of the source tree when
# `root` is one (no compile: the library is already built), else the installed
# package (callr children get this process's library paths) with its internals
# attached, so the child's code calls them unqualified like under load_all().
# Re-homed to the child's global environment like every function that travels
# to a child.
cuplyr_child_loader <- function() {
  load <- function(root) {
    if (file.exists(file.path(root, "DESCRIPTION")) &&
        dir.exists(file.path(root, "inst", "binding"))) {
      suppressMessages(pkgload::load_all(root, quiet = TRUE, compile = FALSE,
                                         export_all = TRUE, helpers = FALSE,
                                         attach_testthat = FALSE))
    } else {
      suppressMessages(library(cuplyr))
      if (!"cuplyr-internals" %in% search()) {
        attach(as.list(asNamespace("cuplyr"), all.names = TRUE), name = "cuplyr-internals",
               warn.conflicts = FALSE)
      }
    }
    invisible(NULL)
  }
  environment(load) <- globalenv()
  load
}

# Run `fn(...)` in a fresh R process with cuplyr's memory pool switched off,
# which loads this worktree (no compile, the library is already built). For the
# tests whose claim is about the CUDA driver (device-level memory), which a pool
# in the test process would hide.
run_with_pool_off <- function(fn, ...) {
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = TRUE)
  gpu_child_r(
    function(root, load, fn, args) {
      load(root)
      stopifnot(identical(gpu_memory_state()$resource, "cuda"))
      do.call(fn, args)
    },
    args = list(root = root, load = cuplyr_child_loader(), fn = fn, args = list(...)),
    env = c(CUPLYR_MEMORY_POOL = "0")
  )
}

# Rows each transfer from the GPU returned (`rows` of the result), recorded
# through the native calls.
local_transfer_log <- function(env = parent.frame()) {
  log <- new.env()
  log$rows <- integer()
  logged <- function(real, columns = identity) {
    force(real)
    function(...) {
      res <- real(...)
      log$rows <- c(log$rows, max(lengths(columns(res)), 0L))
      res
    }
  }
  testthat::local_mocked_bindings(
    gpu_head = logged(gpu_head),
    gpu_collect = logged(gpu_collect),
    gpu_collect_slice = logged(gpu_collect_slice),
    # the group data (keys pointer, offsets, row permutation)
    gpu_group_info = logged(gpu_group_info, function(res) res[c("offsets", "perm")]),
    .package = "cuplyr",
    .env = env
  )
  log
}

# Unset every option and environment variable that memory_resource_config() reads.
local_memory_switches_unset <- function(env = parent.frame()) {
  withr::local_options(
    cuplyr.memory_resource = NULL, cuplyr.memory_pool = NULL,
    cuplyr.pool_initial = NULL, cuplyr.release_threshold = NULL,
    .local_envir = env
  )
  withr::local_envvar(
    CUPLYR_MEMORY_RESOURCE = NA, CUPLYR_MEMORY_POOL = NA,
    CUPLYR_POOL_INITIAL = NA, CUPLYR_RELEASE_THRESHOLD = NA,
    .local_envir = env
  )
}

# A gpu_mr_install() that creates every resource but the kinds in `fail`. Returns an
# environment that records the calls: `kinds` and `enabled`.
local_mock_mr_install <- function(fail = character(), env = parent.frame()) {
  calls <- new.env()
  calls$kinds <- character()
  calls$enabled <- logical()
  local_mocked_bindings(
    gpu_mr_exists = function() FALSE,
    gpu_mr_install = function(enabled, kind, initial, release_threshold) {
      calls$kinds <- c(calls$kinds, kind)
      calls$enabled <- c(calls$enabled, enabled)
      # as the real one: switched off (and none to reuse) creates nothing
      if (!enabled) return("cuda")
      if (kind %in% fail) stop("could not create the ", kind, " memory resource: not supported")
      kind
    },
    .env = env
  )
  calls
}

# Sets the staging chunk size of GPU transfers until `env` exits. Returns the
# size it replaced.
local_chunk_bytes <- function(bytes, env = parent.frame()) {
  old <- gpu_transfer_set_chunk_bytes(bytes)
  withr::defer(gpu_transfer_set_chunk_bytes(old), envir = env)
  invisible(old)
}
