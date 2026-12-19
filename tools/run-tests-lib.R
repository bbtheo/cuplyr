# Planning helpers for tools/run-tests.R (sharded suite runs). No side effects
# when sourced: functions only, nothing is loaded, read or run.

# The shard count `tools/test` uses when neither --shards nor CUPLYR_TEST_SHARDS
# says otherwise. Chosen from measured peaks of GPU and host memory (the figures
# are in .github/CONTRIBUTING.md, "How the suite runs"); capped by a third of
# the cores so the machine keeps headroom. (An explicit count is not capped.)
cuplyr_default_test_shards <- 3L

# Seconds a child process of a sharded run may run before it is killed and
# reported like a crashed shard, unless CUPLYR_TEST_CHILD_TIMEOUT says
# otherwise. The busiest child, the zero-threshold one (#317), takes about 10
# minutes alone; the limit only keeps a hang from holding the GPU lock (and,
# during a gate, every GPU job) forever.
cuplyr_default_child_timeout <- 3600L

# A shard count from user input: a positive whole number written in digits.
# `what` names where it came from, for the error.
check_shard_count <- function(x, what) {
  x <- trimws(as.character(x))
  n <- suppressWarnings(as.numeric(x))
  if (length(x) != 1L || !grepl("^[0-9]+$", x) || is.na(n) || n < 1 || n > .Machine$integer.max) {
    stop(what, " must be a positive whole number, not '", paste(x, collapse = " "), "'",
         call. = FALSE)
  }
  as.integer(n)
}

# Shard count: CUPLYR_TEST_SHARDS if set (a positive whole number), else the
# built-in default capped at a third of the cores (1 when the core count is
# unknown).
default_shards <- function() {
  cores <- parallel::detectCores()
  cap <- if (is.na(cores)) 1L else max(1L, cores %/% 3L)
  env <- trimws(Sys.getenv("CUPLYR_TEST_SHARDS", ""))
  if (!nzchar(env)) {
    return(as.integer(min(cuplyr_default_test_shards, cap)))
  }
  check_shard_count(env, "CUPLYR_TEST_SHARDS")
}

# The time limit per child: CUPLYR_TEST_CHILD_TIMEOUT if set (a positive whole
# number of seconds, checked like a shard count), else the default above.
child_timeout <- function() {
  env <- trimws(Sys.getenv("CUPLYR_TEST_CHILD_TIMEOUT", ""))
  if (!nzchar(env)) return(cuplyr_default_child_timeout)
  check_shard_count(env, "CUPLYR_TEST_CHILD_TIMEOUT")
}

# How skip_if_insufficient_gpu_memory() (tests/testthat/helper-gpu.R) words
# its skip. TRUE for a skip message that starts with it, with or without the
# "Reason: " testthat puts in front; test-parity-176-runner-details.R checks
# this against the real helper, so rewording the helper fails a test.
memory_skip_prefix <- "Insufficient GPU memory"
is_memory_skip <- function(msg) {
  startsWith(sub("^Reason: ", "", msg), memory_skip_prefix)
}

# The sources in `src` (C, C++ and CUDA files and headers, and Makevars.in)
# modified after the library `so`; none when there is no `so`. Only reads
# mtimes: it neither builds nor writes. run-tests.R uses it, rather than
# pkgbuild::needs_compile(), to check a library it was told not to build:
# the make rules in inst/binding/Makefile are the build's own answer, but they
# need make (and a configure run) to ask, and this only reads mtimes. The
# generated src/Makevars is left out: only the sources count. R/ is not
# compiled in: load_all() reads it as it is.
newer_sources <- function(src, so) {
  so_mtime <- file.info(so)$mtime
  if (is.na(so_mtime)) return(character())
  srcs <- c(list.files(src, pattern = "\\.(c|cc|cpp|h|hpp|cu|cuh)$", full.names = TRUE),
            file.path(src, "Makevars.in"))
  m <- file.info(srcs)$mtime
  srcs[!is.na(m) & m > so_mtime]
}

# --- managed mode (tools/runtime-check) ---------------------------------------------
#
# CUPLYR_TEST_MANAGED=1 runs a runner against the managed binding, the one
# cuplyr_install() put in the cache, instead of a development build. tools/run-tests.R
# and tools/run-dplyr-conformance.R refuse to start unless that is what they
# will load, in two steps that share these messages: before the package is
# loaded (no GPU work: nothing is attached, no CUDA context made), from what the
# environment and the tree say, and after it, from what the loader chose.

managed_mode <- function() identical(Sys.getenv("CUPLYR_TEST_MANAGED"), "1")

# The reason a managed run must not start, from the environment and the tree
# alone (`so` is the tree's own inst/binding/cuplyr.so), or NULL. The loader
# prefers CUPLYR_BINDING, then the tree's own build, then a source build in the
# cache (cuplyr_install(source = TRUE); binding_source "source"), then the
# managed one. This check can't see a source build: managed_refusal_after_load()
# refuses it.
managed_refusal_before_load <- function(so, named = Sys.getenv("CUPLYR_BINDING")) {
  if (nzchar(named)) {
    return(paste0("CUPLYR_TEST_MANAGED=1 runs the tests against the managed runtime's binding, but ",
                  "CUPLYR_BINDING names ", named, ". Unset CUPLYR_BINDING. Nothing was run."))
  }
  if (file.exists(so)) {
    return(paste0("CUPLYR_TEST_MANAGED=1 runs the tests against the managed runtime's binding, but ",
                  so, " exists, so the loader would use this tree's own build (binding_source \"package\"). ",
                  "Run from a tree without a build. Nothing was run."))
  }
  NULL
}

# The reason a managed run must not go on once the package is loaded (attaching it
# loads the binding), or NULL: the loader chose a binding that is not the managed
# one, or loaded none. `info` is cuplyr_backend_info(); with nothing loaded its
# binding_source is the one the next load would use, so "managed" there is not
# enough. A second guard behind the one above.
managed_refusal_after_load <- function(info) {
  src <- info$binding_source
  if (!identical(src, "managed")) {
    return(paste0("CUPLYR_TEST_MANAGED=1 needs the managed binding, but this tree's binding_source is ",
                  if (length(src) != 1L || is.na(src)) "NA (no binding can be loaded)" else paste0('"', src, '"'),
                  ". Nothing was run."))
  }
  loaded <- info$loaded_binding
  if (length(loaded) != 1L || is.na(loaded)) {
    err <- info$binding_error
    return(paste0("CUPLYR_TEST_MANAGED=1 needs the managed binding, but no binding is loaded",
                  if (length(err) == 1L && !is.na(err)) paste0(": ", err) else "",
                  ". Nothing was run."))
  }
  NULL
}

# One file name per line; '#' starts a comment; blank lines are ignored. A
# missing file is an empty list.
read_serial_list <- function(path) {
  if (!file.exists(path)) return(character())
  lines <- trimws(sub("#.*$", "", readLines(path, warn = FALSE)))
  lines[nzchar(lines)]
}

# The zero shard's exclusion list (tools/test-sorted0-exclude.txt, #317): one
# `file  # reason` per line, blank lines and lines that are only a comment
# ignored. Returns the reasons named by file. A file with no reason is an
# error naming every such entry (an exclusion is a decision, and says why); a
# missing list is empty.
read_sorted0_exclude <- function(path) {
  empty <- stats::setNames(character(), character())
  if (!file.exists(path)) return(empty)
  lines <- trimws(readLines(path, warn = FALSE))
  lines <- lines[nzchar(lines) & !startsWith(lines, "#")]
  if (length(lines) == 0L) return(empty)
  file <- trimws(sub("#.*$", "", lines))
  reason <- ifelse(grepl("#", lines, fixed = TRUE), trimws(sub("^[^#]*#", "", lines)), "")
  bad <- file[!nzchar(reason)]
  if (length(bad) > 0L) {
    stop(path, ": every exclusion needs a reason (`file  # reason`); none for ",
         paste(bad, collapse = ", "), call. = FALSE)
  }
  stats::setNames(reason, file)
}

# The names that reach the oracle in the test directory `dir`:
# expect_same_as_dplyr(), its lazy twin and oracle_expect_exact() (the exact
# comparison every oracle helper ends in), plus every top-level
# `name <- function(...)` (or `name = function(...)`) in a helper or setup file
# of `dir` whose definition uses a name already in the set, repeated until
# nothing more is added (a wrapper of a wrapper counts, in any file order). The
# files are those testthat's test_file() sources before a test file:
# `^helper.*\.[rR]$` (source_test_helpers()) and `^setup.*\.[rR]$`
# (source_test_setup()). A file that does not parse adds nothing (testthat
# fails to load it anyway).
oracle_names <- function(dir) {
  known <- c("expect_same_as_dplyr", "expect_same_as_dplyr_lazy", "oracle_expect_exact")
  uses <- list()
  for (h in sort_bytes(list.files(dir, pattern = "^(helper|setup).*\\.[rR]$", full.names = TRUE))) {
    exprs <- tryCatch(parse(h, keep.source = FALSE), error = function(e) expression())
    for (e in exprs) {
      if (is.call(e) && (identical(e[[1L]], as.name("<-")) || identical(e[[1L]], as.name("="))) &&
          is.name(e[[2L]]) && is.call(e[[3L]]) && identical(e[[3L]][[1L]], as.name("function"))) {
        nm <- as.character(e[[2L]])
        uses[[nm]] <- unique(c(uses[[nm]], all.names(e[[3L]])))
      }
    }
  }
  repeat {
    more <- setdiff(names(uses)[vapply(uses, function(u) any(u %in% known), NA)], known)
    if (length(more) == 0L) break
    known <- c(known, sort_bytes(more))
  }
  known
}

# Whether the test file at `path` uses one of `oracle` (oracle_names()) in its
# code: as a call, backquoted or not, or as a bare name
# (`run <- if (lazy) expect_same_as_dplyr_lazy else expect_same_as_dplyr`), so
# the use may sit anywhere in the code, but a mention in a comment or in a
# string is not one. A file that does not parse counts as a yes: it stays
# selected, so its parse error shows up in the zero run too.
calls_oracle <- function(path, oracle) {
  exprs <- tryCatch(parse(path, keep.source = FALSE), error = function(e) NULL)
  if (is.null(exprs)) return(TRUE)
  any(all.names(exprs) %in% oracle)
}

# The files that run a second time with every sorted-route threshold at 0
# (#317): among `files` those that use the oracle directly or through a helper
# (calls_oracle() with the names of oracle_names(dir): real code, wherever it
# sits), plus the fuzzer's file test-fuzz-dplyr.R when it is there; minus the
# serial-listed files (they time or measure memory, which can't share the
# machine with the shards) and the declared exclusions (`exclude`, names or a
# named vector). In byte order of the name. Reads the files in `dir`.
sorted0_files <- function(dir, files, serial, exclude) {
  files <- unique(as.character(files))
  oracle <- oracle_names(dir)
  uses <- vapply(files, function(f) {
    path <- file.path(dir, f)
    file.exists(path) && calls_oracle(path, oracle)
  }, NA)
  pick <- files[uses | files == "test-fuzz-dplyr.R"]
  pick <- setdiff(pick, c(as.character(serial), if (is.null(names(exclude))) as.character(exclude) else names(exclude)))
  sort_bytes(pick)
}

# The line a zero-threshold process prints at its end: how often each sorted
# route ran there (gpu_sorted_hits(), summed over the files it ran), so a change
# that cuts a route off from the zero run shows. `hits` is a list of named
# numeric vectors, one per file (NULL entries, files whose counters could not
# be read, are skipped).
sorted0_hits_line <- function(hits) {
  hits <- Filter(Negate(is.null), hits)
  if (length(hits) == 0L) return("sorted0 route hits: not available")
  nms <- unique(unlist(lapply(hits, names)))
  total <- vapply(nms, function(n) sum(vapply(hits, function(h) if (n %in% names(h)) h[[n]] else 0, 0)), 0)
  paste0("sorted0 route hits: ", paste0(nms, "=", format(total, scientific = FALSE, trim = TRUE), collapse = " "))
}

# `file<TAB>seconds` with a header row, as a named numeric vector; a missing
# file is an empty one.
read_durations <- function(path) {
  empty <- stats::setNames(numeric(), character())
  if (!file.exists(path) || file.size(path) == 0L) return(empty)
  d <- utils::read.delim(path, sep = "\t", quote = "", stringsAsFactors = FALSE,
                         colClasses = c(file = "character", seconds = "numeric"))
  d <- d[is.finite(d$seconds), , drop = FALSE]
  if (nrow(d) == 0L) return(empty)
  stats::setNames(d$seconds, d$file)
}

# Byte (C locale) order, whatever the session's locale.
sort_bytes <- function(x) sort(x, method = "radix")

# Which files run in which process. Serial-listed files go to `serial`; the
# rest are dealt out longest-processing-time first: by recorded seconds,
# longest first (ties by name), each to the least loaded shard (equal loads:
# the one with fewer files, then the lowest index). A file with no recorded
# duration counts as the median of the recorded ones of the files being planned
# (1 s when none is recorded). There are never more shards than parallel files,
# and none is left empty, even when every duration is zero. Each shard and
# `serial` list their files in byte order of the name. The result does not
# depend on the order of `files`, `durations` or `serial`.
suite_plan <- function(files, durations, serial, shards) {
  files <- unique(as.character(files))
  serial <- sort_bytes(intersect(as.character(serial), files))
  par <- setdiff(files, serial)
  n <- min(as.integer(shards), length(par))
  if (n < 1L) {
    return(list(shards = list(), serial = serial))
  }

  secs <- as.numeric(durations[par])
  known <- is.finite(secs)
  guess <- if (any(known)) stats::median(secs[known]) else 1
  secs[!known] <- guess
  secs <- pmax(secs, 0)

  ord <- order(-secs, factor(par, levels = sort_bytes(par)))
  load <- numeric(n)
  count <- integer(n)
  bins <- vector("list", n)
  for (i in ord) {
    # least loaded; among equals the one with fewest files (so zero-second
    # files still spread out and no shard stays empty), then the lowest index
    k <- order(load, count)[[1L]]
    bins[[k]] <- c(bins[[k]], par[[i]])
    load[[k]] <- load[[k]] + secs[[i]]
    count[[k]] <- count[[k]] + 1L
  }
  list(shards = lapply(bins, sort_bytes), serial = serial)
}
