# fetch-deps.R LOCK DEST [MIRROR]
#
# Downloads every wheel of the wheel lock LOCK (inst/runtime/linux-x86_64.tsv:
# the runtime, build and tool rows) into DEST, with the code cuplyr_install()
# uses (R/runtime.R): the same retries, the same size and sha256 checks against
# the lock. A wheel already in DEST that passes the checks is used as it is (this
# is what makes a cache restored by actions/cache safe: it is re-checked, never
# trusted); one that fails is downloaded again; one whose download keeps failing
# the checks stops the run with a cuplyr_install_error. MIRROR, when given, is a
# https:// or file:// directory holding the wheels by name instead of the lock's
# URLs. The installed cuplyr package must be loadable: cuplyr:::cuplyr_fetch()
# and cuplyr:::cuplyr_file_problem() do the work.
#
# Sourced (the acceptance tests do), the file only defines fetch_deps(); run with
# Rscript it calls it with the arguments.

fetch_deps <- function(lock, dest, mirror = "", quiet = FALSE) {
  rows <- cuplyr:::cuplyr_read_tsv(lock, cuplyr:::cuplyr_lock_columns)
  dir.create(dest, recursive = TRUE, showWarnings = FALSE)
  mirror <- sub("/+$", "", mirror)
  for (i in seq_len(nrow(rows))) {
    row <- rows[i, , drop = FALSE]
    path <- file.path(dest, row$filename)
    problem <- if (file.exists(path)) cuplyr:::cuplyr_file_problem(path, row$size, row$sha256)
    if (file.exists(path) && is.null(problem)) {
      if (!quiet) message("cached   ", row$filename)
      next
    }
    if (file.exists(path)) {
      if (!quiet) message("cached ", row$filename, " fails its check (", problem, "); fetching it again")
    }
    cuplyr:::cuplyr_fetch(row, mirror, path, quiet)
  }
  invisible(file.path(dest, rows$filename))
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  if (!length(args) %in% c(2L, 3L)) {
    stop("usage: Rscript tools/binding/fetch-deps.R LOCK DEST [MIRROR]", call. = FALSE)
  }
  files <- fetch_deps(args[[1L]], args[[2L]], mirror = if (length(args) == 3L) args[[3L]] else "")
  message("fetch-deps: ", length(files), " wheels in ", args[[2L]])
}
