# The managed runtime: cuplyr_install() downloads the RAPIDS and CUDA libraries
# (PyPI wheels) and a prebuilt binding, both pinned by the lockfiles in
# inst/runtime/, checks them against the pinned size and sha256, lays them out under
# a cache directory, relinks them with patchelf and test-loads them in a child R
# process. Nothing here runs at load time, and nothing but cuplyr_install()
# downloads. R/binding.R loads what it installs.
#
# Layout under the cache root (CUPLYR_CACHE_DIR, else the user cache):
#
#   runtime-v1/<platform>/<runtime id>/{lib/, tools/, licenses/, inventory.tsv, COMPLETE}
#   bindings-v1/<platform>/r-<minor>/<binding id>/<runtime id>/{lib/, THIRD-PARTY-LICENSES.txt, inventory.tsv, COMPLETE}
#   source-builds-v1/<platform>/r-<minor>/<source hash>/{lib/, build.dcf, build.log, COMPLETE}
#
# The last is what cuplyr_install(source = TRUE, prefix = ) builds; it is its own
# tree so that the walk over bindings-v1 never takes it for a managed binding.
#
# A directory counts as installed only when COMPLETE exists; COMPLETE is written
# last, and the directory is renamed into place only after that, so a killed
# install leaves nothing a later call mistakes for an install.
#
# Seams the tests replace: cuplyr_runtime_lock_dir(), cuplyr_platform(),
# cuplyr_download_file(), cuplyr_child_load(), cuplyr_binding_source_dir() and
# cuplyr_glibc_probe().

# NEEDED entries a runtime library may have without bundling them.
cuplyr_system_allowlist <- c(
  "libc.so.6", "libm.so.6", "libdl.so.2", "librt.so.1", "libpthread.so.0",
  "ld-linux-x86-64.so.2", "libstdc++.so.6", "libgcc_s.so.1", "libz.so.1",
  "libcuda.so.1"
)

# --- seams ---------------------------------------------------------------------

# The directory holding runtime.dcf, <platform>.tsv and binding.tsv.
cuplyr_runtime_lock_dir <- function() {
  system.file("runtime", package = "cuplyr")
}

# The binding's sources as the package carries them (an install keeps inst/binding
# as binding/, build outputs left out; load_all() points at inst/binding/, which
# also holds a development build's outputs), "" when there are none.
cuplyr_binding_source_dir <- function() {
  system.file("binding", package = "cuplyr")
}

# This machine: list(os, arch, glibc); glibc is NA_character_ when the C library
# is not glibc (or cannot be told).
cuplyr_platform <- function() {
  info <- Sys.info()
  glibc <- if (identical(info[["sysname"]], "Linux")) cuplyr_glibc_version() else NA_character_
  list(os = info[["sysname"]], arch = info[["machine"]], glibc = glibc)
}

# What is kept for the session: the C library version, and the runtime ids made
# on the load path.
.cuplyr_memo <- new.env(parent = emptyenv())

# What the system says of its C library: getconf's answer, else the lines of
# `ldd --version`; character() when neither runs. A seam.
cuplyr_glibc_probe <- function() {
  out <- character()
  if (nzchar(Sys.which("getconf"))) {
    out <- suppressWarnings(tryCatch(
      system2("getconf", "GNU_LIBC_VERSION", stdout = TRUE, stderr = FALSE),
      error = function(e) character()
    ))
  }
  if (length(out) == 0L && nzchar(Sys.which("ldd"))) {
    out <- suppressWarnings(tryCatch(
      system2("ldd", "--version", stdout = TRUE, stderr = FALSE),
      error = function(e) character()
    ))
  }
  out
}

# The glibc version, "2.35", or NA_character_. Asked from the system (a subprocess)
# once per session, since the load path asks on every GPU need while nothing is
# installed. A probe that failed (NA) is asked again.
cuplyr_glibc_version <- function() {
  if (!is.null(.cuplyr_memo$glibc)) {
    return(.cuplyr_memo$glibc)
  }
  # getconf says "glibc 2.35"; ldd "ldd (Ubuntu GLIBC 2.35-0ubuntu3) 2.35" or
  # "ldd (GNU libc) 2.35", and musl's ldd names musl
  out <- cuplyr_glibc_probe()
  line <- utils::head(out[grepl("glibc|GNU libc", out, ignore.case = TRUE)], 1L)
  version <- regmatches(line, regexpr("[0-9]+\\.[0-9]+", line))
  if (length(version) == 0L) {
    return(NA_character_)
  }
  .cuplyr_memo$glibc <- version[[1L]]
  version[[1L]]
}

# One download attempt; the caller retries and checks the file. download.file()
# reports why it failed in warnings ("cannot open URL ... HTTP status 404"), so a
# failure carries them.
cuplyr_download_file <- function(url, destfile, quiet = TRUE) {
  warnings <- character()
  with_why <- function(what) {
    paste0(what, if (length(warnings) > 0L) paste0(" (", paste(unique(warnings), collapse = "; "), ")"))
  }
  status <- tryCatch(
    withCallingHandlers(
      utils::download.file(url, destfile, mode = "wb", quiet = quiet),
      warning = function(w) {
        warnings <<- c(warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    ),
    error = function(e) stop(with_why(conditionMessage(e)), call. = FALSE)
  )
  if (!identical(as.integer(status), 0L)) {
    stop(with_why(paste0("download.file() returned status ", status)), call. = FALSE)
  }
  invisible(destfile)
}

# The child-process test-load: R started with --vanilla loads `libs` (paths, in
# dependency order) with dyn.load(local = TRUE, now = TRUE), and for a binding
# loads Rcpp first and then the binding itself (local = FALSE) and reports the
# routines it registers. list(ok, message, routines); `routines` is a data frame
# (name, nargs) for a binding.
cuplyr_child_load <- function(libs, binding = NULL) {
  rscript <- file.path(R.home("bin"), "Rscript")
  if (!file.exists(rscript)) {
    rscript <- unname(Sys.which("Rscript"))
  }
  if (!nzchar(rscript)) {
    return(list(ok = FALSE, message = "could not find Rscript to test-load the libraries in a child R process"))
  }
  dir <- tempfile("cuplyr-load-")
  dir.create(dir)
  on.exit(unlink(dir, recursive = TRUE), add = TRUE)
  script <- file.path(dir, "load.R")
  spec <- file.path(dir, "spec.rds")
  result <- file.path(dir, "result.rds")
  writeLines(c(
    "args <- commandArgs(TRUE)",
    "spec <- readRDS(args[[1L]])",
    "file.create(paste0(args[[2L]], '.started'))",
    "res <- tryCatch({",
    "  if (!is.null(spec$binding)) loadNamespace('Rcpp')",
    "  for (p in spec$libs) dyn.load(p, local = TRUE, now = TRUE)",
    "  routines <- NULL",
    "  if (!is.null(spec$binding)) {",
    "    dll <- dyn.load(spec$binding, local = FALSE, now = TRUE)",
    "    r <- getDLLRegisteredRoutines(dll)$.Call",
    "    routines <- data.frame(name = as.character(names(r)),",
    "                           nargs = vapply(r, function(x) as.integer(x$numParameters), 1L),",
    "                           stringsAsFactors = FALSE)",
    "  }",
    "  list(ok = TRUE, message = '', routines = routines)",
    "}, error = function(e) list(ok = FALSE, message = conditionMessage(e), routines = NULL))",
    "saveRDS(res, args[[2L]])"
  ), script)
  saveRDS(list(libs = normalizePath(libs, mustWork = FALSE),
               binding = if (is.null(binding)) NULL else normalizePath(binding, mustWork = FALSE)),
          spec)
  # a library that hangs while loading must not hang the install (124: timed out)
  log <- suppressWarnings(system2(
    rscript, c("--vanilla", shQuote(script), shQuote(spec), shQuote(result)),
    stdout = TRUE, stderr = TRUE, timeout = 600,
    env = paste0("R_LIBS=", shQuote(paste(.libPaths(), collapse = ":")))
  ))
  tail_log <- paste(utils::tail(log, 10L), collapse = "\n")
  if (identical(attr(log, "status"), 124L)) {
    return(list(ok = FALSE, message = "the child R process test-loading the libraries timed out after 600 s"))
  }
  if (!file.exists(paste0(result, ".started"))) {
    return(list(ok = FALSE, message = paste0("could not start R to test-load the libraries: ", tail_log)))
  }
  if (!file.exists(result)) {
    return(list(ok = FALSE, message = paste0("the child R process died while loading the libraries: ", tail_log)))
  }
  readRDS(result)
}

# --- helpers -------------------------------------------------------------------

# Sys.readlink() with "" for a path that is not a link or does not exist (it gives NA).
cuplyr_readlink <- function(paths) {
  out <- Sys.readlink(paths)
  out[is.na(out)] <- ""
  out
}

# The cache root, absolute: a relative CUPLYR_CACHE_DIR is taken against the
# working directory now, whether or not it exists yet. `resolve = FALSE` keeps
# the path as named rather than with its symlinks resolved.
cuplyr_cache_dir <- function(resolve = TRUE) {
  dir <- Sys.getenv("CUPLYR_CACHE_DIR", "")
  dir <- path.expand(if (nzchar(dir)) dir else tools::R_user_dir("cuplyr", "cache"))
  if (!grepl("^([A-Za-z]:)?[/\\\\]", dir)) {
    dir <- file.path(getwd(), dir)
  }
  dir <- sub("(.)[/\\\\]+$", "\\1", dir)
  if (resolve) normalizePath(dir, mustWork = FALSE) else dir
}

# The names of cuplyr's scratch directories in the cache root (kind "staging", "trash"
# or "lock"). Reserved: only names of exactly this form are ever removed as leftovers,
# never another file of the user's.
cuplyr_scratch_name <- function(kind) {
  basename(tempfile(paste0(".cuplyr-", kind, "-")))
}

cuplyr_scratch_pattern <- "^\\.cuplyr-(staging|trash|lock)-[0-9a-f]+$"

cuplyr_r_minor <- function() {
  v <- getRversion()
  paste(v$major, v$minor, sep = ".")
}

cuplyr_source_hash <- function() {
  path <- system.file("binding-source.sha256", package = "cuplyr")
  if (!nzchar(path)) {
    return(NA_character_)
  }
  trimws(readLines(path, n = 1L, warn = FALSE))
}

# sha256 of files: tools::sha256sum() from R 4.5, else digest. Looked up without
# `::` so R CMD check on an older R doesn't see a function that isn't there.
cuplyr_sha256 <- function(paths) {
  fn <- tryCatch(getExportedValue("tools", "sha256sum"), error = function(e) NULL)
  if (!is.null(fn)) {
    return(unname(as.character(fn(paths))))
  }
  rlang::check_installed("digest", "to check downloads with R before 4.5.")
  vapply(paths, function(p) digest::digest(file = p, algo = "sha256"), "", USE.NAMES = FALSE)
}

cuplyr_sha256_text <- function(text) {
  path <- tempfile()
  on.exit(unlink(path), add = TRUE)
  writeBin(charToRaw(text), path)
  cuplyr_sha256(path)
}

# The two ways to hash bytes in memory, with no prompt and no file; seams the
# tests replace. `tools::sha256sum(bytes =)` is what R 4.5 has; before that the
# digest package, when it is installed (never asked for: this is the load path).
cuplyr_tools_sha256 <- function() {
  fn <- tryCatch(getExportedValue("tools", "sha256sum"), error = function(e) NULL)
  if (!is.null(fn) && "bytes" %in% names(formals(fn))) fn else NULL
}

cuplyr_has_digest <- function() {
  requireNamespace("digest", quietly = TRUE)
}

# sha256 of a string with neither a prompt nor a file written, for the load path;
# NA_character_ when this R can't (before 4.5, without digest).
cuplyr_sha256_text_quiet <- function(text) {
  fn <- cuplyr_tools_sha256()
  if (!is.null(fn)) {
    return(unname(as.character(fn(bytes = charToRaw(text)))))
  }
  if (cuplyr_has_digest()) {
    return(digest::digest(charToRaw(text), algo = "sha256", serialize = FALSE))
  }
  NA_character_
}

cuplyr_url_ok <- function(url) {
  grepl("^(https|file)://", url)
}

cuplyr_install_abort <- function(message, parent = NULL) {
  rlang::abort(message, class = "cuplyr_install_error", call = NULL, parent = parent)
}

cuplyr_say <- function(quiet, text) {
  if (!quiet) {
    cli::cli_alert_info("{text}")
  }
  invisible()
}

cuplyr_is_complete <- function(dir) {
  file.exists(file.path(dir, "COMPLETE"))
}

# The members of a lock row as a data frame (path, sha256).
cuplyr_members <- function(members) {
  entries <- strsplit(members, ",", fixed = TRUE)[[1L]]
  data.frame(path = sub("=[^=]*$", "", entries), sha256 = sub("^.*=", "", entries),
             stringsAsFactors = FALSE)
}

cuplyr_read_tsv <- function(path, columns) {
  x <- utils::read.delim(path, colClasses = "character", quote = "", comment.char = "",
                         na.strings = character(), check.names = FALSE)
  if (!identical(names(x), columns)) {
    cuplyr_install_abort(paste0(
      path, " must start with the header ", paste(columns, collapse = " "),
      " (tab-separated)"
    ))
  }
  x
}

cuplyr_lock_columns <- c("role", "component", "package", "version", "filename", "url",
                         "size", "sha256", "members")
cuplyr_binding_columns <- c("platform", "r_version", "cuplyr_version", "source_sha256", "runtime_id",
                            "filename", "url", "size", "sha256", "members")

cuplyr_platform_id <- function(p = cuplyr_platform()) {
  arch <- if (p$arch %in% c("x86_64", "amd64")) "x86_64" else p$arch
  paste(tolower(p$os), arch, sep = "-")
}

# The runtime id: the first 16 hex digits of the sha256 of the runtime and tool
# rows' package, version, filename, size, sha256 and members (not the URL, not
# the build rows), so moving a URL keeps the id and changing a library makes a
# new one.
#
# `quiet` is the load path's: made in memory without asking for a package, kept for
# the session, and NA_character_ when this R can't make it.
cuplyr_runtime_id <- function(rows, quiet = FALSE) {
  cols <- c("package", "version", "filename", "size", "sha256", "members")
  lines <- do.call(paste, c(unname(as.list(rows[cols])), sep = "\t"))
  text <- paste(sort(lines, method = "radix"), collapse = "\n")
  if (!quiet) {
    return(substr(cuplyr_sha256_text(text), 1L, 16L))
  }
  # a list of (text, id): the texts are too long to be names
  for (entry in .cuplyr_memo$ids) {
    if (identical(entry$text, text)) {
      return(entry$id)
    }
  }
  hash <- cuplyr_sha256_text_quiet(text)
  if (is.na(hash)) {
    return(NA_character_)
  }
  id <- substr(hash, 1L, 16L)
  .cuplyr_memo$ids <- c(.cuplyr_memo$ids, list(list(text = text, id = id)))
  id
}

# What the package pins: runtime.dcf, the wheel lock of this platform (`rows`, NULL
# when there is none) and the binding rows. `quiet` is the load path's (see
# cuplyr_runtime_id()): when this R can't make the runtime id, `id_unavailable` says so.
cuplyr_runtime_lock <- function(dir = cuplyr_runtime_lock_dir(), platform = cuplyr_platform_id(),
                                quiet = FALSE) {
  dcf_path <- file.path(dir, "runtime.dcf")
  if (!nzchar(dir) || !file.exists(dcf_path)) {
    cuplyr_install_abort(paste0("the package's runtime lock files are missing (looked for ",
                                dcf_path, ")"))
  }
  dcf <- read.dcf(dcf_path)
  field <- function(x) unname(dcf[1L, x])
  lock_path <- file.path(dir, paste0(platform, ".tsv"))
  rows <- NULL
  runtime_rows <- NULL
  runtime_id <- NA_character_
  id_unavailable <- FALSE
  if (file.exists(lock_path)) {
    rows <- cuplyr_read_tsv(lock_path, cuplyr_lock_columns)
    runtime_rows <- rows[rows$role %in% c("runtime", "tool"), , drop = FALSE]
    runtime_id <- cuplyr_runtime_id(runtime_rows, quiet = quiet)
    id_unavailable <- is.na(runtime_id)
  }
  binding_path <- file.path(dir, "binding.tsv")
  binding_rows <- if (file.exists(binding_path)) {
    cuplyr_read_tsv(binding_path, cuplyr_binding_columns)
  } else {
    NULL
  }
  list(dir = dir, platform = platform, rapids = field("RAPIDS"), cuda = field("CUDA"),
       min_driver = field("Minimum-Driver"), min_glibc = field("Minimum-glibc"),
       rows = rows, runtime_rows = runtime_rows, binding_rows = binding_rows,
       runtime_id = runtime_id, id_unavailable = id_unavailable)
}

# Which of the binding rows `b` are for this lock's runtime; see cuplyr_binding_row()
# for `id_unavailable`.
cuplyr_rows_same_runtime <- function(b, lock) {
  if (isTRUE(lock$id_unavailable)) rep(TRUE, nrow(b)) else b$runtime_id %in% lock$runtime_id
}

# The binding row for this platform, R minor, binding source and runtime, as a list,
# or NULL. When this R can't make the lock's runtime id (`id_unavailable`) a row of
# any runtime matches, only so that cuplyr_backend_info() can tell "install digest"
# from "no binding for this R": nothing is installed or loaded from such a row (the
# cache paths need the id).
cuplyr_binding_row <- function(lock, minor = cuplyr_r_minor(), source = cuplyr_source_hash()) {
  b <- lock$binding_rows
  if (is.null(b) || nrow(b) == 0L || is.na(source)) {
    return(NULL)
  }
  hit <- b[b$platform == lock$platform & b$r_version == minor & b$source_sha256 == source &
             cuplyr_rows_same_runtime(b, lock), , drop = FALSE]
  if (nrow(hit) == 0L) NULL else as.list(hit[1L, , drop = FALSE])
}

cuplyr_runtime_dir <- function(root, lock) {
  file.path(root, "runtime-v1", lock$platform, lock$runtime_id)
}

cuplyr_binding_dir <- function(root, lock, row, minor = cuplyr_r_minor()) {
  file.path(root, "bindings-v1", lock$platform, paste0("r-", minor),
            substr(row$sha256, 1L, 16L), lock$runtime_id)
}

# --- the ELF reader --------------------------------------------------------------

# `path` opened for binary reading. R's warning, which names the file and the cause,
# becomes the error, so a caller that handles the error prints nothing.
cuplyr_open_binary <- function(path) {
  why <- NULL
  con <- withCallingHandlers(
    tryCatch(file(path, "rb"), error = function(e) NULL),
    warning = function(w) {
      why <<- conditionMessage(w)
      invokeRestart("muffleWarning")
    }
  )
  if (is.null(con)) {
    stop(why %||% paste0("cannot open file '", path, "'"), call. = FALSE)
  }
  con
}

# The dynamic section of a 64-bit little-endian ELF shared library, read in base R
# (no readelf on a user's machine): list(needed, soname, rpath, runpath), the last
# three NA_character_ when absent. Reads only the headers and the strings it needs,
# so a 370 MB library is not loaded into memory.
cuplyr_elf_dynamic <- function(path) {
  if (!file.exists(path)) {
    stop("no such file: ", path, call. = FALSE)
  }
  con <- cuplyr_open_binary(path)
  on.exit(close(con), add = TRUE)
  uint <- function(bytes) sum(as.numeric(as.integer(bytes)) * 256^(seq_along(bytes) - 1L))
  hdr <- readBin(con, "raw", 64L)
  if (length(hdr) < 20L || !identical(hdr[1:4], as.raw(c(0x7f, 0x45, 0x4c, 0x46)))) {
    stop(path, " is not an ELF file", call. = FALSE)
  }
  if (length(hdr) < 64L || as.integer(hdr[5L]) != 2L || as.integer(hdr[6L]) != 1L) {
    stop(path, " is not a 64-bit little-endian ELF file", call. = FALSE)
  }
  phoff <- uint(hdr[33:40])
  phentsize <- uint(hdr[55:56])
  phnum <- uint(hdr[57:58])
  # sizes come from the file: refuse what a real 64-bit ELF header never has
  # rather than allocate it
  if (phentsize != 56 || phnum > 1024) {
    stop(path, " has an implausible program header table", call. = FALSE)
  }
  seek(con, phoff, rw = "read")
  ph <- readBin(con, "raw", phnum * phentsize)
  if (phnum == 0 || length(ph) < phnum * phentsize) {
    stop(path, " has no readable program headers", call. = FALSE)
  }
  segs <- lapply(seq_len(phnum), function(i) {
    b <- (i - 1) * phentsize
    list(type = uint(ph[b + 1:4]), offset = uint(ph[b + 9:16]), vaddr = uint(ph[b + 17:24]),
         filesz = uint(ph[b + 33:40]))
  })
  empty <- list(needed = character(), soname = NA_character_, rpath = NA_character_,
                runpath = NA_character_)
  dyn <- Find(function(s) s$type == 2, segs)
  if (is.null(dyn)) {
    return(empty)
  }
  if (dyn$filesz > 1e6) {
    stop(path, " has an implausibly large dynamic section", call. = FALSE)
  }
  seek(con, dyn$offset, rw = "read")
  raw_dyn <- readBin(con, "raw", dyn$filesz)
  n <- length(raw_dyn) %/% 16L
  m <- matrix(as.numeric(as.integer(raw_dyn[seq_len(n * 16L)])), nrow = 16L)
  tags <- colSums(m[1:8, , drop = FALSE] * 256^(0:7))
  vals <- colSums(m[9:16, , drop = FALSE] * 256^(0:7))
  stop_at <- which(tags == 0)
  if (length(stop_at) > 0L) {
    keep <- seq_len(stop_at[[1L]] - 1L)
    tags <- tags[keep]
    vals <- vals[keep]
  }
  strtab_vaddr <- vals[tags == 5][1L]
  if (is.na(strtab_vaddr)) {
    return(empty)
  }
  # DT_STRTAB holds a virtual address; the PT_LOAD segment that covers it maps it
  # to a file offset
  load <- Find(function(s) s$type == 1 && strtab_vaddr >= s$vaddr &&
                 strtab_vaddr < s$vaddr + s$filesz, segs)
  if (is.null(load)) {
    stop(path, ": the dynamic string table is not in a loadable segment", call. = FALSE)
  }
  strtab <- load$offset + (strtab_vaddr - load$vaddr)
  cstring <- function(off) {
    seek(con, strtab + off, rw = "read")
    buf <- raw()
    repeat {
      chunk <- readBin(con, "raw", 256L)
      if (length(chunk) == 0L) break
      nul <- which(chunk == as.raw(0L))
      if (length(nul) > 0L) {
        buf <- c(buf, chunk[seq_len(nul[[1L]] - 1L)])
        break
      }
      buf <- c(buf, chunk)
      if (length(buf) > 65536L) stop(path, " has an implausibly long string", call. = FALSE)
    }
    rawToChar(buf)
  }
  one <- function(tag) {
    v <- vals[tags == tag]
    if (length(v) == 0L) NA_character_ else cstring(v[[1L]])
  }
  list(needed = vapply(vals[tags == 1], cstring, ""), soname = one(14), rpath = one(15),
       runpath = one(29))
}

# The libraries in `dir` (regular files) in an order that loads each one after
# the bundled libraries it needs.
cuplyr_load_order <- function(dir, dyn = NULL) {
  files <- list.files(dir)
  files <- files[!nzchar(cuplyr_readlink(file.path(dir, files)))]
  if (is.null(dyn)) {
    dyn <- stats::setNames(lapply(file.path(dir, files), cuplyr_elf_dynamic), files)
  }
  provides <- c(files, vapply(dyn[files], function(d) d$soname, ""))
  owner <- c(files, files)
  owner <- owner[!is.na(provides)]
  provides <- provides[!is.na(provides)]
  done <- character()
  visit <- function(f) {
    if (f %in% done) return()
    done <<- c(done, f) # marked first: a cycle must not loop
    for (n in dyn[[f]]$needed) {
      dep <- owner[match(n, provides)]
      if (!is.na(dep) && dep != f) visit(dep)
    }
    order <<- c(order, f)
  }
  order <- character()
  for (f in files) visit(f)
  order
}

# --- download and unpack ---------------------------------------------------------

# Why `path` is not the file a lock row describes (NULL when it is).
cuplyr_file_problem <- function(path, size, sha256) {
  if (!file.exists(path)) {
    return("the download produced no file")
  }
  got <- file.size(path)
  if (!identical(as.numeric(got), as.numeric(size))) {
    return(paste0("size is ", got, " bytes, the lock says ", size))
  }
  hash <- cuplyr_sha256(path)
  if (!identical(hash, sha256)) {
    return(paste0("sha256 is ", hash, ", the lock says ", sha256))
  }
  NULL
}

# Download the file of a lock row (three tries, each checked against the lock's
# size and then sha256; a bad file is deleted) to `dest`.
cuplyr_fetch <- function(row, mirror, dest, quiet) {
  url <- if (nzchar(mirror)) paste0(mirror, "/", row$filename) else row$url
  size <- format(structure(as.numeric(row$size), class = "object_size"), units = "auto")
  cuplyr_say(quiet, paste0("Downloading ", row$filename, " (", size, ")"))
  # at least 600 s, and longer for a big file: libcudf is 370 MB, which a 0.5 MB/s
  # link can't fetch in 600 s
  old <- options(timeout = max(600, getOption("timeout"), ceiling(as.numeric(row$size) / 250000)))
  on.exit(options(old), add = TRUE)
  last <- NULL
  for (attempt in 1:3) {
    if (attempt > 1L) Sys.sleep(c(2, 5)[[attempt - 1L]]) # a server or proxy that blipped
    unlink(dest)
    last <- tryCatch({
      cuplyr_download_file(url, dest, quiet = quiet)
      NULL
    }, error = function(e) paste0("the download failed: ", conditionMessage(e)))
    if (is.null(last)) {
      last <- cuplyr_file_problem(dest, row$size, row$sha256)
    }
    if (is.null(last)) {
      return(invisible(dest))
    }
    unlink(dest)
  }
  cuplyr_install_abort(c(
    paste0("could not fetch ", row$filename, " from ", url, " (3 tries)"),
    x = paste0(row$filename, ": ", last)
  ))
}

# Extract the members a lock row lists from the zip at `zip`, flat, into `dest`,
# checking each against its sha256, and keep the licence files under
# `license_dir`. Returns the lock's sha256 of each member, named `<prefix>/<file>`.
cuplyr_unpack <- function(zip, row, dest, prefix, license_dir = NULL, scratch = tempdir()) {
  members <- cuplyr_members(row$members)
  listing <- utils::unzip(zip, list = TRUE)$Name
  absent <- setdiff(members$path, listing)
  if (length(absent) > 0L) {
    cuplyr_install_abort(paste0(row$filename, " has no member ", paste(absent, collapse = ", ")))
  }
  out <- character()
  for (i in seq_len(nrow(members))) {
    path <- members$path[[i]]
    target <- file.path(dest, basename(path))
    if (file.exists(target)) {
      cuplyr_install_abort(paste0("two members would both become ", prefix, "/", basename(path),
                                  " (", path, " in ", row$filename, ")"))
    }
    utils::unzip(zip, files = path, exdir = dest, junkpaths = TRUE)
    if (!file.exists(target)) {
      cuplyr_install_abort(paste0("could not extract ", path, " from ", row$filename))
    }
    got <- cuplyr_sha256(target)
    if (!identical(got, members$sha256[[i]])) {
      cuplyr_install_abort(paste0(path, " from ", row$filename, " has sha256 ", got,
                                  ", the lock says ", members$sha256[[i]]))
    }
    Sys.chmod(target, "755")
    out[[paste0(prefix, "/", basename(path))]] <- members$sha256[[i]]
  }
  if (!is.null(license_dir)) {
    lic <- listing[grepl("^[^/]+\\.dist-info/(licenses/.+|LICEN[CS]E[^/]*)$", listing) &
                     !grepl("/$", listing) & !grepl("(^|/)\\.\\.(/|$)", listing)]
    if (length(lic) > 0L) {
      tmp <- tempfile("licenses-", scratch)
      on.exit(unlink(tmp, recursive = TRUE), add = TRUE)
      utils::unzip(zip, files = lic, exdir = tmp)
      for (f in lic) {
        rel <- sub("^[^/]+\\.dist-info/(licenses/)?", "", f)
        to <- file.path(license_dir, rel)
        dir.create(dirname(to), recursive = TRUE, showWarnings = FALSE)
        file.copy(file.path(tmp, f), to)
      }
    }
  }
  out
}

# The Unix file mode of each entry of a zip, named by entry name, from the central
# directory (NA for an entry not made on Unix). utils::unzip() writes a symlink entry
# as a regular file holding the target, so a symlink can only be seen here.
cuplyr_zip_modes <- function(zip) {
  fail <- function(why) {
    cuplyr_install_abort(paste0("could not read the entries of ", basename(zip), ": ", why))
  }
  con <- file(zip, "rb")
  on.exit(close(con), add = TRUE)
  size <- file.size(zip)
  tail_len <- as.integer(min(size, 65557))
  seek(con, size - tail_len, origin = "start")
  tail <- readBin(con, "raw", tail_len)
  le <- function(bytes, at, n) {
    sum(as.numeric(as.integer(bytes[at + seq_len(n)])) * 256^(seq_len(n) - 1L))
  }
  sig <- as.raw(c(0x50, 0x4b, 0x05, 0x06))
  hits <- which(tail[seq_len(max(length(tail) - 3L, 0L))] == sig[[1L]])
  hits <- hits[vapply(hits, function(i) identical(tail[i + 0:3], sig), NA)]
  if (length(hits) == 0L) fail("no end-of-central-directory record")
  eocd <- hits[[length(hits)]] - 1L
  n <- le(tail, eocd + 10L, 2L)
  cd_size <- le(tail, eocd + 12L, 4L)
  cd_at <- le(tail, eocd + 16L, 4L)
  if (n == 65535 || cd_size == 4294967295 || cd_at == 4294967295) fail("a zip64 archive")
  seek(con, cd_at, origin = "start")
  cd <- readBin(con, "raw", cd_size)
  if (length(cd) != cd_size) fail("the central directory is cut short")
  modes <- rep(NA_real_, n)
  names <- character(n)
  at <- 0
  for (i in seq_len(n)) {
    if (at + 46 > length(cd) || !identical(cd[at + 1:4], as.raw(c(0x50, 0x4b, 0x01, 0x02)))) {
      fail("a bad central directory entry")
    }
    made_by_unix <- as.integer(cd[at + 6L]) == 3L
    name_len <- le(cd, at + 28L, 2L)
    extra_len <- le(cd, at + 30L, 2L)
    comment_len <- le(cd, at + 32L, 2L)
    attrs <- le(cd, at + 38L, 4L)
    names[[i]] <- rawToChar(cd[at + 46L + seq_len(name_len)])
    if (made_by_unix) modes[[i]] <- floor(attrs / 65536)
    at <- at + 46 + name_len + extra_len + comment_len
  }
  stats::setNames(modes, names)
}

# Check the licence file of a binding zip and put it at `to`: a regular, non-empty
# THIRD-PARTY-LICENSES.txt (the notices of what the binding is built from travel with
# it) that is what the row pins when the row lists it. Returns the file's sha256.
cuplyr_unpack_licence <- function(zip, row, to) {
  name <- cuplyr_licence_name
  refuse <- function(why) {
    cuplyr_install_abort(paste0(row$filename, ": its ", name, " ", why, "; the binding is not installed"))
  }
  if (!(name %in% utils::unzip(zip, list = TRUE)$Name)) refuse("is missing")
  mode <- cuplyr_zip_modes(zip)[[name]]
  if (!is.na(mode) && bitwAnd(as.integer(mode), 61440L) == 40960L) refuse("is a symlink")
  tmp <- tempfile("licence-")
  dir.create(tmp)
  on.exit(unlink(tmp, recursive = TRUE), add = TRUE)
  utils::unzip(zip, files = name, exdir = tmp)
  got <- file.path(tmp, name)
  if (nzchar(cuplyr_readlink(got))) refuse("is a symlink")
  if (!file.exists(got)) refuse("could not be extracted")
  if (is.na(file.size(got)) || file.size(got) == 0L) refuse("is empty")
  sha <- cuplyr_sha256(got)
  pinned <- cuplyr_members(row$members)
  pinned <- pinned$sha256[pinned$path == name]
  if (length(pinned) > 0L && !identical(pinned[[1L]], sha)) {
    refuse(paste0("has sha256 ", sha, ", the lock says ", pinned[[1L]]))
  }
  if (!file.copy(got, to)) refuse("could not be copied into the install")
  Sys.chmod(to, "644")
  sha
}

# --- patchelf, links, validation ---------------------------------------------------

cuplyr_patchelf <- function(patchelf, file) {
  out <- suppressWarnings(system2(
    patchelf, c("--force-rpath", "--set-rpath", shQuote("$ORIGIN"), shQuote(file)),
    stdout = TRUE, stderr = TRUE
  ))
  status <- attr(out, "status")
  if (!is.null(status) && status != 0L) {
    cuplyr_install_abort(c(paste0("patchelf failed on ", basename(file)),
                           x = paste(out, collapse = "\n")))
  }
  invisible(file)
}

# A link `<SONAME>` -> file for every library whose SONAME is not its file name.
cuplyr_soname_links <- function(dir, dyn) {
  for (f in names(dyn)) {
    soname <- dyn[[f]]$soname
    if (is.na(soname) || identical(soname, f)) next
    # the SONAME comes from the file: it must be a plain file name, not a path
    if (!nzchar(soname) || grepl("/", soname, fixed = TRUE) || soname %in% c(".", "..")) {
      cuplyr_install_abort(paste0(f, " has SONAME '", soname, "', which is not a plain file name"))
    }
    link <- file.path(dir, soname)
    if (file.exists(link) || nzchar(cuplyr_readlink(link))) {
      cuplyr_install_abort(paste0(f, " has SONAME ", soname, ", which is also the name of another file"))
    }
    if (!file.symlink(f, link)) {
      cuplyr_install_abort(paste0("could not link ", soname, " to ", f))
    }
  }
  invisible()
}

# The notices a binding zip carries, installed beside the binding.
cuplyr_licence_name <- "THIRD-PARTY-LICENSES.txt"

# Names that are never bundled: the driver and cuFile (the CUDA runtime,
# libcudart.so.13, is: the binding links it).
cuplyr_never_bundled <- "^(libcuda\\.so|libcufile)"

# Refuse such a name among the files and links of `dir`: a SONAME link can give
# a library one that its file name doesn't have.
cuplyr_refuse_never_bundled <- function(dir) {
  refused <- list.files(dir)
  refused <- refused[grepl(cuplyr_never_bundled, refused)]
  if (length(refused) > 0L) {
    cuplyr_install_abort(paste0(
      "the runtime would hold ", paste(refused, collapse = ", "),
      "; the driver and cuFile are never bundled"
    ))
  }
  invisible()
}

# Every library must have exactly RPATH $ORIGIN and no RUNPATH, and need only
# libraries in `available` (the directory's files and links) or on `allow`.
cuplyr_validate_libs <- function(dyn, available, allow) {
  for (f in names(dyn)) {
    d <- dyn[[f]]
    if (!identical(d$rpath, "$ORIGIN") || !is.na(d$runpath)) {
      cuplyr_install_abort(paste0(
        f, " has RPATH '", if (is.na(d$rpath)) "<none>" else d$rpath, "' and RUNPATH '",
        if (is.na(d$runpath)) "<none>" else d$runpath,
        "' after patchelf; expected RPATH $ORIGIN and no RUNPATH"
      ))
    }
    missing <- setdiff(d$needed, c(available, allow))
    if (length(missing) > 0L) {
      cuplyr_install_abort(paste0(
        f, " needs ", paste(missing, collapse = ", "),
        ", which is neither bundled nor an allowed system library"
      ))
    }
  }
  invisible()
}

# What to do with the result of a child test-load. "ok", or "driver" when the
# only trouble is the missing NVIDIA driver (one warning per install); anything
# else is an error.
cuplyr_check_load <- function(res, what, state, lock) {
  if (isTRUE(res$ok)) {
    return("ok")
  }
  message <- paste(res$message, collapse = "\n")
  if (grepl("libcuda.so.1", message, fixed = TRUE)) {
    if (!isTRUE(state$warned)) {
      state$warned <- TRUE
      rlang::warn(c(
        paste0("The test-load of ", what, " failed because libcuda.so.1 (the NVIDIA driver) ",
               "is not available here, so it was not checked."),
        i = paste0("The install continues. The GPU needs an NVIDIA driver",
                   if (!is.na(lock$min_driver)) paste0(" of version ", lock$min_driver, " or newer"),
                   ".")
      ), class = "cuplyr_install_warning")
    }
    return("driver")
  }
  if (grepl("libR.so", message, fixed = TRUE)) {
    why <- cuplyr_libr_explanation()
    cuplyr_install_abort(c(paste0("the test-load of ", what, " failed:"), x = message,
                           x = why[[1L]], why[-1L]))
  }
  cuplyr_install_abort(c(paste0("the test-load of ", what, " failed:"), x = message))
}

# --- inventory and moving into place -----------------------------------------------

# inventory.tsv: every file under `dir` with its size, its sha256 as installed, the
# lock's sha256 (patchelf changes a library, so the two differ) and, for a symlink,
# its target. A link's sha256 is its target's when that is listed too and empty
# otherwise: the runtime's libraries are not hashed again for the binding's links.
cuplyr_write_inventory <- function(dir, lock_hashes, link_override = NULL) {
  files <- list.files(dir, recursive = TRUE, all.files = TRUE, no.. = TRUE)
  files <- sort(setdiff(files, c("inventory.tsv", "COMPLETE")), method = "radix")
  full <- file.path(dir, files)
  link <- cuplyr_readlink(full)
  if (!is.null(link_override)) {
    hit <- match(names(link_override), files)
    link[hit[!is.na(hit)]] <- link_override[!is.na(hit)]
  }
  is_link <- nzchar(link)
  sha <- character(length(files))
  sha[!is_link] <- cuplyr_sha256(full[!is_link])
  sha[is_link] <- sha[match(file.path(dirname(files[is_link]), link[is_link]), files)]
  sha[is.na(sha)] <- ""
  lock_sha <- unname(lock_hashes[files])
  lock_sha[is.na(lock_sha)] <- ""
  inv <- data.frame(file = files, size = sprintf("%.0f", file.size(full)),
                    sha256 = sha, lock_sha256 = lock_sha, link = link,
                    stringsAsFactors = FALSE)
  utils::write.table(inv, file.path(dir, "inventory.tsv"), sep = "\t", quote = FALSE,
                     row.names = FALSE)
  invisible(inv)
}

# Rename the finished `work` directory to `final`. A directory already at `final`
# (incomplete, or a complete one being reinstalled) is moved to trash first and
# deleted once the new one is in place.
cuplyr_move_into_place <- function(work, final, root) {
  dir.create(dirname(final), recursive = TRUE, showWarnings = FALSE)
  old <- NULL
  # The two renames are one step: an interrupt between them would leave the old
  # install in the trash and nothing in place.
  suspendInterrupts({
    if (dir.exists(final)) {
      old <- file.path(root, cuplyr_scratch_name("trash"))
      if (!file.rename(final, old)) {
        cuplyr_install_abort(paste0("could not move the old ", final, " out of the way"))
      }
    }
    if (!file.rename(work, final)) {
      if (!is.null(old)) file.rename(old, final)
      cuplyr_install_abort(paste0("could not move the new install to ", final))
    }
  })
  if (!is.null(old)) unlink(old, recursive = TRUE)
  invisible(final)
}

# `to` relative to the directory `from` (both without symlinks or `..`).
cuplyr_relative_path <- function(from, to) {
  a <- strsplit(from, "/", fixed = TRUE)[[1L]]
  b <- strsplit(to, "/", fixed = TRUE)[[1L]]
  common <- 0L
  while (common < min(length(a), length(b)) && a[[common + 1L]] == b[[common + 1L]]) {
    common <- common + 1L
  }
  paste(c(rep("..", length(a) - common), b[seq_len(length(b) - common) + common]), collapse = "/")
}

# --- the install lock ----------------------------------------------------------------

cuplyr_pid_alive <- function(pid) {
  if (is.na(pid)) {
    return(TRUE)
  }
  if (dir.exists("/proc/self")) {
    return(dir.exists(file.path("/proc", pid)))
  }
  isTRUE(tools::pskill(pid, 0L))
}

# The owner file of a lock directory: list(pid, host, token), or NULL when there
# is none (or it can't be read). `token` is NA in a lock written by hand.
cuplyr_lock_owner <- function(lock) {
  path <- file.path(lock, "owner")
  # the file can vanish between the two calls (a lock being released or moved)
  d <- if (file.exists(path)) tryCatch(suppressWarnings(read.dcf(path)), error = function(e) NULL) else NULL
  if (is.null(d) || nrow(d) == 0L || !all(c("PID", "Host") %in% colnames(d))) {
    return(NULL)
  }
  list(pid = suppressWarnings(as.integer(d[1L, "PID"])), host = unname(d[1L, "Host"]),
       token = if ("Token" %in% colnames(d)) unname(d[1L, "Token"]) else NA_character_)
}

# A call's claim on the lock: the lock it takes carries this token, so that
# releasing it can't remove a lock the call never took, even one of this process.
cuplyr_lock_token <- function() {
  basename(tempfile(""))
}

# `expr` with its warnings caught: list(value, why), `why` the text of the last
# warning ("cannot create dir '...', reason 'Permission denied'"), else NA.
cuplyr_with_why <- function(expr) {
  why <- NA_character_
  value <- withCallingHandlers(expr, warning = function(w) {
    why <<- conditionMessage(w)
    invokeRestart("muffleWarning")
  })
  list(value = value, why = why)
}

cuplyr_reason <- function(why) {
  if (is.na(why)) "" else paste0(": ", sub(".*reason '(.*)'.*", "\\1", why))
}

cuplyr_cannot_write <- function(path, what, why) {
  cuplyr_install_abort(c(
    paste0("cuplyr cannot ", what, " ", path, cuplyr_reason(why)),
    i = "Is the cache directory writable? CUPLYR_CACHE_DIR sets where it is."
  ))
}

# Make `lock` with an owner file naming this process and `token`, or return FALSE when
# there is one already. It is built complete under a scratch name and renamed into
# place: rename(2) won't replace a directory that isn't empty, so one of several
# callers wins and no one ever sees a lock without its owner.
cuplyr_lock_claim <- function(root, lock, token) {
  tmp <- file.path(root, cuplyr_scratch_name("lock"))
  on.exit(unlink(tmp, recursive = TRUE), add = TRUE) # gone after a rename: a no-op then
  made <- cuplyr_with_why(dir.create(tmp))
  if (!made$value) {
    cuplyr_cannot_write(root, "create the install lock in", made$why)
  }
  owner <- c(paste0("PID: ", Sys.getpid()), paste0("Host: ", Sys.info()[["nodename"]]),
             paste0("Token: ", token))
  wrote <- tryCatch({
    writeLines(owner, file.path(tmp, "owner"))
    TRUE
  }, error = function(e) conditionMessage(e), warning = function(w) conditionMessage(w))
  if (!isTRUE(wrote)) {
    cuplyr_cannot_write(file.path(tmp, "owner"), "write", wrote)
  }
  cuplyr_with_why(file.rename(tmp, lock))$value
}

# Release the lock if this call's claim (`token`) took it; otherwise a no-op.
cuplyr_lock_release <- function(root, token) {
  lock <- file.path(root, "install.lock")
  if (identical(cuplyr_lock_owner(lock)$token, token)) {
    unlink(lock, recursive = TRUE)
  }
  invisible()
}

# Move away the lock `owner` left, whose process is gone. TRUE when this call moved it,
# FALSE when it is no longer there (another waiter moved it), an error when it is
# still there and this process can't move it.
cuplyr_lock_break <- function(root, lock, owner) {
  gone <- file.path(root, cuplyr_scratch_name("trash"))
  moved <- cuplyr_with_why(file.rename(lock, gone))
  if (moved$value) {
    # Two waiters can both judge the same dead owner stale, and the slower one's
    # rename then moves the faster one's new lock: put back what isn't the dead
    # owner's. (If a third claim got in meanwhile, the put-back fails and two
    # installs run; the window is the time between two renames.)
    if (identical(cuplyr_lock_owner(gone), owner)) {
      unlink(gone, recursive = TRUE)
    } else {
      cuplyr_with_why(file.rename(gone, lock))
    }
    return(TRUE)
  }
  if (!identical(cuplyr_lock_owner(lock), owner)) {
    return(FALSE) # another waiter moved the dead lock; a new holder, if any, is waited for
  }
  cuplyr_install_abort(c(
    paste0(lock, " was left by PID ", owner$pid, " on ", owner$host,
           ", which is no longer running, and cuplyr can't remove it", cuplyr_reason(moved$why)),
    i = paste0("Delete ", lock, ", or make ", root, " writable.")
  ))
}

# Take `<root>/install.lock` for the claim `token`; cuplyr_lock_release(root, token)
# gives it back, and is safe to register before this is called. A lock of this host
# whose process is gone is broken; any other (a live process, another host, no
# readable owner) is waited for, up to cuplyr_opt("install_lock_timeout") seconds.
# A cache that can't be written is an error at once.
cuplyr_lock_acquire <- function(root, token, quiet = FALSE) {
  if (!dir.exists(root)) {
    made <- cuplyr_with_why(dir.create(root, recursive = TRUE))
    if (!dir.exists(root)) {
      cuplyr_cannot_write(root, "create the cache directory", made$why)
    }
  }
  lock <- file.path(root, "install.lock")
  host <- Sys.info()[["nodename"]]
  timeout <- cuplyr_opt("install_lock_timeout")
  start <- Sys.time()
  told <- FALSE
  # Every pass takes the lock, breaks a stale one, stops with an error, or sleeps and
  # checks the timeout, so the loop can't spin.
  repeat {
    if (!file.exists(lock) && cuplyr_lock_claim(root, lock, token)) {
      break
    }
    owner <- cuplyr_lock_owner(lock)
    stale <- !is.null(owner) && identical(owner$host, host) && !cuplyr_pid_alive(owner$pid)
    if (stale && cuplyr_lock_break(root, lock, owner)) {
      next
    }
    if (as.numeric(difftime(Sys.time(), start, units = "secs")) >= timeout) {
      who <- if (is.null(owner)) "an unknown process: it has no readable owner file" else
        paste0("PID ", owner$pid, " on ", owner$host)
      cuplyr_install_abort(c(
        paste0("another cuplyr install holds ", lock, " (", who, "); gave up after ", timeout, " s"),
        i = "If no cuplyr install is running, delete the directory."
      ))
    }
    if (!told && dir.exists(lock)) {
      cuplyr_say(quiet, "Waiting for another cuplyr install to finish")
      told <- TRUE
    }
    Sys.sleep(0.2)
  }
  invisible()
}

# Remove the scratch directories killed installs left in the cache root; the caller
# holds the install lock. A claim on the lock is made without holding it, so a young
# one may be another process's in flight and is left alone. Returns the paths it
# removed; one it couldn't delete is warned about instead.
cuplyr_remove_leftovers <- function(root) {
  left <- list.files(root, pattern = cuplyr_scratch_pattern, all.files = TRUE, full.names = TRUE)
  age <- as.numeric(difftime(Sys.time(), file.mtime(left), units = "secs"))
  young <- grepl("^\\.cuplyr-lock-", basename(left)) & !is.na(age) & age < 60
  left <- left[!young]
  unlink(left, recursive = TRUE)
  kept <- file.exists(left)
  if (any(kept)) {
    rlang::warn(paste0("could not remove ", paste(left[kept], collapse = ", "),
                       "; the next install or cuplyr_cache_clean() tries again"))
  }
  invisible(left[!kept])
}

# --- preflight --------------------------------------------------------------------------

# The way out of a platform the managed runtime doesn't cover (not x86_64, an old
# glibc): a source build needs neither.
cuplyr_source_build_hint <- function() {
  paste0("To build the binding against your own RAPIDS instead, use ",
         "cuplyr_install(source = TRUE, prefix = ...).")
}

# The lines of `ldconfig -p` (the dynamic linker's cache): character() when ldconfig
# is missing or fails. A seam.
cuplyr_ldconfig_libs <- function() {
  exe <- Sys.which("ldconfig")
  if (!nzchar(exe)) {
    exe <- Sys.glob(c("/sbin/ldconfig", "/usr/sbin/ldconfig"))[1L]
  }
  if (is.na(exe) || !nzchar(exe)) {
    return(character())
  }
  out <- tryCatch(suppressWarnings(system2(exe, "-p", stdout = TRUE, stderr = FALSE)),
                  error = function(e) character())
  if (!is.null(attr(out, "status"))) character() else as.character(out)
}

# Does this R have a shared library, libR.so, which the prebuilt binding links to?
# An R built without --enable-R-shlib has none. The evidence, in order: a file named
# libR.so mapped into this process (R's executable is linked to it on every R built
# with the option, wherever the file lives); R.home("lib"); a directory of
# LD_LIBRARY_PATH; ldconfig's cache. No maps (unreadable) is no evidence: TRUE. The
# later arguments are promises, so ldconfig runs only when the rest found nothing.
cuplyr_r_shared_library <- function(maps = cuplyr_mapped_files(), lib_dir = R.home("lib"),
                                    ld_library_path = Sys.getenv("LD_LIBRARY_PATH"),
                                    ldconfig = cuplyr_ldconfig_libs()) {
  if (any(basename(maps) == "libR.so")) {
    return(TRUE)
  }
  if (file.exists(file.path(lib_dir, "libR.so"))) {
    return(TRUE)
  }
  dirs <- strsplit(ld_library_path, ":", fixed = TRUE)[[1L]]
  dirs <- dirs[nzchar(dirs)]
  if (any(file.exists(file.path(dirs, "libR.so")))) {
    return(TRUE)
  }
  if (any(grepl("^\\s*libR\\.so[ \t]", ldconfig))) {
    return(TRUE)
  }
  length(maps) == 0L
}

# The explanation of a libR.so failure, for the preflight, the install's test-load and
# the loader: c(the cause, i = the way out). `source` is where the binding that links
# libR.so came from (the loader's res$source): "source", "CUPLYR_BINDING" or "package"
# say what to do with that one; anything else is the prebuilt binding cuplyr_install()
# downloads. A source build does not need libR.so.
cuplyr_libr_explanation <- function(source = NA_character_) {
  source <- if (length(source) == 1L && !is.na(source)) source else "managed"
  no_libr <- paste0("this R has no shared library libR.so: it was built without R's configure ",
                    "option --enable-R-shlib, and ")
  or_shlib <- "or use an R built with --enable-R-shlib, as the distributions', Posit's and conda-forge's builds are."
  switch(
    source,
    source = c(
      paste0(no_libr, "the binding, a source build, links to libR.so."),
      i = paste0("Rebuild it on this R with cuplyr_install(source = TRUE, reinstall = TRUE), ",
                 "which does not need libR.so, ", or_shlib)),
    CUPLYR_BINDING = c(
      paste0(no_libr, "the binding named by CUPLYR_BINDING links to libR.so."),
      i = paste0("Unset CUPLYR_BINDING and build the binding on this R with ",
                 "cuplyr_install(source = TRUE, prefix = ...), which does not need libR.so, ",
                 "or point CUPLYR_BINDING at a cuplyr.so that does not link it, ", or_shlib)),
    package = c(
      paste0(no_libr, "the binding that comes with the installed cuplyr package links to libR.so."),
      i = paste0("That binding is used before a source build, so cuplyr_install(source = TRUE) ",
                 "would not replace it: install a cuplyr that carries no binding of its own or one ",
                 "built for this R, ", or_shlib)),
    c(paste0(no_libr, "the prebuilt binding links to libR.so."),
      i = paste0("Build one against your own RAPIDS with cuplyr_install(source = TRUE, prefix = ...), ",
                 "which does not need libR.so, ", or_shlib))
  )
}

# The checks that need nothing from the lockfiles: Linux, x86_64, glibc, libR.so.
cuplyr_preflight_platform <- function() {
  p <- cuplyr_platform()
  if (!identical(p$os, "Linux")) {
    cuplyr_install_abort(paste0("cuplyr_install() supports Linux only; this is ", p$os, "."))
  }
  if (!p$arch %in% c("x86_64", "amd64")) {
    cuplyr_install_abort(c(
      paste0("cuplyr_install() downloads x86_64 runtimes only; this machine is ", p$arch, "."),
      i = cuplyr_source_build_hint()
    ))
  }
  if (is.na(p$glibc)) {
    cuplyr_install_abort("cuplyr_install() needs glibc; this system doesn't use it.")
  }
  if (!cuplyr_r_shared_library()) {
    cuplyr_install_abort(cuplyr_libr_explanation())
  }
  p
}

cuplyr_install_preflight <- function(p, lock, row, mirror, minor) {
  if (utils::compareVersion(p$glibc, lock$min_glibc) < 0L) {
    cuplyr_install_abort(c(
      paste0("glibc ", p$glibc, " is older than the ", lock$min_glibc, " the runtime needs."),
      i = cuplyr_source_build_hint()
    ))
  }
  if (is.null(lock$rows)) {
    cuplyr_install_abort(paste0("the package has no runtime lock for ", lock$platform, "."))
  }
  if (is.null(row)) {
    cuplyr_install_abort(c(
      paste0("no prebuilt cuplyr binding is published for R ", minor,
             " and this version of cuplyr."),
      i = paste0("Install a cuplyr release that has one, or build the binding against your own ",
                 "RAPIDS: cuplyr_install(source = TRUE, prefix = ...).")
    ))
  }
  if (nzchar(mirror) && !cuplyr_url_ok(mirror)) {
    cuplyr_install_abort(paste0("the mirror must start with https:// or file://, not ", mirror))
  }
  urls <- c(lock$rows$url, row$url)
  bad <- urls[!cuplyr_url_ok(urls)]
  if (length(bad) > 0L) {
    cuplyr_install_abort(paste0("the lock has URLs that are neither https:// nor file://: ",
                                paste(bad, collapse = ", ")))
  }
  rows <- rbind(lock$runtime_rows[c("package", "filename", "size", "sha256", "members")],
                data.frame(package = "binding", filename = row$filename, size = row$size,
                           sha256 = row$sha256, members = row$members, stringsAsFactors = FALSE))
  for (i in seq_len(nrow(rows))) {
    members <- strsplit(rows$members[[i]], ",", fixed = TRUE)[[1L]]
    ok <- grepl("^[0-9]+$", rows$size[[i]]) && grepl("^[0-9a-f]{64}$", rows$sha256[[i]]) &&
      length(members) > 0L && all(grepl("^[^=]+=[0-9a-f]{64}$", members))
    if (!ok) {
      cuplyr_install_abort(paste0("the lock row for ", rows$package[[i]], " (", rows$filename[[i]],
                                  ") is malformed"))
    }
    names <- basename(sub("=[^=]*$", "", members))
    refused <- names[grepl(cuplyr_never_bundled, names)]
    if (length(refused) > 0L) {
      cuplyr_install_abort(paste0(
        "the lock lists ", paste(refused, collapse = ", "), " (", rows$filename[[i]], "); ",
        "the driver and cuFile are never bundled"
      ))
    }
  }
  if (!any(lock$runtime_rows$role == "tool" & lock$runtime_rows$package == "patchelf")) {
    cuplyr_install_abort("the lock has no patchelf row (role tool, package patchelf)")
  }
  invisible()
}

# --- the install ------------------------------------------------------------------------

cuplyr_install_runtime <- function(lock, root, staging, mirror, reinstall, quiet, state) {
  final <- cuplyr_runtime_dir(root, lock)
  if (!reinstall && cuplyr_is_complete(final)) {
    cuplyr_say(quiet, "The runtime is already installed")
    return(invisible(final))
  }
  work <- file.path(staging, "runtime")
  dl <- file.path(staging, "dl")
  lib <- file.path(work, "lib")
  tools <- file.path(work, "tools")
  for (d in c(lib, tools, dl)) dir.create(d, recursive = TRUE)
  lock_hashes <- character()
  rows <- lock$runtime_rows
  for (i in seq_len(nrow(rows))) {
    row <- rows[i, , drop = FALSE]
    whl <- file.path(dl, row$filename)
    cuplyr_fetch(row, mirror, whl, quiet)
    is_tool <- identical(row$role, "tool")
    got <- cuplyr_unpack(whl, row, dest = if (is_tool) tools else lib,
                         prefix = if (is_tool) "tools" else "lib",
                         license_dir = file.path(work, "licenses", row$package), scratch = dl)
    lock_hashes <- c(lock_hashes, got)
    unlink(whl)
  }
  cuplyr_say(quiet, "Relinking and checking the libraries")
  files <- list.files(lib)
  patchelf <- file.path(tools, "patchelf")
  for (f in files) cuplyr_patchelf(patchelf, file.path(lib, f))
  dyn <- stats::setNames(lapply(file.path(lib, files), cuplyr_elf_dynamic), files)
  cuplyr_soname_links(lib, dyn)
  cuplyr_refuse_never_bundled(lib)
  cuplyr_validate_libs(dyn, list.files(lib), cuplyr_system_allowlist)
  cuplyr_say(quiet, "Test-loading the libraries in a child R process")
  order <- cuplyr_load_order(lib, dyn)
  res <- cuplyr_child_load(libs = file.path(lib, order))
  cuplyr_check_load(res, "the runtime libraries", state, lock)
  cuplyr_write_inventory(work, lock_hashes)
  writeLines(paste("cuplyr runtime", lock$runtime_id), file.path(work, "COMPLETE"))
  cuplyr_move_into_place(work, final, root)
  cuplyr_say(quiet, paste0("Installed the runtime in ", final))
  invisible(final)
}

# Test-load the binding `so` after `libs` in a child R process and stop when it fails
# or registers other routines than this package expects. `what` names the binding.
cuplyr_test_binding <- function(libs, so, what, state, lock) {
  res <- cuplyr_child_load(libs, binding = so)
  if (!identical(cuplyr_check_load(res, "the binding", state, lock), "ok")) {
    return(invisible())
  }
  routines <- stats::setNames(lapply(res$routines$nargs, function(n) list(numParameters = n)),
                              res$routines$name)
  differences <- cuplyr_binding_differences(routines, cuplyr_read_manifest())
  if (length(differences) > 0L) {
    cuplyr_install_abort(c(paste(what, "does not match this version of cuplyr:"),
                           x = paste(differences, collapse = "; ")))
  }
  invisible()
}

cuplyr_install_binding <- function(lock, row, root, staging, mirror, reinstall, quiet, state,
                                   minor) {
  runtime <- cuplyr_runtime_dir(root, lock)
  final <- cuplyr_binding_dir(root, lock, row, minor)
  if (!reinstall && cuplyr_is_complete(final)) {
    cuplyr_say(quiet, "The binding is already installed")
    return(invisible(final))
  }
  work <- file.path(staging, "binding")
  dl <- file.path(staging, "dl")
  lib <- file.path(work, "lib")
  for (d in c(lib, dl)) dir.create(d, recursive = TRUE, showWarnings = FALSE)
  zip <- file.path(dl, row$filename)
  cuplyr_fetch(row, mirror, zip, quiet)
  # the licence file is required whatever the row lists; it goes beside lib/, not into it
  licence_sha <- cuplyr_unpack_licence(zip, row, file.path(work, cuplyr_licence_name))
  lib_row <- row
  lib_members <- cuplyr_members(row$members)
  lib_row$members <- paste(paste0(lib_members$path, "=", lib_members$sha256)[lib_members$path != cuplyr_licence_name],
                           collapse = ",")
  lock_hashes <- cuplyr_unpack(zip, lib_row, dest = lib, prefix = "lib", scratch = dl)
  lock_hashes[[cuplyr_licence_name]] <- licence_sha
  unlink(zip)
  so <- file.path(lib, "cuplyr.so")
  if (!file.exists(so)) {
    cuplyr_install_abort(paste0(row$filename, " does not hold a cuplyr.so"))
  }
  cuplyr_say(quiet, "Relinking and checking the binding")
  cuplyr_patchelf(file.path(runtime, "tools", "patchelf"), so)
  # The runtime's libraries, linked next to the binding so that its $ORIGIN finds
  # them. Absolute while it is tested here; relative (to where it ends up) after.
  rlib <- file.path(runtime, "lib")
  entries <- list.files(rlib)
  if (!all(file.symlink(file.path(rlib, entries), file.path(lib, entries)))) {
    cuplyr_install_abort(paste0("could not link the runtime's libraries next to the binding in ", lib))
  }
  dyn <- list("cuplyr.so" = cuplyr_elf_dynamic(so))
  cuplyr_validate_libs(dyn, c("cuplyr.so", entries), c(cuplyr_system_allowlist, "libR.so"))
  cuplyr_say(quiet, "Test-loading the binding in a child R process")
  cuplyr_test_binding(file.path(rlib, cuplyr_load_order(rlib)), so, "the downloaded binding", state, lock)
  final_lib <- file.path(final, "lib")
  rel <- vapply(entries, function(e) {
    cuplyr_relative_path(final_lib, file.path(rlib, e))
  }, "")
  cuplyr_write_inventory(work, lock_hashes, link_override = stats::setNames(rel, file.path("lib", entries)))
  for (e in entries) {
    unlink(file.path(lib, e))
    if (!file.symlink(rel[[e]], file.path(lib, e))) {
      cuplyr_install_abort(paste0("could not link ", e, " next to the binding"))
    }
  }
  writeLines(paste("cuplyr binding", row$sha256), file.path(work, "COMPLETE"))
  cuplyr_move_into_place(work, final, root)
  cuplyr_say(quiet, paste0("Installed the binding in ", final))
  invisible(final)
}

#' Install the GPU runtime and binding
#'
#' `cuplyr_install()` downloads the RAPIDS and CUDA libraries cuplyr runs on
#' (the PyPI wheels pinned in the package's lockfiles) and a prebuilt binding
#' for your R version, checks every file against the pinned size and sha256,
#' relinks the libraries so they find each other, and test-loads them in a
#' separate R process. It needs Linux on x86_64 with glibc 2.28 or newer and an
#' R built with `--enable-R-shlib` (one that has a shared library, `libR.so`,
#' which the binding links to; it stops before the download on another R, and
#' `source = TRUE` is the way out); the GPU itself needs an NVIDIA driver, which
#' is never downloaded.
#'
#' Before it downloads anything it looks for the driver (in
#' `/proc/driver/nvidia/version`, or `nvidia-smi` where that file doesn't exist,
#' as on WSL2). With none, or one older than the runtime needs, it gives one
#' warning (class `cuplyr_install_warning`) and goes on, so that an image can be
#' built on a machine without a GPU; the GPU can't be used until the driver is
#' fixed. It also stops, before downloading, when files in the cache directory
#' can't be executed (a filesystem mounted `noexec`, as `/tmp` sometimes is):
#' set `CUPLYR_CACHE_DIR` to a directory on one that allows it.
#'
#' With `source = TRUE` it builds the binding on this machine instead, against
#' a RAPIDS you already have (see the section on source builds).
#'
#' @section Nothing downloads except on this explicit call:
#' The download happens only when you call `cuplyr_install()`. Nothing is
#' downloaded when cuplyr is loaded, on first use, when the package is
#' installed, or by `R CMD check`, and the examples are not run. Calling the
#' function is the consent: it asks for no confirmation before it downloads.
#' (On R 4.3 and 4.4 it needs the digest package to hash files, and an
#' interactive session is offered to install it first.) A source build
#' downloads nothing at all.
#'
#' @section Where the files go:
#' The files go under the directory named by the environment variable
#' `CUPLYR_CACHE_DIR`, or when that is unset `tools::R_user_dir("cuplyr",
#' "cache")`. The runtime (about 650 MB unpacked) lives in
#' `runtime-v1/<platform>/<id>/`, where the id changes when the pinned
#' libraries do, and the binding in `bindings-v1/`, one per R version and
#' runtime. An install is complete only once it has passed every check and been
#' renamed into place, so an interrupted one leaves nothing that counts as
#' installed. Two installs at once wait for each other (up to
#' `cuplyr.install_lock_timeout` seconds, 3600 by default; see
#' [cuplyr-options]).
#'
#' @section Licences of the download:
#' The download includes RAPIDS and NVIDIA software, the CUDA runtime among it,
#' which stay under their own licences. The licence files of the wheels are in
#' `licenses/` in the runtime directory of the cache, and the binding's own
#' notices (cuplyr's licence and the licences of what it is compiled against)
#' are in `THIRD-PARTY-LICENSES.txt` in the binding's directory of the cache,
#' beside its `lib/`. The NVIDIA driver is never downloaded.
#'
#' @section Mirrors:
#' Set `CUPLYR_BACKEND_MIRROR` (or pass `mirror`) to a `https://` or `file://`
#' location to fetch every file from `<mirror>/<file name>` instead of PyPI and
#' the project's release page. The same size and sha256 checks apply, so a
#' mirror cannot change what is installed. Plain `http://` is refused.
#'
#' @section Building the binding from source:
#' `cuplyr_install(source = TRUE, prefix = )` compiles the binding from the
#' C++ sources that ship with the package against the RAPIDS headers and
#' libraries in `prefix`: a conda or pixi environment with libcudf, librmm and
#' the CUDA compiler and headers, or any prefix laid out like one. `prefix`
#' defaults to the active conda environment (`CONDA_PREFIX`). It needs a C++
#' compiler, `make` and Linux (any CPU, any glibc); it needs no published
#' binding and no runtime lock row, so it is the way out for an R version or
#' platform that has no prebuilt binding. The compile takes several minutes.
#' The CUDA compiler and headers come, as the build's `configure` picks them,
#' from `CUDA_HOME` when it is set to a directory (a toolkit with `bin/nvcc`
#' and `include/cuda.h`); when `CUDA_HOME` is not set, from the prefix (conda
#' packages `cuda-nvcc` and `cuda-cudart-dev`); otherwise from a system toolkit
#' such as `/usr/local/cuda`. A `CUDA_HOME` that is set, even to a directory
#' that doesn't exist, hides the prefix's toolkit. The call checks that they
#' exist before compiling.
#'
#' A source build needs RAPIDS libcudf 26.02 or newer in `prefix` and a
#' toolkit of CUDA 12.2 or newer (cuplyr is tested with RAPIDS 26.10). The call
#' reads the version of the libcudf in `prefix` and stops before compiling when
#' it is older than the build accepts.
#'
#' A libcudf installed with pip (a `libcudf` directory in a Python
#' `site-packages`, or a virtual environment holding one) is not a source-build
#' prefix: the NVIDIA libraries it needs (libnvcomp, libnvrtc, libnvJitLink) are
#' in other wheels, on no library search path outside Python, so the built
#' binding could not load. The call refuses it and names the two ways out:
#' `cuplyr_install()` (the downloaded runtime, built from the same wheels), or a
#' conda environment with libcudf. The path of `prefix` may hold only letters,
#' digits and `. _ / + - @ ~` (and non-ASCII letters): the build writes it into
#' its makefile, and the call stops before building for any other character.
#'
#' The build is made in a scratch directory in the cache and its log is kept
#' in the result; when it fails the error shows the end of the log and where
#' the whole log was saved (`source-build-failed.log` in the cache directory,
#' replaced by the next failure and removed by a successful build or
#' `cuplyr_cache_clean(all = TRUE)`), and nothing is installed. The finished binding is
#' test-loaded in a separate R process and checked against the routines this
#' version of cuplyr expects, like a downloaded one, and goes to
#' `source-builds-v1/<platform>/r-<R version>/<source id>/` in the cache.
#' cuplyr loads it when the package carries no binding of its own and
#' `CUPLYR_BINDING` is unset, before the managed runtime
#' ([cuplyr_backend_info()]`$binding_source` is `"source"`). It links to the
#' libraries in `prefix`, which must stay where they are. There is one build per
#' R version and version of the sources: building against another `prefix`
#' replaces it, and calling again with the same `prefix` builds nothing unless
#' `reinstall = TRUE`. Upgrading cuplyr needs a new build;
#' [cuplyr_cache_clean()] removes builds no installed cuplyr uses.
#'
#' @param mirror Where to download from instead of the URLs in the lockfiles:
#'   a `https://` or `file://` location holding the files by name. The default
#'   is the environment variable `CUPLYR_BACKEND_MIRROR`; empty means the
#'   lockfiles' URLs. Ignored when `source = TRUE`.
#' @param reinstall Download and install again even if this version is
#'   already installed (with `source = TRUE`: build again). The old install
#'   stays in place until the new one has passed every check.
#' @param quiet Don't report progress.
#' @param source Build the binding from source against a RAPIDS in `prefix`
#'   instead of downloading one. `FALSE` by default.
#' @param prefix With `source = TRUE`, the directory holding the RAPIDS
#'   headers and libraries to build against (it must have
#'   `include/cudf/types.hpp`, and libcudf 26.02 or newer). `NULL` means the
#'   active conda environment, the environment variable `CONDA_PREFIX`. An
#'   error without `source = TRUE`.
#'   A libcudf installed with pip is not a source-build prefix (use
#'   `cuplyr_install()` or a conda environment), and the path may hold only
#'   letters, digits and `. _ / + - @ ~`.
#'
#' @return `cuplyr_backend_info()`, invisibly. Errors have class
#'   `cuplyr_install_error`.
#' @seealso [cuplyr_backend_info()], [cuplyr_runtime_audit()],
#'   [cuplyr_cache_clean()]
#' @examples
#' \dontrun{
#' cuplyr_install()
#'
#' # from a local mirror, into a chosen cache
#' Sys.setenv(CUPLYR_CACHE_DIR = "/data/cuplyr-cache")
#' cuplyr_install(mirror = "file:///data/wheels")
#'
#' # build the binding against a RAPIDS environment you already have
#' cuplyr_install(source = TRUE, prefix = "~/miniforge3/envs/rapids")
#' }
#' @export
cuplyr_install <- function(mirror = Sys.getenv("CUPLYR_BACKEND_MIRROR"), reinstall = FALSE,
                           quiet = FALSE, source = FALSE, prefix = NULL) {
  check_string(mirror)
  check_bool(reinstall)
  check_bool(quiet)
  check_bool(source)
  check_string(prefix, allow_null = TRUE)
  mirror <- sub("/+$", "", trimws(mirror))

  # Every failure is a cuplyr_install_error, the original kept as its parent. An
  # interrupt passes through: the cleanup in cuplyr_install_run() runs while it unwinds.
  tryCatch(
    {
      if (!source && !is.null(prefix)) {
        cuplyr_install_abort(c(
          "`prefix` is only used by a source build.",
          i = "Call cuplyr_install(source = TRUE, prefix = ...) to build the binding against it."
        ))
      }
      if (source) {
        cuplyr_install_source(prefix, reinstall, quiet)
      } else {
        cuplyr_install_all(mirror, reinstall, quiet)
      }
    },
    error = function(e) {
      if (inherits(e, "cuplyr_install_error")) {
        stop(e)
      }
      cuplyr_install_abort("the install failed", parent = e)
    }
  )
}

# The checks that need only the package's lock files, on the lock as `lock` has it.
# New checks of the machine or the package (not of the cache) go here.
cuplyr_install_checks <- function(p, lock, mirror, minor) {
  cuplyr_install_preflight(p, lock, cuplyr_binding_row(lock, minor), mirror, minor)
}

# One warning, before anything is downloaded, when the NVIDIA driver is missing or
# older than the lock's minimum: a machine that builds an image has none and the
# install is still right, so it goes on. `state$warned` keeps the test-load that then
# fails on libcuda.so.1 from saying it again.
cuplyr_warn_driver <- function(lock, state) {
  found <- cuplyr_nvidia_driver_version()
  need <- lock$min_driver
  what <- if (is.na(found)) {
    "No NVIDIA driver was found here"
  } else if (!is.na(need) && utils::compareVersion(found, need) < 0L) {
    paste0("The NVIDIA driver here (", found, ") is older than the ", need, " the runtime needs")
  } else {
    return(invisible())
  }
  state$warned <- TRUE
  rlang::warn(c(
    paste0(what, ", so the GPU can't be used until it is fixed."),
    i = paste0("The install continues. The GPU needs an NVIDIA driver",
               if (!is.na(need)) paste0(" of version ", need, " or newer"), ".")
  ), class = "cuplyr_install_warning")
}

# Stop when files can't be executed in `dir`, a directory of the cache (a noexec mount),
# or when the test file can't be written there (said as that, not as noexec). The
# messages name the cache: `dir` is a staging directory that is gone when they are read.
cuplyr_check_cache_executes <- function(dir) {
  ok <- cuplyr_cache_can_execute(dir)
  if (isTRUE(ok)) {
    return(invisible())
  }
  cache <- cuplyr_cache_dir()
  if (isTRUE(attr(ok, "chmod_failed"))) {
    cuplyr_install_abort(c(
      paste0("cuplyr could not make a test file in the cache directory ", cache, " executable ",
             "(chmod failed)."),
      i = paste0("Check that the filesystem holding the directory allows setting file permissions, ",
                 "or set CUPLYR_CACHE_DIR to another directory, then install again.")
    ))
  }
  why <- attr(ok, "write_error")
  if (!is.null(why)) {
    cuplyr_install_abort(c(
      paste0("cuplyr could not write a test file in the cache directory ", cache, ": ", why, "."),
      i = paste0("Check that the directory is writable and its disk has room, or set CUPLYR_CACHE_DIR ",
                 "to another directory, then install again.")
    ))
  }
  cuplyr_install_abort(c(
    paste0("files in the cache directory ", cache, " can't be executed."),
    i = cuplyr_noexec_fix(cache)
  ))
}

# Whether a script written in `dir` runs. FALSE on a noexec mount, where the libraries
# the install would put there could not be loaded. A script that can't be written
# (quota, full disk, permissions) is FALSE too, with the reason in the attribute
# "write_error", and one whose mode can't be set has the attribute "chmod_failed":
# neither is a noexec mount, and each is said as what it is.
cuplyr_cache_can_execute <- function(dir) {
  if (.Platform$OS.type != "unix") {
    return(TRUE)
  }
  script <- tempfile(".cuplyr-exec-", tmpdir = dir)
  on.exit(unlink(script), add = TRUE)
  failed <- function(e) structure(FALSE, write_error = conditionMessage(e))
  tryCatch({
    writeLines(c("#!/bin/sh", "exit 0"), script)
    if (!isTRUE(Sys.chmod(script, "755"))) {
      return(structure(FALSE, chmod_failed = TRUE))
    }
    identical(suppressWarnings(system2(script, stdout = FALSE, stderr = FALSE)), 0L)
  }, warning = failed, error = failed)
}

# The install: preflight, then the work. The preflight runs first on a lock made without
# asking for a package (before R 4.5 the runtime id needs digest), so a machine the
# install can't serve is told so before any prompt; then again on the real lock.
cuplyr_install_all <- function(mirror, reinstall, quiet) {
  minor <- cuplyr_r_minor()
  p <- cuplyr_preflight_platform()
  cuplyr_install_checks(p, cuplyr_runtime_lock(quiet = TRUE), mirror, minor)
  lock <- cuplyr_runtime_lock()
  cuplyr_install_checks(p, lock, mirror, minor)
  row <- cuplyr_binding_row(lock, minor)
  state <- new.env(parent = emptyenv())
  cuplyr_warn_driver(lock, state)
  cuplyr_install_run(lock, row, mirror, reinstall, quiet, minor, state)
  invisible(cuplyr_backend_info())
}

# The install after the preflight: the lock, a staging directory, the runtime,
# the binding. Everything it created besides the installs is removed on exit.
cuplyr_install_run <- function(lock, row, mirror, reinstall, quiet, minor, state) {
  root <- cuplyr_cache_dir()
  done <- function() {
    !reinstall && cuplyr_is_complete(cuplyr_runtime_dir(root, lock)) &&
      cuplyr_is_complete(cuplyr_binding_dir(root, lock, row, minor))
  }
  # With nothing to do, write nothing (not even the lock): the cache may be
  # read-only, which is fine for using what is in it.
  if (done()) {
    cuplyr_say(quiet, "The runtime and the binding are already installed")
    return(invisible())
  }
  # The cleanup is registered before the lock is taken (releasing a lock this
  # call's token didn't take is a no-op), so no interrupt can fall between taking
  # it and arranging its release; a second Ctrl-C can't stop the release itself.
  token <- cuplyr_lock_token()
  staging <- file.path(root, cuplyr_scratch_name("staging"))
  on.exit({
    suspendInterrupts(cuplyr_lock_release(root, token))
    unlink(staging, recursive = TRUE)
  }, add = TRUE)
  cuplyr_lock_acquire(root, token, quiet)
  # what an install holding the lock before us finished
  if (done()) {
    cuplyr_say(quiet, "The runtime and the binding are already installed")
    return(invisible())
  }
  cuplyr_remove_leftovers(root)
  dir.create(staging)
  cuplyr_check_cache_executes(staging)

  cuplyr_install_runtime(lock, root, staging, mirror, reinstall, quiet, state)
  cuplyr_install_binding(lock, row, root, staging, mirror, reinstall, quiet, state, minor)
  cuplyr_say_unused(root, lock, minor, quiet)
  invisible()
}

# --- the source build ------------------------------------------------------------------------

# The generated file that holds the source hash in the binding (tools/binding/generate.R
# writes it); the hash leaves it out, since it can't contain its own.
cuplyr_hash_source_file <- "src/source_hash.cpp"

# The files the hash of a binding source tree covers (inst/binding-source.sha256, made
# by tools/binding/generate.R): the non-hidden ones except objects, dependency files,
# libraries, src/Makevars and src/source_hash.cpp (which holds the hash), in C order.
cuplyr_binding_tree_files <- function(dir) {
  files <- list.files(dir, recursive = TRUE)
  files <- files[!grepl("\\.(o|so|d)$", files) & !files %in% c("src/Makevars", cuplyr_hash_source_file)]
  files[order(files, method = "radix")]
}

cuplyr_binding_tree_hash <- function(dir) {
  files <- cuplyr_binding_tree_files(dir)
  sums <- if (length(files) > 0L) cuplyr_sha256(file.path(dir, files)) else character()
  cuplyr_sha256_text(paste0(sums, "  ", files, "\n", collapse = ""))
}

# The directory of the source build for these binding sources, R minor and platform.
cuplyr_source_build_dir <- function(root, platform, minor, hash) {
  file.path(root, "source-builds-v1", platform, paste0("r-", minor), substr(hash, 1L, 16L))
}

# The complete source build for this platform, R minor and these binding
# sources, as list(path, so, prefix), or NULL. Only reads.
cuplyr_source_build <- function(root = cuplyr_cache_dir(), platform = cuplyr_platform_id(),
                                minor = cuplyr_r_minor()) {
  hash <- cuplyr_source_hash()
  if (is.na(hash)) {
    return(NULL)
  }
  dir <- cuplyr_source_build_dir(root, platform, minor, hash)
  so <- file.path(dir, "lib", "cuplyr.so")
  if (!cuplyr_is_complete(dir) || !file.exists(so)) {
    return(NULL)
  }
  prefix <- tryCatch(unname(read.dcf(file.path(dir, "build.dcf"), fields = "Prefix")[1L, 1L]),
                     error = function(e) NA_character_)
  list(path = dir, so = so, prefix = prefix)
}

# The system CUDA directories configure looks at: the first is CUDA_HOME's default
# and the toolkit when it is a directory, else the first of them with
# include/cuda.h. A function so that tests can point it at temporary directories.
cuplyr_configure_cuda_dirs <- function() {
  c("/usr/local/cuda", "/opt/cuda", "/opt/conda/targets/x86_64-linux", "/usr/lib/cuda")
}

# The CUDA toolkit the build's configure will use for `prefix`, as list(nvcc, problem,
# fix, tested): its compiler, or (nvcc NULL) why configure finds no complete one and the way
# out. Mirrors configure's "Detect CUDA", run with CONDA_PREFIX = the prefix, first of:
#  - the user's CUDA_HOME, while it is a directory
#  - with no CUDA_HOME set, the prefix's own toolkit when it has both an executable
#    bin/nvcc and cuda.h (in the conda `targets` directory or include)
#  - /usr/local/cuda (CUDA_HOME's default), when it is a directory
#  - the first system directory with include/cuda.h
# The chosen one needs include/cuda.h and an executable bin/nvcc. `prefix = NULL` is
# for check_deps(source = TRUE) with a CUDA_HOME and no prefix yet: there is no prefix
# toolkit and the messages name none. `tested` is every file and directory looked at, in
# order, for check_deps(verbose = TRUE) to print: parallel vectors path, dir (tested with
# dir.exists(), else file.exists()), exists and executable (NA where not tested).
cuplyr_source_toolkit <- function(prefix = NULL) {
  dirs <- cuplyr_configure_cuda_dirs()
  home <- Sys.getenv("CUDA_HOME", "")
  from_user <- nzchar(home)
  tested <- list(path = character(), dir = logical(), exists = logical(), executable = logical())
  note <- function(paths, exists, executable = NA, dir = FALSE) {
    tested$path <<- c(tested$path, paths)
    tested$dir <<- c(tested$dir, rep_len(dir, length(paths)))
    tested$exists <<- c(tested$exists, exists)
    tested$executable <<- c(tested$executable, rep_len(executable, length(paths)))
  }
  # file.exists()/dir.exists() that records what it tested
  probe <- function(paths, dir = FALSE) {
    ok <- if (dir) dir.exists(paths) else file.exists(paths)
    note(paths, ok, dir = dir)
    ok
  }
  # exists and can be run: records both tests
  executable <- function(f) {
    present <- file.exists(f)
    runs <- present && file.access(f, 1L) == 0L
    note(f, present, if (present) runs else NA)
    runs
  }
  has_prefix <- !is.null(prefix)
  prefix_headers <- if (has_prefix) {
    file.path(prefix, c("targets/x86_64-linux/include", "targets/sbsa-linux/include", "include"), "cuda.h")
  }
  prefix_nvcc <- if (has_prefix) file.path(prefix, "bin", "nvcc")
  prefix_complete <- has_prefix && executable(prefix_nvcc) && any(probe(prefix_headers))

  # The way out. configure ignores the prefix's toolkit whenever CUDA_HOME is
  # set (even to a directory that does not exist), so then the fix is to unset
  # it, or to point it at a toolkit laid out as configure reads one.
  conda <- if (has_prefix) paste0("`conda install -p ", prefix, " -c conda-forge cuda-nvcc cuda-cudart-dev`")
  toolkit <- "a complete CUDA toolkit (bin/nvcc and include/cuda.h)"
  unset <- paste0("unset CUDA_HOME (Sys.unsetenv(\"CUDA_HOME\") in this session, and remove it from ",
                  "the .Renviron or shell profile that sets it)")
  fix <- if (!has_prefix) {
    paste0("Point CUDA_HOME at ", toolkit,
           if (from_user) ", or unset it so that configure picks a toolkit itself", ".")
  } else if (!from_user) {
    paste0("Install the compiler and headers into the prefix with ", conda, ", or set CUDA_HOME to ",
           toolkit, ".")
  } else if (prefix_complete) {
    paste0("The prefix ", prefix, " has a complete toolkit of its own (bin/nvcc and cuda.h), which the ",
           "build uses when CUDA_HOME is not set: ", unset, ", or point CUDA_HOME at ", toolkit, ".")
  } else {
    paste0("To build with the prefix's own toolkit, install it there with ", conda, " and ", unset,
           "; or point CUDA_HOME at ", toolkit, ".")
  }
  fail <- function(problem) list(nvcc = NULL, problem = problem, fix = fix, tested = tested)

  # which toolkit configure ends up with: where, its headers, and what it is called
  if (!from_user && prefix_complete) {
    root <- prefix
    headers <- prefix_headers[file.exists(prefix_headers)][[1L]]
    what <- paste0("the prefix ", prefix)
  } else {
    # what the prefix lacks of a toolkit, for the messages below (the clause
    # that leads each message; none without a prefix)
    prefix_lacks <- if (has_prefix) paste0("the prefix ", prefix, " lacks ", paste(c(
      if (!executable(prefix_nvcc)) paste0("the CUDA compiler (", prefix_nvcc, ")"),
      if (!any(probe(prefix_headers))) "the CUDA headers (cuda.h)"
    ), collapse = " and "))
    lead <- function(joint) if (has_prefix) paste0(prefix_lacks, joint) else ""
    root <- if (from_user) home else dirs[[1L]]
    what <- if (from_user) paste0("CUDA_HOME is set to ", home, ", which the build uses, but it")
            else paste0(lead(", so "), "the build uses the system toolkit at ", root, ", which")
    if (!probe(root, dir = TRUE)) {
      # configure looks through its list for one with headers, and fails when none has
      found <- dirs[probe(dirs, dir = TRUE) & probe(file.path(dirs, "include", "cuda.h"))]
      if (length(found) == 0L) {
        return(fail(paste0(
          if (from_user) paste0("CUDA_HOME is set to ", home, ", which does not exist, and the ")
          else lead(", and the "),
          "system CUDA directories (", paste(dirs, collapse = ", "), ") have no include/cuda.h: ",
          "the build finds no complete CUDA toolkit (bin/nvcc and cuda.h)."
        )))
      }
      root <- found[[1L]]
      what <- paste0(if (from_user) paste0("CUDA_HOME is set to ", home, ", which does not exist, so ")
                     else lead(", so "),
                     "the build uses the system toolkit at ", root, ", which")
    }
    headers <- file.path(root, "include", "cuda.h")
  }
  nvcc <- file.path(root, "bin", "nvcc")
  missing <- c(
    if (!executable(nvcc)) paste0("the CUDA compiler (", nvcc, ")"),
    if (!probe(headers)) paste0("the CUDA headers (", headers, ")")
  )
  if (length(missing) > 0L) {
    return(fail(paste0(what, " lacks ", paste(missing, collapse = " and "), ".")))
  }
  list(nvcc = nvcc, problem = NULL, fix = NULL, tested = tested)
}

# The source preflight's toolkit check: stops, with the way out, where the
# build's configure would find no complete CUDA toolkit.
cuplyr_source_preflight_cuda <- function(prefix) {
  toolkit <- cuplyr_source_toolkit(prefix)
  if (!is.null(toolkit$problem)) {
    cuplyr_install_abort(c(toolkit$problem, i = toolkit$fix))
  }
  invisible(toolkit$nvcc)
}

# Whether `prefix` is a libcudf installed with pip: the wheel's directory (in a Python
# `site-packages` or `dist-packages`, or beside the wheel's libcudf*.dist-info, as
# after `pip install --target`), or the root of a virtual environment with a pip
# libcudf below it and no headers of its own. A conda environment that holds Python
# packages is neither: its own headers decide.
cuplyr_pip_libcudf <- function(prefix) {
  prefix <- normalizePath(prefix, mustWork = FALSE)
  parent <- dirname(prefix)
  if (basename(parent) %in% c("site-packages", "dist-packages")) {
    return(TRUE)
  }
  if (identical(basename(prefix), "libcudf")) {
    info <- list.files(parent, pattern = "^libcudf.*\\.dist-info$", full.names = TRUE)
    if (any(dir.exists(info))) {
      return(TRUE)
    }
  }
  if (!file.exists(file.path(prefix, "include", "cudf", "types.hpp"))) {
    below <- Sys.glob(file.path(prefix, "lib", "python*", "site-packages", "libcudf", "include", "cudf",
                                "types.hpp"))
    return(length(below) > 0L)
  }
  FALSE
}

# The refusal of a pip-installed libcudf: what it is, why the binding built on it
# could not load, and both ways out.
cuplyr_pip_libcudf_refusal <- function(prefix) {
  c(
    paste0("the prefix ", prefix, " is a libcudf installed with pip, which a source build cannot use."),
    x = paste0("Its libraries libnvcomp, libnvrtc and libnvJitLink live in other NVIDIA wheels, on no ",
               "library search path outside Python, so a binding built against it could not load."),
    i = paste0("Use cuplyr_install() instead: the downloaded runtime is built from the same wheels, linked so ",
               "that they find each other."),
    i = paste0("Or build from source against a conda environment with libcudf: ",
               "cuplyr_install(source = TRUE, prefix = \"/path/to/conda/env\").")
  )
}

# The characters of `path` that configure cannot write into src/Makevars (it goes
# unquoted into sed, make, the shell and the linker's lists), named for a message: any
# ASCII character outside letters, digits and . _ / + @ ~ -. Works on the bytes as they
# are, since those >= 0x80 (accented letters) are fine.
cuplyr_makevars_bad_chars <- function(path) {
  b <- as.integer(charToRaw(path))
  safe <- (b >= 48L & b <= 57L) | (b >= 65L & b <= 90L) | (b >= 97L & b <= 122L) |
    b %in% utf8ToInt("._/+@~-") | b >= 128L
  bad <- unique(b[!safe])
  vapply(bad, function(x) {
    if (x == 32L) "space" else if (x == 9L) "tab" else if (x == 10L) "newline" else rawToChar(as.raw(x))
  }, character(1))
}

# Why a source build refuses `prefix` before looking at its contents, as a message for
# cuplyr_install_abort(), or NULL. One text for the source preflight and
# check_deps(source = TRUE).
cuplyr_source_prefix_refusal <- function(prefix) {
  if (cuplyr_pip_libcudf(prefix)) {
    return(cuplyr_pip_libcudf_refusal(normalizePath(prefix)))
  }
  path <- normalizePath(prefix, mustWork = FALSE)
  bad <- cuplyr_makevars_bad_chars(path)
  if (length(bad) == 0L) {
    return(NULL)
  }
  c(
    paste0("the prefix ", path, " has characters the build cannot write into ",
           "src/Makevars: ", paste(bad, collapse = " "), "."),
    i = paste0("Use an environment at a path of only letters, digits and . _ / + - @ ~ (create the ",
               "environment at such a path; a symlink does not help, since the path is resolved first).")
  )
}

# The value of the shell assignment `name="value"` in the configure under `src`
# (the one a source build is about to run), or `default` when there is none.
cuplyr_configure_var <- function(src, name, default = NA_character_) {
  if (!nzchar(src) || !file.exists(file.path(src, "configure"))) {
    return(default)
  }
  lines <- tryCatch(readLines(file.path(src, "configure"), warn = FALSE),
                    error = function(e) character())
  hit <- Filter(length, regmatches(lines, regexec(paste0("^", name, "=\"([0-9.]+)\""), lines)))
  if (length(hit) == 0L) default else hit[[1L]][[2L]]
}

# Whether `version` is at or past `floor` by major.minor, as configure compares.
cuplyr_series_at_least <- function(version, floor) {
  series <- function(v) numeric_version(sub("^([0-9]+\\.[0-9]+).*$", "\\1", v), strict = FALSE)
  s <- series(version)
  f <- series(floor)
  is.na(s) || is.na(f) || s >= f
}

# The checks of a source build, before anything is written: Linux, a prefix that
# is not a pip libcudf and has a path the build can use, with libcudf's headers
# at or above the floor in configure and a complete CUDA toolkit, make, and
# binding sources that are the ones this package records. Returns the normalized prefix.
cuplyr_source_preflight <- function(prefix, src) {
  p <- cuplyr_platform()
  if (!identical(p$os, "Linux")) {
    cuplyr_install_abort(paste0("cuplyr_install(source = TRUE) supports Linux only; this is ", p$os, "."))
  }
  given <- !is.null(prefix)
  if (!given) {
    prefix <- Sys.getenv("CONDA_PREFIX", "")
  }
  if (!nzchar(prefix)) {
    cuplyr_install_abort(c(
      if (given) {
        "A source build needs the RAPIDS prefix to build against: `prefix` is empty."
      } else {
        "A source build needs the RAPIDS prefix to build against: `prefix` was not given and CONDA_PREFIX is not set."
      },
      i = "Pass cuplyr_install(source = TRUE, prefix = \"/path/to/rapids\"), or activate the environment."
    ))
  }
  prefix <- path.expand(prefix)
  if (!dir.exists(prefix)) {
    cuplyr_install_abort(paste0("the prefix ", prefix, " is not a directory."))
  }
  refusal <- cuplyr_source_prefix_refusal(prefix)
  if (!is.null(refusal)) {
    cuplyr_install_abort(refusal)
  }
  header <- file.path(prefix, "include", "cudf", "types.hpp")
  if (!file.exists(header)) {
    cuplyr_install_abort(c(
      paste0("the prefix ", prefix, " has no libcudf headers (", header, " is missing)."),
      i = "It must be an environment with libcudf, librmm and the CUDA compiler installed."
    ))
  }
  floor <- cuplyr_configure_var(src, "CUDF_MIN_VERSION")
  found <- libcudf_version_in(prefix)
  if (!is.na(floor) && length(found) == 1L && !is.na(found) &&
      !cuplyr_series_at_least(found, floor)) {
    cuplyr_install_abort(c(
      paste0("the prefix ", prefix, " has libcudf ", found, ", and this binding needs libcudf ",
             floor, " or newer."),
      i = paste0("Install the RAPIDS series cuplyr is tested with (libcudf ",
                 cuplyr_configure_var(src, "CUDF_INSTALL_VERSION", default = floor),
                 ") into that prefix, or use another prefix.")
    ))
  }
  cuplyr_source_preflight_cuda(prefix)
  if (!nzchar(Sys.which("make"))) {
    cuplyr_install_abort("a source build needs `make`, and it was not found on the PATH.")
  }
  want <- cuplyr_source_hash()
  if (!nzchar(src) || !dir.exists(src)) {
    cuplyr_install_abort(c(
      "this cuplyr has no binding sources to build from.",
      i = "Install cuplyr from a source package or a checkout, which carry them."
    ))
  }
  if (is.na(want) || !identical(cuplyr_binding_tree_hash(src), want)) {
    cuplyr_install_abort(c(
      paste0("the binding sources in ", src, " are not the ones this version of cuplyr was released with, ",
             "so they are not built."),
      i = "Reinstall cuplyr, or remove the changes under inst/binding."
    ))
  }
  normalizePath(prefix)
}

# -j for make: the user's MAKEFLAGS decide when set, else a bounded number of
# jobs (the compile is heavy: a job needs a few GB).
cuplyr_make_jobs <- function() {
  if (nzchar(Sys.getenv("MAKEFLAGS", ""))) {
    return(character())
  }
  n <- suppressWarnings(as.integer(getOption("Ncpus", NA)))
  if (is.na(n)) {
    out <- tryCatch(suppressWarnings(system2("nproc", stdout = TRUE, stderr = FALSE)),
                    error = function(e) character())
    n <- suppressWarnings(as.integer(out[1L]))
  }
  paste0("-j", max(1L, min(if (is.na(n)) 2L else n, 4L)))
}

# Run `command` in `dir` with its output appended to `log`; the exit status. The
# environment is the caller's with the wheel mode off and the prefix named.
cuplyr_build_step <- function(dir, command, log, prefix) {
  env <- c("env", "-u", "CUPLYR_WHEEL_PREFIX", paste0("CONDA_PREFIX=", prefix),
           paste0("CUDF_HOME=", prefix))
  script <- 'cd "$1" || exit 127; log=$2; shift 2; exec "$@" >> "$log" 2>&1'
  suppressWarnings(system2("sh", shQuote(c("-c", script, "sh", dir, log, env, command))))
}

# The kept log of a failed source build, in the cache root (outside what leftover
# cleaning removes); a successful build and cuplyr_cache_clean(all = TRUE) remove it.
cuplyr_failed_log_name <- "source-build-failed.log"

# A failed step as an error: the end of the log, and a copy of the whole log kept
# outside the staging directory (which is removed), in the cache root under a fixed
# name that no leftover cleaning matches. The next failure replaces it.
cuplyr_build_failed <- function(what, status, log) {
  lines <- if (file.exists(log)) readLines(log, warn = FALSE) else character()
  kept <- file.path(cuplyr_cache_dir(), cuplyr_failed_log_name)
  if (file.exists(log)) file.copy(log, kept, overwrite = TRUE)
  cuplyr_install_abort(c(
    paste0(what, " failed (exit status ", status, "). The end of the build log:"),
    x = paste(utils::tail(lines, 20L), collapse = "\n"),
    i = paste0("The whole log is in ", kept)
  ))
}

# The source build: preflight, then the work under the install lock.
cuplyr_install_source <- function(prefix, reinstall, quiet) {
  minor <- cuplyr_r_minor()
  prefix <- cuplyr_source_preflight(prefix, cuplyr_binding_source_dir())
  platform <- cuplyr_platform_id()
  root <- cuplyr_cache_dir()
  hash <- cuplyr_source_hash()
  final <- cuplyr_source_build_dir(root, platform, minor, hash)
  # a build of this R and these sources against this prefix, complete
  done <- function() {
    built <- cuplyr_source_build(root, platform, minor)
    !reinstall && !is.null(built) && identical(built$prefix, prefix)
  }
  if (done()) {
    cuplyr_say(quiet, paste0("The source build against ", prefix, " is already installed"))
    return(invisible(cuplyr_backend_info()))
  }
  token <- cuplyr_lock_token()
  staging <- file.path(root, cuplyr_scratch_name("staging"))
  on.exit({
    suspendInterrupts(cuplyr_lock_release(root, token))
    unlink(staging, recursive = TRUE)
  }, add = TRUE)
  cuplyr_lock_acquire(root, token, quiet)
  if (done()) {
    cuplyr_say(quiet, paste0("The source build against ", prefix, " is already installed"))
    return(invisible(cuplyr_backend_info()))
  }
  cuplyr_remove_leftovers(root)
  work <- file.path(staging, "build")
  copy <- file.path(staging, "sources")
  dir.create(file.path(work, "lib"), recursive = TRUE)
  dir.create(copy)
  cuplyr_check_cache_executes(staging)
  log <- file.path(work, "build.log")

  # The hashed files and nothing else: a development build's objects, library and
  # Makevars stay behind, so configure runs and nothing stale is linked.
  src <- cuplyr_binding_source_dir()
  # plus the generated file that records the hash in the binding, which the hash leaves out
  if (!file.exists(file.path(src, cuplyr_hash_source_file))) {
    cuplyr_install_abort(c(
      paste0("the binding sources in ", src, " lack ", cuplyr_hash_source_file,
             ", the generated file that records their hash in the binding."),
      i = "Reinstall cuplyr, or run tools/document in the checkout."
    ))
  }
  files <- c(cuplyr_binding_tree_files(src), cuplyr_hash_source_file)
  for (d in unique(dirname(files))) dir.create(file.path(copy, d), recursive = TRUE, showWarnings = FALSE)
  if (!all(file.copy(file.path(src, files), file.path(copy, files)))) {
    cuplyr_install_abort(paste0("could not copy the binding sources from ", src, " to ", copy))
  }
  if (!identical(cuplyr_binding_tree_hash(copy), hash)) {
    cuplyr_install_abort(paste0("the binding sources in ", src, " changed while they were copied"))
  }

  cuplyr_say(quiet, paste0("Building the binding against ", prefix, " (this takes several minutes)"))
  cuplyr_say(quiet, paste0("The build's output is in ", log, " (kept as ",
                           file.path(final, "build.log"), " when it succeeds)"))
  file.create(log)
  status <- cuplyr_build_step(copy, c("bash", "configure"), log, prefix)
  if (!isTRUE(status == 0L)) {
    cuplyr_build_failed("configuring the binding", status, log)
  }
  r_bin <- file.path(R.home("bin"), "R")
  status <- cuplyr_build_step(copy, c("make", "-C", copy, paste0("R_BIN=", r_bin), cuplyr_make_jobs()),
                              log, prefix)
  if (!isTRUE(status == 0L)) {
    cuplyr_build_failed("compiling the binding", status, log)
  }
  built <- file.path(copy, "cuplyr.so")
  so <- file.path(work, "lib", "cuplyr.so")
  if (!file.exists(built) || !file.copy(built, so)) {
    cuplyr_build_failed("compiling the binding (it made no cuplyr.so)", 0L, log)
  }

  cuplyr_say(quiet, "Test-loading the binding in a child R process")
  # no driver floor is named: the managed runtime's is for its own CUDA, and this
  # build may be against another
  cuplyr_test_binding(character(), so, "the binding that was built", new.env(parent = emptyenv()),
                      list(min_driver = NA_character_))

  info <- matrix(c(prefix, hash, as.character(getRversion()),
                   as.character(utils::packageVersion("cuplyr")),
                   format(Sys.time(), "%Y-%m-%dT%H:%M:%S%z")), nrow = 1L,
                 dimnames = list(NULL, c("Prefix", "Source-SHA256", "R-Version", "cuplyr-Version", "Built")))
  write.dcf(info, file.path(work, "build.dcf"), keep.white = colnames(info))
  writeLines(paste("cuplyr source build", hash), file.path(work, "COMPLETE"))
  cuplyr_move_into_place(work, final, root)
  # a build that works makes the kept log of an earlier failure stale
  unlink(file.path(root, cuplyr_failed_log_name))
  cuplyr_say(quiet, paste0("Installed the binding in ", final))
  # a source build comes after these two in the loader's order
  if (nzchar(Sys.getenv("CUPLYR_BINDING", ""))) {
    cuplyr_say(quiet, "It is not used while the environment variable CUPLYR_BINDING is set; unset it to use it")
  } else if (nzchar(cuplyr_package_binding_path())) {
    cuplyr_say(quiet, paste0("It is not used: this cuplyr carries its own binding (",
                             cuplyr_package_binding_path(), ")"))
  }
  invisible(cuplyr_backend_info())
}

# --- what is installed ---------------------------------------------------------------------

#' What the managed runtime is and what is installed
#'
#' `cuplyr_backend_info()` reports the runtime and binding this version of
#' cuplyr pins and whether they are installed in the cache. It only reads: it
#' creates nothing and downloads nothing. `cuplyr_runtime_audit()` re-checks
#' every installed file against the inventory written at install time.
#' `cuplyr_cache_clean()` removes what no cuplyr installation uses any more.
#'
#' @return
#' `cuplyr_backend_info()` returns a list of class `cuplyr_backend_info`:
#' `cache_dir`, `platform`, `r_version` (the minor version bindings are built
#' for, such as `"4.6"`), `rapids` and `cuda` (the pinned versions), `runtime_id`
#' (what identifies the pinned libraries), `runtime_installed`, `runtime_path`,
#' `binding_available` (whether a binding is published for this platform, R
#' version and cuplyr), `binding_installed`, `binding_path` (the directory
#' holding `lib/cuplyr.so`; `NA` when none is published), `loaded_binding`
#' (the library this session loaded, `NA` when none), `binding_source` (where
#' the binding comes from: `"CUPLYR_BINDING"`, `"package"`, `"source"` (a
#' build made by `cuplyr_install(source = TRUE)`) or `"managed"`; the
#' loaded one, else the one the next load would use, found without loading;
#' `NA` when there is none), `source_build_path` and `source_build_prefix`
#' (the directory of the complete source build for this R version and these
#' binding sources and the RAPIDS prefix it was built against; `NA` when there
#' is none, whether or not it is the one in use) and `binding_error` (why no
#' binding can be used: a load that failed in this session, or what the next
#' load would find now, such as no runtime installed; `NA` when there is no
#' problem).
#'
#' `cuplyr_runtime_audit()` returns a data frame with `path` and `status`, one
#' of `"ok"`, `"missing"`, `"modified"` (the content or link differs from the
#' inventory, or the inventory's lock hash is not the current lock's) or
#' `"unexpected"` (a file the inventory doesn't list), for the runtime and
#' binding of this version of cuplyr. It has no rows when nothing is installed.
#'
#' `cuplyr_cache_clean()` returns the removed paths, invisibly.
#'
#' @section Which binding is used:
#' Attaching cuplyr (`library(cuplyr)`) loads the GPU binding, unless
#' `CUPLYR_DISABLE_GPU` is `"true"` or `"1"` (see [has_gpu()]). Loading only
#' its namespace (`cuplyr::`, `loadNamespace()`) loads no native code; then the
#' first call that needs the GPU (any verb, or [has_gpu()] unless that switch
#' is on) loads the GPU binding. The binding is the first of:
#' 1. the file named by the environment variable `CUPLYR_BINDING` (a missing
#'    file is an error naming it; there is no fallback),
#' 2. the binding shipped in the package (`binding/cuplyr.so`: a conda
#'    package, or an install from a checkout),
#' 3. the complete source build for this R version and these binding sources
#'    that `cuplyr_install(source = TRUE)` made in the cache (`binding_source`
#'    `"source"`),
#' 4. the managed runtime for this version of cuplyr that [cuplyr_install()]
#'    put in the cache. It is only read: nothing is created, downloaded or
#'    asked for, and no file is hashed. Where the runtime would be is named by
#'    a hash of the lock, which R before 4.5 makes only with the digest
#'    package: without it the runtime counts as not installed, and the message
#'    says to run `install.packages("digest")` and then `cuplyr_install()`.
#'
#' A failure is an error that inherits from `cuplyr_binding_error` and says
#' what to do. [has_gpu()] is `FALSE` in each case, without a message.
#' * Not installed (`cuplyr_error_backend_not_installed`): run
#'   `cuplyr_install()`; the message gives the download size. A runtime
#'   installed during the session is found by the next call.
#' * No binding for this R version (`cuplyr_error_backend_r_version`), also
#'   when a binding was built for another R: use an R version it exists for, or
#'   build one with `cuplyr_install(source = TRUE, prefix = )`.
#' * Not Linux x86_64 with a recent enough glibc
#'   (`cuplyr_error_backend_platform`): a source build is the way out on other
#'   Linux machines. Also an R without a shared library, `libR.so` (built
#'   without R's `--enable-R-shlib`): the prebuilt binding links to it, so the
#'   way out is `cuplyr_install(source = TRUE, prefix = )` or an R built with
#'   that option.
#' * No NVIDIA driver (`cuplyr_error_backend_no_driver`: `libcuda.so.1` is
#'   missing, or a driver is installed but the CUDA runtime gets nothing from
#'   it, so check that `nvidia-smi` works) or one too old for CUDA 13
#'   (`cuplyr_error_backend_old_driver`; the message gives the CUDA version the
#'   driver supports, or the driver version when the library failed to load):
#'   install, repair or update the driver.
#' * A GPU below the oldest the binding's CUDA supports
#'   (`cuplyr_error_backend_unsupported_gpu`): compute capability 7.5, Turing,
#'   for a binding built with CUDA 13 (the downloaded runtime), which dropped
#'   Volta. 7.5 is the supported minimum; a binding built from source against
#'   CUDA 12 is refused only below Volta (7.0, the oldest RAPIDS supports), and
#'   is untested on a Volta GPU.
#' * The cache, or the directory of the binding, on a filesystem mounted
#'   `noexec` (`cuplyr_error_backend_noexec`): set `CUPLYR_CACHE_DIR` to a
#'   directory where files can be executed, and install again.
#' * A binding or runtime that cannot be used (`cuplyr_error_backend_corrupt`).
#'   The message says which, and the fix depends on it. For a damaged or
#'   mismatched managed runtime or binding, run `cuplyr_runtime_audit()`, then
#'   `cuplyr_install(reinstall = TRUE)`. When `CUPLYR_BINDING` names a file that
#'   is missing or not called `cuplyr.so`, fix or unset the variable. When
#'   cuplyr's lock files cannot be read, reinstall cuplyr. When a binding
#'   shipped in the package (the conda package carries one) does not load or
#'   does not match, reinstall that package. When a source build no longer
#'   loads, run `cuplyr_install(source = TRUE, reinstall = TRUE)`. A binding
#'   built from other sources than this version of cuplyr's (its hash differs)
#'   is refused too: rebuild it.
#' * A system library older than the binding needs
#'   (`cuplyr_error_backend_system_library`, such as `libstdc++` shadowed by an
#'   older copy on `LD_LIBRARY_PATH`).
#' * Another libcudf already in the process
#'   (`cuplyr_error_backend_libcudf_conflict`): restart R.
#' * Another CUDA runtime already in the process
#'   (`cuplyr_error_backend_cudart_conflict`): a `libcudart.so.13` mapped from
#'   outside the downloaded runtime, by another package or `LD_PRELOAD`.
#'   Restart R and load cuplyr first, or remove it from `LD_PRELOAD` and
#'   `LD_LIBRARY_PATH`. When cuplyr's own load pulled the other copy in (the
#'   message says so), loading cuplyr first does not help: remove what leads
#'   the dynamic linker to it (`LD_PRELOAD`, `LD_LIBRARY_PATH` or another CUDA
#'   installation on the library path) and restart R. Only the downloaded
#'   runtime is checked: the conda package, a source build and a development
#'   build use the CUDA runtime of their own environment.
#'
#' A failure that happened after a library was loaded is kept for the session,
#' which has to be restarted once the cause is fixed. Failures before that are
#' checked again by every call.
#' @seealso [cuplyr_install()]
#' @examples
#' cuplyr_backend_info()
#'
#' \dontrun{
#' cuplyr_runtime_audit()
#' cuplyr_cache_clean()
#' }
#' @export
cuplyr_backend_info <- function() {
  lock <- cuplyr_runtime_lock(quiet = TRUE)
  root <- cuplyr_cache_dir()
  minor <- cuplyr_r_minor()
  row <- cuplyr_binding_row(lock, minor)
  runtime_path <- if (is.na(lock$runtime_id)) NA_character_ else cuplyr_runtime_dir(root, lock)
  binding_path <- if (is.null(row) || is.na(lock$runtime_id)) {
    NA_character_
  } else {
    cuplyr_binding_dir(root, lock, row, minor)
  }
  # `source` and `problem` are the loaded binding's, else what the next load would
  # find now (not the message of an earlier attempt)
  state <- cuplyr_backend_state()
  built <- cuplyr_source_build(root, lock$platform, minor)
  structure(list(
    cache_dir = root,
    platform = lock$platform,
    r_version = minor,
    rapids = lock$rapids,
    cuda = lock$cuda,
    runtime_id = lock$runtime_id,
    runtime_installed = !is.na(runtime_path) && cuplyr_is_complete(runtime_path),
    runtime_path = runtime_path,
    binding_available = !is.null(row),
    binding_installed = !is.na(binding_path) && cuplyr_is_complete(binding_path),
    binding_path = binding_path,
    loaded_binding = if (state$loaded) state$path else NA_character_,
    binding_source = state$source,
    source_build_path = if (is.null(built)) NA_character_ else built$path,
    source_build_prefix = if (is.null(built)) NA_character_ else built$prefix,
    binding_error = state$problem
  ), class = "cuplyr_backend_info")
}

#' @export
print.cuplyr_backend_info <- function(x, ...) {
  yn <- function(b) if (isTRUE(b)) "installed" else "not installed"
  cat("<cuplyr backend>\n")
  cat("  cache:    ", x$cache_dir, "\n", sep = "")
  cat("  runtime:  RAPIDS ", x$rapids, ", CUDA ", x$cuda, " (", x$platform, ", id ", x$runtime_id,
      "): ", yn(x$runtime_installed), "\n", sep = "")
  cat("  binding:  R ", x$r_version, ": ",
      if (x$binding_available) yn(x$binding_installed) else "none published", "\n", sep = "")
  cat("  loaded:   ", if (is.na(x$loaded_binding)) "no binding loaded" else x$loaded_binding,
      "\n", sep = "")
  cat("  source:   ", if (is.na(x$binding_source)) "none" else x$binding_source, "\n", sep = "")
  if (!is.null(x$source_build_path) && !is.na(x$source_build_path)) {
    cat("  source build: built against ", x$source_build_prefix, " (", x$source_build_path, ")\n",
        sep = "")
  }
  if (!is.na(x$binding_error)) {
    cat("  problem:  ", x$binding_error, "\n", sep = "")
  }
  invisible(x)
}

# Audit one installed directory against its inventory. `expected` maps file names
# to the sha256 the current lock gives them.
cuplyr_audit_dir <- function(dir, expected) {
  inv_path <- file.path(dir, "inventory.tsv")
  if (!file.exists(inv_path)) {
    return(data.frame(path = inv_path, status = "missing", stringsAsFactors = FALSE))
  }
  inv <- utils::read.delim(inv_path, colClasses = "character", quote = "", na.strings = character())
  status <- vapply(seq_len(nrow(inv)), function(i) {
    full <- file.path(dir, inv$file[[i]])
    link <- cuplyr_readlink(full)
    if (nzchar(inv$link[[i]])) {
      if (!nzchar(link) && !file.exists(full)) return("missing")
      if (!identical(link, inv$link[[i]])) return("modified")
      if (!file.exists(full)) return("missing")
    } else {
      if (!file.exists(full)) return("missing")
      if (nzchar(link) || !identical(sprintf("%.0f", file.size(full)), inv$size[[i]]) ||
          !identical(cuplyr_sha256(full), inv$sha256[[i]])) {
        return("modified")
      }
    }
    lock_sha <- inv$lock_sha256[[i]]
    want <- expected[basename(inv$file[[i]])]
    if (nzchar(lock_sha) && !is.na(want) && !identical(unname(want), lock_sha)) {
      return("modified")
    }
    "ok"
  }, "")
  present <- list.files(dir, recursive = TRUE, all.files = TRUE, no.. = TRUE)
  extra <- setdiff(present, c(inv$file, "inventory.tsv", "COMPLETE"))
  data.frame(path = c(file.path(dir, inv$file), file.path(dir, extra)),
             status = c(status, rep("unexpected", length(extra))), stringsAsFactors = FALSE)
}

#' @rdname cuplyr_backend_info
#' @export
cuplyr_runtime_audit <- function() {
  lock <- cuplyr_runtime_lock()
  root <- cuplyr_cache_dir()
  minor <- cuplyr_r_minor()
  row <- cuplyr_binding_row(lock, minor)
  pins <- function(rows) {
    if (is.null(rows) || nrow(rows) == 0L) return(character())
    m <- do.call(rbind, lapply(rows$members, cuplyr_members))
    stats::setNames(m$sha256, basename(m$path))
  }
  results <- list()
  if (!is.na(lock$runtime_id)) {
    dir <- cuplyr_runtime_dir(root, lock)
    if (cuplyr_is_complete(dir)) {
      results[[length(results) + 1L]] <- cuplyr_audit_dir(dir, pins(lock$runtime_rows))
    }
    if (!is.null(row)) {
      dir <- cuplyr_binding_dir(root, lock, row, minor)
      if (cuplyr_is_complete(dir)) {
        results[[length(results) + 1L]] <- cuplyr_audit_dir(dir, pins(as.data.frame(row)))
      }
    }
  }
  if (length(results) == 0L) {
    cli::cli_alert_info("No cuplyr runtime or binding is installed in {.path {root}}")
    return(data.frame(path = character(), status = character(), stringsAsFactors = FALSE))
  }
  do.call(rbind, results)
}

# The lock directories of the cuplyr installations this session can see: the
# loaded package's and the one in every library.
cuplyr_visible_lock_dirs <- function() {
  dirs <- c(cuplyr_runtime_lock_dir(), file.path(.libPaths(), "cuplyr", "runtime"))
  unique(normalizePath(dirs[nzchar(dirs) & dir.exists(dirs)]))
}

# The locks with a runtime for `platform` of the cuplyr installations in sight,
# `own` (this package's) first. One that can't be read is left out.
cuplyr_visible_locks <- function(own, platform) {
  others <- lapply(cuplyr_visible_lock_dirs(), function(d) {
    tryCatch(cuplyr_runtime_lock(d, platform), error = function(e) NULL)
  })
  Filter(function(l) !is.null(l) && !is.na(l$runtime_id), c(list(own), others))
}

# The runtime and binding directories no lock in `locks` uses, as paths:
# bindings of R `minor` the locks don't list, any binding whose runtime is not
# installed, and runtimes no lock uses and no binding kept here needs. Bindings
# of other R versions are kept. Only reads.
cuplyr_cache_unused <- function(root, locks, platform, minor) {
  used_ids <- vapply(locks, function(l) l$runtime_id, "")
  used_pairs <- unlist(lapply(locks, function(l) {
    b <- l$binding_rows
    if (is.null(b)) return(character())
    on <- b$platform == platform & b$r_version == minor & b$runtime_id == l$runtime_id
    paste(substr(b$sha256[on], 1L, 16L), l$runtime_id)
  }))
  rt_root <- file.path(root, "runtime-v1", platform)
  bd_root <- file.path(root, "bindings-v1", platform)
  unused <- character()
  needed <- character()
  for (r in list.files(bd_root, pattern = "^r-[0-9.]+$")) {
    for (bid in list.files(file.path(bd_root, r))) {
      for (rid in list.files(file.path(bd_root, r, bid))) {
        drop <- !cuplyr_is_complete(file.path(rt_root, rid)) ||
          (identical(r, paste0("r-", minor)) && !paste(bid, rid) %in% used_pairs)
        if (drop) unused <- c(unused, file.path(bd_root, r, bid, rid)) else needed <- c(needed, rid)
      }
    }
  }
  ids <- list.files(rt_root, pattern = "^[0-9a-f]{16}$")
  c(unused, file.path(rt_root, setdiff(ids, c(used_ids, needed))))
}

# The source builds of R `minor` whose source id is neither this package's nor that of
# a cuplyr in a library. Builds of other R versions are kept. Only reads.
cuplyr_source_builds_unused <- function(root, platform, minor) {
  records <- file.path(.libPaths(), "cuplyr", "binding-source.sha256")
  others <- vapply(records[file.exists(records)], function(f) {
    # an empty record reads as no lines: it names no build
    tryCatch(trimws(readLines(f, n = 1L, warn = FALSE))[1L], error = function(e) NA_character_)
  }, "", USE.NAMES = FALSE)
  keep <- substr(c(cuplyr_source_hash(), others), 1L, 16L)
  dir <- file.path(root, "source-builds-v1", platform, paste0("r-", minor))
  ids <- list.files(dir, pattern = "^[0-9a-f]{16}$")
  file.path(dir, setdiff(ids, keep))
}

# The bytes of the regular files under `paths` (links not followed).
cuplyr_tree_size <- function(paths) {
  files <- unlist(lapply(paths, list.files, recursive = TRUE, all.files = TRUE, full.names = TRUE))
  sum(file.size(files[!nzchar(cuplyr_readlink(files))]), na.rm = TRUE)
}

# After an install, say how much space the runtimes and bindings no visible cuplyr
# uses take (an upgrade leaves the old ones).
cuplyr_say_unused <- function(root, lock, minor, quiet) {
  if (quiet) {
    return(invisible())
  }
  # a hint must not turn a finished install into a failure
  unused <- tryCatch(
    cuplyr_cache_unused(root, cuplyr_visible_locks(lock, lock$platform), lock$platform, minor),
    error = function(e) character()
  )
  if (length(unused) > 0L) {
    size <- format(structure(cuplyr_tree_size(unused), class = "object_size"), units = "auto")
    cuplyr_say(FALSE, paste0("Runtimes and bindings that no cuplyr installation uses take ", size,
                             " in the cache; cuplyr_cache_clean() removes them"))
  }
  invisible()
}

#' @rdname cuplyr_backend_info
#' @param all Remove everything cuplyr keeps in the cache (the runtime and
#'   binding directories, the source builds, the log of a failed source build
#'   and the leftovers of killed
#'   installs, which are the
#'   `.cuplyr-staging-*`, `.cuplyr-trash-*` and `.cuplyr-lock-*` directories;
#'   a `.cuplyr-lock-*` directory younger than 60 seconds may be another
#'   process's claim in flight and is kept),
#'   then the cache directory itself if that leaves it empty and it is not a
#'   symbolic link. Other files in it are never touched. The default removes
#'   only what no visible cuplyr installation uses: leftovers of interrupted
#'   installs, runtimes whose id none of their lockfiles gives, bindings of
#'   this R version they don't list, and source builds of this R version for
#'   binding sources no visible cuplyr has (an upgrade leaves the old build).
#'   Bindings and source builds of other R versions are left alone. It stops
#'   with an error, removing nothing, if this version of cuplyr's own lockfiles
#'   can't be read. On a platform it has no runtime lock for (only a source
#'   build serves it) it keeps the runtimes and bindings and removes the
#'   rest. To drop only a source build, so that the managed runtime is used
#'   again, remove its directory (`source_build_path` of `cuplyr_backend_info()`)
#'   or use `all = TRUE`, which also removes the managed runtime.
#' @param quiet Don't say so when waiting for a running install to finish.
#' @export
cuplyr_cache_clean <- function(all = FALSE, quiet = FALSE) {
  check_bool(all)
  check_bool(quiet)
  root <- cuplyr_cache_dir()
  if (!dir.exists(root)) {
    return(invisible(character()))
  }
  minor <- cuplyr_r_minor()
  platform <- cuplyr_platform_id()
  managed <- FALSE
  if (!all) {
    # Which runtimes are in use comes from the locks of the cuplyr installations in
    # sight. If this package's own can't be read, nothing can be said to be unused:
    # stop before anything is deleted. A platform with no lockfile (only a source
    # build serves it) has no managed runtime to judge, so that part is skipped.
    own <- tryCatch(cuplyr_runtime_lock(), error = function(e) NULL)
    if (is.null(own) || isTRUE(own$id_unavailable)) {
      cuplyr_install_abort(c(
        "cuplyr_cache_clean() can't tell which runtime this version of cuplyr uses, so it removes nothing.",
        i = paste0("Its lockfiles for ", platform, " are missing or unreadable.")
      ))
    }
    managed <- !is.na(own$runtime_id)
    if (managed) {
      locks <- cuplyr_visible_locks(own, platform)
    } else {
      cuplyr_say(quiet, paste0("This version of cuplyr has no runtime lock for ", platform,
                               ", so the runtimes and bindings in the cache are kept"))
    }
  }
  # as in cuplyr_install_run(): the release is registered first and shielded
  token <- cuplyr_lock_token()
  on.exit(suspendInterrupts(cuplyr_lock_release(root, token)), add = TRUE)
  cuplyr_lock_acquire(root, token, quiet)
  removed <- cuplyr_remove_leftovers(root)
  # Each path is moved to a trash name first, then deleted, so that a failed or
  # interrupted delete can't leave a half-deleted directory under its own name
  # (a COMPLETE marker with the libraries gone).
  drop <- function(paths) {
    paths <- paths[file.exists(paths) | nzchar(cuplyr_readlink(paths))]
    for (path in paths) {
      gone <- file.path(root, cuplyr_scratch_name("trash"))
      if (!file.rename(path, gone)) {
        cuplyr_install_abort(paste0("could not remove ", path))
      }
      removed <<- c(removed, path)
      if (unlink(gone, recursive = TRUE) != 0L) {
        rlang::warn(paste0("could not delete ", gone, "; the next install or cuplyr_cache_clean() ",
                           "tries again"))
      }
    }
  }
  empty <- function(dir) dir.exists(dir) && length(list.files(dir, all.files = TRUE, no.. = TRUE)) == 0L
  if (all) {
    drop(file.path(root, c("runtime-v1", "bindings-v1", "source-builds-v1", cuplyr_failed_log_name)))
    # Our own lock last, then the directory itself if nothing else is in it. A
    # root named through a symlink stays: removing the link's target would leave
    # the link dangling.
    cuplyr_lock_release(root, token)
    if (!nzchar(cuplyr_readlink(cuplyr_cache_dir(resolve = FALSE))) && empty(root) &&
        file.remove(root)) {
      removed <- c(removed, root)
    }
    return(invisible(removed))
  }
  drop(c(if (managed) cuplyr_cache_unused(root, locks, platform, minor),
         cuplyr_source_builds_unused(root, platform, minor)))
  # and the directories of binding ids and R versions that this left empty
  sb_root <- file.path(root, "source-builds-v1", platform)
  for (r in list.files(sb_root, pattern = "^r-[0-9.]+$", full.names = TRUE)) {
    if (empty(r)) file.remove(r)
  }
  bd_root <- file.path(root, "bindings-v1", platform)
  for (r in list.files(bd_root, pattern = "^r-[0-9.]+$", full.names = TRUE)) {
    for (bid in list.files(r, full.names = TRUE)) {
      if (empty(bid)) file.remove(bid)
    }
    if (empty(r)) file.remove(r)
  }
  invisible(removed)
}
