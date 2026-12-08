# #251: binding rows are keyed on the runtime lock they were built against.
#
# A row of inst/runtime/binding.tsv records, in a `runtime_id` column right
# after `source_sha256`, the runtime id (cuplyr_runtime_id(): the id that names
# the runtime's cache directory) of the wheel lock its binding was compiled
# against. So:
#
#   - the loader picks only a row of the lock the package ships; after a
#     runtime-lock change the old rows are never picked
#   - tools/binding/runtime-id makes the same id in bash (the publish runners
#     have no R), binding-row writes it, check-rows wants it in every row and
#     merge-rows drops the rows of another runtime
#   - a shipped row of another runtime fails the check at the end of this file
#     (a runtime-lock change that leaves the old rows in place)
#
# No GPU, no network. The tests of the tools/binding/ scripts need a source
# checkout (tools/ is not shipped) and skip elsewhere.

p251_columns <- c("platform", "r_version", "cuplyr_version", "source_sha256", "runtime_id",
                  "filename", "url", "size", "sha256", "members")

p251_hash <- function(ch) strrep(ch, 64L)

p251_skip_unless_hash <- function() {
  skip_if(is.null(cuplyr:::cuplyr_tools_sha256()) && !requireNamespace("digest", quietly = TRUE),
          "this R can hash neither with tools::sha256sum() nor with digest")
}

p251_root <- function() {
  root <- testthat::test_path("..", "..")
  if (!file.exists(file.path(root, "DESCRIPTION")) ||
      !dir.exists(file.path(root, "tools", "binding"))) {
    testthat::skip("not in a source checkout; tools/ is not shipped")
  }
  normalizePath(root)
}

p251_skip_unless <- function(tools) {
  skip_if_not(identical(Sys.info()[["sysname"]], "Linux"), "Linux only")
  for (tool in tools) {
    skip_if(!nzchar(Sys.which(tool)), paste(tool, "not available"))
  }
}

p251_script <- function(name) {
  path <- file.path(p251_root(), "tools", "binding", name)
  if (!file.exists(path)) stop("tools/binding/", name, " does not exist", call. = FALSE)
  path
}

# Run a tools/binding/ bash script: list(status, stdout, stderr).
p251_run <- function(name, args = character(), env = character()) {
  out <- tempfile("p251-out-")
  err <- tempfile("p251-err-")
  cmd <- paste(c("umask 022;", env, "exec bash", shQuote(p251_script(name)),
                 vapply(args, shQuote, "")), collapse = " ")
  status <- suppressWarnings(system2("bash", c("-c", shQuote(cmd)), stdout = out, stderr = err))
  list(status = as.integer(status),
       stdout = readLines(out, warn = FALSE),
       stderr = paste(readLines(err, warn = FALSE), collapse = "\n"))
}

p251_sha <- function(path) sub(" .*$", "", system2("sha256sum", shQuote(path), stdout = TRUE)[[1L]])

p251_read_tsv <- function(path) {
  utils::read.delim(path, colClasses = "character", quote = "", comment.char = "",
                    na.strings = character(), check.names = FALSE)
}

p251_write_tsv <- function(x, path) {
  utils::write.table(x, path, sep = "\t", quote = FALSE, row.names = FALSE)
}

# One binding.tsv row (no header), ten tab-separated fields.
p251_row <- function(minor, runtime_id, src = p251_hash("a"), sha = p251_hash("b"),
                     version = "0.3.0", platform = "linux-x86_64", tag = "binding-0.3.0") {
  file <- sprintf("cuplyr-binding-%s-r%s-%s.zip", version, minor, platform)
  paste(platform, minor, version, src, runtime_id, file,
        paste0("https://github.com/o/r/releases/download/", tag, "/", file),
        "123456", sha, paste0("cuplyr.so=", p251_hash("c")), sep = "\t")
}

# A lock directory: the package's runtime.dcf and linux-x86_64.tsv, and a
# binding.tsv with `rows` under the ten-column header.
p251_lock_dir <- function(rows = character(), env = parent.frame()) {
  dir <- withr::local_tempdir("p251-lock-", .local_envir = env)
  src <- cuplyr:::cuplyr_runtime_lock_dir()
  stopifnot(file.copy(file.path(src, c("runtime.dcf", "linux-x86_64.tsv")), dir))
  p251_write_rows(dir, rows)
  dir
}

p251_write_rows <- function(dir, rows) {
  writeLines(c(paste(p251_columns, collapse = "\t"), rows), file.path(dir, "binding.tsv"))
}

p251_lock <- function(dir) cuplyr:::cuplyr_runtime_lock(dir, "linux-x86_64")

# A runtime id that is not `id`.
p251_other_id <- function(id) if (identical(id, "0123456789abcdef")) "fedcba9876543210" else "0123456789abcdef"

# A new libcudf patch release in the lock of `dir`: the libcudf row's version,
# file name, size and sha256 change.
p251_bump_libcudf <- function(dir) {
  path <- file.path(dir, "linux-x86_64.tsv")
  x <- p251_read_tsv(path)
  i <- which(x$component == "libcudf")
  stopifnot(length(i) == 1L)
  x$version[[i]] <- "26.10.3"
  x$filename[[i]] <- sub("26.10.2", "26.10.3", x$filename[[i]], fixed = TRUE)
  x$size[[i]] <- "301358310"
  x$sha256[[i]] <- p251_hash("9")
  p251_write_tsv(x, path)
}

# The rows of binding.tsv in `dir` whose runtime id is not the id of their
# platform's lock in `dir` (or whose platform has no lock there).
p251_stale_rows <- function(dir) {
  rows <- p251_read_tsv(file.path(dir, "binding.tsv"))
  stale <- logical(nrow(rows))
  for (p in unique(rows$platform)) {
    on <- rows$platform == p
    id <- if (file.exists(file.path(dir, paste0(p, ".tsv")))) {
      cuplyr:::cuplyr_runtime_lock(dir, p)$runtime_id
    } else {
      NA_character_
    }
    stale[on] <- is.na(id) | rows$runtime_id[on] != id
  }
  rows[stale, , drop = FALSE]
}

# --- the row format and the loader ----------------------------------------------------

test_that("binding.tsv has a runtime_id column after source_sha256, in the code and in the shipped file", {
  expect_identical(cuplyr:::cuplyr_binding_columns, p251_columns)
  header <- readLines(file.path(cuplyr:::cuplyr_runtime_lock_dir(), "binding.tsv"), n = 1L, warn = FALSE)
  expect_identical(strsplit(header, "\t", fixed = TRUE)[[1L]], p251_columns)
})

test_that("the loader picks only a row built against the lock it ships", {
  p251_skip_unless_hash()
  dir <- p251_lock_dir()
  rid <- p251_lock(dir)$runtime_id
  expect_match(rid, "^[0-9a-f]{16}$")
  other <- p251_other_id(rid)
  src <- p251_hash("a")

  # the only row for this platform, R minor and source is for another runtime
  p251_write_rows(dir, p251_row("4.6", other, src))
  lock <- p251_lock(dir)
  expect_identical(lock$binding_rows$runtime_id, other)
  expect_null(cuplyr:::cuplyr_binding_row(lock, minor = "4.6", source = src))

  # a stale row first and the current one after it: the current one, whatever the order
  p251_write_rows(dir, c(p251_row("4.6", other, src, sha = p251_hash("1")),
                         p251_row("4.6", rid, src, sha = p251_hash("2"))))
  lock <- p251_lock(dir)
  hit <- cuplyr:::cuplyr_binding_row(lock, minor = "4.6", source = src)
  expect_false(is.null(hit))
  expect_identical(hit$runtime_id, rid)
  expect_identical(hit$sha256, p251_hash("2"))
  # its directory is the lock's runtime's
  expect_identical(basename(cuplyr:::cuplyr_binding_dir("/cache", lock, hit, "4.6")), rid)

  # other R minors and sources still don't match
  expect_null(cuplyr:::cuplyr_binding_row(lock, minor = "4.5", source = src))
  expect_null(cuplyr:::cuplyr_binding_row(lock, minor = "4.6", source = p251_hash("d")))
})

test_that("after a runtime-lock change, the rows built against the old lock are never picked and count as stale", {
  p251_skip_unless_hash()
  dir <- p251_lock_dir()
  old <- p251_lock(dir)$runtime_id
  src <- p251_hash("a")
  p251_write_rows(dir, c(p251_row("4.5", old, src), p251_row("4.6", old, src)))
  expect_false(is.null(cuplyr:::cuplyr_binding_row(p251_lock(dir), minor = "4.6", source = src)))
  expect_identical(nrow(p251_stale_rows(dir)), 0L)

  # a new libcudf patch release that leaves inst/binding/ (the source hash) as it was
  p251_bump_libcudf(dir)
  lock <- p251_lock(dir)
  expect_false(identical(lock$runtime_id, old))
  expect_null(cuplyr:::cuplyr_binding_row(lock, minor = "4.6", source = src))
  expect_null(cuplyr:::cuplyr_binding_row(lock, minor = "4.5", source = src))
  # the check on the shipped rows below calls both stale
  expect_identical(p251_stale_rows(dir)$r_version, c("4.5", "4.6"))
})

test_that("cuplyr_backend_info() has no binding for this R when the only row is for another runtime", {
  p251_skip_unless_hash()
  src <- cuplyr:::cuplyr_source_hash()
  skip_if(is.na(src), "no binding-source.sha256")
  withr::local_envvar(CUPLYR_CACHE_DIR = withr::local_tempdir("p251-cache-"))
  minor <- cuplyr:::cuplyr_r_minor()
  dir <- p251_lock_dir()
  rid <- p251_lock(dir)$runtime_id
  p179_use_lock(dir)
  # the rows are for linux-x86_64: the loader looks them up for that platform on any machine
  local_mocked_bindings(cuplyr_platform = function() list(os = "Linux", arch = "x86_64", glibc = "2.35"))

  p251_write_rows(dir, p251_row(minor, p251_other_id(rid), src))
  info <- cuplyr:::cuplyr_backend_info()
  expect_false(info$binding_available)
  expect_true(is.na(info$binding_path))

  p251_write_rows(dir, p251_row(minor, rid, src))
  info <- cuplyr:::cuplyr_backend_info()
  expect_true(info$binding_available)
  expect_identical(basename(info$binding_path), rid)
})

# --- the scripts ---------------------------------------------------------------------

test_that("tools/binding/runtime-id prints the id cuplyr_runtime_id() makes, from the runtime and tool rows only", {
  p251_skip_unless(c("bash", "awk", "sort", "sha256sum"))
  p251_skip_unless_hash()
  root <- p251_root()
  shipped <- file.path(root, "inst", "runtime")
  res <- p251_run("runtime-id", file.path(shipped, "linux-x86_64.tsv"))
  expect_identical(res$status, 0L, info = res$stderr)
  expect_identical(res$stdout, cuplyr:::cuplyr_runtime_lock(shipped, "linux-x86_64")$runtime_id)

  dir <- p251_lock_dir()
  lockfile <- file.path(dir, "linux-x86_64.tsv")
  base_id <- p251_lock(dir)$runtime_id
  run_id <- function() {
    r <- p251_run("runtime-id", lockfile)
    expect_identical(r$status, 0L, info = r$stderr)
    r$stdout
  }
  expect_identical(run_id(), base_id)

  # a runtime row changes: a new id, the same as R's
  p251_bump_libcudf(dir)
  new_id <- p251_lock(dir)$runtime_id
  expect_false(identical(new_id, base_id))
  expect_identical(run_id(), new_id)

  # a build row or a URL changes: the id stays, as in R
  x <- p251_read_tsv(lockfile)
  x$sha256[x$role == "build"][[1L]] <- p251_hash("8")
  x$url <- sub("https://files.pythonhosted.org/", "https://mirror.example.org/", x$url, fixed = TRUE)
  p251_write_tsv(x, lockfile)
  expect_identical(p251_lock(dir)$runtime_id, new_id)
  expect_identical(run_id(), new_id)

  # not a wheel lock
  bad <- tempfile("p251-bad-", fileext = ".tsv")
  writeLines(c("platform\tr_version", "linux-x86_64\t4.6"), bad)
  expect_false(p251_run("runtime-id", bad)$status == 0L)
  expect_false(p251_run("runtime-id", file.path(dir, "no-such.tsv"))$status == 0L)
})

# A binding zip for R `minor` packed by pack-binding (the bytes don't matter).
p251_zip <- function(minor, dir = tempfile("p251-zipdir-"), version = "0.3.0") {
  pack <- tempfile("p251-pack-")
  dir.create(pack)
  dir.create(dir, showWarnings = FALSE)
  writeBin(as.raw(c(0x7f, 0x45, 0x4c, 0x46, as.integer(charToRaw(minor)), rep(0:255, 4L))),
           file.path(pack, "cuplyr.so"))
  writeLines(c("Package: cuplyr", paste0("Version: ", version), paste0("R-Minor: ", minor)),
             file.path(pack, "binding.dcf"))
  zip <- file.path(dir, sprintf("cuplyr-binding-%s-r%s-linux-x86_64.zip", version, minor))
  res <- p251_run("pack-binding", c(zip, pack), env = "SOURCE_DATE_EPOCH=1764547200")
  stopifnot(identical(res$status, 0L))
  zip
}

p251_binding_row_args <- function(zip, minor, src = p251_hash("a"), runtime_id = NULL) {
  c("--zip", zip, "--r-version", minor, "--cuplyr-version", "0.3.0", "--source-sha256", src,
    if (!is.null(runtime_id)) c("--runtime-id", runtime_id),
    "--url-base", "https://github.com/o/r/releases/download/binding-0.3.0")
}

test_that("binding-row writes the runtime id as the fifth field, and wants a well-formed one", {
  p251_skip_unless(c("bash", "zip", "unzip", "sha256sum"))
  zip <- p251_zip("4.6")
  rid <- "0123456789abcdef"
  res <- p251_run("binding-row", p251_binding_row_args(zip, "4.6", runtime_id = rid))
  expect_identical(res$status, 0L, info = res$stderr)
  expect_length(res$stdout, 1L)
  fields <- strsplit(res$stdout[[1L]], "\t", fixed = TRUE)[[1L]]
  expect_length(fields, 10L)
  row <- as.list(stats::setNames(fields, p251_columns))
  expect_identical(row$runtime_id, rid)
  expect_identical(row$source_sha256, p251_hash("a"))
  expect_identical(row$filename, basename(zip))
  expect_identical(row$sha256, p251_sha(zip))

  for (bad in list(NULL, "0123456789abcde", "0123456789ABCDEF", "0123456789abcdeg", p251_hash("a"))) {
    res <- p251_run("binding-row", p251_binding_row_args(zip, "4.6", runtime_id = bad))
    expect_false(res$status == 0L, info = deparse(bad))
    expect_length(res$stdout, 0L)
  }
})

# The downloaded artifacts of a run: binding-r<minor>/{binding.tsv, the zip},
# each row made by binding-row with `runtime_id`.
p251_artifacts <- function(runtime_id, minors = c("4.3", "4.4", "4.5", "4.6"), src = p251_hash("a")) {
  dir <- tempfile("p251-art-")
  dir.create(dir)
  for (m in minors) {
    art <- file.path(dir, paste0("binding-r", m))
    zip <- p251_zip(m, art)
    res <- p251_run("binding-row", p251_binding_row_args(zip, m, src, runtime_id))
    stopifnot(identical(res$status, 0L))
    writeLines(res$stdout, file.path(art, "binding.tsv"))
  }
  dir
}

p251_check_rows <- function(art, runtime_id = NULL, src = p251_hash("a")) {
  out <- tempfile("p251-rows-", fileext = ".tsv")
  res <- p251_run("check-rows", c("--minors", "4.3 4.4 4.5 4.6", "--source-sha256", src,
                                  if (!is.null(runtime_id)) c("--runtime-id", runtime_id),
                                  "--artifacts", art, "--out", out))
  res$out <- out
  res
}

test_that("check-rows wants every row built against the runtime id it is given", {
  p251_skip_unless(c("bash", "zip", "unzip", "sha256sum"))
  a <- "0123456789abcdef"
  b <- "fedcba9876543210"
  art <- p251_artifacts(a)

  ok <- p251_check_rows(art, a)
  expect_identical(ok$status, 0L, info = ok$stderr)
  rows <- readLines(ok$out)
  expect_length(rows, 4L)
  expect_true(all(vapply(strsplit(rows, "\t", fixed = TRUE), `[[`, "", 5L) == a))

  wrong <- p251_check_rows(art, b)
  expect_false(wrong$status == 0L)
  expect_match(wrong$stderr, a, fixed = TRUE)
  expect_false(file.exists(wrong$out))

  # the runtime id is required
  expect_false(p251_check_rows(art, NULL)$status == 0L)
  expect_false(p251_check_rows(art, "abc")$status == 0L)

  # one build against another lock among four good ones
  f <- file.path(art, "binding-r4.5", "binding.tsv")
  fields <- strsplit(readLines(f), "\t", fixed = TRUE)[[1L]]
  fields[[5L]] <- b
  writeLines(paste(fields, collapse = "\t"), f)
  mixed <- p251_check_rows(art, a)
  expect_false(mixed$status == 0L)
  expect_match(mixed$stderr, "binding-r4.5", fixed = TRUE)
})

p251_merge_lock <- function(rows = character()) {
  path <- file.path(tempfile("p251-merge-"), "binding.tsv")
  dir.create(dirname(path))
  writeLines(c(paste(p251_columns, collapse = "\t"), rows), path)
  path
}

p251_rowfile <- function(rows) {
  path <- tempfile("p251-rows-", fileext = ".tsv")
  writeLines(rows, path)
  path
}

test_that("merge-rows drops the rows of another runtime and refuses new rows of two runtimes", {
  p251_skip_unless(c("bash", "awk", "sort"))
  a <- "0123456789abcdef"
  x <- "fedcba9876543210"
  src <- p251_hash("a")
  lock <- p251_merge_lock(c(p251_row("4.2", a, src), p251_row("4.5", x, src)))
  res <- p251_run("merge-rows", c(lock, p251_rowfile(p251_row("4.6", a, src))))
  expect_identical(res$status, 0L, info = res$stderr)
  got <- p251_read_tsv(lock)
  expect_identical(names(got), p251_columns)
  expect_identical(got$r_version, c("4.2", "4.6"))
  expect_true(all(got$runtime_id == a))
  expect_identical(names(cuplyr:::cuplyr_read_tsv(lock, cuplyr:::cuplyr_binding_columns)), p251_columns)

  # new rows built against two runtimes, or in the nine-column format: refused, the lock as it was
  cases <- list(
    two_runtimes = c(p251_row("4.5", a, src), p251_row("4.6", x, src)),
    bad_runtime_id = p251_row("4.6", "ABC", src),
    nine_fields = sub(paste0("\t", a), "", p251_row("4.6", a, src), fixed = TRUE)
  )
  for (case in names(cases)) {
    lock <- p251_merge_lock(p251_row("4.2", a, src))
    before <- p251_sha(lock)
    res <- p251_run("merge-rows", c(lock, p251_rowfile(cases[[case]])))
    expect_false(res$status == 0L, info = case)
    expect_identical(p251_sha(lock), before, info = case)
  }
})

test_that("the build and both row checks of the workflow use the lock's runtime id", {
  skip_if_not_installed("yaml")
  root <- p251_root()
  ci <- paste(readLines(file.path(root, "tools", "binding", "ci-build"), warn = FALSE), collapse = "\n")
  ci <- gsub("\\\\\n[[:space:]]*", " ", ci)
  expect_match(ci, "tools/binding/runtime-id", fixed = TRUE)
  expect_match(ci, "binding-row[^\n]*--runtime-id")

  wf <- yaml::read_yaml(file.path(root, ".github", "workflows", "binding.yaml"))
  step_run <- function(job, pattern) {
    hit <- Filter(function(s) is.character(s$name) && grepl(pattern, s$name, fixed = TRUE),
                  wf$jobs[[job]]$steps)
    expect_length(hit, 1L)
    gsub("\\\\\n[[:space:]]*", " ", hit[[1L]]$run)
  }
  for (run in list(step_run("publish-dry-run", "Check the rows"),
                   step_run("publish", "Check the tag against main"))) {
    expect_match(run, "check-rows[^\n]*--runtime-id")
    expect_match(run, "tools/binding/runtime-id", fixed = TRUE)
  }

  smoke <- paste(readLines(file.path(root, "tools", "binding", "smoke-test.R"), warn = FALSE), collapse = "\n")
  expect_match(smoke, "runtime_id", fixed = TRUE)
})

# --- the check: no shipped row of another runtime ------------------------------------

test_that("every row of the shipped binding.tsv is for the runtime lock the package ships", {
  # A runtime-lock change (a new wheel in inst/runtime/<platform>.tsv) needs a new
  # binding release: until its lockfile pull request lands, remove the old rows
  # (no install would pick them).
  p251_skip_unless_hash()
  stale <- p251_stale_rows(cuplyr:::cuplyr_runtime_lock_dir())
  expect_identical(nrow(stale), 0L,
                   info = paste("rows built against another runtime lock:",
                                paste(stale$platform, stale$r_version, stale$runtime_id, collapse = "; ")))
})
