# #181: the binding is built per R minor version by a GitHub Actions workflow
# (.github/workflows/binding.yaml) inside manylinux_2_28, packed into a
# deterministic zip, described by one inst/runtime/binding.tsv row, smoke-tested
# without a GPU, and published as a draft release plus a lockfile pull request.
#
# These tests check the workflow's shape and the helper scripts in
# tools/binding/ with small local fixtures (cc-built ELF libraries, fake
# wheels served from file:// URLs). No GPU, no network, no container: the real
# builds are the workflow's own runs. Everything here needs a source checkout
# (.github/ and tools/ are not in the built package), so it skips elsewhere.

b181_root <- function() {
  root <- testthat::test_path("..", "..")
  if (!file.exists(file.path(root, "DESCRIPTION")) ||
      !dir.exists(file.path(root, ".github")) ||
      !dir.exists(file.path(root, "tools", "binding"))) {
    testthat::skip("not in a source checkout; .github/ and tools/ are not shipped")
  }
  normalizePath(root)
}

b181_skip_unless <- function(tools) {
  skip_if_not(identical(Sys.info()[["sysname"]], "Linux"), "Linux only")
  for (tool in tools) {
    skip_if(!nzchar(Sys.which(tool)), paste(tool, "not available"))
  }
}

b181_script <- function(name) {
  path <- file.path(b181_root(), "tools", "binding", name)
  if (!file.exists(path)) {
    stop("tools/binding/", name, " does not exist", call. = FALSE)
  }
  path
}

# Run a tools/binding/ bash script: list(status, stdout, stderr). `env`:
# "NAME=value" strings; `umask`: the umask the script starts with.
b181_run <- function(name, args = character(), env = character(), umask = "022") {
  path <- b181_script(name)
  out <- tempfile("b181-out-")
  err <- tempfile("b181-err-")
  cmd <- paste(c(sprintf("umask %s;", umask), env, "exec bash", shQuote(path),
                 vapply(args, shQuote, "")), collapse = " ")
  status <- suppressWarnings(system2("bash", c("-c", shQuote(cmd)), stdout = out, stderr = err))
  list(status = as.integer(status),
       stdout = readLines(out, warn = FALSE),
       stderr = paste(readLines(err, warn = FALSE), collapse = "\n"))
}

b181_sha <- function(path) {
  sub(" .*$", "", system2("sha256sum", shQuote(path), stdout = TRUE)[[1L]])
}

b181_text <- function(path) paste(readLines(path, warn = FALSE), collapse = "\n")

# The workflow, parsed. YAML 1.1 reads the key `on` as TRUE; it is renamed back.
b181_workflow <- function() {
  path <- file.path(b181_root(), ".github", "workflows", "binding.yaml")
  if (!file.exists(path)) {
    stop(".github/workflows/binding.yaml does not exist", call. = FALSE)
  }
  skip_if_not_installed("yaml")
  wf <- yaml::read_yaml(path)
  names(wf)[names(wf) == "TRUE"] <- "on"
  wf
}

# The workflow's text plus every script in tools/binding/, with shell line
# continuations joined, so a command split over lines reads as one.
b181_all_text <- function() {
  root <- b181_root()
  files <- c(file.path(root, ".github", "workflows", "binding.yaml"),
             list.files(file.path(root, "tools", "binding"), full.names = TRUE))
  files <- files[file.exists(files) & !dir.exists(files)]  # not tools/binding/licenses/
  gsub("\\\\\n[[:space:]]*", " ", paste(vapply(files, b181_text, ""), collapse = "\n"))
}

b181_job_runs <- function(job) {
  paste(unlist(lapply(job$steps, function(s) s$run)), collapse = "\n")
}

# --- the workflow ------------------------------------------------------------------

test_that("the workflow is dispatched by hand, checks pull requests that touch the binding, and has no push trigger", {
  wf <- b181_workflow()
  on <- wf$on
  expect_true("workflow_dispatch" %in% names(on))
  expect_false("push" %in% names(on))
  expect_false(any(c("pull_request_target", "workflow_run", "schedule") %in% names(on)))
  expect_true("pull_request" %in% names(on))
  paths <- unlist(on$pull_request$paths)
  for (p in c(".github/workflows/binding.yaml", "tools/binding/**", "inst/binding/**",
              "inst/runtime/**")) {
    expect_true(p %in% paths, info = p)
  }
})

test_that("the workflow's default token is read-only", {
  wf <- b181_workflow()
  expect_identical(wf$permissions, list(contents = "read"))
})

test_that("the build job covers R 4.3 to 4.6, one job per minor, from the Depends floor", {
  wf <- b181_workflow()
  build <- wf$jobs$build
  expect_false(is.null(build))
  r <- unlist(build$strategy$matrix$r)
  expect_true(all(grepl("^[0-9]+\\.[0-9]+\\.[0-9]+$", r)), info = paste(r, collapse = " "))
  minors <- sub("^([0-9]+\\.[0-9]+)\\..*$", "\\1", r)
  expect_setequal(minors, c("4.3", "4.4", "4.5", "4.6"))
  expect_false(anyDuplicated(minors) > 0)
  desc <- unname(read.dcf(file.path(b181_root(), "DESCRIPTION"), fields = "Depends")[1, 1])
  floor <- regmatches(desc, regexpr("R \\(>= [0-9.]+\\)", desc))
  floor_minor <- sub("^R \\(>= ([0-9]+\\.[0-9]+).*$", "\\1", floor)
  expect_identical(min(numeric_version(minors)), numeric_version(floor_minor))
  expect_identical(build$strategy$`fail-fast`, FALSE)
})

test_that("the build runs on ubuntu-latest inside manylinux_2_28 pinned by digest, with no write permission", {
  wf <- b181_workflow()
  build <- wf$jobs$build
  expect_identical(build$`runs-on`, "ubuntu-latest")
  image <- if (is.list(build$container)) build$container$image else build$container
  expect_match(image, "^quay\\.io/pypa/manylinux_2_28_x86_64@sha256:[0-9a-f]{64}$")
  expect_false(any(unlist(build$permissions) == "write"))
})

test_that("only the publish job writes, and only for a dispatch on a binding-* tag", {
  wf <- b181_workflow()
  pub <- wf$jobs$publish
  expect_false(is.null(pub))
  expect_true("build" %in% unlist(pub$needs))
  cond <- pub[["if"]]
  expect_match(cond, "workflow_dispatch", fixed = TRUE)
  expect_true(grepl("github.ref_type == 'tag'", cond, fixed = TRUE) ||
                grepl("refs/tags/", cond, fixed = TRUE), info = cond)
  expect_match(cond, "binding-", fixed = TRUE)
  perms <- pub$permissions
  expect_setequal(names(perms), c("contents", "pull-requests", "id-token", "attestations"))
  expect_true(all(unlist(perms) == "write"))
  others <- setdiff(names(wf$jobs), "publish")
  for (j in others) {
    expect_false(any(unlist(wf$jobs[[j]]$permissions) == "write"), info = j)
  }
})

test_that("every action is pinned to a commit and the only secret is GITHUB_TOKEN", {
  wf <- b181_workflow()
  uses <- unlist(lapply(wf$jobs, function(j) lapply(j$steps, function(s) s$uses)))
  expect_true(length(uses) > 0)
  expect_true(all(grepl("@[0-9a-f]{40}$", uses)), info = paste(uses, collapse = ", "))
  expect_true(any(startsWith(unlist(lapply(wf$jobs$publish$steps, function(s) s$uses)),
                             "actions/attest-build-provenance@")))
  txt <- b181_text(file.path(b181_root(), ".github", "workflows", "binding.yaml"))
  secrets <- regmatches(txt, gregexpr("secrets\\.[A-Za-z_][A-Za-z0-9_]*", txt))[[1]]
  expect_true(all(secrets == "secrets.GITHUB_TOKEN"), info = paste(unique(secrets), collapse = ", "))
})

test_that("the release is a draft, never published by the workflow, and the rows go to a pull request", {
  txt <- b181_all_text()
  expect_match(txt, "gh release create[^\n]*--draft")
  expect_false(grepl("--draft=false", txt, fixed = TRUE))
  expect_false(grepl("gh release edit", txt, fixed = TRUE))
  expect_match(txt, "gh pr create", fixed = TRUE)
  expect_match(txt, "merge-rows", fixed = TRUE)
})

test_that("the build uses Posit's R, the locked wheels through cuplyr's own fetch code, and checks the glibc floor", {
  txt <- b181_all_text()
  for (needle in c("cdn.posit.co/r/centos-8", "fetch-deps.R", "fetch-wheels",
                   "CUPLYR_WHEEL_PREFIX", "patchelf", "check-elf", "--max-glibc",
                   "Minimum-glibc", "binding-source.sha256", "cuplyr_binding_source_hash",
                   "pack-binding", "binding-row", "SOURCE_DATE_EPOCH", "stub-libcuda",
                   "smoke-test.R", "upload-artifact")) {
    expect_true(grepl(needle, txt, fixed = TRUE), info = needle)
  }
})

test_that("the smoke test installs from a file:// mirror and checks the load without a GPU", {
  txt <- b181_text(b181_script("smoke-test.R"))
  for (needle in c("cuplyr_install(", "file://", "reinstall = TRUE", "cuplyr_install_warning",
                   "has_gpu()", "cuplyr_build_versions", "cuplyr_runtime_audit",
                   "CUPLYR_BINDING")) {
    expect_true(grepl(needle, txt, fixed = TRUE), info = needle)
  }
})

test_that("RELEASING.md tells maintainers how to run a binding release", {
  path <- file.path(b181_root(), ".github", "RELEASING.md")
  expect_true(file.exists(path))
  txt <- b181_text(path)
  for (needle in c("binding.yaml", "gh workflow run", "--ref", "binding-", "draft",
                   "Allow GitHub Actions to create and approve pull requests",
                   "GITHUB_TOKEN", "#185")) {
    expect_true(grepl(needle, txt, fixed = TRUE), info = needle)
  }
})

# --- pack-binding ------------------------------------------------------------------

b181_pack_dir <- function(mtime, mode_so = "755", mode_dcf = "644") {
  d <- tempfile("b181-pack-")
  dir.create(d)
  writeBin(as.raw(c(0x7f, 0x45, 0x4c, 0x46, rep(0:255, 4L))), file.path(d, "cuplyr.so"))
  writeLines(c("Package: cuplyr", "Version: 0.3.0", "R-Minor: 4.6"), file.path(d, "binding.dcf"))
  Sys.chmod(file.path(d, "cuplyr.so"), mode_so, use_umask = FALSE)
  Sys.chmod(file.path(d, "binding.dcf"), mode_dcf, use_umask = FALSE)
  Sys.setFileTime(file.path(d, c("cuplyr.so", "binding.dcf")), mtime)
  d
}

test_that("pack-binding writes the same zip for the same bytes, whatever the mtimes, modes, umask and time zone", {
  b181_skip_unless(c("zip", "unzip", "sha256sum"))
  epoch <- "1764547200" # 2025-12-01 00:00:00 UTC
  d1 <- b181_pack_dir(as.POSIXct("2020-01-02 03:04:05", tz = "UTC"))
  d2 <- b181_pack_dir(as.POSIXct("2024-06-07 08:09:10", tz = "UTC"), "700", "600")
  z1 <- tempfile(fileext = ".zip")
  z2 <- tempfile(fileext = ".zip")
  r1 <- b181_run("pack-binding", c(z1, d1), env = c(paste0("SOURCE_DATE_EPOCH=", epoch), "TZ=UTC"))
  r2 <- b181_run("pack-binding", c(z2, d2), env = c(paste0("SOURCE_DATE_EPOCH=", epoch), "TZ=Asia/Tokyo"),
                 umask = "077")
  expect_identical(r1$status, 0L, info = r1$stderr)
  expect_identical(r2$status, 0L, info = r2$stderr)
  expect_identical(b181_sha(z1), b181_sha(z2))

  # the licence file is the third member (#313; test-parity-313-licences.R checks it)
  expect_identical(system2("unzip", c("-Z1", shQuote(z1)), stdout = TRUE),
                   c("binding.dcf", "cuplyr.so", "THIRD-PARTY-LICENSES.txt"))
  info <- system2("unzip", c("-Z", "-T", shQuote(z1)), stdout = TRUE)
  so_line <- grep(" cuplyr\\.so$", info, value = TRUE)
  dcf_line <- grep(" binding\\.dcf$", info, value = TRUE)
  expect_length(so_line, 1L)
  expect_length(dcf_line, 1L)
  expect_match(so_line, "^-rwxr-xr-x")
  expect_match(dcf_line, "^-rw-r--r--")
  # stored as the epoch in UTC
  expect_match(so_line, " 20251201\\.000000 ")
  expect_match(dcf_line, " 20251201\\.000000 ")
  # the content goes in unchanged
  out <- tempfile("b181-unz-")
  utils::unzip(z1, exdir = out)
  expect_identical(b181_sha(file.path(out, "cuplyr.so")), b181_sha(file.path(d1, "cuplyr.so")))
})

test_that("pack-binding refuses a missing SOURCE_DATE_EPOCH, a missing cuplyr.so and extra files", {
  b181_skip_unless(c("zip", "unzip", "sha256sum"))
  epoch <- "SOURCE_DATE_EPOCH=1764547200"
  d <- b181_pack_dir(as.POSIXct("2021-03-04 05:06:08", tz = "UTC"))
  z <- tempfile(fileext = ".zip")
  expect_false(b181_run("pack-binding", c(z, d), env = "SOURCE_DATE_EPOCH=")$status == 0L)
  expect_false(file.exists(z))

  extra <- b181_pack_dir(as.POSIXct("2021-03-04 05:06:08", tz = "UTC"))
  writeLines("x", file.path(extra, "notes.txt"))
  expect_false(b181_run("pack-binding", c(z, extra), env = epoch)$status == 0L)
  expect_false(file.exists(z))

  missing <- b181_pack_dir(as.POSIXct("2021-03-04 05:06:08", tz = "UTC"))
  unlink(file.path(missing, "cuplyr.so"))
  expect_false(b181_run("pack-binding", c(z, missing), env = epoch)$status == 0L)
  expect_false(file.exists(z))
})

# --- binding-row -------------------------------------------------------------------

b181_hash <- function(ch) strrep(ch, 64L)

test_that("binding-row writes the row cuplyr_install() reads, and the zip round-trips through #179's code", {
  b181_skip_unless(c("cc", "zip", "unzip", "sha256sum"))
  d <- tempfile("b181-row-")
  dir.create(d)
  so <- p179_cc(file.path(d, "cuplyr.so"), "cuplyr.so")
  writeLines(c("Package: cuplyr", "Version: 0.3.0"), file.path(d, "binding.dcf"))
  zip <- file.path(tempfile("b181-zipdir-"), "cuplyr-binding-0.3.0-r4.6-linux-x86_64.zip")
  dir.create(dirname(zip))
  packed <- b181_run("pack-binding", c(zip, d), env = "SOURCE_DATE_EPOCH=1764547200")
  expect_identical(packed$status, 0L, info = packed$stderr)

  src <- b181_hash("a")
  base <- "https://github.com/bbtheo/cuplyr/releases/download/binding-0.3.0"
  inst <- file.path(b181_root(), "inst", "runtime")
  rid <- cuplyr:::cuplyr_runtime_lock(inst, "linux-x86_64")$runtime_id
  res <- b181_run("binding-row", c("--zip", zip, "--r-version", "4.6", "--cuplyr-version", "0.3.0",
                                   "--source-sha256", src, "--runtime-id", rid, "--url-base", base))
  expect_identical(res$status, 0L, info = res$stderr)
  expect_length(res$stdout, 1L)
  fields <- strsplit(res$stdout[[1L]], "\t", fixed = TRUE)[[1L]]
  expect_length(fields, 10L)
  row <- as.list(stats::setNames(fields, cuplyr:::cuplyr_binding_columns))
  expect_identical(row$platform, "linux-x86_64")
  expect_identical(row$r_version, "4.6")
  expect_identical(row$cuplyr_version, "0.3.0")
  expect_identical(row$source_sha256, src)
  expect_identical(row$runtime_id, rid)
  expect_identical(row$filename, basename(zip))
  expect_identical(row$url, paste0(base, "/", basename(zip)))
  expect_identical(row$size, sprintf("%.0f", file.size(zip)))
  expect_identical(row$sha256, b181_sha(zip))
  lic <- tempfile("b181-lic-")
  dir.create(lic)
  utils::unzip(zip, files = "THIRD-PARTY-LICENSES.txt", exdir = lic)
  lic_sha <- b181_sha(file.path(lic, "THIRD-PARTY-LICENSES.txt"))
  expect_identical(row$members, paste0("cuplyr.so=", b181_sha(so), ",THIRD-PARTY-LICENSES.txt=", lic_sha))

  # #179's download check and unpacking accept it, and extract the row's two members
  # (cuplyr_install_binding() puts the licence file beside lib/ instead)
  expect_null(cuplyr:::cuplyr_file_problem(zip, row$size, row$sha256))
  dest <- tempfile("b181-unpack-")
  dir.create(dest)
  got <- cuplyr:::cuplyr_unpack(zip, row, dest, "lib")
  expect_identical(got, c("lib/cuplyr.so" = b181_sha(so), "lib/THIRD-PARTY-LICENSES.txt" = lic_sha))
  expect_setequal(list.files(dest), c("cuplyr.so", "THIRD-PARTY-LICENSES.txt"))

  # and a lock directory holding the row gives it to this R minor and source
  lockdir <- tempfile("b181-lock-")
  dir.create(lockdir)
  file.copy(file.path(inst, c("runtime.dcf", "linux-x86_64.tsv")), lockdir)
  writeLines(c(paste(cuplyr:::cuplyr_binding_columns, collapse = "\t"), res$stdout),
             file.path(lockdir, "binding.tsv"))
  lock <- cuplyr:::cuplyr_runtime_lock(lockdir, "linux-x86_64")
  hit <- cuplyr:::cuplyr_binding_row(lock, minor = "4.6", source = src)
  expect_false(is.null(hit))
  expect_identical(hit$filename, basename(zip))
  expect_null(cuplyr:::cuplyr_binding_row(lock, minor = "4.5", source = src))
})

test_that("binding-row refuses a bad R minor, source hash, URL base or a zip without cuplyr.so or its licence file", {
  b181_skip_unless(c("zip", "unzip", "sha256sum"))
  d <- b181_pack_dir(as.POSIXct("2021-03-04 05:06:08", tz = "UTC"))
  zip <- tempfile(fileext = ".zip")
  expect_identical(b181_run("pack-binding", c(zip, d), env = "SOURCE_DATE_EPOCH=1764547200")$status, 0L)
  base <- "https://github.com/bbtheo/cuplyr/releases/download/binding-0.3.0"
  args <- function(r = "4.6", src = b181_hash("a"), url = base, z = zip) {
    c("--zip", z, "--r-version", r, "--cuplyr-version", "0.3.0", "--source-sha256", src,
      "--runtime-id", "0123456789abcdef", "--url-base", url)
  }
  expect_identical(b181_run("binding-row", args())$status, 0L)
  expect_false(b181_run("binding-row", args(r = "4"))$status == 0L)
  expect_false(b181_run("binding-row", args(r = "4.6.2"))$status == 0L)
  expect_false(b181_run("binding-row", args(src = "abc"))$status == 0L)
  expect_false(b181_run("binding-row", args(url = "http://example.com/x"))$status == 0L)
  nozip <- tempfile(fileext = ".zip")
  withr::with_dir(d, system2("zip", c("-q", shQuote(nozip), "binding.dcf")))
  expect_false(b181_run("binding-row", args(z = nozip))$status == 0L)
})

# --- merge-rows --------------------------------------------------------------------

b181_header <- function() paste(cuplyr:::cuplyr_binding_columns, collapse = "\t")

b181_row <- function(r, src = b181_hash("a"), version = "0.3.0", sha = NULL,
                     platform = "linux-x86_64", rid = "0123456789abcdef") {
  file <- sprintf("cuplyr-binding-%s-r%s-%s.zip", version, r, platform)
  sha <- sha %||% substr(strrep(gsub("\\.", "", r), 64L), 1L, 64L)
  paste(platform, r, version, src, rid, file,
        paste0("https://github.com/bbtheo/cuplyr/releases/download/binding-", version, "/", file),
        "123456", sha, paste0("cuplyr.so=", b181_hash("c")), sep = "\t")
}

b181_lock <- function(rows = character()) {
  path <- file.path(tempfile("b181-merge-"), "binding.tsv")
  dir.create(dirname(path))
  writeLines(c(b181_header(), rows), path)
  path
}

b181_rowfile <- function(rows) {
  path <- tempfile("b181-rows-", fileext = ".tsv")
  writeLines(rows, path)
  path
}

b181_rows_of <- function(lock) {
  lines <- readLines(lock, warn = FALSE)
  expect_identical(lines[[1L]], b181_header())
  x <- utils::read.delim(lock, colClasses = "character", quote = "", comment.char = "")
  x
}

test_that("merge-rows adds a run's rows, sorted by platform and R minor", {
  lock <- b181_lock()
  res <- b181_run("merge-rows", c(lock, b181_rowfile(c(b181_row("4.6"), b181_row("4.3"))),
                                  b181_rowfile(c(b181_row("4.5"), b181_row("4.4")))))
  expect_identical(res$status, 0L, info = res$stderr)
  x <- b181_rows_of(lock)
  expect_identical(x$r_version, c("4.3", "4.4", "4.5", "4.6"))
  raw <- readBin(lock, "raw", file.size(lock))
  expect_identical(raw[[length(raw)]], as.raw(0x0a))
  expect_false(any(raw == as.raw(0x0d)))
  # what #179 reads
  expect_identical(names(cuplyr:::cuplyr_read_tsv(lock, cuplyr:::cuplyr_binding_columns)),
                   cuplyr:::cuplyr_binding_columns)
})

test_that("merge-rows orders R minors as numbers", {
  lock <- b181_lock()
  res <- b181_run("merge-rows", c(lock, b181_rowfile(c(b181_row("4.10"), b181_row("4.9")))))
  expect_identical(res$status, 0L, info = res$stderr)
  expect_identical(b181_rows_of(lock)$r_version, c("4.9", "4.10"))
})

test_that("merge-rows replaces the rows of the same minor, drops stale sources and keeps the rest", {
  old <- b181_hash("0")
  new <- b181_hash("1")
  lock <- b181_lock(c(b181_row("4.6", src = old),
                      b181_row("4.2", src = new),
                      b181_row("4.6", src = new, sha = b181_hash("e"))))
  res <- b181_run("merge-rows", c(lock, b181_rowfile(c(b181_row("4.6", src = new, sha = b181_hash("f")),
                                                       b181_row("4.5", src = new)))))
  expect_identical(res$status, 0L, info = res$stderr)
  x <- b181_rows_of(lock)
  expect_identical(x$r_version, c("4.2", "4.5", "4.6"))
  expect_true(all(x$source_sha256 == new))
  expect_identical(x$sha256[x$r_version == "4.6"], b181_hash("f"))
})

test_that("merge-rows drops another runtime's rows only for the platforms it adds rows for", {
  src <- b181_hash("1")
  old_rid <- "fedcba9876543210"
  new_rid <- "0123456789abcdef"
  other_rid <- "aaaabbbbccccdddd"
  lock <- b181_lock(c(b181_row("4.5", src = src, rid = old_rid, platform = "linux-x86_64"),
                      b181_row("4.5", src = src, rid = other_rid, platform = "linux-aarch64"),
                      # its own source is stale: dropped whatever the platform
                      b181_row("4.4", src = b181_hash("0"), rid = other_rid, platform = "linux-aarch64")))
  res <- b181_run("merge-rows", c(lock, b181_rowfile(b181_row("4.6", src = src, rid = new_rid))))
  expect_identical(res$status, 0L, info = res$stderr)
  x <- b181_rows_of(lock)
  # sorted by platform: aarch64 first
  expect_identical(x$platform, c("linux-aarch64", "linux-x86_64"))
  expect_identical(x$r_version, c("4.5", "4.6"))
  expect_identical(x$runtime_id, c(other_rid, new_rid))
})

test_that("merge-rows refuses bad input and leaves the lock as it was", {
  keep <- b181_row("4.6")
  cases <- list(
    duplicate_minor = c(b181_row("4.6"), b181_row("4.6", sha = b181_hash("d"))),
    mixed_source = c(b181_row("4.5"), b181_row("4.6", src = b181_hash("b"))),
    mixed_version = c(b181_row("4.5"), b181_row("4.6", version = "0.3.1")),
    short_row = sub("\t[^\t]*$", "", b181_row("4.5")),
    bad_hash = sub(b181_hash("a"), "abc", b181_row("4.5"), fixed = TRUE)
  )
  for (case in names(cases)) {
    lock <- b181_lock(keep)
    before <- b181_sha(lock)
    res <- b181_run("merge-rows", c(lock, b181_rowfile(cases[[case]])))
    expect_false(res$status == 0L, info = case)
    expect_identical(b181_sha(lock), before, info = case)
  }
  # a lock with another header
  lock <- b181_lock()
  writeLines(c("platform\tr_version", keep), lock)
  before <- b181_sha(lock)
  expect_false(b181_run("merge-rows", c(lock, b181_rowfile(b181_row("4.5"))))$status == 0L)
  expect_identical(b181_sha(lock), before)
})

# --- check-elf ---------------------------------------------------------------------

b181_versions <- function(lib) {
  paste(system2("readelf", c("-V", "-W", shQuote(lib)), stdout = TRUE), collapse = "\n")
}

test_that("check-elf compares GLIBC versions as numbers and reports the highest", {
  b181_skip_unless(c("cc", "readelf"))
  d <- tempfile("b181-elf-")
  dir.create(d)
  # the runtime's libraries: libcudart.so.13, which every binding needs (#313)
  empty <- tempfile("b181-empty-")
  dir.create(empty)
  p179_cc(file.path(empty, "libcudart.so.13"), "libcudart.so.13")
  lib <- p179_cc(file.path(d, "libcp.so"), "libcp.so",
                 code = c(p179_rmm_map_code(), "#include <string.h>",
                          "void cp(char *d, const char *s, unsigned long n) { memcpy(d, s, n); }"),
                 needed = "libcudart.so.13", libdir = empty,
                 extra = c("-O0", "-fno-builtin"))
  skip_if_not(grepl("GLIBC_2.14", b181_versions(lib), fixed = TRUE),
              "this toolchain's memcpy is not versioned GLIBC_2.14")
  ok <- b181_run("check-elf", c("--max-glibc", "2.28", "--libs", empty, lib))
  expect_identical(ok$status, 0L, info = ok$stderr)
  expect_true("GLIBC_MAX=2.14" %in% ok$stdout, info = paste(ok$stdout, collapse = "\n"))
  # 2.14 is newer than 2.3 (as text it would sort before it)
  low <- b181_run("check-elf", c("--max-glibc", "2.3", "--libs", empty, lib))
  expect_false(low$status == 0L)
  expect_match(low$stderr, "2.14", fixed = TRUE)
})

test_that("check-elf refuses a library that needs a glibc newer than the floor", {
  b181_skip_unless(c("cc", "readelf"))
  d <- tempfile("b181-elf-")
  dir.create(d)
  p179_cc(file.path(d, "libcudart.so.13"), "libcudart.so.13")
  lib <- p179_cc(file.path(d, "librand.so"), "librand.so",
                 code = c(p179_rmm_map_code(), "#include <stdlib.h>", "unsigned int r(void) { return arc4random(); }"),
                 needed = "libcudart.so.13", libdir = d)
  skip_if_not(grepl("GLIBC_2.36", b181_versions(lib), fixed = TRUE), "glibc older than 2.36 here")
  res <- b181_run("check-elf", c("--max-glibc", "2.28", "--libs", d, lib))
  expect_false(res$status == 0L)
  expect_match(res$stderr, "2.36", fixed = TRUE)
})

test_that("check-elf wants exactly RPATH $ORIGIN and no RUNPATH", {
  b181_skip_unless(c("cc", "readelf"))
  d <- tempfile("b181-elf-")
  dir.create(d)
  rmm <- p179_rmm_map_code()
  p179_cc(file.path(d, "libcudart.so.13"), "libcudart.so.13")  # NEEDED by every binding (#313)
  cu <- list(needed = "libcudart.so.13", libdir = d)
  good <- do.call(p179_cc, c(list(file.path(d, "libgood.so"), "libgood.so", code = rmm), cu))
  expect_identical(b181_run("check-elf", c("--max-glibc", "2.28", "--libs", d, good))$status, 0L)
  bad <- list(
    runpath = do.call(p179_cc, c(list(file.path(d, "librun.so"), "librun.so", code = rmm, rpath = NULL,
                                      runpath = "$ORIGIN"), cu)),
    absolute = do.call(p179_cc, c(list(file.path(d, "libabs.so"), "libabs.so", code = rmm,
                                       rpath = "/opt/somewhere/lib"), cu)),
    none = do.call(p179_cc, c(list(file.path(d, "libnone.so"), "libnone.so", code = rmm, rpath = NULL), cu))
  )
  for (case in names(bad)) {
    res <- b181_run("check-elf", c("--max-glibc", "2.28", "--libs", d, bad[[case]]))
    expect_false(res$status == 0L, info = case)
  }
})

test_that("check-elf wants every NEEDED library in the runtime or on the system allowlist, and libcudart.so.N among them", {
  b181_skip_unless(c("cc", "readelf"))
  libs <- tempfile("b181-libs-")
  dir.create(libs)
  empty <- tempfile("b181-empty-")
  dir.create(empty)
  p179_cc(file.path(libs, "libfoo.so"), "libfoo.so")
  p179_cc(file.path(libs, "libcudart.so.13"), "libcudart.so.13")
  d <- tempfile("b181-elf-")
  dir.create(d)
  foo <- p179_cc(file.path(d, "libusefoo.so"), "libusefoo.so", code = p179_rmm_map_code(),
                 needed = c("libfoo.so", "libcudart.so.13"), libdir = libs)
  ok <- b181_run("check-elf", c("--max-glibc", "2.28", "--libs", libs, foo))
  expect_identical(ok$status, 0L, info = ok$stderr)
  missing <- b181_run("check-elf", c("--max-glibc", "2.28", "--libs", empty, foo))
  expect_false(missing$status == 0L)
  expect_match(missing$stderr, "libfoo.so", fixed = TRUE)

  m <- p179_cc(file.path(d, "libusem.so"), "libusem.so",
               code = c(p179_rmm_map_code(), "#include <math.h>", "double f(double x) { return cos(x); }"),
               needed = "libcudart.so.13", libdir = libs, extra = c("-Wl,--no-as-needed", "-lm"))
  expect_identical(b181_run("check-elf", c("--max-glibc", "2.28", "--libs", libs, m))$status, 0L)

  # a binding with no libcudart.so.N has a static CUDA runtime (or none): refused
  static <- p179_cc(file.path(d, "libusestatic.so"), "libusestatic.so", code = p179_rmm_map_code())
  res <- b181_run("check-elf", c("--max-glibc", "2.28", "--libs", libs, static))
  expect_false(res$status == 0L)
  expect_match(res$stderr, "libcudart", fixed = TRUE)
})

# --- stub-libcuda ------------------------------------------------------------------

test_that("stub-libcuda exports the driver symbols the libraries import, under the SONAME libcuda.so.1", {
  b181_skip_unless(c("cc", "readelf", "nm"))
  d <- tempfile("b181-stub-")
  dir.create(d)
  user <- p179_cc(file.path(d, "libuser.so"), "libuser.so", code = c(
    "extern int cuMemAlloc_v2(void *, unsigned long);",
    "extern int cuStreamCreate(void *, unsigned int);",
    "extern int foo_external(void);",
    "int use(void) { return cuMemAlloc_v2(0, 0) + cuStreamCreate(0, 0) + foo_external(); }"
  ))
  out <- tempfile("b181-stubout-")
  dir.create(out)
  res <- b181_run("stub-libcuda", c(out, user))
  expect_identical(res$status, 0L, info = res$stderr)
  stub <- file.path(out, "libcuda.so.1")
  expect_true(file.exists(stub))
  dyn <- paste(system2("readelf", c("-d", shQuote(stub)), stdout = TRUE), collapse = "\n")
  expect_match(dyn, "(SONAME)", fixed = TRUE)
  expect_match(dyn, "[libcuda.so.1]", fixed = TRUE)
  syms <- system2("nm", c("-D", "--defined-only", shQuote(stub)), stdout = TRUE)
  syms <- sub("^.* ", "", syms)
  for (s in c("cuMemAlloc_v2", "cuStreamCreate", "cuInit", "cuDriverGetVersion",
              "cuGetProcAddress", "cuGetProcAddress_v2")) {
    expect_true(s %in% syms, info = s)
  }
  expect_false("foo_external" %in% syms)
})

# --- fetch-deps.R ------------------------------------------------------------------

# A lock of three fake wheels (one per role) whose URLs point nowhere, and a
# mirror directory holding them.
b181_fake_lock <- function() {
  mirror <- tempfile("b181-mirror-")
  dir.create(mirror)
  rows <- list()
  for (role in c("runtime", "build", "tool")) {
    file <- sprintf("fake_%s-1.0-py3-none-manylinux_2_28_x86_64.whl", role)
    writeBin(charToRaw(strrep(paste0(role, "\n"), 100L)), file.path(mirror, file))
    rows[[role]] <- data.frame(
      role = role, component = role, package = paste0("fake-", role), version = "1.0",
      filename = file, url = paste0("https://example.invalid/", file),
      size = sprintf("%.0f", file.size(file.path(mirror, file))),
      sha256 = b181_sha(file.path(mirror, file)),
      members = paste0("lib/", role, ".so=", b181_hash("9")), stringsAsFactors = FALSE)
  }
  lock <- file.path(tempfile("b181-flock-"), "linux-x86_64.tsv")
  dir.create(dirname(lock))
  utils::write.table(do.call(rbind, rows), lock, sep = "\t", quote = FALSE, row.names = FALSE)
  list(lock = lock, mirror = mirror, files = vapply(rows, `[[`, "", "filename"))
}

b181_fetch_env <- function() {
  env <- new.env(parent = globalenv())
  sys.source(b181_script("fetch-deps.R"), envir = env)
  expect_true(is.function(env$fetch_deps))
  env
}

test_that("fetch_deps() fetches every wheel of the lock with cuplyr's own download code", {
  b181_skip_unless("sha256sum")
  fx <- b181_fake_lock()
  env <- b181_fetch_env()
  calls <- character()
  local_mocked_bindings(cuplyr_download_file = function(url, destfile, ...) {
    calls <<- c(calls, url)
    file.copy(sub("^file://", "", url), destfile, overwrite = TRUE)
    invisible(destfile)
  }, .package = "cuplyr")
  dest <- tempfile("b181-dest-")
  env$fetch_deps(fx$lock, dest, mirror = paste0("file://", fx$mirror), quiet = TRUE)
  expect_setequal(list.files(dest), unname(fx$files))
  expect_setequal(calls, paste0("file://", fx$mirror, "/", fx$files))
  for (f in fx$files) {
    expect_identical(b181_sha(file.path(dest, f)), b181_sha(file.path(fx$mirror, f)), info = f)
  }

  # a verified file in DEST is used as it is
  calls <- character()
  env$fetch_deps(fx$lock, dest, mirror = paste0("file://", fx$mirror), quiet = TRUE)
  expect_length(calls, 0L)

  # one that fails its check is fetched again
  writeLines("tampered", file.path(dest, fx$files[["build"]]))
  env$fetch_deps(fx$lock, dest, mirror = paste0("file://", fx$mirror), quiet = TRUE)
  expect_identical(calls, paste0("file://", fx$mirror, "/", fx$files[["build"]]))
  expect_identical(b181_sha(file.path(dest, fx$files[["build"]])),
                   b181_sha(file.path(fx$mirror, fx$files[["build"]])))
})

test_that("fetch_deps() refuses a wheel whose hash is not the lock's", {
  b181_skip_unless("sha256sum")
  fx <- b181_fake_lock()
  writeLines("not the wheel", file.path(fx$mirror, fx$files[["tool"]]))
  env <- b181_fetch_env()
  local_mocked_bindings(cuplyr_download_file = function(url, destfile, ...) {
    file.copy(sub("^file://", "", url), destfile, overwrite = TRUE)
    invisible(destfile)
  }, .package = "cuplyr")
  dest <- tempfile("b181-dest-")
  expect_error(env$fetch_deps(fx$lock, dest, mirror = paste0("file://", fx$mirror), quiet = TRUE),
               class = "cuplyr_install_error")
  expect_false(file.exists(file.path(dest, fx$files[["tool"]])))
})
