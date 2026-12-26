# The build side of the binding workflow (#181, .github/workflows/binding.yaml): its
# shape, and the scripts in tools/binding/ on small local fixtures (cc-built ELF
# libraries, fake wheels at file:// URLs). No GPU, network or container. The
# b181_*() helpers are in helper-release.R; outside a source checkout they skip.

# The workflow's text plus every script in tools/binding/, with shell line
# continuations joined, so a command split over lines reads as one.
b181_all_text <- function() {
  root <- release_source_root()
  files <- c(file.path(root, ".github", "workflows", "binding.yaml"),
             list.files(file.path(root, "tools", "binding"), full.names = TRUE))
  files <- files[file.exists(files) & !dir.exists(files)]  # not tools/binding/licenses/
  gsub("\\\\\n[[:space:]]*", " ", paste(vapply(files, b181_text, ""), collapse = "\n"))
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
  desc <- unname(read.dcf(file.path(release_source_root(), "DESCRIPTION"), fields = "Depends")[1, 1])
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
  txt <- b181_text(file.path(release_source_root(), ".github", "workflows", "binding.yaml"))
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
                   "CUPLYR_BINDING",
                   # the install's test-load, run again: the driver warning hides its failure (#309)
                   "cuplyr_child_load(", "cuplyr_binding_differences(")) {
    expect_true(grepl(needle, txt, fixed = TRUE), info = needle)
  }
})

test_that("RELEASING.md tells maintainers how to run a binding release", {
  path <- file.path(release_source_root(), ".github", "RELEASING.md")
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
  d <- new_tempdir()
  writeBin(as.raw(c(0x7f, 0x45, 0x4c, 0x46, rep(0:255, 4L))), file.path(d, "cuplyr.so"))
  writeLines(c("Package: cuplyr", "Version: 0.3.0", "R-Minor: 4.6"), file.path(d, "binding.dcf"))
  Sys.chmod(file.path(d, "cuplyr.so"), mode_so, use_umask = FALSE)
  Sys.chmod(file.path(d, "binding.dcf"), mode_dcf, use_umask = FALSE)
  Sys.setFileTime(file.path(d, c("cuplyr.so", "binding.dcf")), mtime)
  d
}

test_that("pack-binding writes the same zip for the same bytes, whatever the mtimes, modes, umask and time zone", {
  skip_unless_linux_with(c("zip", "unzip", "sha256sum"))
  epoch <- "1764547200" # 2025-12-01 00:00:00 UTC
  d1 <- b181_pack_dir(as.POSIXct("2020-01-02 03:04:05", tz = "UTC"))
  d2 <- b181_pack_dir(as.POSIXct("2024-06-07 08:09:10", tz = "UTC"), "700", "600")
  z1 <- tempfile(fileext = ".zip")
  z2 <- tempfile(fileext = ".zip")
  r1 <- run_binding_script("pack-binding", c(z1, d1), env = c(paste0("SOURCE_DATE_EPOCH=", epoch), "TZ=UTC"))
  r2 <- run_binding_script("pack-binding", c(z2, d2), env = c(paste0("SOURCE_DATE_EPOCH=", epoch), "TZ=Asia/Tokyo"),
                 umask = "077")
  expect_identical(r1$status, 0L, info = r1$stderr)
  expect_identical(r2$status, 0L, info = r2$stderr)
  expect_identical(sha256_of(z1), sha256_of(z2))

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
  expect_identical(sha256_of(file.path(out, "cuplyr.so")), sha256_of(file.path(d1, "cuplyr.so")))
})

test_that("pack-binding refuses a missing SOURCE_DATE_EPOCH, a missing cuplyr.so and extra files", {
  skip_unless_linux_with(c("zip", "unzip", "sha256sum"))
  epoch <- "SOURCE_DATE_EPOCH=1764547200"
  d <- b181_pack_dir(as.POSIXct("2021-03-04 05:06:08", tz = "UTC"))
  z <- tempfile(fileext = ".zip")
  expect_false(run_binding_script("pack-binding", c(z, d), env = "SOURCE_DATE_EPOCH=")$status == 0L)
  expect_false(file.exists(z))

  extra <- b181_pack_dir(as.POSIXct("2021-03-04 05:06:08", tz = "UTC"))
  writeLines("x", file.path(extra, "notes.txt"))
  expect_false(run_binding_script("pack-binding", c(z, extra), env = epoch)$status == 0L)
  expect_false(file.exists(z))

  missing <- b181_pack_dir(as.POSIXct("2021-03-04 05:06:08", tz = "UTC"))
  unlink(file.path(missing, "cuplyr.so"))
  expect_false(run_binding_script("pack-binding", c(z, missing), env = epoch)$status == 0L)
  expect_false(file.exists(z))
})

# --- binding-row -------------------------------------------------------------------

test_that("binding-row writes the row cuplyr_install() reads, and the zip round-trips through #179's code", {
  skip_unless_linux_with(c("cc", "zip", "unzip", "sha256sum"))
  d <- withr::local_tempdir()
  so <- p179_cc(file.path(d, "cuplyr.so"), "cuplyr.so")
  writeLines(c("Package: cuplyr", "Version: 0.3.0"), file.path(d, "binding.dcf"))
  zip <- file.path(tempfile("b181-zipdir-"), "cuplyr-binding-0.3.0-r4.6-linux-x86_64.zip")
  dir.create(dirname(zip))
  packed <- run_binding_script("pack-binding", c(zip, d), env = "SOURCE_DATE_EPOCH=1764547200")
  expect_identical(packed$status, 0L, info = packed$stderr)

  src <- fake_sha256("a")
  base <- "https://github.com/bbtheo/cuplyr/releases/download/binding-0.3.0"
  inst <- file.path(release_source_root(), "inst", "runtime")
  rid <- cuplyr:::cuplyr_runtime_lock(inst, "linux-x86_64")$runtime_id
  res <- run_binding_script("binding-row", c("--zip", zip, "--r-version", "4.6", "--cuplyr-version", "0.3.0",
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
  expect_identical(row$sha256, sha256_of(zip))
  lic <- withr::local_tempdir()
  utils::unzip(zip, files = "THIRD-PARTY-LICENSES.txt", exdir = lic)
  lic_sha <- sha256_of(file.path(lic, "THIRD-PARTY-LICENSES.txt"))
  expect_identical(row$members, paste0("cuplyr.so=", sha256_of(so), ",THIRD-PARTY-LICENSES.txt=", lic_sha))

  # #179's download check and unpacking accept it, and extract the row's two members
  # (cuplyr_install_binding() puts the licence file beside lib/ instead)
  expect_null(cuplyr:::cuplyr_file_problem(zip, row$size, row$sha256))
  dest <- withr::local_tempdir()
  got <- cuplyr:::cuplyr_unpack(zip, row, dest, "lib")
  expect_identical(got, c("lib/cuplyr.so" = sha256_of(so), "lib/THIRD-PARTY-LICENSES.txt" = lic_sha))
  expect_setequal(list.files(dest), c("cuplyr.so", "THIRD-PARTY-LICENSES.txt"))

  # and a lock directory holding the row gives it to this R minor and source
  lockdir <- withr::local_tempdir()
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
  skip_unless_linux_with(c("zip", "unzip", "sha256sum"))
  d <- b181_pack_dir(as.POSIXct("2021-03-04 05:06:08", tz = "UTC"))
  zip <- tempfile(fileext = ".zip")
  expect_identical(run_binding_script("pack-binding", c(zip, d), env = "SOURCE_DATE_EPOCH=1764547200")$status, 0L)
  base <- "https://github.com/bbtheo/cuplyr/releases/download/binding-0.3.0"
  args <- function(r = "4.6", src = fake_sha256("a"), url = base, z = zip) {
    c("--zip", z, "--r-version", r, "--cuplyr-version", "0.3.0", "--source-sha256", src,
      "--runtime-id", "0123456789abcdef", "--url-base", url)
  }
  expect_identical(run_binding_script("binding-row", args())$status, 0L)
  expect_false(run_binding_script("binding-row", args(r = "4"))$status == 0L)
  expect_false(run_binding_script("binding-row", args(r = "4.6.2"))$status == 0L)
  expect_false(run_binding_script("binding-row", args(src = "abc"))$status == 0L)
  expect_false(run_binding_script("binding-row", args(url = "http://example.com/x"))$status == 0L)
  nozip <- tempfile(fileext = ".zip")
  withr::with_dir(d, system2("zip", c("-q", shQuote(nozip), "binding.dcf")))
  expect_false(run_binding_script("binding-row", args(z = nozip))$status == 0L)
})

# --- merge-rows --------------------------------------------------------------------

b181_rowfile <- function(rows) {
  path <- tempfile("b181-rows-", fileext = ".tsv")
  writeLines(rows, path)
  path
}

b181_rows_of <- function(lock) {
  lines <- readLines(lock, warn = FALSE)
  expect_identical(lines[[1L]], b181_header())
  utils::read.delim(lock, colClasses = "character", quote = "", comment.char = "")
}

test_that("merge-rows adds a run's rows, sorted by platform and R minor", {
  lock <- b181_lock()
  res <- run_binding_script("merge-rows", c(lock, b181_rowfile(c(b181_row("4.6"), b181_row("4.3"))),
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
  res <- run_binding_script("merge-rows", c(lock, b181_rowfile(c(b181_row("4.10"), b181_row("4.9")))))
  expect_identical(res$status, 0L, info = res$stderr)
  expect_identical(b181_rows_of(lock)$r_version, c("4.9", "4.10"))
})

test_that("merge-rows replaces the rows of the same minor, drops stale sources and keeps the rest", {
  old <- fake_sha256("0")
  new <- fake_sha256("1")
  lock <- b181_lock(c(b181_row("4.6", src = old),
                      b181_row("4.2", src = new),
                      b181_row("4.6", src = new, sha = fake_sha256("e"))))
  res <- run_binding_script("merge-rows", c(lock, b181_rowfile(c(b181_row("4.6", src = new, sha = fake_sha256("f")),
                                                       b181_row("4.5", src = new)))))
  expect_identical(res$status, 0L, info = res$stderr)
  x <- b181_rows_of(lock)
  expect_identical(x$r_version, c("4.2", "4.5", "4.6"))
  expect_true(all(x$source_sha256 == new))
  expect_identical(x$sha256[x$r_version == "4.6"], fake_sha256("f"))
})

test_that("merge-rows drops another runtime's rows only for the platforms it adds rows for", {
  src <- fake_sha256("1")
  old_rid <- "fedcba9876543210"
  new_rid <- "0123456789abcdef"
  other_rid <- "aaaabbbbccccdddd"
  lock <- b181_lock(c(b181_row("4.5", src = src, rid = old_rid, platform = "linux-x86_64"),
                      b181_row("4.5", src = src, rid = other_rid, platform = "linux-aarch64"),
                      # its own source is stale: dropped whatever the platform
                      b181_row("4.4", src = fake_sha256("0"), rid = other_rid, platform = "linux-aarch64")))
  res <- run_binding_script("merge-rows", c(lock, b181_rowfile(b181_row("4.6", src = src, rid = new_rid))))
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
    duplicate_minor = c(b181_row("4.6"), b181_row("4.6", sha = fake_sha256("d"))),
    mixed_source = c(b181_row("4.5"), b181_row("4.6", src = fake_sha256("b"))),
    mixed_version = c(b181_row("4.5"), b181_row("4.6", version = "0.3.1")),
    short_row = sub("\t[^\t]*$", "", b181_row("4.5")),
    bad_hash = sub(fake_sha256("a"), "abc", b181_row("4.5"), fixed = TRUE)
  )
  for (case in names(cases)) {
    lock <- b181_lock(keep)
    before <- sha256_of(lock)
    res <- run_binding_script("merge-rows", c(lock, b181_rowfile(cases[[case]])))
    expect_false(res$status == 0L, info = case)
    expect_identical(sha256_of(lock), before, info = case)
  }
  # a lock with another header
  lock <- b181_lock()
  writeLines(c("platform\tr_version", keep), lock)
  before <- sha256_of(lock)
  expect_false(run_binding_script("merge-rows", c(lock, b181_rowfile(b181_row("4.5"))))$status == 0L)
  expect_identical(sha256_of(lock), before)
})

# --- check-elf ---------------------------------------------------------------------

test_that("check-elf compares GLIBC versions as numbers and reports the highest", {
  skip_unless_linux_with(c("cc", "readelf"))
  d <- withr::local_tempdir()
  runtime <- b181_cudart_dir()
  lib <- p179_cc(file.path(d, "libcp.so"), "libcp.so",
                 code = c(p179_rmm_map_code(), "#include <string.h>",
                          "void cp(char *d, const char *s, unsigned long n) { memcpy(d, s, n); }"),
                 needed = "libcudart.so.13", libdir = runtime,
                 extra = c("-O0", "-fno-builtin"))
  skip_if_not(grepl("GLIBC_2.14", b181_versions(lib), fixed = TRUE),
              "this toolchain's memcpy is not versioned GLIBC_2.14")
  ok <- b181_check_elf(lib, runtime)
  expect_identical(ok$status, 0L, info = ok$stderr)
  expect_true("GLIBC_MAX=2.14" %in% ok$stdout, info = paste(ok$stdout, collapse = "\n"))
  # 2.14 is newer than 2.3 (as text it would sort before it)
  b181_expect_refused(b181_check_elf(lib, runtime, "2.3"), "2.14")
})

test_that("check-elf refuses a library that needs a glibc newer than the floor", {
  skip_unless_linux_with(c("cc", "readelf"))
  d <- b181_cudart_dir()
  lib <- p179_cc(file.path(d, "librand.so"), "librand.so",
                 code = c(p179_rmm_map_code(), "#include <stdlib.h>", "unsigned int r(void) { return arc4random(); }"),
                 needed = "libcudart.so.13", libdir = d)
  skip_if_not(grepl("GLIBC_2.36", b181_versions(lib), fixed = TRUE), "glibc older than 2.36 here")
  b181_expect_refused(b181_check_elf(lib, d), "2.36")
})

test_that("check-elf wants exactly RPATH $ORIGIN and no RUNPATH", {
  skip_unless_linux_with(c("cc", "readelf"))
  d <- b181_cudart_dir()
  rmm <- p179_rmm_map_code()
  cu <- list(needed = "libcudart.so.13", libdir = d)
  good <- do.call(p179_cc, c(list(file.path(d, "libgood.so"), "libgood.so", code = rmm), cu))
  expect_identical(b181_check_elf(good, d)$status, 0L)
  bad <- list(
    runpath = do.call(p179_cc, c(list(file.path(d, "librun.so"), "librun.so", code = rmm, rpath = NULL,
                                      runpath = "$ORIGIN"), cu)),
    absolute = do.call(p179_cc, c(list(file.path(d, "libabs.so"), "libabs.so", code = rmm,
                                       rpath = "/opt/somewhere/lib"), cu)),
    none = do.call(p179_cc, c(list(file.path(d, "libnone.so"), "libnone.so", code = rmm, rpath = NULL), cu))
  )
  for (case in names(bad)) {
    res <- b181_check_elf(bad[[case]], d)
    expect_false(res$status == 0L, info = case)
  }
})

test_that("check-elf wants every NEEDED library in the runtime or on the system allowlist, and libcudart.so.N among them", {
  skip_unless_linux_with(c("cc", "readelf"))
  libs <- b181_cudart_dir()
  empty <- withr::local_tempdir()
  p179_cc(file.path(libs, "libfoo.so"), "libfoo.so")
  d <- withr::local_tempdir()
  foo <- p179_cc(file.path(d, "libusefoo.so"), "libusefoo.so", code = p179_rmm_map_code(),
                 needed = c("libfoo.so", "libcudart.so.13"), libdir = libs)
  ok <- b181_check_elf(foo, libs)
  expect_identical(ok$status, 0L, info = ok$stderr)
  b181_expect_refused(b181_check_elf(foo, empty), "libfoo.so")

  m <- p179_cc(file.path(d, "libusem.so"), "libusem.so",
               code = c(p179_rmm_map_code(), "#include <math.h>", "double f(double x) { return cos(x); }"),
               needed = "libcudart.so.13", libdir = libs, extra = c("-Wl,--no-as-needed", "-lm"))
  expect_identical(b181_check_elf(m, libs)$status, 0L)

  # a binding with no libcudart.so.N has a static CUDA runtime (or none): refused
  static <- p179_cc(file.path(d, "libusestatic.so"), "libusestatic.so", code = p179_rmm_map_code())
  b181_expect_refused(b181_check_elf(static, libs), "libcudart")
})

# --- stub-libcuda ------------------------------------------------------------------

test_that("stub-libcuda exports the driver symbols the libraries import, under the SONAME libcuda.so.1", {
  skip_unless_linux_with(c("cc", "readelf", "nm"))
  d <- withr::local_tempdir()
  user <- p179_cc(file.path(d, "libuser.so"), "libuser.so", code = c(
    "extern int cuMemAlloc_v2(void *, unsigned long);",
    "extern int cuStreamCreate(void *, unsigned int);",
    "extern int foo_external(void);",
    "int use(void) { return cuMemAlloc_v2(0, 0) + cuStreamCreate(0, 0) + foo_external(); }"
  ))
  out <- withr::local_tempdir()
  res <- run_binding_script("stub-libcuda", c(out, user))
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
  mirror <- new_tempdir()
  rows <- list()
  for (role in c("runtime", "build", "tool")) {
    file <- sprintf("fake_%s-1.0-py3-none-manylinux_2_28_x86_64.whl", role)
    writeBin(charToRaw(strrep(paste0(role, "\n"), 100L)), file.path(mirror, file))
    rows[[role]] <- data.frame(
      role = role, component = role, package = paste0("fake-", role), version = "1.0",
      filename = file, url = paste0("https://example.invalid/", file),
      size = sprintf("%.0f", file.size(file.path(mirror, file))),
      sha256 = sha256_of(file.path(mirror, file)),
      members = paste0("lib/", role, ".so=", fake_sha256("9")), stringsAsFactors = FALSE)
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
  skip_unless_linux_with("sha256sum")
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
    expect_identical(sha256_of(file.path(dest, f)), sha256_of(file.path(fx$mirror, f)), info = f)
  }

  # a verified file in DEST is used as it is
  calls <- character()
  env$fetch_deps(fx$lock, dest, mirror = paste0("file://", fx$mirror), quiet = TRUE)
  expect_length(calls, 0L)

  # one that fails its check is fetched again
  writeLines("tampered", file.path(dest, fx$files[["build"]]))
  env$fetch_deps(fx$lock, dest, mirror = paste0("file://", fx$mirror), quiet = TRUE)
  expect_identical(calls, paste0("file://", fx$mirror, "/", fx$files[["build"]]))
  expect_identical(sha256_of(file.path(dest, fx$files[["build"]])),
                   sha256_of(file.path(fx$mirror, fx$files[["build"]])))
})

test_that("fetch_deps() refuses a wheel whose hash is not the lock's", {
  skip_unless_linux_with("sha256sum")
  fx <- b181_fake_lock()
  writeLines("not the wheel", file.path(fx$mirror, fx$files[["tool"]]))
  env <- b181_fetch_env()
  local_mocked_bindings(cuplyr_download_file = function(url, destfile, ...) {
    file.copy(sub("^file://", "", url), destfile, overwrite = TRUE)
  }, .package = "cuplyr")
  dest <- tempfile("b181-dest-")
  expect_error(env$fetch_deps(fx$lock, dest, mirror = paste0("file://", fx$mirror), quiet = TRUE),
               class = "cuplyr_install_error")
  expect_false(file.exists(file.path(dest, fx$files[["tool"]])))
})
