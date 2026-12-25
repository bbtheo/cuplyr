# Acceptance tests for #359 (the small follow-ups of the licence and dynamic
# CUDA runtime change, #354) and the Rcpp pin of #251:
#
#   - inst/COPYRIGHTS names CCCL's holders as CCCL's own licence does, "NVIDIA
#     CORPORATION & AFFILIATES, and others", and counts libcudf's hashing
#     snippets right;
#   - .github/RELEASING.md tells a failed checkout of the rows branch apart from
#     a failed merge-rows after MERGE FAILED;
#   - tools/binding/check-rows prints a reason for an input it cannot read (a
#     row file, a zip, a directory) beside every other reason, instead of
#     exiting under `set -e`;
#   - the Rcpp file the binding build installs is pinned per R minor in
#     tools/binding/rcpp.sha256, and tools/binding/ci-build check-rcpp stops
#     the build on a mismatch, before anything is compiled.
#
# The gating fixture's `set -e` and the CRLF negative controls of #359 are in
# test-parity-251-followups.R and test-parity-313-releasing.R.
#
# No GPU, no network; source checkout only (.github/ and tools/ are not
# shipped). Everything is written under temporary directories.

p358f_root <- function() {
  root <- testthat::test_path("..", "..")
  if (!file.exists(file.path(root, "DESCRIPTION")) ||
      !dir.exists(file.path(root, ".github")) ||
      !dir.exists(file.path(root, "tools", "binding"))) {
    testthat::skip("not in a source checkout; .github/ and tools/ are not shipped")
  }
  normalizePath(root)
}

p358f_skip_unless <- function(tools) {
  skip_if_not(identical(Sys.info()[["sysname"]], "Linux"), "Linux only")
  for (tool in tools) skip_if(!nzchar(Sys.which(tool)), paste(tool, "not available"))
}

p358f_text <- function(...) paste(readLines(file.path(p358f_root(), ...), warn = FALSE), collapse = "\n")

# Run a bash command line: list(status, stdout, stderr).
p358f_sh <- function(cmd, env = character()) {
  out <- tempfile("p358f-out-")
  err <- tempfile("p358f-err-")
  full <- paste(c("unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE;", "umask 022;", env, cmd), collapse = " ")
  status <- suppressWarnings(system2("bash", c("-c", shQuote(full)), stdout = out, stderr = err))
  list(status = as.integer(status),
       stdout = paste(readLines(out, warn = FALSE), collapse = "\n"),
       stderr = paste(readLines(err, warn = FALSE), collapse = "\n"))
}

p358f_script <- function(name) file.path(p358f_root(), "tools", "binding", name)

p358f_run <- function(name, args = character(), env = character()) {
  p358f_sh(paste("exec bash", shQuote(p358f_script(name)), paste(vapply(args, shQuote, ""), collapse = " ")),
           env = env)
}

# --- inst/COPYRIGHTS ----------------------------------------------------------------------------

test_that("inst/COPYRIGHTS names CCCL's holders as CCCL's licence does", {
  txt <- p358f_text("inst", "COPYRIGHTS")
  flat <- gsub("[[:space:]]+", " ", txt)
  # the CCCL entry, up to the next component (NVTX)
  cccl <- regmatches(flat, regexpr("CCCL [0-9.]+ .*? NVTX ", flat, perl = TRUE))
  expect_length(cccl, 1L)
  expect_match(cccl, "NVIDIA CORPORATION & AFFILIATES, and others", fixed = TRUE)
  # libcudf's hashing headers hold three snippets (two BSL-1.0, one MIT), not two
  expect_false(grepl("two snippets", flat, fixed = TRUE))
  # still plain ASCII
  expect_false(any(grepl("[^\\x01-\\x7f]", strsplit(txt, "")[[1L]], perl = TRUE)))
})

# --- .github/RELEASING.md -------------------------------------------------------------------------

test_that("RELEASING.md tells a failed checkout of the rows branch apart from a failed merge-rows", {
  lines <- readLines(file.path(p358f_root(), ".github", "RELEASING.md"), warn = FALSE)
  at <- grep("^If it prints MERGE FAILED", lines)
  expect_length(at, 1L)
  end <- at + which(lines[-seq_len(at)] == "")[[1L]] - 1L
  para <- gsub("[[:space:]]+", " ", paste(lines[at:end], collapse = " "))
  # the old text gave one explanation and one fix for both
  expect_false(grepl("the first diff is empty for that reason too", para, fixed = TRUE))
  # each cause is named, with its own fix
  expect_match(para, "checkout", fixed = TRUE)
  expect_match(para, "merge-rows", fixed = TRUE)
  expect_match(para, "fix the file on `main` first", fixed = TRUE)
})

test_that("RELEASING.md says how the Rcpp pin is kept, and why the other imports are not pinned", {
  txt <- gsub("[[:space:]]+", " ", p358f_text(".github", "RELEASING.md"))
  expect_match(txt, "tools/binding/rcpp.sha256", fixed = TRUE)
  expect_match(txt, "P3M_DATE", fixed = TRUE)
})

# --- tools/binding/check-rows: inputs it cannot read --------------------------------------------------

p358f_hash <- function(ch) strrep(ch, 64L)

p358f_rid <- function() {
  res <- p358f_run("runtime-id", file.path(p358f_root(), "inst", "runtime", "linux-x86_64.tsv"))
  stopifnot(identical(res$status, 0L))
  res$stdout
}

# The downloaded artifacts of a release: binding-r<minor>/{binding.tsv,
# binding.dcf, the zip}, made by the real pack-binding and binding-row.
p358f_artifacts <- function(minors = c("4.3", "4.4", "4.5", "4.6"), src = p358f_hash("a"),
                            env = parent.frame()) {
  dir <- withr::local_tempdir("p358f-art-", .local_envir = env)
  rid <- p358f_rid()
  for (m in minors) {
    art <- file.path(dir, paste0("binding-r", m))
    pack <- file.path(art, "pack")
    dir.create(pack, recursive = TRUE)
    writeBin(as.raw(c(0x7f, 0x45, 0x4c, 0x46, as.integer(charToRaw(m)), rep(0:255, 4L))),
             file.path(pack, "cuplyr.so"))
    writeLines(c("Package: cuplyr", "Version: 0.3.0", paste0("R-Minor: ", m), "GLIBC-Max: 2.26"),
               file.path(pack, "binding.dcf"))
    zip <- file.path(art, sprintf("cuplyr-binding-0.3.0-r%s-linux-x86_64.zip", m))
    packed <- p358f_run("pack-binding", c(zip, pack), env = "SOURCE_DATE_EPOCH=1764547200")
    stopifnot(identical(packed$status, 0L))
    row <- p358f_run("binding-row", c("--zip", zip, "--r-version", m, "--cuplyr-version", "0.3.0",
                                      "--source-sha256", src, "--runtime-id", rid,
                                      "--url-base", "https://example.org/releases/download/binding-0.3.0"))
    stopifnot(identical(row$status, 0L))
    writeLines(row$stdout, file.path(art, "binding.tsv"))
    file.copy(file.path(pack, "binding.dcf"), file.path(art, "binding.dcf"))
    unlink(pack, recursive = TRUE)
  }
  dir
}

p358f_check_rows <- function(dir, src = p358f_hash("a")) {
  out <- tempfile("p358f-rows-", fileext = ".tsv")
  res <- p358f_run("check-rows", c("--minors", "4.3 4.4 4.5 4.6", "--source-sha256", src,
                                   "--runtime-id", p358f_rid(), "--artifacts", dir, "--out", out))
  res$out <- out
  res
}

# Make `path` unreadable for the rest of the calling test (and readable again
# afterwards, so the temporary directory can be removed).
p358f_unreadable <- function(path, env = parent.frame()) {
  mode <- if (dir.exists(path)) "755" else "644"
  Sys.chmod(path, "000")
  withr::defer(Sys.chmod(path, mode), envir = env)
}

p358f_skip_unless_unreadable <- function() {
  p358f_skip_unless(c("zip", "unzip", "sha256sum"))
  probe <- tempfile("p358f-probe-")
  writeLines("x", probe)
  Sys.chmod(probe, "000")
  readable <- file.access(probe, 4L) == 0L
  Sys.chmod(probe, "644")
  unlink(probe)
  skip_if(readable, "a file with mode 000 is still readable here (running as root)")
}

# An early reason: the 4.3 row's size field no longer the zip's.
p358f_break_size <- function(dir) {
  f <- file.path(dir, "binding-r4.3", "binding.tsv")
  fields <- strsplit(readLines(f, warn = FALSE), "\t", fixed = TRUE)[[1L]]
  fields[[8L]] <- "1"
  writeLines(paste(fields, collapse = "\t"), f)
}

test_that("the check-rows fixture passes untouched", {
  p358f_skip_unless(c("zip", "unzip", "sha256sum"))
  d <- p358f_artifacts()
  res <- p358f_check_rows(d)
  expect_identical(res$status, 0L, info = res$stderr)
  expect_length(readLines(res$out), 4L)
})

test_that("check-rows records a row file it cannot read beside the earlier reasons, and writes nothing", {
  p358f_skip_unless_unreadable()
  d <- p358f_artifacts()
  p358f_break_size(d)
  p358f_unreadable(file.path(d, "binding-r4.4", "binding.tsv"))
  res <- p358f_check_rows(d)
  expect_identical(res$status, 1L)
  expect_match(res$stderr, "check-rows: binding-r4.3: the row says", fixed = TRUE)
  expect_match(res$stderr, "check-rows: binding-r4.4[^\n]*cannot read[^\n]*binding.tsv", perl = TRUE)
  expect_false(file.exists(res$out))
})

test_that("check-rows records a zip it cannot read beside the earlier reasons, and writes nothing", {
  p358f_skip_unless_unreadable()
  d <- p358f_artifacts()
  p358f_break_size(d)
  p358f_unreadable(file.path(d, "binding-r4.5", "cuplyr-binding-0.3.0-r4.5-linux-x86_64.zip"))
  res <- p358f_check_rows(d)
  expect_identical(res$status, 1L)
  expect_match(res$stderr, "check-rows: binding-r4.3: the row says", fixed = TRUE)
  expect_match(res$stderr,
               "check-rows: binding-r4.5[^\n]*cannot read[^\n]*cuplyr-binding-0.3.0-r4.5-linux-x86_64.zip",
               perl = TRUE)
  expect_false(file.exists(res$out))
})

test_that("check-rows records a directory it cannot read beside the earlier reasons, and writes nothing", {
  p358f_skip_unless_unreadable()
  d <- p358f_artifacts()
  p358f_break_size(d)
  extra <- file.path(d, "binding-extra")
  dir.create(extra)
  p358f_unreadable(extra)
  res <- p358f_check_rows(d)
  expect_identical(res$status, 1L)
  expect_match(res$stderr, "check-rows: binding-r4.3: the row says", fixed = TRUE)
  expect_match(res$stderr, "check-rows: [^\n]*cannot read[^\n]*binding-extra", perl = TRUE)
  expect_false(file.exists(res$out))
})

# --- the Rcpp pin (#251) ----------------------------------------------------------------------------

p358f_rcpp_pins <- c(
  "4.3" = "7e283533b4466588a83d25d617c15785f5078d57c0562223c293eb40702d388a",
  "4.4" = "e3a3ec310d0028d8458ffbba67aeef05d2fef0f68d4339e600940b1e24366651",
  "4.5" = "ed6af36c76144c04f7b0e0e7fc7ad8011241a2a652709fe842d09ca7bf342697",
  "4.6" = "7e178b933c5cd29991c5273d41fa21cdebbc850914052eff0ee409fe084ea503"
)

p358f_workflow <- function() {
  skip_if_not_installed("yaml")
  wf <- yaml::read_yaml(file.path(p358f_root(), ".github", "workflows", "binding.yaml"))
  names(wf)[names(wf) == "TRUE"] <- "on"
  wf
}

test_that("tools/binding/rcpp.sha256 pins the Rcpp file of each R minor the workflow builds for", {
  path <- file.path(p358f_root(), "tools", "binding", "rcpp.sha256")
  expect_true(file.exists(path))
  pins <- readLines(path, warn = FALSE)
  r <- unlist(p358f_workflow()$jobs$build$strategy$matrix$r)
  minors <- sub("\\.[0-9]+$", "", r)
  expect_setequal(minors, names(p358f_rcpp_pins))
  expect_identical(pins, sprintf("%s  %s/Rcpp_1.1.2.tar.gz", p358f_rcpp_pins[minors], minors))
})

test_that("the workflow checks the Rcpp file against the pin after installing it and before compiling", {
  steps <- p358f_workflow()$jobs$build$steps
  runs <- vapply(steps, function(s) if (is.character(s$run)) s$run else "", "")
  install <- grep("install-r-packages.R", runs, fixed = TRUE)
  check <- grep("tools/binding/ci-build check-rcpp", runs, fixed = TRUE)
  compile <- grep("tools/binding/ci-build compile", runs, fixed = TRUE)
  expect_length(install, 1L)
  expect_length(check, 1L)
  expect_length(compile, 1L)
  expect_true(install < check && check < compile)
})

# Run `ci-build check-rcpp` with the R running these tests first on the PATH,
# `sums` as $RPKGS/SHA256SUMS (NULL: no such file) and `pins` as the pin file.
p358f_check_rcpp <- function(sums, pins, env = parent.frame()) {
  p358f_skip_unless(c("bash", "sed"))
  rscript <- file.path(R.home("bin"), "Rscript")
  skip_if_not(file.exists(rscript), "no Rscript beside this R")
  dir <- withr::local_tempdir("p358f-rcpp-", .local_envir = env)
  rpkgs <- file.path(dir, "rpkgs")
  dir.create(rpkgs)
  if (!is.null(sums)) writeLines(sums, file.path(rpkgs, "SHA256SUMS"))
  pin_file <- file.path(dir, "rcpp.sha256")
  writeLines(pins, pin_file)
  p358f_run("ci-build", "check-rcpp",
            env = c(paste0("PATH=", shQuote(paste0(R.home("bin"), ":", Sys.getenv("PATH")))),
                    paste0("RPKGS=", shQuote(rpkgs)), paste0("RCPP_PINS=", shQuote(pin_file)),
                    paste0("OUT=", shQuote(dir))))
}

p358f_this_minor <- function() {
  v <- getRversion()
  paste(v$major, v$minor, sep = ".")
}

test_that("ci-build check-rcpp accepts the Rcpp file the pin names for this R minor", {
  m <- p358f_this_minor()
  sums <- c(paste0(p358f_hash("1"), "  cli_3.6.5.tar.gz"), paste0(p358f_hash("2"), "  Rcpp_1.1.2.tar.gz"))
  pins <- c(sprintf("%s  9.9/Rcpp_1.1.2.tar.gz", p358f_hash("3")),
            sprintf("%s  %s/Rcpp_1.1.2.tar.gz", p358f_hash("2"), m))
  res <- p358f_check_rcpp(sums, pins)
  expect_identical(res$status, 0L, info = paste(res$stdout, res$stderr))
})

test_that("ci-build check-rcpp stops on another hash, another Rcpp file, no pin for this R, or no list", {
  m <- p358f_this_minor()
  sums <- c(paste0(p358f_hash("1"), "  cli_3.6.5.tar.gz"), paste0(p358f_hash("2"), "  Rcpp_1.1.2.tar.gz"))

  # the same file name with other bytes
  res <- p358f_check_rcpp(sums, sprintf("%s  %s/Rcpp_1.1.2.tar.gz", p358f_hash("4"), m))
  expect_false(res$status == 0L)
  expect_match(res$stderr, p358f_hash("2"), fixed = TRUE)
  expect_match(res$stderr, p358f_hash("4"), fixed = TRUE)
  expect_match(res$stderr, m, fixed = TRUE)

  # the snapshot served another Rcpp version
  res <- p358f_check_rcpp(sums, sprintf("%s  %s/Rcpp_1.1.1.tar.gz", p358f_hash("2"), m))
  expect_false(res$status == 0L)
  expect_match(res$stderr, "Rcpp_1.1.2.tar.gz", fixed = TRUE)
  expect_match(res$stderr, "Rcpp_1.1.1.tar.gz", fixed = TRUE)

  # no line for this R minor
  res <- p358f_check_rcpp(sums, sprintf("%s  9.9/Rcpp_1.1.2.tar.gz", p358f_hash("2")))
  expect_false(res$status == 0L)
  expect_match(res$stderr, m, fixed = TRUE)
  expect_match(res$stderr, "rcpp.sha256", fixed = TRUE)

  # no SHA256SUMS
  res <- p358f_check_rcpp(NULL, sprintf("%s  %s/Rcpp_1.1.2.tar.gz", p358f_hash("2"), m))
  expect_false(res$status == 0L)
  expect_match(res$stderr, "SHA256SUMS", fixed = TRUE)
})
