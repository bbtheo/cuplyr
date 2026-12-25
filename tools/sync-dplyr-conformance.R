#!/usr/bin/env Rscript
# Vendor dplyr's own testthat suite into inst/dplyr-conformance/tests/.
#
# Usage:
#   Rscript tools/sync-dplyr-conformance.R
#
# What it does:
#   1. Find dplyr's tests/testthat/: an installed dplyr that still ships it
#      (source installs do, CRAN binaries strip tests/), else a shallow git clone
#      of tidyverse/dplyr at the tag below.
#   2. Copy its test files, helpers, _snaps/ and fixture files into
#      inst/dplyr-conformance/tests/, replacing the previous copy.
#   3. Regenerate inst/dplyr-conformance/PROVENANCE.txt (version, source, commit,
#      date).
#
# dplyr is MIT licensed: inst/dplyr-conformance/README.md holds the attribution
# note that copying its files verbatim requires.

pinned_tag <- "v1.2.1"

find_pkg_root <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) == 1) {
    script_path <- normalizePath(sub("^--file=", "", file_arg))
    return(normalizePath(file.path(dirname(script_path), "..")))
  }
  normalizePath(".")
}
pkg_root <- find_pkg_root()
dest_dir <- file.path(pkg_root, "inst", "dplyr-conformance", "tests")
dir.create(dest_dir, recursive = TRUE, showWarnings = FALSE)

message("cuplyr conformance vendoring: pkg_root = ", pkg_root)

# ---- 1. Locate a source of dplyr's tests/testthat/ -------------------------

candidate_test_dirs <- function() {
  candidates <- character(0)
  for (lib in .libPaths()) {
    d <- file.path(lib, "dplyr", "tests", "testthat")
    if (dir.exists(d)) candidates <- c(candidates, d)
  }
  # Also the user libraries of other R versions than the one running this.
  home_r_glob <- Sys.glob(file.path(Sys.getenv("HOME"), "R", "*", "*"))
  for (lib in home_r_glob) {
    d <- file.path(lib, "dplyr", "tests", "testthat")
    if (dir.exists(d) && !(d %in% candidates)) candidates <- c(candidates, d)
  }
  unique(candidates)
}

dplyr_version_at <- function(lib_dplyr_dir) {
  desc <- file.path(lib_dplyr_dir, "DESCRIPTION")
  if (!file.exists(desc)) {
    return(NA_character_)
  }
  read.dcf(desc, fields = "Version")[1, 1]
}

installed_candidates <- candidate_test_dirs()
installed_candidates <- Filter(function(d) {
  length(Sys.glob(file.path(d, "test-*.R"))) > 0
}, installed_candidates)

source_kind <- NULL
source_dir <- NULL
source_version <- NA_character_
source_note <- NULL

if (length(installed_candidates) > 0) {
  source_dir <- installed_candidates[[1]]
  lib_dplyr_dir <- dirname(dirname(source_dir))
  source_version <- dplyr_version_at(lib_dplyr_dir)
  source_kind <- "installed-library"
  source_note <- sprintf(
    "Copied from a local installed dplyr package that still ships tests/testthat/ (%s), dplyr %s.",
    source_dir, source_version
  )
  message(
    "Found installed dplyr tests at ", source_dir,
    " (dplyr ", source_version, ")"
  )
} else {
  message(
    "No installed dplyr copy ships tests/testthat/ -- falling back to a ",
    "shallow git clone of tidyverse/dplyr@", pinned_tag
  )
  tmp <- tempfile("dplyr-conformance-clone-")
  dir.create(tmp)
  clone_cmd <- sprintf(
    "git clone --depth 1 --branch %s https://github.com/tidyverse/dplyr.git %s",
    shQuote(pinned_tag), shQuote(tmp)
  )
  status <- system(clone_cmd)
  if (status != 0) {
    stop(
      "Could not find an installed dplyr copy with tests/testthat/, and ",
      "the fallback git clone of tidyverse/dplyr@", pinned_tag, " failed ",
      "(network access may be unavailable in this environment). ",
      "Install a source copy of dplyr (install.packages('dplyr', type = 'source')) ",
      "or provide network access and re-run this script."
    )
  }
  source_dir <- file.path(tmp, "tests", "testthat")
  source_version <- pinned_tag
  source_kind <- "git-clone"
  commit <- tryCatch(
    system2("git", c("-C", shQuote(tmp), "rev-parse", "HEAD"), stdout = TRUE),
    error = function(e) NA_character_
  )
  source_note <- sprintf(
    "Cloned from https://github.com/tidyverse/dplyr.git @ %s (commit %s).",
    pinned_tag, commit
  )
}

# ---- 2. Copy test-*.R and helper-*.R into inst/dplyr-conformance/tests/ ----

src_files <- sort(c(
  Sys.glob(file.path(source_dir, "test-*.R")),
  Sys.glob(file.path(source_dir, "helper-*.R"))
))
if (length(src_files) == 0) {
  stop("No test-*.R/helper-*.R files found at ", source_dir)
}

# Wipe previous vendor drop so deletions upstream are reflected on re-sync.
old_files <- Sys.glob(file.path(dest_dir, "*.R"))
if (length(old_files) > 0) file.remove(old_files)
old_snaps <- file.path(dest_dir, "_snaps")
if (dir.exists(old_snaps)) unlink(old_snaps, recursive = TRUE)

invisible(file.copy(src_files, dest_dir, overwrite = TRUE))
message("Vendored ", length(src_files), " files into ", dest_dir)

# _snaps/ decides which statements of an error snapshot must error
# (tools/conformance-lib.R); fixture data files (utf-8.txt) are read by helpers.
snaps_src <- file.path(source_dir, "_snaps")
if (dir.exists(snaps_src)) {
  invisible(file.copy(snaps_src, dest_dir, recursive = TRUE, overwrite = TRUE))
  message("Vendored _snaps/ reference output into ", dest_dir)
}
fixture_files <- setdiff(
  list.files(source_dir, full.names = TRUE),
  c(src_files, snaps_src, file.path(source_dir, "testthat.R"))
)
fixture_files <- fixture_files[!file.info(fixture_files)$isdir %in% TRUE]
if (length(fixture_files) > 0) {
  invisible(file.copy(fixture_files, dest_dir, overwrite = TRUE))
  message("Vendored ", length(fixture_files), " fixture file(s): ", paste(basename(fixture_files), collapse = ", "))
}

# ---- 3. Provenance record ---------------------------------------------------

provenance <- c(
  "# Provenance for inst/dplyr-conformance/tests/",
  "# Generated by tools/sync-dplyr-conformance.R -- do not hand-edit.",
  "",
  paste0("Sync date: ", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")),
  paste0("Source kind: ", source_kind),
  paste0("dplyr version: ", source_version),
  paste0("Source detail: ", source_note),
  paste0("File count: ", length(src_files)),
  "",
  "License: dplyr is released under the MIT license (2026 dplyr authors).",
  "These files are vendored verbatim (copyright/license notice preserved",
  "in inst/dplyr-conformance/README.md) solely to run as an opt-in,",
  "non-CRAN-shipped conformance harness against cuplyr's tbl_gpu backend",
  "(see tools/run-dplyr-conformance.R). They are not part of cuplyr's own",
  "test suite and are not exercised by `pixi run test`/R CMD check.",
  "",
  "Files:",
  paste0("  - ", basename(src_files))
)
writeLines(provenance, file.path(dirname(dest_dir), "PROVENANCE.txt"))
message("Wrote provenance record to ", file.path(dirname(dest_dir), "PROVENANCE.txt"))
