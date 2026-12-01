# Make CRAN's package index available offline, as a local repository.
#
#   Rscript .github/scripts/cran-index.R <dir>
#
# R CMD check's "unstated dependencies in tests" check keeps only the names it
# finds in CRAN's index (tools:::.check_packages_used_in_tests calls
# utils::available.packages() on the standard repositories), so quoted test
# code naming a placeholder package or a package that is not on CRAN is not
# reported. With the network cut and no index, available.packages() is empty
# and every such name is reported. This script runs BEFORE the network is cut:
# it downloads CRAN's PACKAGES files into <dir>, and writes <dir>/repositories,
# a copy of R's own repositories file whose CRAN and BioC rows point at those
# local directories (the BioC ones are empty). Setting R_REPOSITORIES to that
# file makes tools:::.get_standard_repository_URLs(), and so every R process
# of the check, use it (utils:::.get_repositories() honours the variable).
# Base R only.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("usage: cran-index.R <dir>")
dir <- args[[1L]]
dir.create(dir, recursive = TRUE, showWarnings = FALSE)
dir <- normalizePath(dir, winslash = "/")

# Where available.packages() looks for a repository's index, for each package
# type it may resolve to (source, and the binary type of this platform).
contrib_dirs <- function(repo) {
  urls <- unique(unlist(lapply(c("source", "binary"), function(type) {
    tryCatch(utils::contrib.url(repo, type = type), error = function(e) NULL)
  })))
  sub("^file://", "", urls)
}

# CRAN: the real index, in the same layout as the mirror.
cran <- file.path(dir, "cran")
cran_url <- "https://cloud.r-project.org"
src <- file.path(cran, "src", "contrib")
dir.create(src, recursive = TRUE, showWarnings = FALSE)
for (f in c("PACKAGES", "PACKAGES.gz", "PACKAGES.rds")) {
  utils::download.file(paste0(cran_url, "/src/contrib/", f), file.path(src, f),
                       mode = "wb", quiet = TRUE)
}
for (d in contrib_dirs(paste0("file://", cran))) {
  if (identical(normalizePath(d, mustWork = FALSE), normalizePath(src))) next
  dir.create(d, recursive = TRUE, showWarnings = FALSE)
  file.copy(file.path(src, c("PACKAGES", "PACKAGES.gz", "PACKAGES.rds")), d,
            overwrite = TRUE)
}
n <- nrow(readRDS(file.path(src, "PACKAGES.rds")))
if (n < 15000L) stop("CRAN's index has only ", n, " packages; the download looks wrong")

# BioC rows: empty repositories (the index file may be empty).
bioc <- c("BioCsoft", "BioCann", "BioCexp")
for (b in bioc) {
  repo <- file.path(dir, b)
  for (d in contrib_dirs(paste0("file://", repo))) {
    dir.create(d, recursive = TRUE, showWarnings = FALSE)
    file.create(file.path(d, "PACKAGES"))
  }
}

# R's repositories file with those URLs.
rep_file <- file.path(R.home("etc"), "repositories")
lines <- readLines(rep_file)
set_url <- function(lines, row, url) {
  i <- grep(paste0("^", row, "\t"), lines)
  if (length(i) != 1L) stop("no unique ", row, " row in ", rep_file)
  fields <- strsplit(lines[[i]], "\t", fixed = TRUE)[[1L]]
  fields[[3L]] <- url
  lines[[i]] <- paste(fields, collapse = "\t")
  lines
}
lines <- set_url(lines, "CRAN", paste0("file://", cran))
for (b in bioc) lines <- set_url(lines, b, paste0("file://", file.path(dir, b)))
out <- file.path(dir, "repositories")
writeLines(lines, out)

# Prove it from the reader's side, the way the check will use it.
Sys.setenv(R_REPOSITORIES = out)
repos <- tools:::.get_standard_repository_URLs()
avail <- utils::available.packages(repos = repos)
if (!"dplyr" %in% rownames(avail) || "polars" %in% rownames(avail)) {
  stop("the offline index does not look like CRAN's: ", nrow(avail), " packages")
}
cat("offline CRAN index:", nrow(avail), "packages;", out, "\n")
