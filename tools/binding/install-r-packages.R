# install-r-packages.R DATE [KEEPDIR]
#
# Installs what the binding build and its smoke test need from a dated Posit
# Package Manager snapshot: the package's Imports (Rcpp among them, which the
# binding is compiled against and the child R that test-loads it loads) and
# digest where this R has no tools::sha256sum() (before R 4.5, cuplyr_sha256()'s
# fallback). Nothing from Suggests. Run from the repository root, in the
# manylinux container; DATE is the snapshot, such as 2026-11-30, so that a
# rerun of the workflow installs the same versions. With KEEPDIR the downloaded
# package files are kept there, with a SHA256SUMS file listing them (in
# `sha256sum -c` format): the build records the Rcpp file's hash in binding.dcf.
#
# Package Manager serves binaries for the RHEL 8 family under the name
# `centos8` (`rhel8` is only an alias in its own setup page), and only when the
# user agent names the R version.

args <- commandArgs(trailingOnly = TRUE)
if (!length(args) %in% 1:2 || !grepl("^[0-9]{4}-[0-9]{2}-[0-9]{2}$", args[[1L]])) {
  stop("usage: Rscript tools/binding/install-r-packages.R YYYY-MM-DD [KEEPDIR]", call. = FALSE)
}
keep <- if (length(args) == 2L) args[[2L]] else NULL
repo <- paste0("https://packagemanager.posit.co/cran/__linux__/centos8/", args[[1L]])
options(
  repos = c(CRAN = repo),
  HTTPUserAgent = sprintf("R/%s R (%s)", getRversion(),
                          paste(getRversion(), R.version["platform"], R.version["arch"], R.version["os"]))
)

desc <- read.dcf("DESCRIPTION", fields = "Imports")[1L, 1L]
imports <- trimws(gsub("\\([^)]*\\)", "", strsplit(desc, ",", fixed = TRUE)[[1L]]))
imports <- imports[nzchar(imports)]
base <- rownames(installed.packages(priority = "base"))
pkgs <- setdiff(imports, base)
if (getRversion() < "4.5.0") {
  pkgs <- c(pkgs, "digest")
}
cat("Installing from", repo, ":", paste(pkgs, collapse = " "), "\n")

# a failed install is a warning in install.packages(), so check afterwards
if (is.null(keep)) {
  install.packages(pkgs, Ncpus = 4L)
} else {
  dir.create(keep, recursive = TRUE, showWarnings = FALSE)
  install.packages(pkgs, Ncpus = 4L, destdir = keep)
  files <- list.files(keep, pattern = "[.]tar[.]gz$")
  if (length(files) == 0L) {
    stop("install.packages() kept no package files in ", keep, call. = FALSE)
  }
  sums <- system2("sha256sum", shQuote(file.path(keep, files)), stdout = TRUE)
  writeLines(sub("  .*/", "  ", sums), file.path(keep, "SHA256SUMS"))
}
missing <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing) > 0L) {
  stop("could not install: ", paste(missing, collapse = ", "), call. = FALSE)
}
for (p in pkgs) {
  cat(sprintf("%-12s %s\n", p, as.character(packageVersion(p))))
}
