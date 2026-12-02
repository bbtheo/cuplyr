# Remember which Suggests packages did not build on R devel.
#
#   source(".github/scripts/failed-builds.R")
#
# On R devel a package can stop building for weeks (duckdb from source runs for
# most of an hour before it fails). The dependency step records such a package
# and the version the lockfile named in a file inside the cached library, and
# the next runs leave it out of the resolution until the lockfile names another
# version: the failure is not built again on every run. Base R only; sourcing
# this file defines functions and runs nothing.

failed_builds_file <- function(lib) file.path(lib, ".failed-builds.tsv")

# The package names of a DESCRIPTION's Suggests field (`dcf` from read.dcf()).
suggests_of <- function(dcf) {
  if (!"Suggests" %in% colnames(dcf)) return(character())
  s <- trimws(sub("\\(.*$", "", strsplit(dcf[1, "Suggests"], ",")[[1]]))
  s[nzchar(s)]
}

# `dcf` without the packages `drop` in Suggests.
drop_suggests <- function(dcf, drop) {
  s <- trimws(strsplit(dcf[1, "Suggests"], ",")[[1]])
  s <- s[nzchar(s)]
  keep <- !(trimws(sub("\\(.*$", "", s)) %in% drop)
  dcf[1, "Suggests"] <- paste(s[keep], collapse = ",\n    ")
  dcf
}

# package -> version of what is installed in the library `lib`.
installed_versions <- function(lib) {
  ip <- utils::installed.packages(lib.loc = lib)
  stats::setNames(unname(ip[, "Version"]), rownames(ip))
}

# Which of `pkgs` are installed (`have`, from installed_versions()) at the
# version `locked` (from locked_versions()) names. Element by element.
installed_at_locked <- function(have, locked, pkgs) {
  ok <- pkgs %in% names(have) & pkgs %in% names(locked)
  ok[ok] <- unname(have[pkgs[ok]]) == unname(locked[pkgs[ok]])
  ok
}

# package -> version for every package a pak lockfile names. The lockfile is
# JSON, one object per package that starts with its "ref" and "package"; the
# first "version" after a "package" key is that package's.
locked_versions <- function(lock) {
  txt <- paste(readLines(lock, warn = FALSE), collapse = "\n")
  chunks <- strsplit(txt, '"package": *"', perl = TRUE)[[1L]][-1L]
  if (!length(chunks)) return(character())
  name <- regmatches(chunks, regexpr('^[^"]*', chunks))
  m <- regmatches(chunks, regexec('"version": *"([^"]*)"', chunks))
  version <- vapply(m, function(x) if (length(x) == 2L) x[[2L]] else NA_character_, character(1))
  ok <- !is.na(version) & !duplicated(name)
  stats::setNames(version[ok], name[ok])
}

# The recorded failures: a data frame of package and version.
read_failed_builds <- function(lib) {
  empty <- data.frame(package = character(), version = character(), stringsAsFactors = FALSE)
  f <- failed_builds_file(lib)
  if (!file.exists(f)) return(empty)
  d <- tryCatch(utils::read.delim(f, colClasses = "character", stringsAsFactors = FALSE),
                error = function(e) empty)
  if (!all(c("package", "version") %in% names(d))) return(empty)
  d[, c("package", "version"), drop = FALSE]
}

write_failed_builds <- function(lib, failed) {
  f <- failed_builds_file(lib)
  if (!nrow(failed)) {
    unlink(f)
  } else {
    utils::write.table(failed, f, sep = "\t", quote = FALSE, row.names = FALSE)
  }
  invisible(failed)
}

# Of `candidates`, the packages that failed before at the version `locked`
# (the output of locked_versions()) names now.
still_failing <- function(failed, locked, candidates) {
  v <- unname(locked[failed$package])
  failed$package[!is.na(v) & v == failed$version & failed$package %in% candidates]
}

# Of `candidates`, the packages an error message names on a line about a
# failure: pak's error for a package that did not build says so on the line
# that names it.
named_in_failure <- function(msg, candidates) {
  lines <- unlist(strsplit(msg, "\n", fixed = TRUE))
  lines <- lines[grepl("fail|error", lines, ignore.case = TRUE)]
  hit <- vapply(candidates, function(p) {
    # A name ends at a character that can't be part of one; a full stop ends
    # it too, unless a name character follows (the end of a sentence).
    re <- paste0("(^|[^A-Za-z0-9._])", gsub(".", "\\.", p, fixed = TRUE),
                 "([^A-Za-z0-9._]|[.]([^A-Za-z0-9._]|$)|$)")
    any(grepl(re, lines))
  }, logical(1))
  candidates[hit]
}
