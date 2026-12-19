#!/usr/bin/env Rscript
# Perf-baseline step of the merge gate (called by tools/merge-gate; not for
# agents). Pure R on the baseline JSON and the perf run's TSV: no GPU, no
# package load.
#
#   Rscript tools/perf-gate.R --baseline <perf_baseline.json> --perf <perf.tsv>
#
# A perf run that "passes" proves nothing when its benchmarks skipped (#315).
# This requires, for every id of the baseline that does not start with an
# underscore (the `_calibration*` entries are not benchmarks), a `pass` row
# named `perf: <id>` in the run's TSV (tests/testthat/test-perf-regression.R
# names each benchmark's test_that() block that way, which a test pins). An id
# the baseline does not hold yet needs nothing: the merge queue's ratchet adds
# it. A missing, unreadable, unparsable or empty baseline, or a missing perf
# TSV, fails.
#
# Prints `perf: PASS` or `perf: FAIL (...)` naming the missing ids. Exit 0 =
# PASS, 3 = FAIL; anything else is a script error.

args <- commandArgs(trailingOnly = TRUE)
opt <- function(name) {
  i <- match(name, args)
  if (is.na(i) || i == length(args)) stop("missing ", name, call. = FALSE)
  args[[i + 1L]]
}
baseline_path <- opt("--baseline")
perf_path <- opt("--perf")

fail <- function(why) {
  cat(sprintf("perf: FAIL (%s)\n", why))
  quit(status = 3L)
}

if (!file.exists(baseline_path)) fail(sprintf("no perf baseline at %s", baseline_path))
if (!requireNamespace("jsonlite", quietly = TRUE)) stop("jsonlite is needed to read the baseline", call. = FALSE)
txt <- paste(readLines(baseline_path, warn = FALSE), collapse = "\n")
baseline <- if (nzchar(trimws(txt))) {
  tryCatch(jsonlite::fromJSON(txt, simplifyVector = FALSE), error = function(e) NULL)
} else {
  NULL
}
if (is.null(baseline) || !is.list(baseline) || is.null(names(baseline))) {
  fail(sprintf("the perf baseline %s is empty or does not parse as a JSON object", baseline_path))
}
ids <- setdiff(names(baseline), "")
ids <- ids[!startsWith(ids, "_")]
if (length(ids) == 0L) fail(sprintf("the perf baseline %s holds no benchmark", baseline_path))

if (!file.exists(perf_path)) fail(sprintf("no perf results at %s", perf_path))
perf <- utils::read.delim(perf_path, sep = "\t", quote = "", stringsAsFactors = FALSE,
                          colClasses = "character", na.strings = character(), comment.char = "")
if (!all(c("test", "status") %in% names(perf))) stop("the perf results lack the test and status columns", call. = FALSE)

passed <- perf$test[perf$status == "pass"]
missing <- ids[!(paste0("perf: ", ids) %in% passed)]
if (length(missing) > 0L) {
  shown <- utils::head(missing, 20L)
  fail(sprintf("%d baseline id(s) without a pass row: %s%s", length(missing), paste(shown, collapse = ", "),
               if (length(missing) > length(shown)) ", ..." else ""))
}
cat("perf: PASS\n")
quit(status = 0L)
