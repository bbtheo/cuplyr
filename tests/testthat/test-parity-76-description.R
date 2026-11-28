# #76: DESCRIPTION states the dplyr version cuplyr really needs.
#
# cuplyr imports dplyr::filter_out() (and registers a filter_out() method),
# which first appeared in dplyr 1.2.0. With a lower floor, installing next to
# dplyr 1.1.x succeeds and loading then fails.

p76_description <- function() {
  path <- system.file("DESCRIPTION", package = "cuplyr")
  skip_if(!nzchar(path), "DESCRIPTION not found")
  read.dcf(path)
}

# The `>=` version required for `pkg` in the Imports field, or NULL.
p76_required_version <- function(pkg) {
  imports <- p76_description()[1, "Imports"]
  entries <- trimws(strsplit(imports, ",", fixed = TRUE)[[1]])
  names <- trimws(sub("\\(.*$", "", entries))
  entry <- entries[names == pkg]
  if (length(entry) != 1L || !grepl(">=", entry, fixed = TRUE)) {
    return(NULL)
  }
  package_version(trimws(sub("^.*>=\\s*([0-9.-]+)\\s*\\).*$", "\\1", entry)))
}

# dplyr functions by the version that added them (dplyr NEWS.md).
p76_dplyr_added <- c(
  filter_out = "1.2.0", when_any = "1.2.0", when_all = "1.2.0",
  replace_when = "1.2.0", recode_values = "1.2.0", replace_values = "1.2.0",
  reframe = "1.1.0", pick = "1.1.0", join_by = "1.1.0", cross_join = "1.1.0",
  consecutive_id = "1.1.0", case_match = "1.1.0", symdiff = "1.1.0"
)

# dplyr names cuplyr imports (NAMESPACE) or calls as dplyr::name (R/ sources).
p76_dplyr_names_used <- function() {
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
  ns_file <- file.path(root, "NAMESPACE")
  r_dir <- file.path(root, "R")
  skip_if(!file.exists(ns_file) || !dir.exists(r_dir), "package source tree not available")
  ns <- readLines(ns_file, warn = FALSE)
  imported <- sub("^importFrom\\(dplyr,\\s*([^)]+)\\)$", "\\1",
                  grep("^importFrom\\(dplyr,", ns, value = TRUE))
  src <- unlist(lapply(list.files(r_dir, pattern = "[.]R$", full.names = TRUE),
                       readLines, warn = FALSE))
  called <- sub("^dplyr::", "", unlist(regmatches(src, gregexpr("dplyr::[A-Za-z_.][A-Za-z0-9_.]*", src))))
  unique(gsub("`", "", c(imported, called)))
}

test_that("DESCRIPTION requires dplyr >= 1.2.0, the release that added filter_out()", {
  req <- p76_required_version("dplyr")
  expect_false(is.null(req), info = "Imports should list dplyr with a `>=` version")
  expect_identical(as.character(req), "1.2.0")
})

test_that("the dplyr floor covers every dplyr function cuplyr imports or calls", {
  req <- p76_required_version("dplyr")
  expect_false(is.null(req))
  used <- p76_dplyr_names_used()
  expect_true("filter_out" %in% used)
  known <- intersect(used, names(p76_dplyr_added))
  for (nm in known) {
    expect_true(req >= package_version(p76_dplyr_added[[nm]]),
                info = sprintf("dplyr::%s needs dplyr >= %s, DESCRIPTION says >= %s",
                               nm, p76_dplyr_added[[nm]], req))
  }
})

test_that("the installed dplyr satisfies the stated floor", {
  req <- p76_required_version("dplyr")
  expect_false(is.null(req))
  expect_true(utils::packageVersion("dplyr") >= req)
})
