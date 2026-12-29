# The development section of NEWS.md is grouped like the 0.2.0 entry, with the
# changes that break scripts or change results first (#307). The checks read
# the source tree, so they skip where it isn't there, through
# skip_if_no_source_tree() (helper-memory.R).

p307n_lines <- function() {
  readLines(file.path(cuplyr_source_root(), "NEWS.md"), warn = FALSE, encoding = "UTF-8")
}

# The lines of one release's entry: from its "# cuplyr ..." heading to the next.
p307n_release <- function(lines, heading) {
  tops <- grep("^# ", lines)
  start <- which(lines == heading)
  stopifnot(length(start) == 1L)
  end <- c(tops[tops > start], length(lines) + 1L)[1L] - 1L
  lines[(start + 1L):end]
}

p307n_dev <- function() p307n_release(p307n_lines(), "# cuplyr (development version)")

# The `## ` sections of an entry, as a named list of their lines.
p307n_sections <- function(entry) {
  heads <- grep("^## ", entry)
  ends <- c(heads[-1L] - 1L, length(entry))
  stats::setNames(
    lapply(seq_along(heads), function(i) entry[seq.int(heads[i] + 1L, length.out = ends[i] - heads[i])]),
    sub("^## ", "", entry[heads])
  )
}

test_that("the development section is grouped like 0.2.0, breaking changes first", {
  skip_if_no_source_tree()
  dev <- p307n_dev()
  released <- names(p307n_sections(p307n_release(p307n_lines(), "# cuplyr 0.2.0")))
  heads <- sub("^## ", "", grep("^## ", dev, value = TRUE))
  expect_gte(length(heads), 3L)
  expect_identical(heads[1L], "Breaking changes")
  # only 0.2.0's section names, in 0.2.0's order
  expect_identical(setdiff(heads, released), character())
  expect_identical(heads, released[released %in% heads])
  # no bullet sits outside a section
  first <- c(grep("^## ", dev), length(dev) + 1L)[1L]
  expect_identical(grep("^\\* ", dev[seq_len(first - 1L)], value = TRUE), character())
})

test_that("the changes that alter results or break scripts are under Breaking changes", {
  skip_if_no_source_tree()
  breaking <- paste(p307n_sections(p307n_dev())[["Breaking changes"]], collapse = "\n")
  breaking <- gsub("\\s+", " ", breaking)
  needles <- c(
    year = "`year()`, `month()`, `yday()` and `wday()` on a `tbl_gpu` now return doubles",
    second = "`second()` from lubridate on a POSIXct column",
    case_when = "gives dplyr's recycling error where it used to return a value (#140)",
    dplyr = "cuplyr now requires dplyr 1.2.0 or later",
    infer_schema = "`infer_schema()` is deprecated",
    binding = "The C++ is no longer compiled when the package is installed",
    bind = "`bind_rows()` and `bind_cols()` are no longer exported",
    base = "`duplicated()`, `anyDuplicated()`, `unlist()` and `str()` on a `tbl_gpu` now stop",
    tidyr = "and `tidyr::replace_na()` returned the table unchanged"
  )
  for (nm in names(needles)) {
    expect_match(breaking, needles[[nm]], fixed = TRUE, info = nm)
  }
})

test_that("NEWS no longer says check_deps() never asks for a CUDA toolkit", {
  skip_if_no_source_tree()
  dev <- gsub("\\s+", " ", paste(p307n_dev(), collapse = "\n"))
  expect_false(grepl("`check_deps()` no longer asks for a CUDA toolkit", dev, fixed = TRUE))
  expect_false(grepl("fail until the new installers arrive", dev, fixed = TRUE))
})

test_that("NEWS has a bullet for the documentation pass", {
  skip_if_no_source_tree()
  dev <- paste(p307n_dev(), collapse = "\n")
  expect_match(dev, "(#307)", fixed = TRUE)
  expect_match(dev, "?cuplyr", fixed = TRUE)
})
