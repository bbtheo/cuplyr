# NEWS.md stays short enough to read (#431): the newest section has a summary
# and short entries, 0.3.0 keeps its breaking changes, and released sections are
# left alone. The checks read the source tree, so they skip where it isn't there.

p431_lines <- function() {
  readLines(file.path(cuplyr_source_root(), "NEWS.md"), warn = FALSE, encoding = "UTF-8")
}

# The lines under the `# ` heading at line `start`, up to the next one.
p431_entry <- function(lines, start) {
  tops <- c(grep("^# ", lines), length(lines) + 1L)
  lines[seq_len(tops[tops > start][1L] - 1L)][-seq_len(start)]
}

# The bullets of a section, each as one line; a nested list is part of its bullet.
p431_bullets <- function(entry) {
  entry <- entry[!grepl("^#", entry)]
  first <- grep("^\\* ", entry)
  if (!length(first)) return(character())
  entry <- entry[first[1L]:length(entry)]
  text <- tapply(entry, cumsum(grepl("^\\* ", entry)), paste, collapse = " ")
  trimws(gsub("\\s+", " ", as.vector(text)))
}

p431_words <- function(x) lengths(strsplit(trimws(x), "\\s+"))

max_words <- 90L

test_that("the entries of the newest section are short and end with their issue number", {
  skip_if_no_source_tree()
  lines <- p431_lines()
  bullets <- p431_bullets(p431_entry(lines, grep("^# ", lines)[1L]))
  long <- bullets[p431_words(bullets) > max_words]
  expect(length(long) == 0L, paste0(
    length(long), " NEWS entries have more than ", max_words, " words. Write one to three ",
    "sentences about what a user notices, and put limits and rare cases on the help page:\n",
    paste0("  ", substr(long, 1L, 70L), " ...", collapse = "\n")
  ))
  unnumbered <- bullets[!grepl("\\(#[0-9]+(, #[0-9]+)*\\)\\.?$", bullets)]
  expect(length(unnumbered) == 0L, paste0(
    length(unnumbered), " NEWS entries don't end with their issue number, as in (#123):\n",
    paste0("  ", substr(unnumbered, 1L, 70L), " ...", collapse = "\n")
  ))
})

# 0.3.0's section: under its own heading once it is released, else the
# development version's.
p431_0_3_0 <- function() {
  lines <- p431_lines()
  start <- c(grep("^# cuplyr 0\\.3\\.0\\s*$", lines), grep("^# cuplyr \\(development version\\)", lines))
  p431_entry(lines, start[1L])
}

test_that("the 0.3.0 section starts with a short summary", {
  skip_if_no_source_tree()
  entry <- p431_0_3_0()
  summary <- paste(entry[seq_len(grep("^## ", entry)[1L] - 1L)], collapse = " ")
  expect_gte(p431_words(summary), 40L)
  expect_lte(p431_words(summary), 150L)
})

test_that("0.3.0 lists every breaking change", {
  skip_if_no_source_tree()
  entry <- p431_0_3_0()
  heads <- grep("^## ", entry)
  start <- which(entry == "## Breaking changes")
  expect_length(start, 1L)
  breaking <- paste(entry[start:(c(heads[heads > start], length(entry) + 1L)[1L] - 1L)], collapse = "\n")
  issues <- c(74, 76, 112, 140, 171, 172, 178, 180, 184, 197, 269, 272, 280, 284, 286, 304, 305)
  found <- vapply(issues, function(i) grepl(paste0("#", i, "\\b"), breaking), logical(1))
  expect_identical(issues[!found], numeric())
})

test_that("the sections of 0.2.0 and older releases are unchanged", {
  skip_if_no_source_tree()
  lines <- p431_lines()
  released <- lines[grep("^# cuplyr 0\\.2\\.0\\s*$", lines):length(lines)]
  file <- withr::local_tempfile()
  con <- file(file, "wb")
  writeLines(released, con, sep = "\n", useBytes = TRUE)
  close(con)
  expect_identical(unname(tools::md5sum(file)), "002da0962c788e8910102e60d752a7a1")
})
