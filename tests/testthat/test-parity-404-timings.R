# #404: the published timings come from one benchmark run, named with the card,
# the cuplyr version and the date, and the README, the vignettes and
# ?collect.tbl_gpu say in the same words when the GPU pays off. Two wording
# fixes ride along: "below" in vignette("query-optimization") and the #385 entry
# of NEWS.md. The checks read the source tree, so they skip where it isn't there
# (an installed package under R CMD check).

p404_root <- function() cuplyr_source_root()

p404_lines <- function(...) {
  readLines(file.path(p404_root(), ...), warn = FALSE, encoding = "UTF-8")
}

p404_read <- function(...) paste(p404_lines(...), collapse = "\n")

# Collapse runs of whitespace (line breaks included) to one space.
p404_squash <- function(x) gsub("[[:space:]]+", " ", x)

# The lines of a Markdown section: from the heading that matches `heading`
# (a regular expression for the heading's text) up to the next heading of the
# same or a higher level. Code chunks are skipped when looking for headings.
p404_section <- function(lines, heading, level = 2L) {
  in_code <- cumsum(grepl("^```", lines)) %% 2 == 1
  is_head <- !in_code & grepl("^#{1,6} ", lines)
  lev <- nchar(sub(" .*", "", lines))
  start <- which(is_head & lev == level & grepl(heading, sub("^#+ ", "", lines)))
  if (length(start) == 0L) return(character())
  start <- start[[1]]
  after <- which(is_head & lev <= level & seq_along(lines) > start)
  end <- if (length(after)) after[[1]] - 1L else length(lines)
  lines[start:end]
}

# The run the performance article reports: the text between `## Measurements`
# and its first `###` heading, which states the date, version and hardware.
p404_method <- function() {
  sec <- p404_section(p404_lines("vignettes", "performance.Rmd.orig"), "^Measurements$")
  sub3 <- which(grepl("^### ", sec))
  if (length(sub3)) sec <- sec[seq_len(sub3[[1]] - 1L)]
  paste(sec, collapse = "\n")
}

p404_dates <- function(x) regmatches(x, gregexpr("20[0-9]{2}-[0-9]{2}-[0-9]{2}", x))[[1]]

p404_version <- function(x) {
  regmatches(x, regexpr("cuplyr [0-9]+[.][0-9]+[.][0-9]+([.][0-9]+)?", x))
}

# Every "<number> ms" figure in `x`, as written.
p404_ms <- function(x) {
  m <- regmatches(x, gregexpr("[0-9]+([.][0-9]+)? ?ms\\b", x))[[1]]
  unique(trimws(sub("ms$", "", m)))
}

# The numeric cells of the Markdown tables in `lines`, first column left out
# (it holds the row counts).
p404_table_numbers <- function(lines) {
  rows <- grep("^\\|", lines, value = TRUE)
  rows <- rows[!grepl("^\\|[-| :]+\\|$", rows)]
  cells <- unlist(lapply(strsplit(rows, "|", fixed = TRUE), function(r) {
    r <- trimws(r[-1])
    r[-1]
  }))
  unique(cells[grepl("^[0-9]+([.][0-9]+)?$", cells)])
}

# The break-even statement: from "The GPU pays off" to the end of its paragraph.
p404_break_even <- function(...) {
  paras <- strsplit(p404_read(...), "\n[[:space:]]*\n")[[1]]
  hit <- grep("The GPU pays off", paras, fixed = TRUE, value = TRUE)
  if (length(hit) != 1L) return(NA_character_)
  trimws(sub("^.*?(The GPU pays off)", "\\1", p404_squash(hit), perl = TRUE))
}

test_that("vignette('performance') reports one new run: date, version, card and driver", {
  skip_if_no_source_tree()
  method <- p404_method()
  expect_true(nzchar(method))
  dates <- p404_dates(method)
  expect_true(length(dates) >= 1L)
  # the run comes after the machine's speed was restored on 2026-12-28
  expect_true(all(as.Date(dates) >= as.Date("2026-12-28")), info = paste(dates, collapse = ", "))
  expect_match(method, "RTX 5070", fixed = TRUE)
  expect_match(method, "620.85.02", fixed = TRUE)
  expect_match(p404_squash(method), "cuplyr 0.2.0.9000", fixed = TRUE)
  expect_no_match(method, "2026-10-26", fixed = TRUE)
  expect_no_match(method, "0.1.1.9000", fixed = TRUE)
  expect_no_match(method, "615.78.08", fixed = TRUE)
})

test_that("vignette('performance') drops the old table rows", {
  skip_if_no_source_tree()
  text <- p404_read("vignettes", "performance.Rmd.orig")
  old_rows <- c(
    "| 1e3 | 1.87 | 1.75 | 3.50 |",
    "| 1e6 | 2.00 | 2.00 | 22.0 |",
    "| 1e7 | 4.33 | 5.00 | 213 |",
    "| 5e7 | 17.5 | 18.5 | not run |",
    "| 68.4 | 18.0 |",
    "| filter | 0.36 | 0.35 |",
    "| 1e6 | 6.00 | 6.00 |",
    "| 1e7 | 63.0 | 54.0 |",
    "| 1e6 | 1.73 | 1.73 | 22.5 |",
    "| 1e7 | 6.20 | 4.86 | 183 |"
  )
  for (row in old_rows) expect_no_match(text, row, fixed = TRUE)
})

test_that("the README's timings name the card, version and date of the vignette's run, and match its numbers", {
  skip_if_no_source_tree()
  readme <- p404_lines("README.md")
  perf <- p404_section(readme, "^Performance$")
  lazy <- p404_section(readme, "^Lazy by default$")
  expect_true(length(perf) > 0L)
  perf_text <- p404_squash(paste(perf, collapse = "\n"))

  method <- p404_squash(p404_method())
  run_date <- p404_dates(method)[[1]]
  version <- p404_version(method)
  expect_length(version, 1L)
  expect_match(perf_text, "RTX 5070", fixed = TRUE)
  expect_match(perf_text, run_date, fixed = TRUE)
  expect_match(perf_text, version, fixed = TRUE)

  vignette <- p404_read("vignettes", "performance.Rmd.orig")
  figures <- c(
    p404_ms(perf_text),
    p404_ms(p404_squash(paste(lazy, collapse = "\n"))),
    p404_table_numbers(perf)
  )
  expect_true(length(figures) >= 3L)
  for (f in unique(figures)) {
    expect_match(vignette, f, fixed = TRUE, info = paste("README figure", f, "is not in vignette('performance')"))
  }
  # the old figures without a date are gone
  expect_no_match(perf_text, "63 ms", fixed = TRUE)
  expect_no_match(perf_text, "54 ms", fixed = TRUE)
})

test_that("README, getting-started, complex-analysis and performance state the break-even point in the same words", {
  skip_if_no_source_tree()
  statements <- c(
    readme = p404_break_even("README.md"),
    getting_started = p404_break_even("vignettes", "getting-started.Rmd.orig"),
    complex_analysis = p404_break_even("vignettes", "complex-analysis.Rmd.orig"),
    performance = p404_break_even("vignettes", "performance.Rmd.orig"),
    getting_started_knit = p404_break_even("vignettes", "getting-started.Rmd"),
    complex_analysis_knit = p404_break_even("vignettes", "complex-analysis.Rmd"),
    performance_knit = p404_break_even("vignettes", "performance.Rmd")
  )
  expect_false(anyNA(statements), info = paste(names(statements)[is.na(statements)], collapse = ", "))
  expect_length(unique(statements), 1L)
  s <- statements[[1]]
  # two measured thresholds: data already on the GPU, and upload plus collect counted
  numbers <- unique(regmatches(s, gregexpr("[0-9][0-9,.]*(e[0-9]+)?", s))[[1]])
  expect_true(length(numbers) >= 2L, info = s)
  expect_match(s, "dplyr", fixed = TRUE)

  # the three old statements are gone
  gs <- p404_squash(p404_read("vignettes", "getting-started.Rmd.orig"))
  ca <- p404_squash(p404_read("vignettes", "complex-analysis.Rmd.orig"))
  expect_no_match(gs, "usually above 10 million rows", fixed = TRUE)
  expect_no_match(gs, "Below about 100,000 rows", fixed = TRUE)
  expect_no_match(ca, "The GPU pays off at millions of rows.", fixed = TRUE)
})

test_that("?collect.tbl_gpu gives a measured transfer time instead of the PCIe estimate", {
  skip_if_no_source_tree()
  src <- p404_read("R", "collect.R")
  rd <- p404_squash(p404_read("man", "collect.tbl_gpu.Rd"))
  for (x in list(src, rd)) {
    expect_no_match(x, "16-32 GB/s", fixed = TRUE)
    expect_no_match(x, "50-100ms", fixed = TRUE)
  }
  perf <- regmatches(rd, regexpr("\\\\subsection\\{Performance\\}\\{.*?\\}\\s*\\}", rd, perl = TRUE))
  expect_length(perf, 1L)
  figures <- p404_ms(perf)
  expect_true(length(figures) >= 1L, info = perf)
  vignette <- p404_read("vignettes", "performance.Rmd.orig")
  for (f in figures) expect_match(vignette, f, fixed = TRUE)
  expect_match(perf, "vignette(\"performance\"", fixed = TRUE)
})

test_that("vignette('query-optimization') no longer uses 'below' in two senses", {
  skip_if_no_source_tree()
  for (f in c("query-optimization.Rmd.orig", "query-optimization.Rmd")) {
    text <- p404_squash(p404_read("vignettes", f))
    expect_no_match(text, "so that the steps below it see fewer rows", fixed = TRUE)
    expect_no_match(text, "means the steps below it see fewer rows", fixed = TRUE)
  }
})

test_that("NEWS.md: the #385 entry names dplyr::bind_rows() and dplyr::bind_cols(), and #404 has an entry", {
  skip_if_no_source_tree()
  news <- p404_lines("NEWS.md")
  dev_end <- which(grepl("^# ", news))
  dev <- news[seq_len(if (length(dev_end) > 1L) dev_end[[2]] - 1L else length(news))]
  bullets <- strsplit(p404_squash(paste(dev, collapse = "\n")), " (?=\\* )", perl = TRUE)[[1]]
  e385 <- grep("input named `call`", bullets, fixed = TRUE, value = TRUE)
  expect_length(e385, 1L)
  expect_match(e385, "`dplyr::bind_rows()`", fixed = TRUE)
  expect_match(e385, "`dplyr::bind_cols()`", fixed = TRUE)
  expect_no_match(e385, "* `bind_rows()` and `bind_cols()`", fixed = TRUE)
  expect_true(any(grepl("(#404)", bullets, fixed = TRUE)))
})
