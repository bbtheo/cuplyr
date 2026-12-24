# #184: the installation docs say "no CUDA toolkit" only for the routes that
# need none (the downloaded runtime and the conda package). A source build,
# `cuplyr_install(source = TRUE, prefix = ...)`, runs the binding's configure,
# which needs nvcc and the CUDA headers, from `prefix` (the conda packages
# cuda-nvcc and cuda-cudart-dev) or a system CUDA toolkit
# (inst/binding/configure). Each source-build passage names that requirement.

p184t_read <- function(path) readLines(path, warn = FALSE, encoding = "UTF-8")

# The prose of the section under `heading` (an exact heading line), up to the
# next heading of the same or a higher level; fenced code is dropped.
p184t_section <- function(lines, heading) {
  start <- which(lines == heading)
  expect_length(start, 1L)
  if (length(start) != 1L) return(character())
  level <- nchar(sub("^(#+).*", "\\1", heading))
  rest <- lines[-seq_len(start)]
  in_fence <- FALSE
  out <- character()
  for (line in rest) {
    if (grepl("^\\s*(```|~~~)", line)) {
      in_fence <- !in_fence
      next
    }
    if (in_fence) next
    if (grepl("^#{1,6}\\s", line) && nchar(sub("^(#+).*", "\\1", line)) <= level) break
    out <- c(out, line)
  }
  out
}

# Sentences of a block of prose (lines joined, split after . ! or ?).
p184t_sentences <- function(lines) {
  txt <- gsub("\\s+", " ", paste(lines, collapse = " "))
  s <- trimws(strsplit(txt, "(?<=[.!?])\\s+", perl = TRUE)[[1]])
  s[nzchar(s)]
}

p184t_root <- function(...) file.path(cuplyr_source_root(), ...)

# The README's and getting-started's installation sections, and the
# installation article's introduction and requirements, are the places a
# reader takes as covering every route.
p184t_overview_sections <- function() {
  list(
    "README.md" = p184t_section(p184t_read(p184t_root("README.md")), "## Installation"),
    "getting-started.Rmd.orig" = p184t_section(
      p184t_read(p184t_root("vignettes", "getting-started.Rmd.orig")), "## Installation"),
    "getting-started.Rmd" = p184t_section(
      p184t_read(p184t_root("vignettes", "getting-started.Rmd")), "## Installation")
  )
}

test_that("'no CUDA toolkit' is said only of the download and the conda package", {
  skip_if_no_source_tree()
  bad <- character()
  for (nm in names(secs <- p184t_overview_sections())) {
    s <- p184t_sentences(secs[[nm]])
    claim <- s[grepl("no CUDA toolkit", s, ignore.case = TRUE)]
    scoped <- grepl("download", claim, ignore.case = TRUE) &
      grepl("conda", claim, ignore.case = TRUE)
    bad <- c(bad, sprintf("%s: %s", nm, claim[!scoped]))
  }
  expect_identical(bad, character())
})

test_that("the sentence scan flags an unconditional toolkit claim", {
  s <- p184t_sentences(c(
    "cuplyr needs Linux and no CUDA toolkit. Unless you build it,",
    "it compiles nothing. The download and the conda package need no CUDA toolkit."
  ))
  claim <- s[grepl("no CUDA toolkit", s, ignore.case = TRUE)]
  scoped <- grepl("download", claim, ignore.case = TRUE) &
    grepl("conda", claim, ignore.case = TRUE)
  expect_identical(scoped, c(FALSE, TRUE))
})

test_that("each source-build passage names the CUDA compiler and headers it needs", {
  skip_if_no_source_tree()
  passages <- list(
    "README.md ### The development version: build the binding from source" = p184t_section(
      p184t_read(p184t_root("README.md")),
      "### The development version: build the binding from source"),
    "getting-started.Rmd.orig ## Installation" = p184t_section(
      p184t_read(p184t_root("vignettes", "getting-started.Rmd.orig")), "## Installation"),
    "getting-started.Rmd ## Installation" = p184t_section(
      p184t_read(p184t_root("vignettes", "getting-started.Rmd")), "## Installation"),
    "installation.Rmd.orig ### Building the binding from source" = p184t_section(
      p184t_read(p184t_root("vignettes", "installation.Rmd.orig")),
      "### Building the binding from source"),
    "installation.Rmd ### Building the binding from source" = p184t_section(
      p184t_read(p184t_root("vignettes", "installation.Rmd")),
      "### Building the binding from source")
  )
  for (nm in names(passages)) {
    txt <- gsub("\\s+", " ", paste(passages[[nm]], collapse = " "))
    expect_true(grepl("CUDA compiler", txt, fixed = TRUE), label = paste(nm, "names the CUDA compiler"))
    expect_true(grepl("cuda-nvcc", txt, fixed = TRUE), label = paste(nm, "names cuda-nvcc"))
    expect_true(grepl("cuda-cudart-dev", txt, fixed = TRUE), label = paste(nm, "names cuda-cudart-dev"))
    expect_true(grepl("C++ compiler", txt, fixed = TRUE), label = paste(nm, "names a C++ compiler"))
  }
})

test_that("install.sh's deprecation notice says what a source build needs", {
  skip_if_no_source_tree()
  lines <- p184t_read(p184t_root("install.sh"))
  start <- grep("<<'DEPRECATED'", lines, fixed = TRUE)
  end <- which(lines == "DEPRECATED")
  expect_length(start, 1L)
  expect_length(end, 1L)
  skip_if(length(start) != 1L || length(end) != 1L)
  notice <- gsub("\\s+", " ", paste(lines[(start + 1L):(end - 1L)], collapse = " "))
  expect_match(notice, "cuda-nvcc", fixed = TRUE)
  expect_match(notice, "cuda-cudart-dev", fixed = TRUE)
})
