# #150: the minimum GPU is stated the same way everywhere. Every supported route
# installs a RAPIDS built for CUDA 13, whose libcudf ships machine code for sm_75
# and newer only: the floor is compute capability 7.5 (Turing), not Volta. Volta
# is mentioned, if at all, only to say it isn't supported or needs a source build
# against a CUDA 12 RAPIDS.
#
# No GPU needed. A file absent from the test context is skipped (an installed
# package has no conda/ or .github/).

p150_file <- function(...) {
  file.path(normalizePath(testthat::test_path("..", ".."), mustWork = FALSE), ...)
}

p150_sysreq <- function() {
  gsub("\\s+", " ", read.dcf(p150_file("DESCRIPTION"), fields = "SystemRequirements")[[1]])
}

p150_docs <- function() {
  files <- c(
    README = "README.md",
    vignette = file.path("vignettes", "getting-started.Rmd"),
    CONTRIBUTING = file.path(".github", "CONTRIBUTING.md"),
    conda_README = file.path("conda", "README.md")
  )
  paths <- p150_file(files)
  names(paths) <- names(files)
  texts <- lapply(paths[file.exists(paths)], function(p) readLines(p, warn = FALSE))
  if (file.exists(p150_file("DESCRIPTION"))) {
    texts <- c(list(DESCRIPTION = strsplit(p150_sysreq(), ",\\s*")[[1]]), texts)
  }
  texts
}

p150_floor <- "compute capability\\s*(of\\s*)?(>=\\s*)?7\\.5"

p150_unsupported <- "CUDA 12|not supported|unsupported|isn't supported|no longer"

# Lines joined into paragraphs (split at blank lines and list items).
p150_paragraphs <- function(lines) {
  out <- character()
  cur <- character()
  for (l in lines) {
    if (!nzchar(trimws(l)) || grepl("^\\s*([-*]|[0-9]+\\.)\\s", l)) {
      if (length(cur)) out <- c(out, paste(cur, collapse = " "))
      cur <- if (nzchar(trimws(l))) l else character()
    } else {
      cur <- c(cur, l)
    }
  }
  if (length(cur)) out <- c(out, paste(cur, collapse = " "))
  out
}

test_that("every document states compute capability 7.5 as the minimum GPU", {
  docs <- p150_docs()
  skip_if(length(docs) == 0L, "no documents in this test context")
  for (nm in names(docs)) {
    text <- paste(docs[[nm]], collapse = "\n")
    expect_match(text, p150_floor, ignore.case = TRUE, info = nm)
  }
})

test_that("no document states a lower GPU floor", {
  docs <- p150_docs()
  skip_if(length(docs) == 0L, "no documents in this test context")
  for (nm in names(docs)) {
    lines <- docs[[nm]]
    low <- grep("compute capability[^\n.]{0,20}\\b(6\\.[0-9]|7\\.0)\\b", lines,
                ignore.case = TRUE, value = TRUE)
    expect_length(low, 0L)
    newer <- grep("Volta\\)? or (newer|higher|later)", lines, ignore.case = TRUE, value = TRUE)
    expect_length(newer, 0L)
    # Volta only to say it isn't supported or needs a CUDA 12 source build
    # (per paragraph, so a wrapped sentence counts as one)
    volta <- grep("Volta", p150_paragraphs(lines), ignore.case = TRUE, value = TRUE)
    ok <- grepl(p150_unsupported, volta, ignore.case = TRUE)
    expect_true(all(ok), info = paste(nm, paste(volta[!ok], collapse = "\n"), sep = ": "))
  }
})

test_that("README says plainly that Volta GPUs are not supported", {
  readme <- p150_file("README.md")
  skip_if_not(file.exists(readme), "README.md not available")
  paras <- p150_paragraphs(readLines(readme, warn = FALSE))
  volta <- grep("Volta", paras, value = TRUE)
  expect_true(any(grepl("not supported|unsupported|isn't supported", volta, ignore.case = TRUE)),
              info = paste(volta, collapse = "\n"))
})

test_that("?gpu_details lists Volta only as unsupported", {
  src <- p150_file("R", "gpu.R")
  skip_if_not(file.exists(src), "R/gpu.R not available")
  lines <- grep("^#'", readLines(src, warn = FALSE), value = TRUE)
  volta <- grep("Volta", lines, ignore.case = TRUE, value = TRUE)
  expect_true(all(grepl(p150_unsupported, volta, ignore.case = TRUE)),
              info = paste(volta, collapse = "\n"))
  # Turing (7.5) is listed as the oldest supported architecture
  expect_true(any(grepl("7\\.5.*Turing|Turing.*7\\.5", lines)), info = paste(lines, collapse = "\n"))
})

test_that("the GPU test checks for compute capability 7.5", {
  f <- p150_file("tests", "testthat", "test-gpu-info.R")
  skip_if_not(file.exists(f), "test-gpu-info.R not available")
  code <- sub("#.*$", "", readLines(f, warn = FALSE))
  code <- paste(code, collapse = "\n")
  expect_no_match(code, "major\\s*>=\\s*6")
  expect_match(code, "minor\\s*>=\\s*5")
})

test_that("DESCRIPTION and the README requirements table give 7.5", {
  skip_if_not(file.exists(p150_file("DESCRIPTION")), "DESCRIPTION not available")
  expect_match(p150_sysreq(), "Compute Capability >= 7\\.5", ignore.case = TRUE)

  readme <- p150_file("README.md")
  skip_if_not(file.exists(readme), "README.md not available")
  row <- grep("^\\|\\s*NVIDIA GPU\\s*\\|", readLines(readme, warn = FALSE), value = TRUE)
  expect_length(row, 1L)
  expect_match(row, "7\\.5")
})
