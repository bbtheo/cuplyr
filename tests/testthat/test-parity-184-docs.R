# #184: the installation docs show `install.packages("cuplyr")` followed by
# `cuplyr_install()` (since #306 after the development-version route, which is
# a source build), and no documented install path compiles C++ unless it is in
# a section that says it is a source build.
#
# Files scanned: README.md and every vignette (the .Rmd.orig sources and the
# knitted .Rmd files). A "section" is the text under a Markdown heading
# (outside fenced code); a line belongs to every heading above it of a lower
# level, so a `###` under `## Building from source` is a source-build section
# too. A section whose heading names a source build ("source") or the
# deprecated or defunct helpers ("deprecat", "defunct") may mention the
# compiling commands.

p184_doc_files <- function() {
  root <- cuplyr_source_root()
  c(file.path(root, "README.md"),
    list.files(file.path(root, "vignettes"), pattern = "[.]Rmd([.]orig)?$", full.names = TRUE))
}

p184_read <- function(path) readLines(path, warn = FALSE, encoding = "UTF-8")

# For each line of `lines`, the headings above it (outside fenced code), as one
# string joined by " / ".
p184_heading_paths <- function(lines) {
  stack <- character(6)
  in_fence <- FALSE
  out <- character(length(lines))
  for (i in seq_along(lines)) {
    line <- lines[[i]]
    if (grepl("^\\s*(```|~~~)", line)) {
      in_fence <- !in_fence
    } else if (!in_fence && grepl("^#{1,6}\\s", line)) {
      level <- nchar(sub("^(#+).*", "\\1", line))
      stack[level] <- sub("^#+\\s*", "", line)
      if (level < 6L) stack[(level + 1L):6L] <- ""
    }
    out[[i]] <- paste(stack[nzchar(stack)], collapse = " / ")
  }
  out
}

# Commands that compile cuplyr's C++ on the user's machine.
p184_compiling <- c(
  "install\\.sh",
  "install_cuplyr\\(",
  "R CMD INSTALL",
  "pixi run install",
  "make -C inst/binding",
  "\\./configure",
  "cuplyr_install\\([^)]*source\\s*=\\s*TRUE"
)

test_that("no documented install path compiles C++ outside a source-build section", {
  skip_if_no_source_tree()
  hits <- character()
  for (f in p184_doc_files()) {
    lines <- p184_read(f)
    paths <- p184_heading_paths(lines)
    allowed <- grepl("source|deprecat|defunct", paths, ignore.case = TRUE)
    for (pat in p184_compiling) {
      at <- grep(pat, lines, perl = TRUE)
      at <- at[!allowed[at]]
      if (length(at)) {
        hits <- c(hits, sprintf("%s:%d [%s]: %s", basename(f), at, paths[at], trimws(lines[at])))
      }
    }
  }
  expect_identical(hits, character())
})

test_that("the section scan itself finds a compiling command outside a source section", {
  lines <- c(
    "# Title", "## Installation", "```bash", "# a comment, not a heading",
    "curl -fsSL https://example.org/install.sh | bash", "```",
    "## Building from source", "### With pixi", "pixi run install",
    "## Defunct helpers", "install_cuplyr() is defunct."
  )
  paths <- p184_heading_paths(lines)
  expect_identical(paths[[5]], "Title / Installation")
  expect_identical(paths[[9]], "Title / Building from source / With pixi")
  allowed <- grepl("source|deprecat|defunct", paths, ignore.case = TRUE)
  expect_false(allowed[[5]])
  expect_true(allowed[[9]])
  expect_true(allowed[[11]])
})

# The `## Installation` section of the README (up to the next `## `).
p184_readme_install <- function() {
  lines <- p184_read(file.path(cuplyr_source_root(), "README.md"))
  start <- which(lines == "## Installation")
  expect_length(start, 1L)
  if (length(start) != 1L) return(character())
  rest <- lines[-seq_len(start)]
  end <- which(grepl("^## ", rest))
  if (length(end)) rest <- rest[seq_len(end[[1]] - 1L)]
  rest
}

# #306 moved the development-version route (a source build) ahead of the
# release route in the README, so the order checked is only that
# install.packages("cuplyr") is followed by cuplyr_install(), not that it leads.
test_that("the README installs a release with install.packages() and then cuplyr_install()", {
  skip_if_no_source_tree()
  sec <- p184_readme_install()
  txt <- paste(sec, collapse = "\n")
  first_pkg <- grep("install.packages(\"cuplyr\")", sec, fixed = TRUE)
  first_rt <- grep("cuplyr_install()", sec, fixed = TRUE)
  expect_true(length(first_pkg) >= 1L)
  expect_true(length(first_rt) >= 1L)
  if (length(first_pkg) && length(first_rt)) {
    expect_true(any(first_rt > first_pkg[[1]]))
  }
  # the alternatives are still there, and the full guide is linked
  expect_match(txt, "r-cuplyr", fixed = TRUE)
  expect_match(txt, "source = TRUE", fixed = TRUE)
  expect_match(txt, "installation", fixed = TRUE)
  expect_false(grepl("install.sh", txt, fixed = TRUE))
})

test_that("there is an installation vignette with no code that runs at build time", {
  skip_if_no_source_tree()
  dir <- file.path(cuplyr_source_root(), "vignettes")
  for (f in c("installation.Rmd.orig", "installation.Rmd")) {
    path <- file.path(dir, f)
    expect_true(file.exists(path), label = paste(f, "exists"))
    if (!file.exists(path)) next
    lines <- p184_read(path)
    expect_true(any(grepl("%\\VignetteIndexEntry{", lines, fixed = TRUE)), info = f)
    # only plain ```r / ```bash fences: nothing is evaluated when the vignette is built
    expect_false(any(grepl("^\\s*```\\s*\\{", lines)), info = f)
  }
})

test_that("the installation vignette covers the install, the cache, the platforms and the helpers", {
  skip_if_no_source_tree()
  path <- file.path(cuplyr_source_root(), "vignettes", "installation.Rmd.orig")
  skip_if_not(file.exists(path), "no installation vignette")
  lines <- p184_read(path)
  txt <- paste(lines, collapse = "\n")
  pkg <- grep("install.packages(\"cuplyr\")", lines, fixed = TRUE)
  rt <- grep("cuplyr_install()", lines, fixed = TRUE)
  expect_true(length(pkg) >= 1L && length(rt) >= 1L)
  if (length(pkg) && length(rt)) expect_true(any(rt > pkg[[1]]))
  for (needle in c(
    # where the download goes and how to move it
    "R_user_dir", "CUPLYR_CACHE_DIR", "CUPLYR_BACKEND_MIRROR", "435 MB",
    # alternatives
    "r-cuplyr", "cuplyr_install(source = TRUE", "prefix",
    # platforms
    "x86_64", "glibc", "2.28", "CUDA 13", "WSL2", "macOS",
    # managing the runtime
    "cuplyr_backend_info()", "cuplyr_runtime_audit()", "cuplyr_cache_clean()",
    "verify_installation()"
  )) {
    expect_true(grepl(needle, txt, fixed = TRUE), label = paste("the vignette mentions", needle))
  }
})

test_that("the installation vignette says what each loader error means", {
  skip_if_no_source_tree()
  path <- file.path(cuplyr_source_root(), "vignettes", "installation.Rmd.orig")
  skip_if_not(file.exists(path), "no installation vignette")
  txt <- paste(p184_read(path), collapse = "\n")
  classes <- paste0("cuplyr_error_backend_", c(
    "not_installed", "r_version", "platform", "no_driver", "old_driver",
    "unsupported_gpu", "noexec",
    "corrupt", "system_library", "libcudf_conflict", "cudart_conflict"
  ))
  for (cls in classes) {
    expect_true(grepl(cls, txt, fixed = TRUE), label = paste("the vignette explains", cls))
  }
  # the corrupt case of a binding built from other sources (#309)
  expect_true(grepl("other binding sources", txt, fixed = TRUE),
              label = "the vignette explains a binding built from other sources")
})

test_that("the installation vignette names each defunct helper and says it is defunct", {
  skip_if_no_source_tree()
  path <- file.path(cuplyr_source_root(), "vignettes", "installation.Rmd.orig")
  skip_if_not(file.exists(path), "no installation vignette")
  txt <- paste(p184_read(path), collapse = "\n")
  for (needle in c("install_cuplyr()", "install.sh", "detect_environment()", "diagnose_loader()", "defunct")) {
    expect_true(grepl(needle, txt, fixed = TRUE), label = paste("the vignette mentions", needle))
  }
})

test_that("the getting-started vignette points to the installation vignette", {
  skip_if_no_source_tree()
  path <- file.path(cuplyr_source_root(), "vignettes", "getting-started.Rmd.orig")
  txt <- paste(p184_read(path), collapse = "\n")
  expect_match(txt, "vignette(\"installation\")", fixed = TRUE)
  expect_match(txt, "cuplyr_install()", fixed = TRUE)
  expect_false(grepl("CUDA Toolkit", txt, fixed = TRUE))
})

test_that("the pkgdown navbar links the installation article", {
  skip_if_no_source_tree()
  path <- file.path(cuplyr_source_root(), "_pkgdown.yml")
  txt <- paste(p184_read(path), collapse = "\n")
  expect_match(txt, "articles/installation.html", fixed = TRUE)
})
