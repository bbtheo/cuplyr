# Acceptance tests for #306: the install docs a new user reads.
#
# - The README and the getting-started vignette point to the installation
#   instructions in their first paragraph.
# - The README's Installation section shows, as commands, the route that works
#   for the development version from GitHub (no binding is published for it:
#   `pak::pak("bbtheo/cuplyr")`, a RAPIDS environment, then
#   `cuplyr_install(source = TRUE, prefix = )`), before the route of a release
#   with a published binding (`install.packages("cuplyr")`, `cuplyr_install()`),
#   and says how to tell whether a binding is published.
# - The installation vignette and ?cuplyr_install state the source build's
#   libcudf and CUDA floors, as configure defines them.
# - The vignette's "Manage the runtime" says how much disk the runtime takes and
#   how to remove it, says that an R upgrade also needs cuplyr_install() again,
#   and the vignette says the download follows R's proxy settings.
# - ?verify_installation describes the round trip the code runs, and the
#   function no longer names CUDA stub libraries as a cause.
# - ?cuplyr_backend_info and ?has_gpu tell attaching from loading.
# - The pkgdown navbar's "Get started" entry has a target.
#
# Text only (plus one mocked call of verify_installation()): no GPU, no network.

p306_root <- function() cuplyr_source_root()
p306_read <- function(...) readLines(file.path(p306_root(), ...), warn = FALSE, encoding = "UTF-8")

# The lines under the heading `heading` (exactly that line), up to the next
# heading of the same or a higher level, outside fenced code.
p306_section <- function(lines, heading) {
  start <- which(lines == heading)
  if (length(start) != 1L) {
    return(NULL)
  }
  level <- nchar(sub("^(#+).*", "\\1", heading))
  rest <- lines[-seq_len(start)]
  in_fence <- FALSE
  for (i in seq_along(rest)) {
    if (grepl("^\\s*(```|~~~)", rest[[i]])) {
      in_fence <- !in_fence
    } else if (!in_fence && grepl(sprintf("^#{1,%d}\\s", level), rest[[i]])) {
      return(rest[seq_len(i - 1L)])
    }
  }
  rest
}

# The fenced code blocks of `lines`, as a list of character vectors.
p306_code_blocks <- function(lines) {
  out <- list()
  cur <- NULL
  for (line in lines) {
    if (grepl("^\\s*(```|~~~)", line)) {
      if (is.null(cur)) {
        cur <- character()
      } else {
        out[[length(out) + 1L]] <- cur
        cur <- NULL
      }
    } else if (!is.null(cur)) {
      cur <- c(cur, line)
    }
  }
  out
}

# The first paragraph of prose: the first block of non-blank lines that is not
# YAML front matter, a comment, a badge, a heading, a code fence or a chunk.
p306_first_paragraph <- function(lines) {
  # drop YAML front matter
  if (length(lines) && lines[[1]] == "---") {
    end <- which(lines == "---")
    lines <- lines[-seq_len(end[[2]])]
  }
  keep <- !grepl("^\\s*(<!--|\\[!\\[|#|```|<img)", lines)
  para <- character()
  in_fence <- FALSE
  for (i in seq_along(lines)) {
    if (grepl("^\\s*```", lines[[i]])) {
      in_fence <- !in_fence
      next
    }
    if (in_fence || !keep[[i]]) next
    if (!nzchar(trimws(lines[[i]]))) {
      if (length(para)) break
      next
    }
    para <- c(para, lines[[i]])
  }
  paste(para, collapse = " ")
}

p306_configure_var <- function(name) {
  lines <- p306_read("inst", "binding", "configure")
  re <- paste0("^", name, '="(\\$\\{[A-Z_]+:-)?([0-9.]+)\\}?"')
  hit <- Filter(length, regmatches(lines, regexec(re, lines)))
  if (length(hit) == 0L) NA_character_ else hit[[1L]][[3L]]
}

# --- first paragraphs -----------------------------------------------------------------

test_that("the README's first paragraph links to the installation section", {
  skip_if_no_source_tree()
  para <- p306_first_paragraph(p306_read("README.md"))
  expect_match(para, "tbl_gpu()", fixed = TRUE) # it is the opening paragraph
  expect_match(para, "](#installation)", fixed = TRUE)
})

test_that("the getting-started vignette's first paragraph points to the installation instructions", {
  skip_if_no_source_tree()
  for (f in c("getting-started.Rmd.orig", "getting-started.Rmd")) {
    para <- p306_first_paragraph(p306_read("vignettes", f))
    expect_true(grepl("](#installation)", para, fixed = TRUE) ||
                  grepl("vignette(\"installation\")", para, fixed = TRUE),
                label = paste(f, "first paragraph links the installation instructions:", para))
  }
})

# --- the README's routes ----------------------------------------------------------------

test_that("the README shows the development-version route as its first install commands", {
  skip_if_no_source_tree()
  sec <- p306_section(p306_read("README.md"), "## Installation")
  expect_false(is.null(sec))
  blocks <- p306_code_blocks(sec)
  expect_true(length(blocks) >= 2L)
  # the first R block installs from GitHub and builds the binding from source
  r_blocks <- Filter(function(b) any(grepl("cuplyr_install|pak::pak|install.packages", b)), blocks)
  first <- paste(r_blocks[[1]], collapse = "\n")
  expect_match(first, "pak::pak(\"bbtheo/cuplyr\")", fixed = TRUE)
  expect_match(first, "cuplyr_install(source = TRUE, prefix =", fixed = TRUE)
  # a command that makes the RAPIDS environment the prefix names
  all_code <- paste(unlist(blocks), collapse = "\n")
  expect_match(all_code, "libcudf", fixed = TRUE)
  # the route of a release with a published binding comes after it, as commands
  pos_dev <- grep("pak::pak(\"bbtheo/cuplyr\")", sec, fixed = TRUE)[[1]]
  pos_rel <- grep("install.packages(\"cuplyr\")", sec, fixed = TRUE)
  expect_true(length(pos_rel) >= 1L)
  expect_true(all(pos_rel > pos_dev))
  after <- sec[seq.int(pos_rel[[1]], length(sec))]
  expect_true(any(grepl("cuplyr_install()", after, fixed = TRUE)))
})

test_that("the installation vignette shows the source-build route before the download route", {
  skip_if_no_source_tree()
  for (f in c("installation.Rmd.orig", "installation.Rmd")) {
    sec <- p306_section(p306_read("vignettes", f), "## Install the package and the GPU runtime")
    expect_false(is.null(sec), info = f)
    dev <- grep("pak::pak(\"bbtheo/cuplyr\")", sec, fixed = TRUE)
    src <- grep("cuplyr_install(source = TRUE, prefix =", sec, fixed = TRUE)
    rel <- grep("install.packages(\"cuplyr\")", sec, fixed = TRUE)
    expect_true(length(dev) >= 1L && length(src) >= 1L && length(rel) >= 1L, info = f)
    if (length(dev) && length(src) && length(rel)) {
      expect_lt(dev[[1]], rel[[1]], label = paste(f, "pak command line"))
      expect_lt(src[[1]], rel[[1]], label = paste(f, "source-build line"))
    }
  }
})

test_that("the getting-started vignette shows the development-version commands before the CRAN one", {
  skip_if_no_source_tree()
  for (f in c("getting-started.Rmd.orig", "getting-started.Rmd")) {
    sec <- p306_section(p306_read("vignettes", f), "## Installation")
    expect_false(is.null(sec), info = f)
    code <- unlist(p306_code_blocks(sec))
    dev <- grep("pak::pak(\"bbtheo/cuplyr\")", code, fixed = TRUE)
    rel <- grep("install.packages(\"cuplyr\")", code, fixed = TRUE)
    expect_true(length(dev) >= 1L, info = paste(f, "has the pak command in a code block"))
    if (length(dev) && length(rel)) expect_lt(dev[[1]], rel[[1]])
  }
})

# The source-build-first order is for the time before the first CRAN release.
# .github/RELEASING.md ("When cuplyr 0.3.0 is on CRAN") finds what to reword
# then with `git grep -ni "until cuplyr 0.3.0"`, so each install page marks the
# order with such a sentence in its install section. The CRAN release pull
# request rewords them, deletes this test with this comment and changes the
# three order tests above (README, installation and getting-started).
test_that("each install page marks the source-first order for RELEASING.md's CRAN step", {
  skip_if_no_source_tree()
  pages <- list(
    list(c("README.md"), "## Installation"),
    list(c("vignettes", "installation.Rmd.orig"), "## Install the package and the GPU runtime"),
    list(c("vignettes", "installation.Rmd"), "## Install the package and the GPU runtime"),
    list(c("vignettes", "getting-started.Rmd.orig"), "## Installation"),
    list(c("vignettes", "getting-started.Rmd"), "## Installation")
  )
  for (pg in pages) {
    f <- paste(pg[[1]], collapse = "/")
    sec <- p306_section(do.call(p306_read, as.list(pg[[1]])), pg[[2]])
    expect_false(is.null(sec), info = f)
    txt <- gsub("\\s+", " ", paste(sec, collapse = " "))
    expect_match(txt, "until cuplyr 0.3.0 is on CRAN", ignore.case = TRUE, info = f)
  }
})

test_that("every section the install docs point to with see \"...\" exists", {
  skip_if_no_source_tree()
  for (f in list(c("README.md"), c("vignettes", "installation.Rmd.orig"), c("vignettes", "installation.Rmd"),
                 c("vignettes", "getting-started.Rmd.orig"), c("vignettes", "getting-started.Rmd"))) {
    lines <- do.call(p306_read, as.list(f))
    fence <- cumsum(grepl("^\\s*(```|~~~)", lines)) %% 2L == 1L # inside a code block
    prose <- lines[!fence]
    headings <- tolower(trimws(sub("^#+\\s*", "", grep("^#{1,6}\\s", prose, value = TRUE))))
    txt <- gsub("\\s+", " ", paste(lines, collapse = " "))
    # `see "X"`, `under "X"`, and `"X" below|above|shows`
    before <- regmatches(txt, gregexpr("\\b([Ss]ee|under) \"[^\"]+\"", txt))[[1]]
    after <- regmatches(txt, gregexpr("\"[^\"]+\" (below|above|shows)\\b", txt))[[1]]
    refs <- tolower(c(sub("^\\S+ \"([^\"]+)\"$", "\\1", before), sub("^\"([^\"]+)\" \\S+$", "\\1", after)))
    for (r in refs) {
      expect_true(r %in% headings, label = paste0(paste(f, collapse = "/"), ': see "', r, '" is a heading'))
    }
  }
})

test_that("the README says how to tell whether a binding is published for the installed cuplyr", {
  skip_if_no_source_tree()
  sec <- paste(p306_section(p306_read("README.md"), "## Installation"), collapse = "\n")
  expect_match(sec, "binding_available", fixed = TRUE)
  expect_match(sec, "cuplyr_backend_info()", fixed = TRUE)
})

test_that("the docs' commands that install RAPIDS use configure's pinned recipe", {
  skip_if_no_source_tree()
  files <- list(c("README.md"), c("vignettes", "installation.Rmd.orig"), c("vignettes", "installation.Rmd"),
                c("vignettes", "getting-started.Rmd.orig"), c("vignettes", "getting-started.Rmd"))
  n <- 0L
  # the series configure's own install hint names
  tested <- p306_configure_var("CUDF_INSTALL_VERSION")
  expect_match(tested, "^[0-9]+\\.[0-9]+$")
  for (f in files) {
    lines <- do.call(p306_read, as.list(f))
    # one command per line: join shell continuation lines
    cmds <- unlist(lapply(p306_code_blocks(lines), function(b) {
      strsplit(gsub("\\\\\n\\s*", " ", paste(b, collapse = "\n")), "\n", fixed = TRUE)[[1]]
    }))
    hint <- grep("(mamba|conda)\\s+(create|install)\\b.*libcudf", cmds, value = TRUE)
    n <- n + length(hint)
    for (h in hint) {
      info <- paste(paste(f, collapse = "/"), ":", h)
      # as configure's CONDA_INSTALL_CMD: the pinned solve fails under strict
      # channel priority (#47)
      for (pkg in c("libcudf", "librmm", "libkvikio")) {
        expect_match(h, paste0(pkg, "=", tested), fixed = TRUE, info = info)
      }
      expect_match(h, "--no-channel-priority", fixed = TRUE, info = info)
      expect_match(h, "-c rapidsai", fixed = TRUE, info = info)
      expect_match(h, "-c conda-forge", fixed = TRUE, info = info)
      expect_match(h, "-c nvidia", fixed = TRUE, info = info)
      expect_match(h, "[\"']cuda-version>=13,<14[\"']", info = info)
      expect_match(h, "cuda-nvcc", fixed = TRUE, info = info)
      expect_match(h, "cuda-cudart-dev", fixed = TRUE, info = info)
    }
  }
  # the README and the installation vignette both show one
  expect_gte(n, 3L)
})

# --- the floors of a source build -------------------------------------------------------

test_that("configure's floors are readable", {
  skip_if_no_source_tree()
  expect_match(p306_configure_var("CUDF_MIN_VERSION"), "^[0-9]+\\.[0-9]+$")
  expect_match(p306_configure_var("CUDA_MIN_VERSION"), "^[0-9]+\\.[0-9]+$")
})

test_that("the installation vignette states the source build's libcudf and CUDA floors", {
  skip_if_no_source_tree()
  cudf <- p306_configure_var("CUDF_MIN_VERSION")
  cuda <- p306_configure_var("CUDA_MIN_VERSION")
  for (f in c("installation.Rmd.orig", "installation.Rmd")) {
    lines <- p306_read("vignettes", f)
    req <- paste(p306_section(lines, "## Requirements"), collapse = "\n")
    expect_match(req, cudf, fixed = TRUE, info = paste(f, "Requirements"))
    src <- paste(p306_section(lines, "### Building the binding from source"), collapse = "\n")
    expect_match(src, paste("libcudf", cudf), fixed = TRUE, info = paste(f, "source build"))
    expect_match(src, cuda, fixed = TRUE, info = paste(f, "source build"))
    expect_match(src, "CUDA", fixed = TRUE, info = paste(f, "source build"))
  }
})

test_that("?cuplyr_install states the source build's libcudf and CUDA floors", {
  skip_if_no_source_tree()
  rd <- paste(p306_read("man", "cuplyr_install.Rd"), collapse = "\n")
  expect_match(rd, paste("libcudf", p306_configure_var("CUDF_MIN_VERSION")), fixed = TRUE)
  expect_match(rd, paste("CUDA", p306_configure_var("CUDA_MIN_VERSION")), fixed = TRUE)
})

# --- managing the runtime ---------------------------------------------------------------

test_that("the vignette says how much disk the runtime takes and how to remove it", {
  skip_if_no_source_tree()
  for (f in c("installation.Rmd.orig", "installation.Rmd")) {
    sec <- paste(p306_section(p306_read("vignettes", f), "## Manage the runtime"), collapse = "\n")
    expect_match(sec, "650 MB", fixed = TRUE, info = f)
    expect_match(sec, "cuplyr_cache_clean(all = TRUE)", fixed = TRUE, info = f)
    expect_match(sec, "remove.packages(", fixed = TRUE, info = f)
  }
})

test_that("the vignette says an R upgrade needs cuplyr_install() again", {
  skip_if_no_source_tree()
  for (f in c("installation.Rmd.orig", "installation.Rmd")) {
    lines <- p306_read("vignettes", f)
    txt <- gsub("\\s+", " ", paste(lines, collapse = " "))
    # every sentence that says the download is once per cuplyr version also
    # names the R version
    once <- regmatches(txt, gregexpr("[^.]*once per version of cuplyr[^.]*\\.", txt))[[1]]
    for (s in once) expect_match(s, "\\bR\\b", info = paste(f, ":", s))
    sec <- gsub("\\s+", " ", paste(p306_section(lines, "## Manage the runtime"), collapse = " "))
    expect_match(sec, paste0("upgrad[a-z]*( to)? (a new (minor )?version of )?R\\b|",
                             "\\bR\\b[^.]{0,30}upgrade|new (minor )?version of R\\b"),
                 perl = TRUE, info = f)
  }
})

test_that("the vignette says the download follows R's download and proxy settings", {
  skip_if_no_source_tree()
  for (f in c("installation.Rmd.orig", "installation.Rmd")) {
    txt <- paste(p306_read("vignettes", f), collapse = "\n")
    expect_match(txt, "download.file()", fixed = TRUE, info = f)
    expect_match(txt, "proxy", fixed = TRUE, info = f)
  }
})

# --- help pages -------------------------------------------------------------------------

test_that("?verify_installation describes the round trip the function runs", {
  skip_if_no_source_tree()
  rd <- paste(p306_read("man", "verify_installation.Rd"), collapse = "\n")
  expect_no_match(rd, "mtcars", fixed = TRUE)
  expect_no_match(rd, "mpg > 20", fixed = TRUE)
})

test_that("verify_installation() does not name CUDA stub libraries as a cause", {
  local_mocked_bindings(
    cuplyr_backend_state = function(...) {
      list(loaded = TRUE, source = "package", path = "/somewhere/cuplyr.so", problem = NA_character_)
    },
    cuplyr_build_versions = function() c(libcudf = "26.10.2"),
    gpu_details = function(...) list(available = FALSE)
  )
  out <- paste(utils::capture.output(res <- verify_installation()), collapse = "\n")
  expect_false(res$ok)
  expect_false(res$gpu_available)
  expect_match(out, "No GPU detected", fixed = TRUE)
  expect_no_match(out, "stub", ignore.case = TRUE)
})

test_that("?cuplyr_backend_info and ?has_gpu tell attaching cuplyr from loading its namespace", {
  skip_if_no_source_tree()
  for (f in c("cuplyr_backend_info.Rd", "has_gpu.Rd")) {
    rd <- paste(p306_read("man", f), collapse = "\n")
    expect_no_match(rd, "Loading cuplyr loads no native code", fixed = TRUE)
    expect_match(rd, "loadNamespace", fixed = TRUE, info = f)
    expect_match(rd, "library(cuplyr)", fixed = TRUE, info = f)
  }
})

# --- the site ---------------------------------------------------------------------------

test_that("the pkgdown navbar's intro (Get started) entry has a target", {
  skip_if_no_source_tree()
  skip_if_not_installed("yaml")
  cfg <- yaml::read_yaml(file.path(p306_root(), "_pkgdown.yml"))
  left <- unlist(cfg$navbar$structure$left)
  expect_true("intro" %in% left)
  # pkgdown fills `intro` by itself only from a vignette named after the package
  named <- file.exists(file.path(p306_root(), "vignettes", "cuplyr.Rmd"))
  href <- cfg$navbar$components$intro$href
  if (!named) {
    expect_identical(href, "articles/getting-started.html")
    expect_true(file.exists(file.path(p306_root(), "vignettes", "getting-started.Rmd")))
    expect_identical(cfg$navbar$components$intro$text, "Get started")
  }
})
