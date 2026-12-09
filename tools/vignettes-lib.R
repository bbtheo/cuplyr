# Precomputed vignettes (#138, #195).
#
# vignettes/<name>.Rmd.orig is the source; vignettes/<name>.Rmd is what ships:
# the same text with every chunk run on the GPU and its output written into the
# file as plain Markdown (no chunks, no inline code), so building the package
# runs nothing and needs no GPU. tools/vignettes-knit re-knits them for a
# commit (and, with --check, compares fresh knits with the shipped files);
# scripts/build_pkgdown.R re-knits them for a site build. Both source this file
# and call cuplyr_knit_vignettes(), which loads cuplyr itself in a fresh
# `Rscript --vanilla` session per vignette.
#
# Chunk options this file gives meaning to:
#   cuplyr.expect_warning = TRUE  the chunk's warning is meant to be shown; any
#                                 other warning that would reach the text fails
#                                 the knit
#   cuplyr.volatile = TRUE        the chunk's output differs between runs
#                                 (timings, memory figures); --check skips it

# The last line of a shipped file records the checksum of its source's code.
.cuplyr_checksum_pattern <- "^<!-- cuplyr-vignette-checksum: ([0-9a-f]+) -->$"
# In --check mode the output of a volatile chunk gets this comment prefix.
.cuplyr_volatile_prefix <- "#~>"

# Split a source into the code that decides the output (R chunks, header and
# body, and inline `r ...` code) and the prose (every other line, except the
# lines holding inline code, which the knit rewrites).
.cuplyr_split_source <- function(lines) {
  pat <- knitr::all_patterns$md
  code <- character()
  prose <- character()
  in_chunk <- FALSE
  for (line in lines) {
    if (in_chunk) {
      if (grepl(pat$chunk.end, line, perl = TRUE)) in_chunk <- FALSE
      else code <- c(code, line)
    } else if (grepl(pat$chunk.begin, line, perl = TRUE)) {
      in_chunk <- TRUE
      code <- c(code, line)
    } else if (grepl(pat$inline.code, line, perl = TRUE)) {
      code <- c(code, regmatches(line, gregexpr(pat$inline.code, line, perl = TRUE))[[1]])
    } else {
      prose <- c(prose, line)
    }
  }
  list(code = code, prose = prose)
}

# md5 of the R chunks (header with its options, and body) and the inline R code
# of `input`: what, besides the machine, decides the knitted output. Prose, the
# front matter and static code blocks don't count, so a prose fix can be made in
# the source and the shipped file by hand. md5 of a file's bytes, so it is the
# same on every R version and platform.
cuplyr_vignette_checksum <- function(input) {
  code <- .cuplyr_split_source(readLines(input, warn = FALSE, encoding = "UTF-8"))$code
  tmp <- tempfile("checksum-")
  on.exit(unlink(tmp), add = TRUE)
  writeLines(enc2utf8(code), tmp, useBytes = TRUE)
  unname(tools::md5sum(tmp))
}

# The sources in `dir` (or just `names`): their stems and paths.
.cuplyr_vignette_sources <- function(dir, names) {
  sources <- list.files(dir, pattern = "[.]Rmd[.]orig$", full.names = TRUE)
  stems <- sub("[.]Rmd[.]orig$", "", basename(sources))
  if (!is.null(names)) {
    unknown <- setdiff(names, stems)
    if (length(unknown)) {
      stop("No ", paste0(unknown, ".Rmd.orig", collapse = ", "), " in ", dir,
           call. = FALSE)
    }
    keep <- stems %in% names
    sources <- sources[keep]
    stems <- stems[keep]
  }
  list(stems = stems, sources = sources)
}

# Is `needle` an in-order subsequence of `haystack`?
.cuplyr_is_subsequence <- function(needle, haystack) {
  j <- 1L
  n <- length(haystack)
  for (line in needle) {
    while (j <= n && !identical(haystack[[j]], line)) j <- j + 1L
    if (j > n) return(FALSE)
    j <- j + 1L
  }
  TRUE
}

# Shipped vignettes that no longer match their sources, without a GPU: a named
# character vector (vignette stem -> what is wrong), empty when all is well. A
# vignette is stale when it has no shipped .Rmd, the .Rmd records no checksum,
# the recorded checksum is not the source's (the code changed since the knit),
# or the source's prose is not in the shipped file (an edit made on one side
# only).
cuplyr_vignettes_stale <- function(dir = "vignettes", names = NULL) {
  dir <- normalizePath(dir, mustWork = TRUE)
  found <- .cuplyr_vignette_sources(dir, names)
  stale <- character()
  for (i in seq_along(found$stems)) {
    stem <- found$stems[i]
    shipped_path <- file.path(dir, paste0(stem, ".Rmd"))
    problem <- NULL
    if (!file.exists(shipped_path)) {
      problem <- paste0(stem, ".Rmd does not exist; run tools/vignettes-knit ", stem)
    } else {
      shipped <- readLines(shipped_path, warn = FALSE, encoding = "UTF-8")
      recorded <- sub(.cuplyr_checksum_pattern, "\\1",
                      grep(.cuplyr_checksum_pattern, shipped, value = TRUE))
      source_lines <- readLines(found$sources[i], warn = FALSE, encoding = "UTF-8")
      if (!length(recorded)) {
        problem <- paste0(stem, ".Rmd records no source checksum; run tools/vignettes-knit ", stem)
      } else if (!identical(recorded[[length(recorded)]],
                            cuplyr_vignette_checksum(found$sources[i]))) {
        problem <- paste0(stem, ".Rmd was knitted from other code than ",
                          stem, ".Rmd.orig holds now; run tools/vignettes-knit ", stem)
      } else if (!.cuplyr_is_subsequence(.cuplyr_split_source(source_lines)$prose, shipped)) {
        problem <- paste0("the prose of ", stem, ".Rmd.orig is not in ", stem,
                          ".Rmd; make the same edit in both, or run tools/vignettes-knit ", stem)
      }
    }
    if (!is.null(problem)) stale[[stem]] <- problem
  }
  stale
}

# Knit one source to `output`. Stops before anything else, and writes nothing,
# when there is no GPU or a chunk fails (a chunk with `error = TRUE` keeps its
# error in the output) or when a warning would end up in the text (unless the
# chunk sets `cuplyr.expect_warning = TRUE`). The knit goes to a file in this
# session's own temporary directory, which R removes however the session ends
# (a chunk may call quit()), and is copied to `output` only when it succeeded.
# The last line of the output records the checksum of the source's code.
#
# With `check = TRUE` the output of chunks marked `cuplyr.volatile = TRUE` gets
# a distinct comment prefix, so cuplyr_check_vignettes() can skip it.
cuplyr_knit_vignette <- function(input, output, check = FALSE) {
  if (!isTRUE(cuplyr::has_gpu())) {
    stop(
      "Knitting a vignette runs its code on the GPU, but cuplyr::has_gpu() is ",
      "FALSE (no GPU, or CUPLYR_DISABLE_GPU is set).",
      call. = FALSE
    )
  }
  input <- normalizePath(input, mustWork = TRUE)
  output <- file.path(normalizePath(dirname(output), mustWork = TRUE),
                      basename(output))
  tmp <- tempfile("knit-", fileext = ".md")
  on.exit(unlink(tmp), add = TRUE)

  # The knit must not leak into the caller: options a vignette sets (and the
  # ones it adds), the working directory and knitr's own settings are put back.
  old_options <- options()
  old_wd <- setwd(dirname(input))
  old_chunk <- knitr::opts_chunk$get()
  old_knit <- knitr::opts_knit$get()
  old_opts_hooks <- knitr::opts_hooks$get()
  old_patterns <- knitr::knit_patterns$get()
  old_hooks <- knitr::knit_hooks$get()
  on.exit({
    setwd(old_wd)
    added <- setdiff(names(options()), names(old_options))
    options(old_options)
    if (length(added)) options(stats::setNames(vector("list", length(added)), added))
    knitr::opts_chunk$restore(old_chunk)
    knitr::opts_knit$restore(old_knit)
    knitr::opts_hooks$restore(old_opts_hooks)
    knitr::knit_patterns$restore(old_patterns)
    knitr::knit_hooks$restore(old_hooks)
  }, add = TRUE)

  # ".Rmd.orig" has no extension knitr knows, so say it is Markdown.
  knitr::knit_patterns$set(knitr::pat_md())
  knitr::render_markdown()
  # knit() defaults to error = TRUE and would bake an unexpected failure into
  # the shipped text.
  knitr::opts_chunk$set(error = FALSE)

  # A warning that reaches the text is a new thing the reader sees: fail unless
  # the chunk says it expects one. (`warning = FALSE` chunks never get here.)
  write_warning <- knitr::knit_hooks$get("warning")
  knitr::knit_hooks$set(warning = function(x, options) {
    if (!isTRUE(options[["cuplyr.expect_warning"]])) {
      stop(
        "Chunk '", options$label, "' of ", basename(input), " raised a warning ",
        "that would be written into the vignette:\n", paste(x, collapse = "\n"),
        "\nFix the cause, or set `cuplyr.expect_warning = TRUE` on the chunk if ",
        "the warning is meant to be shown.",
        call. = FALSE
      )
    }
    write_warning(x, options)
  })
  if (isTRUE(check)) {
    knitr::opts_hooks$set(cuplyr.volatile = function(options) {
      if (isTRUE(options[["cuplyr.volatile"]])) {
        options$comment <- .cuplyr_volatile_prefix
      }
      options
    })
  }

  knitr::knit(
    basename(input), output = tmp, quiet = TRUE,
    envir = new.env(parent = globalenv()), encoding = "UTF-8"
  )
  lines <- readLines(tmp, warn = FALSE, encoding = "UTF-8")
  lines <- c(
    lines,
    sprintf("<!-- cuplyr-vignette-checksum: %s -->", cuplyr_vignette_checksum(input))
  )
  writeLines(enc2utf8(lines), tmp, useBytes = TRUE)

  # Copy next to the target and rename, so `output` is never half written.
  staged <- tempfile("knit-", tmpdir = dirname(output), fileext = ".md")
  on.exit(unlink(staged), add = TRUE)
  if (!file.copy(tmp, staged) || !file.rename(staged, output)) {
    stop("Could not write ", output, call. = FALSE)
  }
  invisible(output)
}

# Run one knit session per source, each in its own fresh `Rscript --vanilla`.
# A shipped vignette shows what a reader's session prints, so it must not carry
# what the vignettes knitted before it left behind (options, the GPU memory
# pool, attached packages, global objects), nor anything from the contributor's
# .Rprofile or .Renviron (--vanilla reads neither; the R libraries come from
# R's own Renviron). The session loads the checkout `pkg` the way the site does
# (no internals exported, no test helpers). Its script runs inside local() and
# keeps the knit functions in a private environment, so the vignette's global
# environment is empty. The session writes a done marker after the knit
# returned; a session without one (a chunk called quit(), even with status 0)
# is a failure. The sessions run in the caller's GPU lock: they start Rscript
# directly and take none of their own.
#
# `outputs` are the files the sessions write; with `check = TRUE` they are fresh
# copies in which volatile chunks are marked. The error of a failed session
# names the vignette and carries the session's output.
.cuplyr_run_knit_sessions <- function(sources, stems, outputs, pkg, check = FALSE) {
  script <- tempfile("knit-session-", fileext = ".R")
  marker_dir <- tempfile("knit-done-")
  dir.create(marker_dir)
  on.exit(unlink(c(script, marker_dir), recursive = TRUE), add = TRUE)
  writeLines(c(
    "local({",
    "  args <- commandArgs(trailingOnly = TRUE)",
    "  pkgload::load_all(args[[1]], quiet = TRUE, debug = FALSE, compile = FALSE,",
    "                    export_all = FALSE, helpers = FALSE)",
    "  lib <- new.env(parent = globalenv())",
    "  sys.source(file.path(args[[1]], \"tools\", \"vignettes-lib.R\"), envir = lib)",
    "  lib$cuplyr_knit_vignette(args[[2]], args[[3]], check = identical(args[[5]], \"check\"))",
    "  writeLines(\"done\", args[[4]])",
    "})"
  ), script)
  rscript <- file.path(R.home("bin"), "Rscript")

  for (i in seq_along(sources)) {
    message(if (check) "Checking " else "Knitting ", basename(sources[i]))
    marker <- file.path(marker_dir, paste0(stems[i], ".done"))
    log <- suppressWarnings(system2(
      rscript,
      shQuote(c("--vanilla", script, pkg, sources[i], outputs[i], marker,
                if (check) "check" else "knit")),
      stdout = TRUE, stderr = TRUE
    ))
    status <- attr(log, "status")
    if ((!is.null(status) && status != 0L) || !file.exists(marker)) {
      stop(
        if (check) "Checking " else "Knitting ", stems[i],
        if (is.null(status) || status == 0L) {
          " ended without finishing the knit (a chunk quit the R session?)"
        } else {
          " failed"
        },
        " in its own R session:\n", paste(log, collapse = "\n"),
        call. = FALSE
      )
    }
  }
  invisible(outputs)
}

# Knit every `<name>.Rmd.orig` in `dir` (or just `names`) over `<name>.Rmd`,
# each in its own fresh R session (see .cuplyr_run_knit_sessions()). A vignette
# is written only when its own session succeeds, so when one fails the ones
# before it are already rewritten and the rest are left as they were.
cuplyr_knit_vignettes <- function(dir = "vignettes", names = NULL, pkg = ".") {
  dir <- normalizePath(dir, mustWork = TRUE)
  pkg <- normalizePath(pkg, mustWork = TRUE)
  found <- .cuplyr_vignette_sources(dir, names)
  outputs <- file.path(dir, paste0(found$stems, ".Rmd"))
  .cuplyr_run_knit_sessions(found$sources, found$stems, outputs, pkg)
}

# The first place where `fresh` (a fresh knit, with volatile output marked) and
# `shipped` differ, as a message; NULL when they agree. A run of marked lines in
# `fresh` stands for the run of `#>` lines at that place in `shipped`.
.cuplyr_first_difference <- function(fresh, shipped) {
  volatile <- startsWith(fresh, .cuplyr_volatile_prefix)
  run_start <- volatile & !c(FALSE, utils::head(volatile, -1L))
  keep <- !volatile | run_start
  idx <- which(keep)
  j <- 1L
  n <- length(shipped)
  for (i in idx) {
    if (volatile[i]) {
      while (j <= n && startsWith(shipped[j], "#>")) j <- j + 1L
      next
    }
    if (j > n || !identical(fresh[i], shipped[j])) {
      show <- function(x, from) {
        x <- x[seq.int(from, length.out = 3L)]
        paste0("    ", ifelse(is.na(x), "<end of file>", x), collapse = "\n")
      }
      return(paste0(
        "first difference at line ", i, " of the fresh knit:\n",
        "  fresh:\n", show(c(fresh, NA, NA), i), "\n",
        "  shipped (line ", j, "):\n", show(c(shipped, NA, NA), j)
      ))
    }
    j <- j + 1L
  }
  if (j <= n) {
    return(paste0(
      "the shipped file has more lines than the fresh knit, from line ", j, ":\n",
      paste0("    ", shipped[j:min(n, j + 2L)], collapse = "\n")
    ))
  }
  NULL
}

# Knit fresh copies of the sources into a temporary directory (nothing is
# written in `dir`) and compare each with its shipped file line by line, except
# the output of chunks marked `cuplyr.volatile = TRUE`. Stops, naming the
# vignette and showing the first differing lines, when one differs; so a changed
# explain() plan, a changed figure or a new warning (which fails the knit)
# can't be shipped unnoticed. Runs the same sessions as cuplyr_knit_vignettes(),
# so it needs the GPU.
cuplyr_check_vignettes <- function(dir = "vignettes", names = NULL, pkg = ".") {
  dir <- normalizePath(dir, mustWork = TRUE)
  pkg <- normalizePath(pkg, mustWork = TRUE)
  found <- .cuplyr_vignette_sources(dir, names)
  fresh_dir <- tempfile("vignettes-check-")
  dir.create(fresh_dir)
  on.exit(unlink(fresh_dir, recursive = TRUE), add = TRUE)
  fresh <- file.path(fresh_dir, paste0(found$stems, ".Rmd"))
  .cuplyr_run_knit_sessions(found$sources, found$stems, fresh, pkg, check = TRUE)

  problems <- character()
  for (i in seq_along(found$stems)) {
    shipped_path <- file.path(dir, paste0(found$stems[i], ".Rmd"))
    if (!file.exists(shipped_path)) {
      problems[[found$stems[i]]] <- paste0(found$stems[i], ".Rmd does not exist")
      next
    }
    diff <- .cuplyr_first_difference(
      readLines(fresh[i], warn = FALSE, encoding = "UTF-8"),
      readLines(shipped_path, warn = FALSE, encoding = "UTF-8")
    )
    if (!is.null(diff)) problems[[found$stems[i]]] <- diff
  }
  if (length(problems)) {
    stop(
      "The shipped vignettes differ from a fresh knit (run tools/vignettes-knit ",
      "and commit the result, or mark a chunk whose output changes between runs ",
      "with `cuplyr.volatile = TRUE`):\n",
      paste0(names(problems), ".Rmd: ", problems, collapse = "\n"),
      call. = FALSE
    )
  }
  invisible(NULL)
}
