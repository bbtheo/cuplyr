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
#                                 the knit (a chunk whose output is not shown,
#                                 `include = FALSE`, is never checked)
#   cuplyr.volatile = TRUE        the chunk's output differs between runs
#                                 (timings, memory figures); --check skips it

# The last line of a shipped file records the checksum of its source's code.
.cuplyr_checksum_pattern <- "^<!-- cuplyr-vignette-checksum: ([0-9a-f]+) -->$"
# In --check mode the output of a volatile chunk gets this comment prefix.
.cuplyr_volatile_prefix <- "#~>"

# What each line of a source is to knitr: "begin" (a chunk's header, knitr's
# Markdown chunk.begin pattern: braces around an engine name, ```{r} or another
# engine such as ```{bash}, as for knitr), "body", "end" (its closing fence) or "text"
# (everything knitr passes through, static code blocks included).
.cuplyr_source_roles <- function(lines) {
  pat <- knitr::all_patterns$md
  roles <- character(length(lines))
  in_chunk <- FALSE
  for (i in seq_along(lines)) {
    if (in_chunk) {
      in_chunk <- !grepl(pat$chunk.end, lines[[i]], perl = TRUE)
      roles[[i]] <- if (in_chunk) "body" else "end"
    } else if (grepl(pat$chunk.begin, lines[[i]], perl = TRUE)) {
      in_chunk <- TRUE
      roles[[i]] <- "begin"
    } else {
      roles[[i]] <- "text"
    }
  }
  roles
}

# The code of a source that decides the output: chunks (header and body) and
# inline `r ...` code. Everything else is prose or static code.
.cuplyr_source_code <- function(lines) {
  inline <- knitr::all_patterns$md$inline.code
  roles <- .cuplyr_source_roles(lines)
  code <- character()
  for (i in seq_along(lines)) {
    if (roles[[i]] %in% c("begin", "body")) {
      code <- c(code, lines[[i]])
    } else if (roles[[i]] == "text" && grepl(inline, lines[[i]], perl = TRUE)) {
      code <- c(code, regmatches(lines[[i]], gregexpr(inline, lines[[i]], perl = TRUE))[[1]])
    }
  }
  code
}

# md5 of the chunks (header with its options, and body) and the inline R code
# of `input`: what, besides the machine, decides the knitted output. Prose, the
# front matter and static code blocks don't count, so a prose fix can be made in
# the source and the shipped file by hand. md5 of the bytes of a file written
# with "\n" line endings (a binary connection, so Windows writes no CRLF), so it
# is the same on every platform; it does depend on knitr's Markdown patterns.
# Not covered, so not seen when they change: child documents, read_chunk() and
# chunks with `file =` or `code =` (their code is in other files), data files
# the chunks read, and inline code split over two lines (the text check never
# matches such a line to its knitted form either, so that vignette is always
# reported stale).
cuplyr_vignette_checksum <- function(input) {
  code <- .cuplyr_source_code(readLines(input, warn = FALSE, encoding = "UTF-8"))
  tmp <- tempfile("checksum-")
  on.exit(unlink(tmp), add = TRUE)
  con <- file(tmp, "wb")
  writeLines(enc2utf8(code), con, useBytes = TRUE)
  close(con)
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

# Lines with their line numbers in the file (`at`), whitespace-only lines made
# "" and each run of blank lines collapsed to one.
.cuplyr_squeeze <- function(text, at = seq_along(text)) {
  text[!nzchar(trimws(text))] <- ""
  blank <- !nzchar(text)
  keep <- !(blank & c(FALSE, utils::head(blank, -1L)))
  list(text = text[keep], at = at[keep])
}

# The text knitr passes through from a source, as segments: the lines before the
# first chunk, between two chunks, and after the last (n chunks, n + 1
# segments, some maybe empty), each squeezed and without blank lines at its edges.
.cuplyr_source_segments <- function(lines) {
  roles <- .cuplyr_source_roles(lines)
  segment <- cumsum(roles == "begin")
  lapply(seq(0L, max(c(0L, segment))), function(k) {
    at <- which(segment == k & roles == "text")
    s <- .cuplyr_squeeze(lines[at], at)
    filled <- which(nzchar(s$text))
    keep <- if (length(filled)) seq(filled[[1]], filled[[length(filled)]]) else integer()
    list(text = s$text[keep], at = s$at[keep])
  })
}

# Where the text of a source and of its shipped file disagree, as a message;
# NULL when they agree. The shipped file must read as the source's segments P0,
# P1, ..., Pn in order, each line for line, with what the knit made of chunk i
# between P(i-1) and Pi: blank lines and fenced blocks (its echo and output),
# nothing else. So a prose line changed, added or deleted on one side only, or a
# line changed inside a static block (its `#>` sample lines included), is found,
# and the blank lines around a chunk don't matter. A source line holding inline
# code stands for whatever the knit made of it: each inline expression matches
# any text, so an edit right next to an inline value is not found. Every way to split the shipped
# file is tried, so a static block in both files right after a chunk is matched
# as text and not skipped as the chunk's output. Not found: a whole fenced block
# that only the shipped file has (added there, or deleted from the source), with
# only blank lines between it and a chunk, which reads as that chunk's output (a
# bare fenced block looks exactly like knitr's `collapse = FALSE` output).
# test-parity-138-no-gpu.R, which compares the non-`#>` lines with an in-process
# knit (GPU), finds such a block (its fence lines are not `#>` lines), and so
# does `tools/vignettes-knit --check`.
.cuplyr_first_text_difference <- function(source, shipped, source_name, shipped_name) {
  inline <- knitr::all_patterns$md$inline.code
  quote_re <- function(x) gsub("([][{}()+*^$|\\\\?.])", "\\\\\\1", x)
  same_line <- function(s, t) {
    if (identical(s, t)) return(TRUE)
    if (!grepl(inline, s, perl = TRUE)) return(FALSE)
    pieces <- regmatches(s, gregexpr(inline, s, perl = TRUE), invert = TRUE)[[1]]
    grepl(paste0("^", paste(quote_re(pieces), collapse = ".*"), "$"), t, perl = TRUE)
  }
  segments <- .cuplyr_source_segments(source)
  keep <- which(!grepl(.cuplyr_checksum_pattern, shipped))
  ship <- .cuplyr_squeeze(shipped[keep], keep)
  n <- length(ship$text)

  # Where a fenced block opening at shipped line p ends (the line after its
  # closing fence); NA when line p opens none or the block never closes.
  after_block <- function(p) {
    open <- regmatches(ship$text[[p]], regexec("^[\t >]*(`{3,}|~{3,})", ship$text[[p]],
                                                perl = TRUE))[[1]]
    if (!length(open)) return(NA_integer_)
    close <- paste0("^[\t >]*", substr(open[[2]], 1L, 1L), "{", nchar(open[[2]]), ",}\\s*$")
    for (q in seq_len(n - p) + p) if (grepl(close, ship$text[[q]], perl = TRUE)) return(q + 1L)
    NA_integer_
  }
  # The places a segment may start from position j: past blank lines and, after
  # a chunk, past the fenced blocks of its output too.
  starts_from <- function(j, chunk_output) {
    out <- integer()
    while (TRUE) {
      out <- c(out, j)
      if (j > n) break
      if (!nzchar(ship$text[[j]])) {
        j <- j + 1L
      } else if (chunk_output && !is.na(next_j <- after_block(j))) {
        j <- next_j
      } else {
        break
      }
    }
    out
  }
  matched <- function(seg, k) {
    m <- 0L
    while (m < length(seg$text) && k + m <= n && same_line(seg$text[[m + 1L]], ship$text[[k + m]])) {
      m <- m + 1L
    }
    m
  }
  show_shipped <- function(p) {
    if (p > n) return(paste0("the end of ", shipped_name))
    paste0("line ", ship$at[[p]], " of ", shipped_name, " (\"", ship$text[[p]], "\")")
  }

  ends <- 1L
  for (i in seq_along(segments)) {
    seg <- segments[[i]]
    tries <- unique(unlist(lapply(ends, starts_from, chunk_output = i > 1L)))
    reached <- vapply(tries, function(k) matched(seg, k), integer(1))
    whole <- reached == length(seg$text)
    if (!any(whole)) {
      # Report the try that matched the most lines, then the one furthest into
      # the shipped file; a blank line is passed for the next line on its side.
      best <- which.max(reached * (n + 2) + tries)
      s <- reached[[best]] + 1L
      p <- tries[[best]] + reached[[best]]
      if (!nzchar(seg$text[[s]]) && s < length(seg$text)) s <- s + 1L
      if (p <= n && !nzchar(ship$text[[p]])) p <- p + 1L
      return(paste0("line ", seg$at[[s]], " of ", source_name, " (\"", seg$text[[s]],
                    "\") and ", show_shipped(p)))
    }
    ends <- unique(tries[whole] + reached[whole])
  }
  # Only blank lines may follow the last segment.
  rest <- vapply(ends, function(j) {
    while (j <= n && !nzchar(ship$text[[j]])) j <- j + 1L
    j
  }, integer(1))
  if (any(rest > n)) return(NULL)
  paste0("the end of ", source_name, " and ", show_shipped(max(rest)))
}

# Shipped vignettes that no longer match their sources, without a GPU: a named
# character vector (vignette stem -> what is wrong), empty when all is well. A
# vignette is stale when it has no shipped .Rmd, the .Rmd records no checksum,
# the recorded checksum is not the source's (the code changed since the knit),
# or the text outside the chunks differs between the source and the shipped
# file (an edit made on one side only; what is and isn't found: see
# .cuplyr_first_text_difference()). Not supported: output that is not a fenced
# block, which reads as lines added to the shipped file, so such a vignette is
# stale right after a fresh knit: figures, `results = "asis"`, knitr::kable()
# tables, and asis, css or js engine chunks; htmlwidgets fail the knit unless
# webshot is installed, and are then a screenshot, a figure (no vignette has
# any of these).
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
      } else {
        diff <- .cuplyr_first_text_difference(source_lines, shipped,
                                              paste0(stem, ".Rmd.orig"), paste0(stem, ".Rmd"))
        if (!is.null(diff)) {
          problem <- paste0("the text outside the R chunks differs between ", stem,
                            ".Rmd.orig and ", stem, ".Rmd, first at ", diff,
                            "; make the same edit in both, or run tools/vignettes-knit ", stem)
        }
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
  # ones it adds), the working directory, knitr's own settings and what it
  # attaches (library(), attach()) are put back.
  old_search <- search()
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
    # everything the knit put on the search path (packages, attach()ed data
    # frames and environments), newest first so one attached on top of another
    # goes first; a failed detach is a warning, not hidden
    for (entry in setdiff(search(), old_search)) {
      tryCatch(
        detach(entry, character.only = TRUE, unload = FALSE),
        error = function(e) {
          warning("could not detach `", entry, "` after the knit: ", conditionMessage(e),
                  call. = FALSE)
        },
        warning = function(w) {
          warning("could not detach `", entry, "` after the knit: ", conditionMessage(w),
                  call. = FALSE)
        }
      )
    }
  }, add = TRUE)

  # ".Rmd.orig" has no extension knitr knows, so say it is Markdown.
  knitr::knit_patterns$set(knitr::pat_md())
  knitr::render_markdown()
  # knit() defaults to error = TRUE and would bake an unexpected failure into
  # the shipped text.
  knitr::opts_chunk$set(error = FALSE)

  # A warning that reaches the text is a new thing the reader sees: fail unless
  # the chunk says it expects one. (`warning = FALSE` chunks never get here, and
  # knitr calls this hook for a chunk with `include = FALSE` before it drops the
  # output, so that one is skipped here.)
  write_warning <- knitr::knit_hooks$get("warning")
  knitr::knit_hooks$set(warning = function(x, options) {
    if (!isTRUE(options[["cuplyr.expect_warning"]]) && !isFALSE(options$include)) {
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
  con <- file(tmp, "wb")
  writeLines(enc2utf8(lines), con, useBytes = TRUE)
  close(con)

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
# R's own Renviron), nor the package's settings in the caller's shell: the
# script unsets every CUPLYR_* variable (CUPLYR_EXEC_MODE, CUPLYR_MEMORY_RESOURCE,
# CUPLYR_POOL_INITIAL, ...) before it loads the package, except CUPLYR_BINDING
# (the binding the tools export), CUPLYR_DISABLE_GPU (an explicit no-GPU
# switch, which makes the knit refuse) and CUPLYR_CACHE_DIR (the cache the
# runtime is found in, e.g. the release check's, made absolute against the
# caller's working directory because the knit changes it). CUPLYR_BINDING and
# CUPLYR_CACHE_DIR decide only where the binding comes from, and no vignette
# prints a cache path, so they can't change the shipped text; CUPLYR_DISABLE_GPU
# can only make the knit refuse. What else a shell exports (CUDA_HOME, the
# pixi activation, the library paths) still reaches the session, and some of it
# can change the text: TZ how a POSIXct prints; LANG, LC_* and LANGUAGE the
# characters tibble prints and the language of R's messages. The session loads
# the checkout `pkg` the way the site does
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
    "  vars <- grep(\"^CUPLYR_\", names(Sys.getenv()), value = TRUE)",
    "  keep <- c(\"CUPLYR_BINDING\", \"CUPLYR_DISABLE_GPU\", \"CUPLYR_CACHE_DIR\")",
    "  Sys.unsetenv(setdiff(vars, keep))",
    "  # The knit runs in the vignette's directory, so a relative cache is made",
    "  # absolute here, the way cuplyr_cache_dir() (R/runtime.R) reads it, against",
    "  # the caller's. Keep the two in step.",
    "  cache <- path.expand(Sys.getenv(\"CUPLYR_CACHE_DIR\", \"\"))",
    "  if (nzchar(cache)) {",
    "    if (!grepl(\"^([A-Za-z]:)?[/\\\\\\\\]\", cache)) cache <- file.path(getwd(), cache)",
    "    Sys.setenv(CUPLYR_CACHE_DIR = cache)",
    "  }",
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
