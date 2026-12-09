# Precomputed vignettes (#138).
#
# vignettes/<name>.Rmd.orig is the source; vignettes/<name>.Rmd is what ships:
# the same text with every chunk run on the GPU and its output written into the
# file as plain Markdown (no chunks, no inline code), so building the package
# runs nothing and needs no GPU. tools/vignettes-knit re-knits them for a
# commit; scripts/build_pkgdown.R re-knits them for a site build. Both source
# this file and call cuplyr_knit_vignettes(), which loads cuplyr itself in a
# fresh R session per vignette.

# Knit one source to `output`. Stops before anything else, and writes nothing,
# when there is no GPU or a chunk fails (a chunk with `error = TRUE` keeps its
# error in the output). The file is written only when the knit succeeds.
cuplyr_knit_vignette <- function(input, output) {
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
  tmp <- tempfile("knit-", tmpdir = dirname(output), fileext = ".md")
  on.exit(unlink(tmp), add = TRUE)

  # The knit must not leak into the caller: options a vignette sets (and the
  # ones it adds), the working directory, knitr's own settings and what
  # it attaches (library(), attach()) are put back.
  old_search <- search()
  old_options <- options()
  old_wd <- setwd(dirname(input))
  old_chunk <- knitr::opts_chunk$get()
  old_knit <- knitr::opts_knit$get()
  old_patterns <- knitr::knit_patterns$get()
  old_hooks <- knitr::knit_hooks$get()
  on.exit({
    setwd(old_wd)
    added <- setdiff(names(options()), names(old_options))
    options(old_options)
    if (length(added)) options(stats::setNames(vector("list", length(added)), added))
    knitr::opts_chunk$restore(old_chunk)
    knitr::opts_knit$restore(old_knit)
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
  knitr::knit(
    basename(input), output = tmp, quiet = TRUE,
    envir = new.env(parent = globalenv()), encoding = "UTF-8"
  )
  if (!file.rename(tmp, output)) {
    stop("Could not write ", output, call. = FALSE)
  }
  invisible(output)
}

# Knit every `<name>.Rmd.orig` in `dir` (or just `names`) over `<name>.Rmd`,
# each in its own fresh R session. A shipped vignette shows what a reader's
# session prints, so it must not carry what the vignettes knitted before it left
# behind (options, the GPU memory pool, attached packages, global objects). A
# session loads the checkout `pkg` the way the site does (no internals exported,
# no test helpers) and calls cuplyr_knit_vignette(). The sessions run in the
# caller's GPU lock: they start Rscript directly and take none of their own.
#
# A vignette is written only when its own session succeeds, so when one fails
# the ones before it are already rewritten and the rest are left as they were.
# The error names the failed vignette and carries its session's output.
cuplyr_knit_vignettes <- function(dir = "vignettes", names = NULL, pkg = ".") {
  dir <- normalizePath(dir, mustWork = TRUE)
  pkg <- normalizePath(pkg, mustWork = TRUE)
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
  outputs <- file.path(dir, paste0(stems, ".Rmd"))

  script <- tempfile("knit-session-", fileext = ".R")
  on.exit(unlink(script), add = TRUE)
  writeLines(c(
    "args <- commandArgs(trailingOnly = TRUE)",
    "pkgload::load_all(args[[1]], quiet = TRUE, debug = FALSE, compile = FALSE,",
    "                  export_all = FALSE, helpers = FALSE)",
    "source(file.path(args[[1]], \"tools\", \"vignettes-lib.R\"))",
    "cuplyr_knit_vignette(args[[2]], args[[3]])"
  ), script)
  rscript <- file.path(R.home("bin"), "Rscript")

  for (i in seq_along(sources)) {
    message("Knitting ", basename(sources[i]))
    log <- suppressWarnings(system2(
      rscript, shQuote(c(script, pkg, sources[i], outputs[i])),
      stdout = TRUE, stderr = TRUE
    ))
    status <- attr(log, "status")
    if (!is.null(status) && status != 0L) {
      stop("Knitting ", stems[i], " failed in its own R session:\n",
           paste(log, collapse = "\n"), call. = FALSE)
    }
  }
  invisible(outputs)
}
