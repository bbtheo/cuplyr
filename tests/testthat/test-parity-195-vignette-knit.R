# The vignette knit (tools/vignettes-knit, tools/vignettes-lib.R): its sessions
# don't see the contributor's R profile or cuplyr settings, a failed knit writes
# nothing, an unexpected warning fails it, and cuplyr_vignettes_stale() (no GPU)
# and `--check` (GPU) tell a shipped vignette that no longer matches its source.
# Every test but the stale check of the shipped vignettes works on a tiny source in
# a temporary directory.

p195_root <- function() {
  normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
}

p195_skip_if_no_source_tree <- function() {
  root <- p195_root()
  skip_if_not(
    file.exists(file.path(root, "DESCRIPTION")) &&
      dir.exists(file.path(root, "vignettes")) &&
      file.exists(file.path(root, "tools", "vignettes-lib.R")),
    "source tree not available in this test context"
  )
}

p195_lib <- function() {
  env <- new.env(parent = globalenv())
  sys.source(file.path(p195_root(), "tools", "vignettes-lib.R"), envir = env)
  env
}

p195_setup_chunk <- c(
  "```{r, include = FALSE}",
  "knitr::opts_chunk$set(collapse = TRUE, comment = \"#>\")",
  "```",
  ""
)

p195_chunk <- function(..., options = "") {
  c(sprintf("```{r%s}", options), ..., "```", "")
}

# Write p195.Rmd.orig in `dir`: a front matter, one line of prose, the setup chunk
# and `body`.
p195_write_orig <- function(dir, body, prose = "Some text.") {
  path <- file.path(dir, "p195.Rmd.orig")
  writeLines(c("---", "title: \"p195\"", "---", "", prose, "", p195_setup_chunk, body), path)
  path
}

# A vignette source in a temporary directory of the calling test: the functions
# of tools/vignettes-lib.R (`lib`), `dir`, the source `src`, the knitted file
# `out`, and `is_stale()`.
p195_case <- function(body, prose = "Some text.", env = parent.frame()) {
  p195_skip_if_no_source_tree()
  lib <- p195_lib()
  dir <- withr::local_tempdir("p195-", .local_envir = env)
  list(
    lib = lib, dir = dir, src = p195_write_orig(dir, body, prose), out = file.path(dir, "p195.Rmd"),
    is_stale = function() "p195" %in% names(lib$cuplyr_vignettes_stale(dir))
  )
}

# The output line right after the code line `code` in `lines`.
p195_after <- function(lines, code) lines[match(code, lines) + 1L]

# md5 of every file in `dir`, so a test can tell nothing was written.
p195_dir_state <- function(dir) {
  files <- list.files(dir, all.files = TRUE, no.. = TRUE, full.names = TRUE)
  stats::setNames(unname(tools::md5sum(files)), basename(files))
}

# Knit sessions run GPU code: hand this process's cached memory back first.
# (`pkg` is resolved before a test changes the working directory.)
p195_knit_sessions <- function(v, pkg = p195_root()) {
  gpu_free_for_child()
  v$lib$cuplyr_knit_vignettes(dir = v$dir, pkg = pkg)
}

p195_check_sessions <- function(v, pkg = p195_root()) {
  gpu_free_for_child()
  v$lib$cuplyr_check_vignettes(dir = v$dir, pkg = pkg)
}

# --- The command line -----------------------------------------------------------

test_that("tools/vignettes-knit knits under Rscript --vanilla and has a --check mode", {
  p195_skip_if_no_source_tree()
  tool <- readLines(file.path(p195_root(), "tools", "vignettes-knit"), warn = FALSE)
  code <- tool[!grepl("^\\s*#", tool)]
  # the knit itself runs in a vanilla R (building the binding may not: its
  # configure step reads CUDA_HOME)
  rscript <- grep("\\bRscript\\b", code, value = TRUE)
  vanilla <- grepl("Rscript --vanilla", rscript, fixed = TRUE)
  expect_true(any(vanilla))
  # at most one plain Rscript, and only for the binding check
  expect_lte(sum(!vanilla), 1L)
  expect_true(sum(!vanilla) == 0L ||
                any(grepl("cuplyr_ensure_optimized_dll", code, fixed = TRUE)))
  expect_true(any(grepl("--check", code, fixed = TRUE)))
  expect_true(any(grepl("cuplyr_check_vignettes", code, fixed = TRUE)))
  # the header documents the new mode
  header <- tool[grepl("^#", tool)]
  expect_true(any(grepl("--check", header, fixed = TRUE)))
})

# --- Source checksum (no GPU) ---------------------------------------------------

test_that("the source checksum follows the code, not the prose", {
  body <- c(
    p195_chunk("x <- 1 + 1", "x"),
    "```r", "static_example()", "```", "",
    "The answer is `r 6 * 7`."
  )
  v <- p195_case(body)
  base <- v$lib$cuplyr_vignette_checksum(v$src)
  expect_type(base, "character")
  expect_length(base, 1L)
  expect_true(nzchar(base))

  checksum_of <- function(...) v$lib$cuplyr_vignette_checksum(p195_write_orig(v$dir, ...))
  edited <- function(from, to) checksum_of(sub(from, to, body, fixed = TRUE))
  expect_identical(checksum_of(body), base)
  # prose, the front matter and a block knitr doesn't run: same checksum
  expect_identical(checksum_of(body, prose = "Other text."), base)
  expect_identical(edited("static_example", "other_example"), base)
  # chunk code, chunk options and inline code: a new checksum
  expect_false(identical(edited("1 + 1", "1 + 2"), base))
  expect_false(identical(edited("```{r}", "```{r, echo = FALSE}"), base))
  expect_false(identical(edited("6 * 7", "6 * 8"), base))
})

test_that("the shipped vignettes are knitted from their current sources", {
  p195_skip_if_no_source_tree()
  stale <- p195_lib()$cuplyr_vignettes_stale(file.path(p195_root(), "vignettes"))
  expect_length(stale, 0L)
  expect_identical(names(stale) %||% character(), character())
})

test_that("a shipped vignette with no recorded checksum, or none at all, is stale", {
  v <- p195_case(p195_chunk("1 + 1"))
  # no p195.Rmd at all
  expect_true(v$is_stale())
  # a hand-written .Rmd with the prose but no checksum
  writeLines(readLines(v$src), v$out)
  expect_true(v$is_stale())
  expect_type(v$lib$cuplyr_vignettes_stale(v$dir), "character")
})

# --- Knitting with a checksum, and the stale check (tiny sources, GPU) ----------

test_that("a knit records its source's checksum; code or prose edits make it stale", {
  skip_if_no_gpu()
  body <- p195_chunk("1 + 1")
  v <- p195_case(body, prose = "Prose one.")
  v$lib$cuplyr_knit_vignette(v$src, v$out)
  shipped <- readLines(v$out)
  expect_true(any(shipped == "#> [1] 2"))
  expect_false(v$is_stale())
  # the checksum is in the shipped file, once
  expect_identical(sum(grepl(v$lib$cuplyr_vignette_checksum(v$src), shipped, fixed = TRUE)), 1L)

  # a code edit not re-knitted
  p195_write_orig(v$dir, p195_chunk("1 + 2"), prose = "Prose one.")
  expect_true(v$is_stale())

  # a prose edit in the source only
  p195_write_orig(v$dir, body, prose = "Prose two.")
  expect_true(v$is_stale())
  # the same prose edit made by hand in the shipped file too: not stale
  writeLines(sub("^Prose one[.]$", "Prose two.", shipped), v$out)
  expect_false(v$is_stale())
})

test_that("a sentence removed or added on one side only makes a vignette stale", {
  skip_if_no_gpu()
  v <- p195_case(c("Second sentence.", "", p195_chunk("1 + 1"), "Last line."), prose = "First sentence.")
  v$lib$cuplyr_knit_vignette(v$src, v$out)
  expect_false(v$is_stale())
  shipped <- readLines(v$out)
  orig <- readLines(v$src)
  add_last <- function(lines) append(lines, c("", "Added only here."), after = match("Last line.", lines))

  # deleted from the source only
  writeLines(orig[orig != "Second sentence."], v$src)
  expect_true(v$is_stale())
  # deleted from both: fine again
  writeLines(shipped[shipped != "Second sentence."], v$out)
  expect_false(v$is_stale())

  # added to the shipped file only
  writeLines(orig, v$src)
  writeLines(add_last(shipped), v$out)
  expect_true(v$is_stale())
  # added to the source only
  writeLines(shipped, v$out)
  writeLines(add_last(orig), v$src)
  expect_true(v$is_stale())
})

test_that("a fresh knit is not stale whatever the blank lines around its chunks", {
  # knitr puts a blank line before each chunk's output and leaves an empty line
  # for an include = FALSE chunk; prose right above and below a chunk is valid.
  skip_if_no_gpu()
  layouts <- list(
    tight = c("Text before.", "```{r}", "1 + 1", "```", "Text after."),
    hidden = c("Text before.", "```{r, include = FALSE}", "x <- 1", "```", "Text after."),
    list = c("1. Make a vector:", "```{r}", "x <- 1:3", "```", "2. Then sum it:"),
    heading = c("## Setup", "```{r}", "y <- 2", "```", "The value is ready."),
    spaces = c("Text before.", "", "```{r}", "1 + 1", "```", "   ", "Text after."),
    one_side = c("Text before.", "", "```{r}", "1 + 1", "```", "Text after."),
    # a static block right after a chunk is not that chunk's output
    static_tight = c("Run:", "", "```{r}", "1 + 1", "```", "```", "static output", "```",
                     "", "Text after."),
    static_after = c("Run:", "", "```{r}", "1 + 1", "```", "", "```r", "static_call()",
                     "#> static sample", "```", "", "Text after.")
  )
  for (name in names(layouts)) {
    v <- p195_case(NULL)
    writeLines(c("---", "title: \"p195\"", "---", "", p195_setup_chunk, layouts[[name]]), v$src)
    v$lib$cuplyr_knit_vignette(v$src, v$out)
    expect_identical(names(v$lib$cuplyr_vignettes_stale(v$dir)) %||% character(), character(), info = name)
  }
})

# Blocks knitr doesn't run (```r, ```bash, sample output written by hand) pass into
# the shipped file unchanged, so they must match too.
p195_expect_edits_stale <- function(v, edits) {
  v$lib$cuplyr_knit_vignette(v$src, v$out)
  expect_false(v$is_stale())
  orig <- readLines(v$src)
  shipped <- readLines(v$out)
  for (e in edits) {
    # source only
    writeLines(replace(orig, orig == e[1], e[2]), v$src)
    writeLines(shipped, v$out)
    expect_true(v$is_stale(), info = e[2])
    # shipped only
    writeLines(orig, v$src)
    writeLines(replace(shipped, shipped == e[1], e[2]), v$out)
    expect_true(v$is_stale(), info = e[2])
    # both
    writeLines(replace(orig, orig == e[1], e[2]), v$src)
    expect_false(v$is_stale(), info = e[2])
  }
}

test_that("a one-sided edit inside a static code block makes a vignette stale", {
  skip_if_no_gpu()
  v <- p195_case(c(
    "Install it:", "",
    "```bash", "conda install -c somewhere r-p195", "```", "",
    "It prints:", "",
    "```r", "check_p195()", "#> Checking p195... OK (1.0.0)", "```", "",
    p195_chunk("1 + 1")
  ))
  p195_expect_edits_stale(v, list(
    c("conda install -c somewhere r-p195", "conda install -c elsewhere r-p195"),
    c("#> Checking p195... OK (1.0.0)", "#> Checking p195... OK (2.0.0)")
  ))
})

test_that("a one-sided edit in a static block right after a chunk makes a vignette stale", {
  # the block starts the text after the chunk: it is not the chunk's output
  skip_if_no_gpu()
  v <- p195_case(c(
    "Run:", "", p195_chunk("1 + 1"),
    "```r", "static_call()", "#> static sample", "```", "", "Text after."
  ))
  p195_expect_edits_stale(v, list(c("#> static sample", "#> edited sample")))
})

# --- Warnings -------------------------------------------------------------------

test_that("a warning that would reach the shipped text fails the knit", {
  skip_if_no_gpu()
  v <- p195_case(p195_chunk("warning('w195')", "1"))
  expect_error(v$lib$cuplyr_knit_vignette(v$src, v$out), "w195")
  expect_false(file.exists(v$out))
  expect_identical(list.files(v$dir, all.files = TRUE, no.. = TRUE), "p195.Rmd.orig")
})

test_that("a chunk that expects its warning keeps it; a suppressed one is fine", {
  skip_if_no_gpu()
  v <- p195_case(c(
    p195_chunk("warning('shown195')", options = ", cuplyr.expect_warning = TRUE"),
    p195_chunk("warning('hidden195')", options = ", warning = FALSE")
  ))
  v$lib$cuplyr_knit_vignette(v$src, v$out)
  lines <- readLines(v$out)
  expect_true(any(grepl("^#> Warning.*shown195", lines)))
  expect_false(any(grepl("hidden195", lines[grepl("^#>", lines)])))
})

test_that("a warning in a chunk whose output is not shown doesn't fail the knit", {
  skip_if_no_gpu()
  v <- p195_case(c(
    p195_chunk("warning('notshown195')", options = ", include = FALSE"),
    p195_chunk("1 + 1")
  ))
  v$lib$cuplyr_knit_vignette(v$src, v$out)
  lines <- readLines(v$out)
  expect_false(any(grepl("notshown195", lines)))
  expect_true(any(lines == "#> [1] 2"))
})

# --- The knit sessions (GPU: each session loads the package and checks for one) -

test_that("a contributor's .Rprofile or .Renviron doesn't reach a knit session", {
  skip_if_no_gpu()
  code <- c("getOption('p195.profile')", "getOption('p195.cwd_profile')",
            "Sys.getenv('P195_FROM_PROFILE')", "Sys.getenv('P195_ENVIRON')", "cuplyr::has_gpu()")
  v <- p195_case(p195_chunk(code))
  root <- p195_root()
  profile <- file.path(v$dir, "profile.R")
  writeLines(c("options(p195.profile = 'read')", "Sys.setenv(P195_FROM_PROFILE = 'read')"), profile)
  environ <- file.path(v$dir, "environ")
  writeLines("P195_ENVIRON=read", environ)
  # a project .Rprofile in the working directory as well
  writeLines("options(p195.cwd_profile = 'read')", file.path(v$dir, ".Rprofile"))
  withr::local_envvar(R_PROFILE_USER = profile, R_ENVIRON_USER = environ)
  p195_knit_sessions(v)
  lines <- readLines(v$out)
  expect_identical(p195_after(lines, code[1]), "#> NULL")
  expect_identical(p195_after(lines, code[3]), "#> [1] \"\"")
  expect_identical(p195_after(lines, code[4]), "#> [1] \"\"")
  expect_identical(p195_after(lines, code[5]), "#> [1] TRUE")

  # without R_PROFILE_USER, R would read ./.Rprofile of the working directory
  withr::local_envvar(R_PROFILE_USER = NA)
  withr::local_dir(v$dir)
  p195_knit_sessions(v, pkg = root)
  expect_identical(p195_after(readLines(v$out), code[2]), "#> NULL")
})

test_that("cuplyr's environment variables in the caller's shell don't reach a session", {
  # They change what the package does (lazy or eager plans, the memory pool). The
  # binding the tools export still does, and so does
  # CUPLYR_CACHE_DIR (where the runtime is found; #341).
  skip_if_no_gpu()
  code <- c("Sys.getenv('CUPLYR_EXEC_MODE')", "Sys.getenv('CUPLYR_P195_SETTING')",
            "nzchar(Sys.getenv('CUPLYR_BINDING'))", "cuplyr::has_gpu()")
  v <- p195_case(p195_chunk(code))
  withr::local_envvar(CUPLYR_EXEC_MODE = "eager", CUPLYR_P195_SETTING = "set")
  p195_knit_sessions(v)
  lines <- readLines(v$out)
  expect_identical(p195_after(lines, code[1]), "#> [1] \"\"")
  expect_identical(p195_after(lines, code[2]), "#> [1] \"\"")
  if (nzchar(Sys.getenv("CUPLYR_BINDING"))) {
    expect_identical(p195_after(lines, code[3]), "#> [1] TRUE")
  }
  expect_identical(p195_after(lines, code[4]), "#> [1] TRUE")
})

test_that("the session script leaves nothing in the vignette's global environment", {
  skip_if_no_gpu()
  code <- "setdiff(ls(globalenv(), all.names = TRUE), '.Random.seed')"
  v <- p195_case(p195_chunk(code))
  p195_knit_sessions(v)
  expect_identical(p195_after(readLines(v$out), code), "#> character(0)")
})

# A knit of `code` fails with an error that names the vignette, and leaves the
# shipped file and the directory as they were.
p195_expect_failed_knit <- function(code, info = NULL) {
  v <- p195_case(p195_chunk(code))
  writeLines("shipped before", v$out)
  before <- p195_dir_state(v$dir)
  err <- expect_error(p195_knit_sessions(v), "p195", info = info)
  expect_identical(p195_dir_state(v$dir), before, info = info)
  err
}

test_that("a chunk that quits the session fails the knit, whatever the status", {
  skip_if_no_gpu()
  for (status in c(0L, 3L)) {
    p195_expect_failed_knit(sprintf("quit(status = %dL)", status), info = paste("status", status))
  }
})

test_that("a chunk error in a session names the vignette and writes nothing", {
  skip_if_no_gpu()
  err <- p195_expect_failed_knit("stop('boom195')")
  expect_match(conditionMessage(err), "boom195")
})

# --- The --check mode (GPU) -----------------------------------------------------

test_that("check passes on a fresh knit, skipping the output of volatile chunks", {
  skip_if_no_gpu()
  v <- p195_case(c(
    p195_chunk("1 + 1"),
    p195_chunk("stats::runif(3)", options = ", cuplyr.volatile = TRUE"),
    p195_chunk("Sys.getenv('P195_VALUE')")
  ))
  withr::local_envvar(P195_VALUE = "first")
  p195_knit_sessions(v)
  before <- p195_dir_state(v$dir)
  expect_no_error(p195_check_sessions(v))
  expect_no_error(p195_check_sessions(v))
  # the check writes nothing
  expect_identical(p195_dir_state(v$dir), before)
})

test_that("check fails when a fresh knit's output differs from the shipped one", {
  skip_if_no_gpu()
  v <- p195_case(p195_chunk("Sys.getenv('P195_VALUE')"))
  withr::local_envvar(P195_VALUE = "first")
  p195_knit_sessions(v)
  before <- p195_dir_state(v$dir)

  # the output changed (as a changed explain() plan would)
  withr::local_envvar(P195_VALUE = "second")
  err <- expect_error(p195_check_sessions(v), "p195")
  expect_match(conditionMessage(err), "second")
  expect_identical(p195_dir_state(v$dir), before)

  # a new warning fails the check too
  withr::local_envvar(P195_VALUE = "first")
  p195_write_orig(v$dir, p195_chunk("warning('w195')", "Sys.getenv('P195_VALUE')"))
  expect_error(p195_check_sessions(v), "w195")
})
