# #195: hardening the vignette knit (tools/vignettes-knit, tools/vignettes-lib.R).
#
# - Each knit session starts with `Rscript --vanilla`, so a contributor's
#   .Rprofile or .Renviron can't change the shipped output.
# - The session script runs inside local(): its own variables (and the knit
#   functions) don't reach the vignette's global environment.
# - A session that ends without finishing its knit (a chunk that calls
#   quit(status = 0), an error) fails the knit and writes nothing.
# - A warning that would end up in the shipped text fails the knit, unless the
#   chunk says it expects one (`cuplyr.expect_warning = TRUE`).
# - Each shipped .Rmd records a checksum of the code of the source it was
#   knitted from; cuplyr_vignettes_stale() (no GPU) reports a shipped vignette
#   whose source code changed since its knit, or whose prose no longer matches
#   the source. cuplyr_check_vignettes() (GPU, `tools/vignettes-knit --check`)
#   knits fresh copies and compares them with the shipped files, skipping the
#   output of chunks marked `cuplyr.volatile = TRUE` (timings, memory figures).
#
# Every test works on a tiny source in a temporary directory; none knits a
# shipped vignette (a tester runs `tools/vignettes-knit --check` for that).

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

# Write `<name>.Rmd.orig` in `dir`: a front matter, one line of prose, the
# setup chunk and `body`.
p195_write_orig <- function(dir, body, name = "p195", prose = "Some text.") {
  path <- file.path(dir, paste0(name, ".Rmd.orig"))
  writeLines(c(
    "---", sprintf("title: \"%s\"", name), "---", "",
    prose, "",
    p195_setup_chunk,
    body
  ), path)
  path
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
p195_knit_sessions <- function(lib, dir, pkg = p195_root()) {
  gpu_free_for_child()
  lib$cuplyr_knit_vignettes(dir = dir, pkg = pkg)
}

p195_check_sessions <- function(lib, dir, pkg = p195_root()) {
  gpu_free_for_child()
  lib$cuplyr_check_vignettes(dir = dir, pkg = pkg)
}

# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------
# Source checksum (no GPU)
# ---------------------------------------------------------------------------

test_that("the source checksum follows the code, not the prose", {
  p195_skip_if_no_source_tree()
  lib <- p195_lib()
  dir <- withr::local_tempdir("p195-")
  body <- c(
    "```{r}",
    "x <- 1 + 1",
    "x",
    "```",
    "",
    "```r",
    "static_example()",
    "```",
    "",
    "The answer is `r 6 * 7`."
  )
  src <- p195_write_orig(dir, body)
  base <- lib$cuplyr_vignette_checksum(src)
  expect_type(base, "character")
  expect_length(base, 1L)
  expect_true(nzchar(base))
  expect_identical(lib$cuplyr_vignette_checksum(src), base)

  # prose, the front matter and a block knitr doesn't run: same checksum
  p195_write_orig(dir, body, prose = "Other text.")
  expect_identical(lib$cuplyr_vignette_checksum(src), base)
  p195_write_orig(dir, sub("static_example", "other_example", body, fixed = TRUE))
  expect_identical(lib$cuplyr_vignette_checksum(src), base)

  # chunk code, chunk options and inline code: a new checksum
  p195_write_orig(dir, sub("1 + 1", "1 + 2", body, fixed = TRUE))
  expect_false(identical(lib$cuplyr_vignette_checksum(src), base))
  p195_write_orig(dir, sub("```{r}", "```{r, echo = FALSE}", body, fixed = TRUE))
  expect_false(identical(lib$cuplyr_vignette_checksum(src), base))
  p195_write_orig(dir, sub("6 * 7", "6 * 8", body, fixed = TRUE))
  expect_false(identical(lib$cuplyr_vignette_checksum(src), base))
})

test_that("the shipped vignettes are knitted from their current sources", {
  # Runs without a GPU, in the suite (the built package has no sources, so the
  # package check skips it): every shipped .Rmd carries the checksum of
  # the source code it was knitted from, and the source's prose.
  p195_skip_if_no_source_tree()
  lib <- p195_lib()
  stale <- lib$cuplyr_vignettes_stale(file.path(p195_root(), "vignettes"))
  expect_length(stale, 0L)
  expect_identical(names(stale) %||% character(), character())
})

test_that("a shipped vignette with no recorded checksum, or none at all, is stale", {
  p195_skip_if_no_source_tree()
  lib <- p195_lib()
  dir <- withr::local_tempdir("p195-")
  src <- p195_write_orig(dir, c("```{r}", "1 + 1", "```"))
  # no p195.Rmd at all
  stale <- lib$cuplyr_vignettes_stale(dir)
  expect_true("p195" %in% names(stale))
  # a hand-written .Rmd with the prose but no checksum
  writeLines(readLines(src), file.path(dir, "p195.Rmd"))
  stale <- lib$cuplyr_vignettes_stale(dir)
  expect_true("p195" %in% names(stale))
  expect_type(stale, "character")
})

# ---------------------------------------------------------------------------
# Knitting with a checksum, and the stale check (tiny sources, GPU)
# ---------------------------------------------------------------------------

test_that("a knit records its source's checksum; code or prose edits make it stale", {
  skip_if_no_gpu()
  p195_skip_if_no_source_tree()
  lib <- p195_lib()
  dir <- withr::local_tempdir("p195-")
  body <- c("```{r}", "1 + 1", "```")
  src <- p195_write_orig(dir, body, prose = "Prose one.")
  out <- file.path(dir, "p195.Rmd")
  lib$cuplyr_knit_vignette(src, out)
  expect_true(any(readLines(out) == "#> [1] 2"))
  expect_length(lib$cuplyr_vignettes_stale(dir), 0L)
  # the checksum is in the shipped file, once
  shipped <- readLines(out)
  expect_identical(
    sum(grepl(lib$cuplyr_vignette_checksum(src), shipped, fixed = TRUE)), 1L
  )

  # a code edit not re-knitted
  p195_write_orig(dir, c("```{r}", "1 + 2", "```"), prose = "Prose one.")
  expect_true("p195" %in% names(lib$cuplyr_vignettes_stale(dir)))

  # a prose edit in the source only
  p195_write_orig(dir, body, prose = "Prose two.")
  expect_true("p195" %in% names(lib$cuplyr_vignettes_stale(dir)))
  # the same prose edit made by hand in the shipped file too: not stale
  writeLines(sub("^Prose one[.]$", "Prose two.", shipped), out)
  expect_length(lib$cuplyr_vignettes_stale(dir), 0L)
})

test_that("a sentence removed or added on one side only makes a vignette stale", {
  skip_if_no_gpu()
  p195_skip_if_no_source_tree()
  lib <- p195_lib()
  dir <- withr::local_tempdir("p195-")
  body <- c("Second sentence.", "", "```{r}", "1 + 1", "```", "", "Last line.")
  src <- p195_write_orig(dir, body, prose = "First sentence.")
  out <- file.path(dir, "p195.Rmd")
  lib$cuplyr_knit_vignette(src, out)
  expect_length(lib$cuplyr_vignettes_stale(dir), 0L)
  shipped <- readLines(out)
  orig <- readLines(src)

  # deleted from the source only
  writeLines(orig[orig != "Second sentence."], src)
  expect_true("p195" %in% names(lib$cuplyr_vignettes_stale(dir)))
  # deleted from both: fine again
  writeLines(shipped[shipped != "Second sentence."], out)
  expect_length(lib$cuplyr_vignettes_stale(dir), 0L)

  # added to the shipped file only
  writeLines(orig, src)
  writeLines(append(shipped, c("", "Added only here."), after = match("Last line.", shipped)), out)
  expect_true("p195" %in% names(lib$cuplyr_vignettes_stale(dir)))
  # added to the source only
  writeLines(shipped, out)
  writeLines(append(orig, c("", "Added only here."), after = match("Last line.", orig)), src)
  expect_true("p195" %in% names(lib$cuplyr_vignettes_stale(dir)))
})

test_that("a fresh knit is not stale whatever the blank lines around its chunks", {
  # knitr puts a blank line before each chunk's output and leaves an empty line
  # for an include = FALSE chunk; prose right above and below a chunk is valid.
  skip_if_no_gpu()
  p195_skip_if_no_source_tree()
  lib <- p195_lib()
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
    dir <- withr::local_tempdir("p195-")
    src <- file.path(dir, "p195.Rmd.orig")
    writeLines(c("---", "title: \"p195\"", "---", "", p195_setup_chunk, layouts[[name]]), src)
    lib$cuplyr_knit_vignette(src, file.path(dir, "p195.Rmd"))
    expect_identical(names(lib$cuplyr_vignettes_stale(dir)) %||% character(), character(),
                     info = name)
  }
})

test_that("a one-sided edit inside a static code block makes a vignette stale", {
  # Blocks knitr doesn't run (```r, ```bash, sample output written by hand)
  # pass into the shipped file unchanged, so they must match too.
  skip_if_no_gpu()
  p195_skip_if_no_source_tree()
  lib <- p195_lib()
  dir <- withr::local_tempdir("p195-")
  src <- p195_write_orig(dir, c(
    "Install it:",
    "",
    "```bash",
    "conda install -c somewhere r-p195",
    "```",
    "",
    "It prints:",
    "",
    "```r",
    "check_p195()",
    "#> Checking p195... OK (1.0.0)",
    "```",
    "",
    "```{r}",
    "1 + 1",
    "```"
  ))
  out <- file.path(dir, "p195.Rmd")
  lib$cuplyr_knit_vignette(src, out)
  expect_length(lib$cuplyr_vignettes_stale(dir), 0L)
  orig <- readLines(src)
  shipped <- readLines(out)
  edits <- list(
    c("conda install -c somewhere r-p195", "conda install -c elsewhere r-p195"),
    c("#> Checking p195... OK (1.0.0)", "#> Checking p195... OK (2.0.0)")
  )
  for (e in edits) {
    # source only
    writeLines(replace(orig, orig == e[1], e[2]), src)
    writeLines(shipped, out)
    expect_true("p195" %in% names(lib$cuplyr_vignettes_stale(dir)), info = e[2])
    # shipped only
    writeLines(orig, src)
    writeLines(replace(shipped, shipped == e[1], e[2]), out)
    expect_true("p195" %in% names(lib$cuplyr_vignettes_stale(dir)), info = e[2])
    # both
    writeLines(replace(orig, orig == e[1], e[2]), src)
    expect_length(lib$cuplyr_vignettes_stale(dir), 0L)
  }
})

test_that("a one-sided edit in a static block right after a chunk makes a vignette stale", {
  # The static block starts the text after the chunk, so it must not be taken
  # for the chunk's output.
  skip_if_no_gpu()
  p195_skip_if_no_source_tree()
  lib <- p195_lib()
  dir <- withr::local_tempdir("p195-")
  src <- p195_write_orig(dir, c(
    "Run:", "", "```{r}", "1 + 1", "```", "",
    "```r", "static_call()", "#> static sample", "```", "", "Text after."
  ))
  out <- file.path(dir, "p195.Rmd")
  lib$cuplyr_knit_vignette(src, out)
  expect_length(lib$cuplyr_vignettes_stale(dir), 0L)
  orig <- readLines(src)
  shipped <- readLines(out)
  writeLines(replace(shipped, shipped == "#> static sample", "#> edited sample"), out)
  expect_true("p195" %in% names(lib$cuplyr_vignettes_stale(dir)))
  writeLines(shipped, out)
  writeLines(replace(orig, orig == "#> static sample", "#> edited sample"), src)
  expect_true("p195" %in% names(lib$cuplyr_vignettes_stale(dir)))
})

# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------

test_that("a warning that would reach the shipped text fails the knit", {
  skip_if_no_gpu()
  p195_skip_if_no_source_tree()
  lib <- p195_lib()
  dir <- withr::local_tempdir("p195-")
  src <- p195_write_orig(dir, c("```{r}", "warning(\"w195\")", "1", "```"))
  out <- file.path(dir, "p195.Rmd")
  expect_error(lib$cuplyr_knit_vignette(src, out), "w195")
  expect_false(file.exists(out))
  expect_identical(sort(list.files(dir, all.files = TRUE, no.. = TRUE)), "p195.Rmd.orig")
})

test_that("a chunk that expects its warning keeps it; a suppressed one is fine", {
  skip_if_no_gpu()
  p195_skip_if_no_source_tree()
  lib <- p195_lib()
  dir <- withr::local_tempdir("p195-")
  src <- p195_write_orig(dir, c(
    "```{r, cuplyr.expect_warning = TRUE}",
    "warning(\"shown195\")",
    "```",
    "",
    "```{r, warning = FALSE}",
    "warning(\"hidden195\")",
    "```"
  ))
  out <- file.path(dir, "p195.Rmd")
  lib$cuplyr_knit_vignette(src, out)
  lines <- readLines(out)
  expect_true(any(grepl("^#> Warning.*shown195", lines)))
  expect_false(any(grepl("hidden195", lines[grepl("^#>", lines)])))
})

test_that("a warning in a chunk whose output is not shown doesn't fail the knit", {
  skip_if_no_gpu()
  p195_skip_if_no_source_tree()
  lib <- p195_lib()
  dir <- withr::local_tempdir("p195-")
  src <- p195_write_orig(dir, c(
    "```{r, include = FALSE}",
    "warning(\"notshown195\")",
    "```",
    "",
    "```{r}",
    "1 + 1",
    "```"
  ))
  out <- file.path(dir, "p195.Rmd")
  lib$cuplyr_knit_vignette(src, out)
  lines <- readLines(out)
  expect_false(any(grepl("notshown195", lines)))
  expect_true(any(lines == "#> [1] 2"))
})

# ---------------------------------------------------------------------------
# The knit sessions (GPU: each session loads the package and checks for one)
# ---------------------------------------------------------------------------

test_that("a contributor's .Rprofile or .Renviron doesn't reach a knit session", {
  skip_if_no_gpu()
  p195_skip_if_no_source_tree()
  lib <- p195_lib()
  root <- p195_root()
  dir <- withr::local_tempdir("p195-")
  profile <- file.path(dir, "profile.R")
  writeLines(c(
    "options(p195.profile = 'read')",
    "Sys.setenv(P195_FROM_PROFILE = 'read')"
  ), profile)
  environ <- file.path(dir, "environ")
  writeLines("P195_ENVIRON=read", environ)
  # a project .Rprofile in the working directory as well
  writeLines("options(p195.cwd_profile = 'read')", file.path(dir, ".Rprofile"))
  p195_write_orig(dir, c(
    "```{r}",
    "getOption(\"p195.profile\")",
    "getOption(\"p195.cwd_profile\")",
    "Sys.getenv(\"P195_FROM_PROFILE\")",
    "Sys.getenv(\"P195_ENVIRON\")",
    "cuplyr::has_gpu()",
    "```"
  ))
  withr::local_envvar(R_PROFILE_USER = profile, R_ENVIRON_USER = environ)
  p195_knit_sessions(lib, dir)
  lines <- readLines(file.path(dir, "p195.Rmd"))
  expect_identical(p195_after(lines, "getOption(\"p195.profile\")"), "#> NULL")
  expect_identical(p195_after(lines, "Sys.getenv(\"P195_FROM_PROFILE\")"), "#> [1] \"\"")
  expect_identical(p195_after(lines, "Sys.getenv(\"P195_ENVIRON\")"), "#> [1] \"\"")
  expect_identical(p195_after(lines, "cuplyr::has_gpu()"), "#> [1] TRUE")

  # without R_PROFILE_USER, R would read ./.Rprofile of the working directory
  withr::local_envvar(R_PROFILE_USER = NA)
  withr::local_dir(dir)
  p195_knit_sessions(lib, dir, pkg = root)
  lines <- readLines(file.path(dir, "p195.Rmd"))
  expect_identical(p195_after(lines, "getOption(\"p195.cwd_profile\")"), "#> NULL")
})

test_that("cuplyr's environment variables in the caller's shell don't reach a session", {
  # They change what the package does (lazy or eager plans, the memory pool),
  # so a contributor's settings would change the shipped text. The binding the
  # tools export still does.
  skip_if_no_gpu()
  p195_skip_if_no_source_tree()
  lib <- p195_lib()
  dir <- withr::local_tempdir("p195-")
  p195_write_orig(dir, c(
    "```{r}",
    "Sys.getenv(\"CUPLYR_EXEC_MODE\")",
    "Sys.getenv(\"CUPLYR_P195_SETTING\")",
    "nzchar(Sys.getenv(\"CUPLYR_BINDING\"))",
    "cuplyr::has_gpu()",
    "```"
  ))
  withr::local_envvar(CUPLYR_EXEC_MODE = "eager", CUPLYR_P195_SETTING = "set")
  had_binding <- nzchar(Sys.getenv("CUPLYR_BINDING"))
  p195_knit_sessions(lib, dir)
  lines <- readLines(file.path(dir, "p195.Rmd"))
  expect_identical(p195_after(lines, "Sys.getenv(\"CUPLYR_EXEC_MODE\")"), "#> [1] \"\"")
  expect_identical(p195_after(lines, "Sys.getenv(\"CUPLYR_P195_SETTING\")"), "#> [1] \"\"")
  if (had_binding) {
    expect_identical(
      p195_after(lines, "nzchar(Sys.getenv(\"CUPLYR_BINDING\"))"),
      "#> [1] TRUE"
    )
  }
  expect_identical(p195_after(lines, "cuplyr::has_gpu()"), "#> [1] TRUE")
})

test_that("the session script leaves nothing in the vignette's global environment", {
  skip_if_no_gpu()
  p195_skip_if_no_source_tree()
  lib <- p195_lib()
  dir <- withr::local_tempdir("p195-")
  p195_write_orig(dir, c(
    "```{r}",
    "setdiff(ls(globalenv(), all.names = TRUE), \".Random.seed\")",
    "```"
  ))
  p195_knit_sessions(lib, dir)
  lines <- readLines(file.path(dir, "p195.Rmd"))
  expect_identical(
    p195_after(lines, "setdiff(ls(globalenv(), all.names = TRUE), \".Random.seed\")"),
    "#> character(0)"
  )
})

test_that("a chunk that quits the session fails the knit, whatever the status", {
  skip_if_no_gpu()
  p195_skip_if_no_source_tree()
  lib <- p195_lib()
  for (status in c(0L, 3L)) {
    dir <- withr::local_tempdir("p195-")
    p195_write_orig(dir, c("```{r}", sprintf("quit(status = %dL)", status), "```"))
    writeLines("shipped before", file.path(dir, "p195.Rmd"))
    before <- p195_dir_state(dir)
    expect_error(p195_knit_sessions(lib, dir), "p195", info = paste("status", status))
    # the shipped file is untouched and no stray file is left behind
    expect_identical(p195_dir_state(dir), before, info = paste("status", status))
  }
})

test_that("a chunk error in a session names the vignette and writes nothing", {
  skip_if_no_gpu()
  p195_skip_if_no_source_tree()
  lib <- p195_lib()
  dir <- withr::local_tempdir("p195-")
  p195_write_orig(dir, c("```{r}", "stop(\"boom195\")", "```"))
  writeLines("shipped before", file.path(dir, "p195.Rmd"))
  before <- p195_dir_state(dir)
  err <- expect_error(p195_knit_sessions(lib, dir), "p195")
  expect_match(conditionMessage(err), "boom195")
  expect_identical(p195_dir_state(dir), before)
})

# ---------------------------------------------------------------------------
# The --check mode (GPU)
# ---------------------------------------------------------------------------

test_that("check passes on a fresh knit, skipping the output of volatile chunks", {
  skip_if_no_gpu()
  p195_skip_if_no_source_tree()
  lib <- p195_lib()
  dir <- withr::local_tempdir("p195-")
  p195_write_orig(dir, c(
    "```{r}",
    "1 + 1",
    "```",
    "",
    "```{r, cuplyr.volatile = TRUE}",
    "stats::runif(3)",
    "```",
    "",
    "```{r}",
    "Sys.getenv(\"P195_VALUE\")",
    "```"
  ))
  withr::local_envvar(P195_VALUE = "first")
  p195_knit_sessions(lib, dir)
  before <- p195_dir_state(dir)
  expect_no_error(p195_check_sessions(lib, dir))
  expect_no_error(p195_check_sessions(lib, dir))
  # the check writes nothing
  expect_identical(p195_dir_state(dir), before)
})

test_that("check fails when a fresh knit's output differs from the shipped one", {
  skip_if_no_gpu()
  p195_skip_if_no_source_tree()
  lib <- p195_lib()
  dir <- withr::local_tempdir("p195-")
  p195_write_orig(dir, c("```{r}", "Sys.getenv(\"P195_VALUE\")", "```"))
  withr::local_envvar(P195_VALUE = "first")
  p195_knit_sessions(lib, dir)
  before <- p195_dir_state(dir)

  # the output changed (as a changed explain() plan would)
  withr::local_envvar(P195_VALUE = "second")
  err <- expect_error(p195_check_sessions(lib, dir), "p195")
  expect_match(conditionMessage(err), "second")
  expect_identical(p195_dir_state(dir), before)

  # a new warning fails the check too
  withr::local_envvar(P195_VALUE = "first")
  p195_write_orig(dir, c("```{r}", "warning(\"w195\")", "Sys.getenv(\"P195_VALUE\")", "```"))
  expect_error(p195_check_sessions(lib, dir), "w195")
})
