# cuplyr_knit_vignette() (tools/vignettes-lib.R) knits a vignette in the calling
# process, so it puts back what the vignette puts on the search path, packages,
# attach()ed data and environments, and says so when it can't.

r263_load_knit_lib <- function() {
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = TRUE)
  lib_file <- file.path(root, "tools", "vignettes-lib.R")
  testthat::skip_if_not(file.exists(lib_file), "needs the source tree")
  lib <- new.env(parent = globalenv())
  sys.source(lib_file, envir = lib)
  lib
}

# Knits a vignette whose one chunk is `code`, which attaches `name`. TRUE if the
# search path is as before (`name` is detached afterwards in any case).
r263_knit <- function(lib, code, name) {
  dir <- withr::local_tempdir("r263-")
  src <- file.path(dir, "r263.Rmd.orig")
  writeLines(c("---", "title: \"r263\"", "---", "", "```{r}", code, "```"), src)
  withr::defer(if (name %in% search()) base::detach(name, character.only = TRUE))
  before <- search()
  lib$cuplyr_knit_vignette(src, file.path(dir, "r263.Rmd"))
  expect_true(file.exists(file.path(dir, "r263.Rmd")))
  identical(search(), before)
}

test_that("packages a vignette attaches don't outlive its knit", {
  skip_if_no_gpu()
  skip_if("package:tools" %in% search(), "tools is attached already")
  expect_true(r263_knit(r263_load_knit_lib(), "library(tools)", "package:tools"))
})

test_that("an attach()ed data frame doesn't outlive the knit", {
  skip_if_no_gpu()
  code <- "attach(list(r263_value = 1), name = \"r263_attached\")"
  expect_true(r263_knit(r263_load_knit_lib(), code, "r263_attached"))
})

test_that("a detach that fails is a warning", {
  skip_if_no_gpu()
  lib <- r263_load_knit_lib()
  # the knit's own detach() fails here (it looks the function up in `lib`)
  lib$detach <- function(...) stop("boom")
  expect_warning(
    r263_knit(lib, "attach(list(a = 1), name = \"r263_one\")", "r263_one"),
    "could not detach `r263_one` after the knit: boom"
  )
})
