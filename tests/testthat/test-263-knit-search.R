# #263: cuplyr_knit_vignette() (tools/vignettes-lib.R) puts back what a vignette
# puts on the search path, attach()ed data and environments included, and says
# so when it can't.

r263_load_knit_lib <- function() {
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = TRUE)
  lib_file <- file.path(root, "tools", "vignettes-lib.R")
  testthat::skip_if_not(file.exists(lib_file), "needs the source tree")
  lib <- new.env(parent = globalenv())
  sys.source(lib_file, envir = lib)
  lib
}

test_that("an attach()ed data frame doesn't outlive the knit", {
  skip_if_no_gpu()
  lib <- r263_load_knit_lib()
  dir <- withr::local_tempdir("r263-")
  src <- file.path(dir, "r263.Rmd.orig")
  writeLines(c("---", "title: \"r263\"", "---", "", "```{r}",
               "attach(list(r263_value = 1), name = \"r263_attached\")",
               "```"), src)
  withr::defer(if ("r263_attached" %in% search()) detach("r263_attached", character.only = TRUE))
  before <- search()
  lib$cuplyr_knit_vignette(src, file.path(dir, "r263.Rmd"))
  expect_identical(search(), before)
})

test_that("a detach that fails is a warning", {
  skip_if_no_gpu()
  lib <- r263_load_knit_lib()
  # the knit's own detach() fails here (it looks the function up in `lib`)
  lib$detach <- function(...) stop("boom")
  dir <- withr::local_tempdir("r263-")
  src <- file.path(dir, "r263.Rmd.orig")
  writeLines(c("---", "title: \"r263\"", "---", "", "```{r}",
               "attach(list(a = 1), name = \"r263_one\")",
               "```"), src)
  withr::defer(if ("r263_one" %in% search()) base::detach("r263_one", character.only = TRUE))
  expect_warning(
    lib$cuplyr_knit_vignette(src, file.path(dir, "r263.Rmd")),
    "could not detach `r263_one` after the knit: boom"
  )
})
