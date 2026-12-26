# The query-optimization article prints the plans the optimizer gives today
# (#368), and the help topics the vignettes point to exist.
#
# vignettes/query-optimization.Rmd ships precomputed: its explain() output is
# text in the file. A change to the optimizer changes those plans without
# touching the file, and the manual `tools/vignettes-knit --check` was the only
# thing that noticed. The first test runs that check on this one article, which
# only prints plans (no timings, a few seconds to knit), so a change that moves
# a step fails here: re-knit the article and check its prose against the new plan.

p368_root <- function() {
  normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
}

p368_skip_if_no_source_tree <- function() {
  root <- p368_root()
  skip_if_not(
    file.exists(file.path(root, "DESCRIPTION")) &&
      file.exists(file.path(root, "vignettes", "query-optimization.Rmd.orig")) &&
      file.exists(file.path(root, "tools", "vignettes-lib.R")) &&
      dir.exists(file.path(root, "man")),
    "source tree not available in this test context"
  )
}

p368_lib <- function() {
  env <- new.env(parent = globalenv())
  sys.source(file.path(p368_root(), "tools", "vignettes-lib.R"), envir = env)
  env
}

test_that("the shipped query-optimization article matches a fresh knit", {
  skip_if_no_gpu()
  p368_skip_if_no_source_tree()
  # the shipped text is English R messages and UTF-8 tibble output
  skip_if_not(isTRUE(l10n_info()[["UTF-8"]]), "the shipped vignette is knitted in a UTF-8 locale")
  withr::local_envvar(LANGUAGE = "en")
  root <- p368_root()
  lib <- p368_lib()
  # the knit session is a GPU child: hand this process's cached memory back
  gpu_free_for_child()
  expect_no_error(lib$cuplyr_check_vignettes(
    dir = file.path(root, "vignettes"), names = "query-optimization", pkg = root
  ))
})

test_that("every `?topic` in the vignettes opens a cuplyr or base R help page", {
  p368_skip_if_no_source_tree()
  root <- p368_root()
  rd <- list.files(file.path(root, "man"), pattern = "\\.Rd$", full.names = TRUE)
  aliases <- unlist(lapply(rd, function(f) {
    lines <- readLines(f, warn = FALSE)
    sub("^\\\\alias\\{(.*)\\}$", "\\1", grep("^\\\\alias\\{", lines, value = TRUE))
  }))
  base_pkgs <- c("base", "utils", "stats", "methods", "tools", "graphics", "grDevices")
  in_base <- function(topic) length(utils::help((topic), package = (base_pkgs))) > 0L

  sources <- list.files(file.path(root, "vignettes"), pattern = "\\.Rmd\\.orig$", full.names = TRUE)
  for (src in sources) {
    text <- readLines(src, warn = FALSE)
    topics <- unique(sub("^`\\?(.*)`$", "\\1",
                         unlist(regmatches(text, gregexpr("`\\?[A-Za-z0-9_.]+`", text)))))
    for (topic in topics) {
      # `?compute` would open dplyr's generic, not cuplyr's method
      expect_true(topic %in% aliases || in_base(topic),
                  label = paste0(basename(src), ": `?", topic, "` names a help page"))
    }
  }
})
