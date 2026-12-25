# A vignette knit session (tools/vignettes-lib.R, .cuplyr_run_knit_sessions())
# finds a runtime that is reachable only through CUPLYR_CACHE_DIR (#341).
#
# The release check (tools/runtime-check) installs the runtime into a fresh
# cache named by CUPLYR_CACHE_DIR and runs the suite with CUPLYR_BINDING unset.
# A knit session that drops CUPLYR_CACHE_DIR looks in the default cache, finds
# nothing and has no GPU. The merge gate runs with CUPLYR_BINDING set, which the
# session keeps, so these tests make a session whose binding is in a cache
# only:
#
# - in a run on the managed runtime (the release check), the cache it runs from;
# - otherwise, a copy of the package without its built binding, and a temporary
#   cache holding a source build (source-builds-v1/) that is the binding this
#   process loaded.
#
# Either way CUPLYR_BINDING is unset and the default cache (R_USER_CACHE_DIR) is
# an empty directory, so the session finds the binding only if it keeps
# CUPLYR_CACHE_DIR.

p341_root <- function() {
  normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
}

p341_skip_if_no_source_tree <- function() {
  root <- p341_root()
  skip_if_not(
    file.exists(file.path(root, "DESCRIPTION")) &&
      dir.exists(file.path(root, "R")) &&
      file.exists(file.path(root, "tools", "vignettes-lib.R")),
    "source tree not available in this test context"
  )
}

# A copy of the package in `dir` that loads with pkgload::load_all() but has no
# binding of its own: DESCRIPTION, NAMESPACE, R/, the files of inst/ the loader
# reads (not inst/binding/) and tools/vignettes-lib.R.
p341_package_copy <- function(dir) {
  root <- p341_root()
  pkg <- file.path(dir, "pkg")
  dir.create(file.path(pkg, "inst"), recursive = TRUE)
  dir.create(file.path(pkg, "tools"))
  stopifnot(
    all(file.copy(file.path(root, c("DESCRIPTION", "NAMESPACE")), pkg)),
    file.copy(file.path(root, "R"), pkg, recursive = TRUE),
    file.copy(file.path(root, "inst", "runtime"), file.path(pkg, "inst"), recursive = TRUE),
    all(file.copy(file.path(root, "inst", c("native-symbols.tsv", "binding-source.sha256")),
                  file.path(pkg, "inst"))),
    file.copy(file.path(root, "tools", "vignettes-lib.R"), file.path(pkg, "tools"))
  )
  pkg
}

# A cache in `dir` whose one binding is a complete source build of this
# package's binding sources, for this platform and R: the binding this process
# loaded, copied.
p341_source_build_cache <- function(dir, so) {
  hash <- cuplyr_source_hash()
  skip_if(is.na(hash), "no binding-source.sha256 in this test context")
  cache <- file.path(dir, "cache")
  build <- cuplyr_source_build_dir(cache, cuplyr_platform_id(), cuplyr_r_minor(), hash)
  dir.create(file.path(build, "lib"), recursive = TRUE)
  stopifnot(file.copy(so, file.path(build, "lib", "cuplyr.so")))
  writeLines(c(paste0("Prefix: ", dirname(so)), paste0("Hash: ", hash)),
             file.path(build, "build.dcf"))
  writeLines("complete", file.path(build, "COMPLETE"))
  cache
}

# Where a knit session can find a binding only through CUPLYR_CACHE_DIR:
# list(pkg, cache, source, root), `source` being the binding_source the session
# should report and `root` this source tree. For the calling test, unsets
# CUPLYR_BINDING, sets CUPLYR_CACHE_DIR to `cache` and points R_USER_CACHE_DIR
# at an empty directory.
p341_cache_only <- function(env = parent.frame()) {
  p341_skip_if_no_source_tree()
  skip_if_no_gpu()
  info <- cuplyr_backend_info()
  so <- info$loaded_binding
  skip_if(is.na(so) || !file.exists(so), "no loaded binding to put in a cache")
  base <- withr::local_tempdir("p341-", .local_envir = env)
  user <- file.path(base, "user-cache")
  dir.create(user)
  if (identical(info$binding_source, "managed")) {
    # the release check: the package has no binding of its own, and its runtime
    # is in the cache it runs from
    out <- list(pkg = p341_root(), cache = info$cache_dir, source = "managed")
  } else {
    out <- list(pkg = p341_package_copy(base), cache = p341_source_build_cache(base, so),
                source = "source")
  }
  withr::local_envvar(CUPLYR_BINDING = NA, CUPLYR_CACHE_DIR = out$cache,
                      R_USER_CACHE_DIR = user, .local_envir = env)
  out$root <- p341_root()
  out
}

# Knit one vignette whose single chunk is `code` in its own session (the way
# tools/vignettes-knit does), loading the package `x$pkg`, and return the line
# after each code line.
p341_knit <- function(code, x, env = parent.frame()) {
  dir <- withr::local_tempdir("p341-vig-", .local_envir = env)
  writeLines(c(
    "---", "title: \"p341\"", "---", "",
    "```{r, include = FALSE}",
    "knitr::opts_chunk$set(collapse = TRUE, comment = \"#>\")",
    "```", "",
    "```{r}", code, "```", ""
  ), file.path(dir, "p341.Rmd.orig"))
  lib <- new.env(parent = globalenv())
  sys.source(file.path(x$root, "tools", "vignettes-lib.R"), envir = lib)
  gpu_free_for_child()
  lib$cuplyr_knit_vignettes(dir = dir, pkg = x$pkg)
  lines <- readLines(file.path(dir, "p341.Rmd"))
  lines[match(code, lines) + 1L]
}

test_that("a knit session finds a binding that only CUPLYR_CACHE_DIR leads to", {
  x <- p341_cache_only()
  code <- c("cuplyr::has_gpu()",
            "cuplyr::cuplyr_backend_info()$binding_source",
            "nzchar(Sys.getenv('CUPLYR_BINDING'))")
  out <- p341_knit(code, x)
  expect_identical(out[[1]], "#> [1] TRUE")
  expect_identical(out[[2]], paste0("#> [1] \"", x$source, "\""))
  expect_identical(out[[3]], "#> [1] FALSE")
})

test_that("a knit session uses the caller's cache directory", {
  x <- p341_cache_only()
  code <- "cuplyr::cuplyr_backend_info()$cache_dir"
  out <- p341_knit(code, x)
  expect_identical(out, paste0("#> [1] \"", normalizePath(x$cache), "\""))
})

test_that("a relative CUPLYR_CACHE_DIR is taken against the caller's working directory", {
  # The knit runs in the vignette's directory, but the cache the caller named is
  # the one relative to where it was named.
  x <- p341_cache_only()
  cache <- normalizePath(x$cache)
  withr::local_dir(dirname(cache))
  withr::local_envvar(CUPLYR_CACHE_DIR = basename(cache))
  code <- c("cuplyr::has_gpu()", "cuplyr::cuplyr_backend_info()$cache_dir")
  out <- p341_knit(code, x)
  expect_identical(out[[1]], "#> [1] TRUE")
  expect_identical(out[[2]], paste0("#> [1] \"", cache, "\""))
})

test_that("without CUPLYR_CACHE_DIR the session looks in the default cache, not the caller's", {
  # The other half: the session finds the cache through the variable, not by
  # chance. With it unset and an empty default cache there is no binding, and
  # the knit fails for want of a GPU.
  x <- p341_cache_only()
  withr::local_envvar(CUPLYR_CACHE_DIR = NA)
  # (the session's log is part of the error)
  expect_error(p341_knit("cuplyr::has_gpu()", x), "has_gpu\\(\\) is FALSE")
})
