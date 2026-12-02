# Acceptance tests for #178, the built package: the source tarball has no src/
# and nothing to compile, it installs with every compiler disabled and no CUDA
# in sight, and the installed package loads without a binding (no GPU, and a
# native call says the binding is missing) or with the development binding
# named by CUPLYR_BINDING (pipelines run on the GPU). A binding whose
# registered routines differ from the installed manifest is refused, naming the
# routine that differs.
#
# The tarball is built once for the file (scripts/build-tarball.sh, as
# tools/check does) and installed once into a temporary library; nothing is
# installed anywhere else.

p178t_root <- function() {
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
  if (file.exists(file.path(root, "DESCRIPTION")) && dir.exists(file.path(root, "R")) &&
      file.exists(file.path(root, "scripts", "build-tarball.sh"))) {
    root
  } else {
    NULL
  }
}

p178t_skip_if_no_source <- function() {
  root <- p178t_root()
  skip_if(is.null(root), "package source tree not available in this test context")
  root
}

# Build and install state shared by the tests of this file.
p178t_state <- new.env(parent = emptyenv())
p178t_dir <- function() {
  if (is.null(p178t_state$dir)) {
    p178t_state$dir <- tempfile("p178t-")
    dir.create(p178t_state$dir)
    withr::defer(unlink(p178t_state$dir, recursive = TRUE), envir = testthat::teardown_env())
  }
  p178t_state$dir
}

p178t_r <- function() file.path(R.home("bin"), "R")

p178t_tarball <- function() {
  if (!is.null(p178t_state$tarball)) return(p178t_state$tarball)
  root <- p178t_skip_if_no_source()
  out <- file.path(p178t_dir(), "out")
  stage <- file.path(p178t_dir(), "stage")
  dir.create(out)
  dir.create(stage)
  log <- suppressWarnings(system2("bash", c(shQuote(file.path(root, "scripts", "build-tarball.sh")),
                                            "--out-dir", shQuote(out), "--stage-dir", shQuote(stage)),
                                  stdout = TRUE, stderr = TRUE))
  tarball <- list.files(out, pattern = "^cuplyr_.*\\.tar\\.gz$", full.names = TRUE)
  if (length(tarball) != 1L) {
    stop("the tarball build failed:\n", paste(utils::tail(log, 40), collapse = "\n"))
  }
  p178t_state$tarball <- tarball
  tarball
}

# Install the tarball into a temporary library with no compiler (every
# compiler variable is `false`), no CUDA or libcudf variables and no binding.
p178t_install <- function() {
  if (!is.null(p178t_state$lib)) return(p178t_state$lib)
  tarball <- p178t_tarball()
  lib <- file.path(p178t_dir(), "lib")
  dir.create(lib)
  makevars <- file.path(p178t_dir(), "Makevars-no-compiler")
  writeLines(paste0(c("CC", "CXX", "CXX11", "CXX14", "CXX17", "CXX20", "CXX23", "FC", "F77", "OBJC",
                      "OBJCXX"), "=false"), makevars)
  env <- c(R_MAKEVARS_USER = makevars, CUPLYR_BINDING = "", CUDA_HOME = "", CUDF_HOME = "",
           CUPLYR_WHEEL_PREFIX = "", CUDA_VISIBLE_DEVICES = "")
  log <- suppressWarnings(system2(
    p178t_r(), c("CMD", "INSTALL", "--no-docs", paste0("--library=", shQuote(lib)), shQuote(tarball)),
    stdout = TRUE, stderr = TRUE, env = paste0(names(env), "=", shQuote(env))
  ))
  p178t_state$install_log <- log
  p178t_state$install_status <- attr(log, "status") %||% 0L
  p178t_state$lib <- lib
  lib
}

p178t_read_manifest <- function(path) {
  m <- utils::read.delim(path, colClasses = "character", quote = "", comment.char = "")
  m$nargs <- as.integer(m$nargs)
  m
}

p178t_source_hash <- function(dir) {
  files <- list.files(dir, recursive = TRUE)
  files <- files[!grepl("\\.(o|so|d)$", files) & files != "src/Makevars"]
  files <- files[order(files, method = "radix")]
  sums <- unname(tools::sha256sum(file.path(dir, files)))
  txt <- paste0(sums, "  ", files, "\n", collapse = "")
  tmp <- tempfile("p178t-hash-")
  on.exit(unlink(tmp), add = TRUE)
  writeBin(charToRaw(txt), tmp)
  unname(tools::sha256sum(tmp))
}

p178t_dev_binding <- function() {
  b <- Sys.getenv("CUPLYR_BINDING")
  if (!nzchar(b)) {
    root <- p178t_root()
    if (!is.null(root)) b <- file.path(root, "inst", "binding", "cuplyr.so")
  }
  skip_if(!nzchar(b) || !file.exists(b), "no built binding (run tools/build)")
  normalizePath(b)
}

# In a fresh session: the installed package from `lib`, then the state below.
p178t_probe <- function(lib) {
  suppressPackageStartupMessages(library(cuplyr, lib.loc = lib))
  ns <- asNamespace("cuplyr")
  err <- tryCatch({
    ns$cuplyr_build_versions()
    list(message = NA_character_, class = character())
  }, error = function(e) list(message = conditionMessage(e), class = class(e)))
  dlls <- unclass(getLoadedDLLs())
  dlls <- dlls[names(dlls) == "cuplyr"]
  list(pkg = normalizePath(find.package("cuplyr")),
       gpu = has_gpu(),
       dlls = unname(vapply(dlls, function(d) unclass(d)[["path"]], "")),
       err = err$message,
       err_class = err$class)
}

test_that("the source tarball has no src/, nothing to compile, and ships the binding sources", {
  tarball <- p178t_tarball()
  files <- utils::untar(tarball, list = TRUE)
  files <- sub("/$", "", files)

  expect_false(any(grepl("^cuplyr/src(/|$)", files)), label = "a src/ directory in the tarball")
  expect_false(any(files %in% c("cuplyr/configure", "cuplyr/cleanup")),
               label = "a top-level configure or cleanup script")
  expect_identical(grep("\\.(o|so|dll)$", files, value = TRUE), character())
  expect_false("cuplyr/inst/binding/src/Makevars" %in% files, label = "a generated Makevars")
  for (f in c("cuplyr/inst/binding/configure", "cuplyr/inst/binding/Makefile",
              "cuplyr/inst/binding/src/RcppExports.cpp", "cuplyr/inst/binding/src/Makevars.in",
              "cuplyr/inst/native-symbols.tsv", "cuplyr/inst/binding-source.sha256",
              "cuplyr/R/native.R")) {
    expect_true(f %in% files, label = paste(f, "is in the tarball"))
  }
  expect_false("cuplyr/R/RcppExports.R" %in% files, label = "R/RcppExports.R in the tarball")

  ex <- file.path(p178t_dir(), "extract")
  dir.create(ex, showWarnings = FALSE)
  utils::untar(tarball, files = c("cuplyr/DESCRIPTION", "cuplyr/NAMESPACE"), exdir = ex)
  desc <- read.dcf(file.path(ex, "cuplyr", "DESCRIPTION"))
  expect_identical(unname(desc[1, "NeedsCompilation"]), "no")
  expect_true("OS_type" %in% colnames(desc))
  if ("OS_type" %in% colnames(desc)) expect_identical(unname(desc[1, "OS_type"]), "unix")
  expect_false("LinkingTo" %in% colnames(desc), label = "a LinkingTo field")
  ns <- readLines(file.path(ex, "cuplyr", "NAMESPACE"), warn = FALSE)
  expect_false(any(grepl("^\\s*useDynLib", ns)), label = "useDynLib() in NAMESPACE")
})

test_that("the tarball installs with every compiler disabled and no CUDA, compiling nothing", {
  lib <- p178t_install()
  log <- p178t_state$install_log
  expect_identical(as.integer(p178t_state$install_status), 0L,
                   info = paste(utils::tail(log, 40), collapse = "\n"))
  expect_false(any(grepl("^\\*\\* libs", log)), label = "an '** libs' step in the install log")
  pkg <- file.path(lib, "cuplyr")
  expect_false(dir.exists(file.path(pkg, "libs")), label = "a libs/ directory in the installed package")
  expect_true(file.exists(file.path(pkg, "native-symbols.tsv")))
  expect_true(file.exists(file.path(pkg, "binding", "src", "RcppExports.cpp")))
  expect_false(file.exists(file.path(pkg, "binding", "cuplyr.so")),
               label = "a binding shipped inside the source package")
})

test_that("the installed binding sources hash to the recorded value", {
  skip_if_not(exists("sha256sum", envir = asNamespace("tools"), inherits = FALSE),
              "tools::sha256sum() needs R >= 4.5")
  lib <- p178t_install()
  skip_if(p178t_state$install_status != 0L, "the install failed (see the install test)")
  pkg <- file.path(lib, "cuplyr")
  recorded <- trimws(readLines(file.path(pkg, "binding-source.sha256"), n = 1L, warn = FALSE))
  expect_identical(p178t_source_hash(file.path(pkg, "binding")), recorded)
})

test_that("without a binding the installed package loads, has no GPU, and native calls say why", {
  lib <- p178t_install()
  skip_if(p178t_state$install_status != 0L, "the install failed (see the install test)")
  # an empty cache of its own: a managed runtime in the user's cache, or in the
  # one tools/runtime-check names, would be a binding this child can find
  cache <- withr::local_tempdir("p178t-cache-")
  res <- gpu_child_r(p178t_probe, args = list(lib = lib),
                     env = c(CUPLYR_BINDING = "", CUPLYR_CACHE_DIR = cache))

  expect_identical(res$pkg, normalizePath(file.path(lib, "cuplyr")))
  expect_false(res$gpu)
  expect_identical(res$dlls, character())
  # the error says why there is no GPU: no binding found, or (when the tree's lock
  # has a row for this R, as a release's does) the runtime is not installed and
  # cuplyr_install() fetches it
  expect_match(res$err, "binding|cuplyr_install\\(\\)", ignore.case = TRUE)
  # and it is the loader's own error, whichever of the two messages it carries
  expect_true("cuplyr_binding_error" %in% res$err_class,
              label = paste("the error's class is", paste(res$err_class, collapse = "/")))
})

test_that("with CUPLYR_BINDING the installed package runs pipelines on the development binding", {
  skip_if_no_gpu()
  lib <- p178t_install()
  skip_if(p178t_state$install_status != 0L, "the install failed (see the install test)")
  dev <- p178t_dev_binding()

  res <- gpu_child_r(function(lib, probe) {
    state <- probe(lib)
    suppressPackageStartupMessages(library(dplyr))
    out <- tbl_gpu(mtcars) |>
      filter(mpg > 20) |>
      group_by(cyl) |>
      summarise(n = n(), m = mean(mpg)) |>
      arrange(cyl) |>
      collect()
    c(state, list(out = tibble::as_tibble(out)))
  }, args = list(lib = lib, probe = p178t_probe), env = c(CUPLYR_BINDING = dev))

  expect_identical(res$pkg, normalizePath(file.path(lib, "cuplyr")))
  expect_true(res$gpu)
  expect_identical(normalizePath(res$dlls), dev)
  expect_identical(res$err, NA_character_)
  want <- mtcars |>
    dplyr::filter(mpg > 20) |>
    dplyr::group_by(cyl) |>
    dplyr::summarise(n = dplyr::n(), m = mean(mpg)) |>
    dplyr::arrange(cyl) |>
    tibble::as_tibble()
  expect_equal(res$out, want)
})

test_that("a binding whose routines differ from the installed manifest is refused, naming the routine", {
  lib <- p178t_install()
  skip_if(p178t_state$install_status != 0L, "the install failed (see the install test)")
  dev <- p178t_dev_binding()
  path <- file.path(lib, "cuplyr", "native-symbols.tsv")
  original <- readLines(path, warn = FALSE)
  withr::defer(writeLines(original, path))
  m <- p178t_read_manifest(path)

  # A routine the manifest expects and the binding doesn't register.
  writeLines(c(original, "_cuplyr_no_such_routine\t0"), path)
  res <- gpu_child_r(p178t_probe, args = list(lib = lib), env = c(CUPLYR_BINDING = dev))
  expect_false(res$gpu)
  expect_match(res$err, "_cuplyr_no_such_routine", fixed = TRUE)

  # A routine whose arity differs.
  changed <- m
  changed$nargs[1] <- changed$nargs[1] + 1L
  writeLines(c("symbol\tnargs", paste0(changed$symbol, "\t", changed$nargs)), path)
  res <- gpu_child_r(p178t_probe, args = list(lib = lib), env = c(CUPLYR_BINDING = dev))
  expect_false(res$gpu)
  expect_match(res$err, m$symbol[1], fixed = TRUE)
})
