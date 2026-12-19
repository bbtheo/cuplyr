# #358/#359: the compiled-headers check of inst/COPYRIGHTS runs in the release
# build (tools/binding/ci-build compile, then check-headers) instead of being a
# block of commands in .github/RELEASING.md, and the loader keeps one reading of
# the mapped files and one refusal across a namespace reload.
#
#   - ci-build check-headers fails closed: it passes only when every .cpp has a
#     non-empty, readable .d file (written by the compile phase with -MD) and
#     none lists a thrust/detail/complex/ or cudf/hashing/ header;
#   - the compile phase turns -MD on through the user Makevars R reads, whether
#     or not R has a C++20 compiler of its own recorded, and runs the make that
#     MAKE names (here a stand-in that builds nothing);
#   - the workflow runs the check right after compiling and before packing;
#   - the maps of the process are parsed once (cuplyr_mapped_files()) for the
#     libcudf and libcudart checks;
#   - a libcudart the binding's own load pulled in stays refused when the
#     namespace is loaded again in the same process, and a copy that another
#     package maps after cuplyr loaded cleanly is no refusal;
#   - the Rcpp pin and check-rows messages, and the RELEASING.md text about them.
#
# No GPU, no network; source checkout only for the tools/ and .github/ tests.
# Everything is written under temporary directories.

p358h_root <- function() {
  root <- testthat::test_path("..", "..")
  if (!file.exists(file.path(root, "DESCRIPTION")) ||
      !dir.exists(file.path(root, ".github")) ||
      !dir.exists(file.path(root, "tools", "binding"))) {
    testthat::skip("not in a source checkout; .github/ and tools/ are not shipped")
  }
  normalizePath(root)
}

p358h_skip_unless <- function(tools) {
  skip_if_not(identical(Sys.info()[["sysname"]], "Linux"), "Linux only")
  for (tool in tools) skip_if(!nzchar(Sys.which(tool)), paste(tool, "not available"))
}

p358h_text <- function(...) paste(readLines(file.path(p358h_root(), ...), warn = FALSE), collapse = "\n")

# Run a bash command line: list(status, stdout, stderr).
p358h_sh <- function(cmd, env = character()) {
  out <- tempfile("p358h-out-")
  err <- tempfile("p358h-err-")
  full <- paste(c("unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE;", "umask 022;", env, cmd), collapse = " ")
  status <- suppressWarnings(system2("bash", c("-c", shQuote(full)), stdout = out, stderr = err))
  list(status = as.integer(status),
       stdout = paste(readLines(out, warn = FALSE), collapse = "\n"),
       stderr = paste(readLines(err, warn = FALSE), collapse = "\n"))
}

# `tools/binding/<name> args` with the R running these tests first on the PATH
# (ci-build asks R for its version).
p358h_run <- function(name, args = character(), env = character(), path = character()) {
  rscript <- file.path(R.home("bin"), "Rscript")
  skip_if_not(file.exists(rscript), "no Rscript beside this R")
  script <- file.path(p358h_root(), "tools", "binding", name)
  p358h_sh(paste("exec bash", shQuote(script), paste(vapply(args, shQuote, ""), collapse = " ")),
           env = c(paste0("PATH=", shQuote(paste(c(path, R.home("bin"), Sys.getenv("PATH")), collapse = ":"))),
                   env))
}

# --- ci-build check-headers ---------------------------------------------------------------------

# A directory of sources and dependency files: `deps` is a named list, the names
# the sources (without .cpp) and the values their .d text (NULL: no .d file).
# What the compiler writes with -MD: "<object>: <source> <header> ... \" lines.
p358h_dep_text <- function(source, headers) {
  c(paste0(source, ".o: ", source, ".cpp \\"),
    paste0("  ", headers, c(rep(" \\", length(headers) - 1L), "")),
    "")
}

p358h_ok_headers <- c("/usr/include/c++/14/vector", "/opt/deps/include/cudf/column/column.hpp",
                      "/opt/deps/include/cudf/hashing.hpp", "/opt/deps/include/thrust/complex.h",
                      "/opt/deps/include/rmm/device_buffer.hpp")

p358h_src_dir <- function(deps, env = parent.frame()) {
  dir <- withr::local_tempdir("p358h-src-", .local_envir = env)
  for (name in names(deps)) {
    writeLines("// source", file.path(dir, paste0(name, ".cpp")))
    if (!is.null(deps[[name]])) writeLines(deps[[name]], file.path(dir, paste0(name, ".d")))
  }
  dir
}

p358h_check_headers <- function(dir) {
  p358h_skip_unless(c("bash", "sed", "grep"))
  p358h_run("ci-build", "check-headers", env = paste0("BINDING_SRC=", shQuote(dir)))
}

test_that("check-headers passes when every source has a header list without the two licensed sets", {
  dir <- p358h_src_dir(list(
    a = p358h_dep_text("a", p358h_ok_headers),
    b = p358h_dep_text("b", p358h_ok_headers[1:2])
  ))
  res <- p358h_check_headers(dir)
  expect_identical(res$status, 0L, info = paste(res$stdout, res$stderr))
  # public headers beside the forbidden directories (cudf/hashing.hpp, thrust/complex.h) are no hit,
  # and the count of checked sources is printed
  expect_match(res$stdout, "2 sources", fixed = TRUE)
})

test_that("check-headers fails on a thrust/detail/complex header and names the source and the header", {
  hit <- "/opt/deps/include/thrust/detail/complex/catrig.h"
  dir <- p358h_src_dir(list(
    clean = p358h_dep_text("clean", p358h_ok_headers),
    uses_complex = p358h_dep_text("uses_complex", c(p358h_ok_headers, hit))
  ))
  res <- p358h_check_headers(dir)
  expect_false(res$status == 0L)
  expect_match(res$stderr, "uses_complex.cpp", fixed = TRUE)
  expect_match(res$stderr, hit, fixed = TRUE)
  expect_false(grepl("clean.cpp", res$stderr, fixed = TRUE))
  expect_match(res$stderr, "inst/COPYRIGHTS", fixed = TRUE)
  expect_false(grepl("sources read no", res$stdout, fixed = TRUE))
})

test_that("check-headers fails on a cudf/hashing header and names the source and the header", {
  hit <- "/opt/deps/include/cudf/hashing/detail/xxhash_64.cuh"
  dir <- p358h_src_dir(list(
    hashes = p358h_dep_text("hashes", c(hit, p358h_ok_headers))
  ))
  res <- p358h_check_headers(dir)
  expect_false(res$status == 0L)
  expect_match(res$stderr, "hashes.cpp", fixed = TRUE)
  expect_match(res$stderr, hit, fixed = TRUE)
  expect_match(res$stderr, "inst/COPYRIGHTS", fixed = TRUE)
})

test_that("check-headers reports a hit on the last line of a list, with no trailing newline", {
  hit <- "/opt/deps/include/cudf/hashing/detail/hash_functions.cuh"
  dir <- p358h_src_dir(list(a = NULL))
  writeChar(paste0("a.o: a.cpp /usr/include/c++/14/vector \\\n ", hit), file.path(dir, "a.d"), eos = NULL)
  res <- p358h_check_headers(dir)
  expect_false(res$status == 0L)
  expect_match(res$stderr, hit, fixed = TRUE)
})

test_that("check-headers fails closed: no .d file, a missing or empty one, no source, no directory", {
  # an empty directory: nothing was checked
  res <- p358h_check_headers(withr::local_tempdir("p358h-empty-"))
  expect_false(res$status == 0L)
  expect_match(res$stderr, "not checked", ignore.case = TRUE)
  expect_false(grepl("sources read no", res$stdout, fixed = TRUE))

  # sources and no dependency files at all (a build without -MD)
  dir <- p358h_src_dir(list(a = NULL, b = NULL))
  res <- p358h_check_headers(dir)
  expect_false(res$status == 0L)
  expect_match(res$stderr, "not checked", ignore.case = TRUE)

  # fewer .d files than sources: the one without a list is named
  dir <- p358h_src_dir(list(a = p358h_dep_text("a", p358h_ok_headers), lonely = NULL))
  res <- p358h_check_headers(dir)
  expect_false(res$status == 0L)
  expect_match(res$stderr, "lonely.d", fixed = TRUE)
  expect_match(res$stderr, "not checked", ignore.case = TRUE)

  # an empty list is no list
  dir <- p358h_src_dir(list(a = p358h_dep_text("a", p358h_ok_headers), b = character()))
  res <- p358h_check_headers(dir)
  expect_false(res$status == 0L)
  expect_match(res$stderr, "b.d", fixed = TRUE)

  # lists and no source
  dir <- withr::local_tempdir("p358h-nosrc-")
  writeLines(p358h_dep_text("a", p358h_ok_headers), file.path(dir, "a.d"))
  res <- p358h_check_headers(dir)
  expect_false(res$status == 0L)
  expect_match(res$stderr, "not checked", ignore.case = TRUE)

  # a directory that does not exist
  res <- p358h_check_headers(file.path(withr::local_tempdir("p358h-"), "nope"))
  expect_false(res$status == 0L)
  expect_match(res$stderr, "nope", fixed = TRUE)
})

test_that("check-headers fails as not checked on a header list it cannot read", {
  skip_if(identical(unname(Sys.info()[["effective_user"]]), "root"), "root reads any file")
  dir <- p358h_src_dir(list(a = p358h_dep_text("a", p358h_ok_headers),
                            locked = p358h_dep_text("locked", p358h_ok_headers)))
  Sys.chmod(file.path(dir, "locked.d"), "000")
  withr::defer(Sys.chmod(file.path(dir, "locked.d"), "644"))
  skip_if(file.access(file.path(dir, "locked.d"), 4L) == 0L, "the file is still readable")
  res <- p358h_check_headers(dir)
  expect_false(res$status == 0L)
  expect_match(res$stderr, "locked.d", fixed = TRUE)
  expect_match(res$stderr, "not checked", ignore.case = TRUE)
  expect_false(grepl("sources read no", res$stdout, fixed = TRUE))
})

test_that("ci-build knows the check-headers phase and lists it in its usage", {
  txt <- p358h_text("tools", "binding", "ci-build")
  expect_match(txt, "check-headers", fixed = TRUE)
  p358h_skip_unless(c("bash"))
  res <- p358h_run("ci-build", "no-such-phase")
  expect_false(res$status == 0L)
  expect_match(res$stderr, "check-headers", fixed = TRUE)
})

# --- the compile phase writes the dependency files -----------------------------------------------

# Run the compile phase with stand-ins: `make` (named by MAKE, not on the PATH)
# records the R_MAKEVARS_USER it was given and builds nothing; `R`, first on the
# PATH, answers `R CMD config CXX20` with `cxx20` ("" = this R records no C++20
# compiler). Another `make` first on the PATH stands for the make of a
# gcc-toolset the phase puts in front of the PATH: it builds nothing either and
# only records that it ran. Returns the result, the user Makevars it made, what
# the stand-in make was given, and whether the other make ran.
p358h_compile <- function(cxx20, env = parent.frame()) {
  p358h_skip_unless(c("bash", "sed", "g++"))
  dir <- withr::local_tempdir("p358h-compile-", .local_envir = env)
  bin <- file.path(dir, "bin")
  stub <- file.path(dir, "stub")
  out <- file.path(dir, "out")
  dir.create(bin)
  dir.create(stub)
  writeLines(c("#!/bin/sh", sprintf("echo %s", shQuote(cxx20))), file.path(bin, "R"))
  writeLines(c("#!/bin/sh", sprintf("touch %s", shQuote(file.path(dir, "path-make.ran"))), "exit 1"),
             file.path(bin, "make"))
  writeLines(c("#!/bin/sh",
               sprintf("echo \"R_MAKEVARS_USER=$R_MAKEVARS_USER\" > %s", shQuote(file.path(dir, "make.env"))),
               "exit 0"),
             file.path(stub, "make"))
  Sys.chmod(c(file.path(bin, c("R", "make")), file.path(stub, "make")), "755")
  res <- p358h_run("ci-build", "compile", path = bin,
                   env = c(paste0("OUT=", shQuote(out)), paste0("DEPS=", shQuote(file.path(dir, "deps"))),
                           paste0("MAKE=", shQuote(file.path(stub, "make")))))
  list(res = res, makevars = file.path(out, "Makevars.user"),
       made_with = if (file.exists(file.path(dir, "make.env"))) readLines(file.path(dir, "make.env")) else NA_character_,
       path_make_ran = file.exists(file.path(dir, "path-make.ran")))
}

test_that("the compile phase runs the make MAKE names, not a make earlier on the PATH", {
  got <- p358h_compile("g++ -std=gnu++20")
  expect_false(got$path_make_ran)
  expect_false(is.na(got$made_with[[1L]]))
  expect_match(p358h_text("tools", "binding", "ci-build"), "MAKE", fixed = TRUE)
})

test_that("the compile phase adds -MD to C++20 compiles whether or not R records a C++20 compiler", {
  for (cxx20 in c("g++ -std=gnu++20", "")) {
    got <- p358h_compile(cxx20)
    label <- if (nzchar(cxx20)) "R with a C++20 compiler" else "R without one"
    # the stand-in make ran (the phase's last command, `ls` of the binding, may fail: nothing was built)
    expect_false(is.na(got$made_with[[1L]]), label = paste("make ran,", label))
    expect_true(file.exists(got$makevars), label = paste("user Makevars,", label))
    lines <- readLines(got$makevars)
    expect_true("CXX20FLAGS += -MD" %in% lines, label = paste("-MD appended,", label))
    # make was given exactly that file
    expect_identical(got$made_with[[1L]], paste0("R_MAKEVARS_USER=", got$makevars), label = label)
    # the flag is appended after any CXX20FLAGS the file sets itself
    flags <- grep("^CXX20FLAGS", lines)
    expect_identical(lines[[max(flags)]], "CXX20FLAGS += -MD", label = label)
  }
})

test_that("a user Makevars with -MD makes R CMD SHLIB write the .d file that check-headers then reads", {
  p358h_skip_unless(c("bash", "sed", "grep", "g++"))
  got <- p358h_compile("")
  skip_if(!file.exists(got$makevars), "the compile phase did not write its user Makevars")
  src <- withr::local_tempdir("p358h-shlib-")
  writeLines("CXX_STD = CXX20", file.path(src, "Makevars"))
  writeLines(c("#include <vector>", "int p358h_size() { std::vector<int> v(3); return (int) v.size(); }"),
             file.path(src, "probe.cpp"))
  r <- file.path(R.home("bin"), "R")
  out <- withr::with_dir(src, suppressWarnings(
    system2(r, c("CMD", "SHLIB", "-o", "probe.so", "probe.cpp"), stdout = TRUE, stderr = TRUE,
            env = paste0("R_MAKEVARS_USER=", got$makevars))))
  skip_if(!file.exists(file.path(src, "probe.so")),
          paste("R CMD SHLIB could not build a C++20 probe here:", paste(utils::tail(out, 3L), collapse = " | ")))
  expect_true(file.exists(file.path(src, "probe.d")))
  expect_true(any(grepl("-MD", out, fixed = TRUE)), info = "the compile line carries -MD")
  expect_true(any(grepl("vector", readLines(file.path(src, "probe.d")), fixed = TRUE)))
  res <- p358h_check_headers(src)
  expect_identical(res$status, 0L, info = paste(res$stdout, res$stderr))
})

# --- the workflow ------------------------------------------------------------------------------------

test_that("the workflow checks the headers right after compiling and before packing", {
  skip_if_not_installed("yaml")
  wf <- yaml::read_yaml(file.path(p358h_root(), ".github", "workflows", "binding.yaml"))
  steps <- wf$jobs$build$steps
  runs <- vapply(steps, function(s) if (is.character(s$run)) s$run else "", "")
  at <- function(pattern) grep(pattern, runs, fixed = TRUE)
  install <- at("install-r-packages.R")
  rcpp <- at("tools/binding/ci-build check-rcpp")
  source <- at("tools/binding/ci-build check-source")
  compile <- at("tools/binding/ci-build compile")
  headers <- at("tools/binding/ci-build check-headers")
  pack <- at("tools/binding/ci-build pack")
  for (x in list(install, rcpp, source, compile, headers, pack)) expect_length(x, 1L)
  expect_true(install < rcpp && rcpp < source && source < compile)
  # nothing between the compile and the check, and the check before the pack
  expect_identical(headers, compile + 1L)
  expect_true(headers < pack)
  # a step of its own, named for what it does
  expect_match(steps[[headers]]$name, "headers", ignore.case = TRUE)
})

# --- RELEASING.md ----------------------------------------------------------------------------------

test_that("RELEASING.md leaves the header check to the build and says what to do when it stops", {
  txt <- p358h_text(".github", "RELEASING.md")
  flat <- gsub("[[:space:]]+", " ", txt)
  # the manual block is gone: no `make clean`, no -MD command line, no "it holds" verdict
  expect_false(grepl("clean all", txt, fixed = TRUE))
  expect_false(grepl("it holds", txt, fixed = TRUE))
  expect_false(grepl("R_MAKEVARS_USER=", txt, fixed = TRUE))
  expect_false(grepl("its last paragraph", flat, fixed = TRUE))
  # the step that checks it, and the fix
  expect_match(flat, "Check the headers the binding compiled", fixed = TRUE)
  expect_match(flat, "ci-build check-headers", fixed = TRUE)
  expect_match(flat, "thrust/detail/complex/", fixed = TRUE)
  expect_match(flat, "cudf/hashing/", fixed = TRUE)
  expect_match(flat, "inst/COPYRIGHTS", fixed = TRUE)
  expect_match(flat, "tools/binding/licenses/", fixed = TRUE)
})

test_that("RELEASING.md: after a failed checkout only the first diff compares what is checked out", {
  lines <- readLines(file.path(p358h_root(), ".github", "RELEASING.md"), warn = FALSE)
  at <- grep("^If it prints MERGE FAILED", lines)
  expect_length(at, 1L)
  end <- at + which(lines[-seq_len(at)] == "")[[1L]] - 1L
  para <- gsub("[[:space:]]+", " ", paste(lines[at:end], collapse = " "))
  expect_false(grepl("the diffs compare whatever is checked out", para, fixed = TRUE))
  expect_match(para, "the first diff compares whatever is checked out", fixed = TRUE)
  expect_match(para, "the second diff and the log compare commits", fixed = TRUE)
})

test_that("RELEASING.md: a pin failure prints the line to paste, and the matrix item lists the pin file", {
  flat <- gsub("[[:space:]]+", " ", p358h_text(".github", "RELEASING.md"))
  expect_match(flat, "ready to paste", fixed = TRUE)
  expect_false(grepl("Put those four lines", flat, fixed = TRUE))
  expect_false(grepl("also the `Rcpp-SHA256` of a `binding.dcf`", flat, fixed = TRUE))
  bullet <- regmatches(flat, regexpr("\\*\\*R versions\\*\\*:.*?\\*\\*R packages\\*\\*", flat, perl = TRUE))
  expect_length(bullet, 1L)
  expect_match(bullet, "tools/binding/rcpp.sha256", fixed = TRUE)
})

# --- ci-build check-rcpp: the line to paste, the dots of the minor --------------------------------

p358h_rcpp <- function(sums, pins, env = parent.frame()) {
  p358h_skip_unless(c("bash", "sed"))
  dir <- withr::local_tempdir("p358h-rcpp-", .local_envir = env)
  rpkgs <- file.path(dir, "rpkgs")
  dir.create(rpkgs)
  writeLines(sums, file.path(rpkgs, "SHA256SUMS"))
  pin_file <- file.path(dir, "rcpp.sha256")
  writeLines(pins, pin_file)
  p358h_run("ci-build", "check-rcpp",
            env = c(paste0("RPKGS=", shQuote(rpkgs)), paste0("RCPP_PINS=", shQuote(pin_file)),
                    paste0("OUT=", shQuote(dir))))
}

test_that("a pin failure prints the line to put in the pin file, for a moved hash and for a missing minor", {
  v <- getRversion()
  m <- paste(v$major, v$minor, sep = ".")
  h <- function(ch) strrep(ch, 64L)
  sums <- c(paste0(h("1"), "  cli_3.6.5.tar.gz"), paste0(h("2"), "  Rcpp_1.1.2.tar.gz"))
  line <- sprintf("%s  %s/Rcpp_1.1.2.tar.gz", h("2"), m)

  moved <- p358h_rcpp(sums, sprintf("%s  %s/Rcpp_1.1.2.tar.gz", h("4"), m))
  expect_false(moved$status == 0L)
  expect_match(moved$stderr, line, fixed = TRUE)

  missing <- p358h_rcpp(sums, sprintf("%s  9.9/Rcpp_1.1.2.tar.gz", h("2")))
  expect_false(missing$status == 0L)
  expect_match(missing$stderr, line, fixed = TRUE)
  # not the hint of a binding.dcf that does not exist after a failed pin
  expect_false(grepl("binding.dcf", moved$stderr, fixed = TRUE))
})

test_that("the dots of the R minor are literal when its pin line is looked up", {
  v <- getRversion()
  m <- paste(v$major, v$minor, sep = ".")
  other <- gsub(".", "x", m, fixed = TRUE)
  h <- function(ch) strrep(ch, 64L)
  sums <- paste0(h("2"), "  Rcpp_1.1.2.tar.gz")
  # "4x6" is not "4.6"
  res <- p358h_rcpp(sums, sprintf("%s  %s/Rcpp_1.1.2.tar.gz", h("2"), other))
  expect_false(res$status == 0L)
  expect_match(res$stderr, "has no line for R", fixed = TRUE)
})

# --- check-rows: --artifacts DIR itself unreadable -------------------------------------------------

test_that("check-rows says so when --artifacts DIR itself cannot be read", {
  p358h_skip_unless(c("bash", "sha256sum", "unzip"))
  probe <- tempfile("p358h-probe-")
  dir.create(probe)
  Sys.chmod(probe, "000")
  readable <- file.access(probe, 4L) == 0L
  Sys.chmod(probe, "755")
  unlink(probe, recursive = TRUE)
  skip_if(readable, "a directory with mode 000 is still readable here (running as root)")

  d <- withr::local_tempdir("p358h-art-")
  dir.create(file.path(d, "binding-r4.6"))
  Sys.chmod(d, "000")
  withr::defer(Sys.chmod(d, "755"))
  res <- p358h_run("check-rows", c("--minors", "4.6", "--source-sha256", strrep("a", 64L),
                                   "--runtime-id", strrep("b", 16L), "--artifacts", d))
  expect_identical(res$status, 1L)
  expect_match(res$stderr, "cannot read --artifacts", fixed = TRUE)
  expect_false(grepl("holds no", res$stderr, fixed = TRUE))
})

# --- one parser of the mapped files --------------------------------------------------------------------

p358h_maps <- function(lines, env = parent.frame()) {
  path <- withr::local_tempfile(pattern = "p358h-maps-", .local_envir = env)
  writeLines(lines, path)
  path
}

test_that("loaded_libcudf_path() reads through cuplyr_mapped_files(): first hit, NA when none, deleted files seen", {
  maps <- p358h_maps(c(
    "7f0000000000-7f0000001000 r-xp 00000000 103:02 99   /opt/other/libcudf.so.26 (deleted)",
    "7f0000002000-7f0000003000 r-xp 00000000 103:02 98   /opt/mine/lib/libcudf.so",
    "7f0000004000-7f0000005000 r-xp 00000000 103:02 97   /opt/mine/lib/libcudf_kafka.so"
  ))
  # the one parser strips " (deleted)", so a libcudf deleted from disk is seen as well
  expect_identical(loaded_libcudf_path(maps), "/opt/other/libcudf.so.26")
  expect_identical(loaded_libcudf_path(maps), cuplyr_mapped_files(maps)[[1L]])
  none <- p358h_maps("7f0000002000-7f0000003000 r-xp 00000000 103:02 98   /opt/mine/lib/libcudf_kafka.so")
  expect_identical(loaded_libcudf_path(none), NA_character_)
  expect_identical(loaded_libcudf_path(file.path(tempdir(), "p358h-no-such-maps")), NA_character_)
  # a list read by the caller is used as it is
  expect_identical(loaded_libcudf_path(mapped = c("/usr/lib/libc.so.6", "/opt/x/libcudf.so.26")),
                   "/opt/x/libcudf.so.26")
})

test_that("the loader's plan reads the mapped files once for the libcudf and the libcudart checks", {
  runtime <- withr::local_tempdir("p358h-runtime-")
  dir.create(file.path(runtime, "lib"))
  file.create(file.path(runtime, "lib", "libcudart.so.13"))
  res <- list(source = "managed", path = file.path(runtime, "cuplyr.so"), runtime = runtime, problem = NULL)
  reads <- 0L
  local_mocked_bindings(
    cuplyr_resolve_binding = function() res,
    cuplyr_loaded_dll = function(path) NULL,
    cuplyr_mapped_files = function(...) {
      reads <<- reads + 1L
      c("/usr/lib/libc.so.6", "/opt/other/libcudf.so.26", "/opt/venv/lib/libcudart.so.13")
    }
  )
  plan <- cuplyr_backend_plan()
  expect_identical(reads, 1L)
  # the libcudf check comes first and wins
  expect_identical(plan$problem$class, "cuplyr_error_backend_libcudf_conflict")
  reads <- 0L
  local_mocked_bindings(cuplyr_mapped_files = function(...) {
    reads <<- reads + 1L
    c("/usr/lib/libc.so.6", "/opt/venv/lib/libcudart.so.13")
  })
  plan <- cuplyr_backend_plan()
  expect_identical(reads, 1L)
  expect_identical(plan$problem$class, "cuplyr_error_backend_cudart_conflict")
})

# --- the libcudart check: file names read by bytes, and the advice after the load ----------------------

test_that("a mapped path that is not valid text neither warns nor produces a conflict that names NA", {
  m <- list(runtime = withr::local_tempdir("p358h-runtime-"))
  dir.create(file.path(m$runtime, "lib"))
  file.create(file.path(m$runtime, "lib", "libcudart.so.13"))
  res <- list(source = "managed", path = file.path(m$runtime, "x.so"), runtime = m$runtime)
  latin1 <- rawToChar(as.raw(c(0x6c, 0x69, 0x62, 0xe9)))   # "lib" and a lone latin-1 e-acute
  # an unmatched file with a non-UTF-8 name
  mapped <- c("/usr/lib/libc.so.6", paste0("/opt/venv/lib/", latin1, ".so.13"))
  expect_no_warning(got <- cuplyr_cudart_conflict(res, mapped = mapped))
  expect_null(got)
  # a match in a directory with a non-UTF-8 name is still found, and named
  other <- paste0("/opt/", latin1, "/lib/libcudart.so.13")
  expect_no_warning(got <- cuplyr_cudart_conflict(res, mapped = c(mapped, other)))
  expect_false(is.null(got))
  expect_false(grepl("(NA)", got, fixed = TRUE, useBytes = TRUE))
})

test_that("the message after the load gives its own advice, the one before the load keeps its own", {
  runtime <- withr::local_tempdir("p358h-runtime-")
  dir.create(file.path(runtime, "lib"))
  file.create(file.path(runtime, "lib", "libcudart.so.13"))
  res <- list(source = "managed", path = file.path(runtime, "x.so"), runtime = runtime)
  other <- "/opt/venv/lib/libcudart.so.13"
  before <- cuplyr_cudart_conflict(res, mapped = other)
  after <- cuplyr_cudart_conflict(res, mapped = other, after_load = TRUE)
  expect_match(before, other, fixed = TRUE)
  expect_match(after, other, fixed = TRUE)
  expect_match(before, "load cuplyr", fixed = TRUE)
  # cuplyr's own load pulled it in, so "load cuplyr first" is no advice
  expect_false(grepl("load cuplyr", after, fixed = TRUE))
  expect_false(grepl("has_gpu", after, fixed = TRUE))
  expect_match(after, "LD_LIBRARY_PATH", fixed = TRUE)
  expect_match(after, "LD_PRELOAD", fixed = TRUE)
  expect_match(after, "own load", fixed = TRUE)
})

# --- the refusal survives a namespace reload -----------------------------------------------------------

p358h_hex <- function(ch) strrep(ch, 64L)

p358h_minor <- function() {
  v <- getRversion()
  paste(v$major, v$minor, sep = ".")
}

# A lock directory with one runtime row and one binding row for this R and these
# binding sources (as the cudart acceptance tests make it).
p358h_lock <- function(env = parent.frame()) {
  dir <- withr::local_tempdir("p358h-lock-", .local_envir = env)
  writeLines(c("Schema: 1", "RAPIDS: 26.10.2", "CUDA: 13.3", "Minimum-Driver: 580.65.06",
               "Minimum-glibc: 2.28", "Platforms: linux-x86_64"),
             file.path(dir, "runtime.dcf"))
  rows <- data.frame(
    role = "runtime", component = "cudart", package = "nvidia-cuda-runtime", version = "13.3.29",
    filename = "nvidia_cuda_runtime-fake.whl", url = "file:///nonexistent/nvidia_cuda_runtime-fake.whl",
    size = "1000000", sha256 = p358h_hex("a"),
    members = paste0("nvidia/cu13/lib/libcudart.so.13=", p358h_hex("b")),
    stringsAsFactors = FALSE
  )
  utils::write.table(rows, file.path(dir, "linux-x86_64.tsv"), sep = "\t", quote = FALSE,
                     row.names = FALSE)
  brows <- data.frame(
    platform = "linux-x86_64", r_version = p358h_minor(),
    cuplyr_version = as.character(utils::packageVersion("cuplyr")),
    source_sha256 = cuplyr_source_hash(), runtime_id = p179_runtime_id(rows),
    filename = "cuplyr-binding.zip", url = "file:///nonexistent/cuplyr-binding.zip",
    size = "35000000", sha256 = p358h_hex("c"), members = paste0("cuplyr.so=", p358h_hex("d")),
    stringsAsFactors = FALSE
  )
  utils::write.table(brows, file.path(dir, "binding.tsv"), sep = "\t", quote = FALSE,
                     row.names = FALSE)
  dir
}

# What cuplyr_install() leaves under `cache`: the runtime's lib/ with a fake
# libcudart.so.13 and the binding `so` as lib/cuplyr.so.
p358h_install <- function(cache, lock_dir, so) {
  lock <- cuplyr_runtime_lock(lock_dir, "linux-x86_64")
  row <- cuplyr_binding_row(lock, p358h_minor())
  runtime <- cuplyr_runtime_dir(cache, lock)
  binding <- cuplyr_binding_dir(cache, lock, row, p358h_minor())
  dir.create(file.path(runtime, "lib"), recursive = TRUE)
  p179_cc(file.path(runtime, "lib", "libcudart.so.13"), "libcudart.so.13")
  writeLines("cuplyr runtime", file.path(runtime, "COMPLETE"))
  dir.create(file.path(binding, "lib"), recursive = TRUE)
  file.copy(so, file.path(binding, "lib", "cuplyr.so"))
  writeLines("cuplyr binding", file.path(binding, "COMPLETE"))
  invisible(list(runtime = runtime))
}

# A shared library named cuplyr.so that registers no routines: it loads, then the
# routine check refuses it (class corrupt).
p358h_plain_binding <- function(env = parent.frame()) {
  dir <- withr::local_tempdir("p358h-bin-", .local_envir = env)
  p179_cc(file.path(dir, "cuplyr.so"), "cuplyr.so", code = "int p358h_plain(void) { return 1; }")
}

p358h_foreign_cudart <- function(env = parent.frame()) {
  dir <- file.path(withr::local_tempdir("p358h-venv-", .local_envir = env), "nvidia", "cu13", "lib")
  dir.create(dir, recursive = TRUE)
  p179_cc(file.path(dir, "libcudart.so.13"), "libcudart.so.13",
          code = "int p358h_foreign_cudart(void) { return 13; }")
}

# Run `func(ctx)` in a fresh R process on this tree with the managed runtime of
# `lock` under `cache` the only source. ctx$load_ns() loads the package from
# the tree and returns its namespace, ctx$unload() unloads it (the DLL of the
# binding stays, as it does in a session), ctx$mocks(code) runs `code` with the
# lock and the package-binding seams replaced, ctx$catch(expr) gives NULL or
# list(class, message), ctx$dlls() the paths of the loaded DLLs named cuplyr.
p358h_child <- function(func, cache, lock, args = list()) {
  root <- p358h_root()
  skip_if_not_installed("pkgload")
  wrapper <- function(root, lock, func, args) {
    ctx <- list(
      load_ns = function() {
        suppressMessages(pkgload::load_all(root, quiet = TRUE, compile = FALSE, attach = FALSE,
                                           export_all = TRUE, helpers = FALSE,
                                           attach_testthat = FALSE))
        asNamespace("cuplyr")
      },
      unload = function() suppressMessages(pkgload::unload("cuplyr", quiet = TRUE)),
      mocks = function(code) {
        testthat::with_mocked_bindings(
          code,
          cuplyr_runtime_lock_dir = function() lock,
          cuplyr_package_binding_path = function() "",
          .package = "cuplyr"
        )
      },
      catch = function(expr) {
        tryCatch({
          force(expr)
          NULL
        }, error = function(e) list(class = class(e), message = conditionMessage(e)))
      },
      dlls = function() {
        d <- unclass(getLoadedDLLs())
        d <- d[names(d) == "cuplyr"]
        unname(vapply(d, function(x) unclass(x)[["path"]], ""))
      }
    )
    do.call(func, c(list(ctx = ctx), args))
  }
  environment(func) <- globalenv()
  env <- c(CUPLYR_BINDING = "", CUPLYR_CACHE_DIR = cache, CUPLYR_DISABLE_GPU = "")
  gpu_child_r(wrapper, args = list(root = root, lock = lock, func = func, args = args), env = env)
}

test_that("a binding refused for the libcudart its own load pulled in stays refused when the namespace is loaded again", {
  p179_skip_unless_tools()
  cache <- file.path(withr::local_tempdir("p358h-"), "cache")
  lock <- p358h_lock()
  plain <- p358h_plain_binding()
  p358h_install(cache, lock, plain)
  foreign <- p358h_foreign_cudart()

  res <- p358h_child(function(ctx, foreign) {
    ns <- ctx$load_ns()
    # the binding's own load maps another libcudart.so.13
    pull_in <- function(path, local = TRUE) {
      out <- dyn.load(path, local = local, now = TRUE)
      if (identical(basename(path), "cuplyr.so")) dyn.load(foreign, local = TRUE, now = TRUE)
      out
    }
    first <- ctx$mocks(testthat::with_mocked_bindings(
      ctx$catch(ns$cuplyr_require_backend()), cuplyr_dyn_load = pull_in, .package = "cuplyr"))
    recorded <- getOption("cuplyr.binding_refusal")
    dlls <- ctx$dlls()

    # a new namespace in the same process: the DLL is reused, the loader's state is new
    ctx$unload()
    ns2 <- ctx$load_ns()
    out <- ctx$mocks(list(
      before = ns2$cuplyr_backend_info()$binding_error,
      second = ctx$catch(ns2$cuplyr_require_backend()),
      third = ctx$catch(ns2$cuplyr_require_backend()),
      gpu = ns2$has_gpu(),
      info = ns2$cuplyr_backend_info()$binding_error
    ))
    c(list(first = first, recorded_path = recorded$path, dlls = dlls, dlls_after = ctx$dlls()), out)
  }, cache, lock, args = list(foreign = foreign))

  expect_false(is.null(res$first))
  expect_true("cuplyr_error_backend_cudart_conflict" %in% res$first$class)
  expect_match(res$first$message, normalizePath(foreign), fixed = TRUE)
  # the first message's own advice (cuplyr's load pulled the copy in)
  expect_match(res$first$message, "LD_LIBRARY_PATH", fixed = TRUE)
  expect_false(grepl("has_gpu", res$first$message, fixed = TRUE))
  # recorded for the DLL that is bound to the foreign runtime
  expect_identical(res$recorded_path, normalizePath(res$dlls))
  # the second namespace refuses it again, with the same message and class, and loads nothing
  expect_false(is.null(res$second))
  expect_true("cuplyr_error_backend_cudart_conflict" %in% res$second$class)
  expect_true("cuplyr_binding_error" %in% res$second$class)
  expect_identical(res$second$message, res$first$message)
  expect_identical(res$third$message, res$first$message)
  expect_identical(res$dlls_after, res$dlls)
  expect_false(res$gpu)
  # the reports agree with the loader, also before the new namespace tried to load
  expect_identical(res$before, res$first$message)
  expect_identical(res$info, res$first$message)
})

test_that("a libcudart another package maps after cuplyr loaded cleanly is no reason to refuse it on a reload", {
  p179_skip_unless_tools()
  cache <- file.path(withr::local_tempdir("p358h-"), "cache")
  lock <- p358h_lock()
  plain <- p358h_plain_binding()
  p358h_install(cache, lock, plain)
  foreign <- p358h_foreign_cudart()

  res <- p358h_child(function(ctx, foreign) {
    ns <- ctx$load_ns()
    # the load itself is clean (the plain library is refused for having no routines)
    first <- ctx$mocks(ctx$catch(ns$cuplyr_require_backend()))
    recorded <- getOption("cuplyr.binding_refusal")
    # another package maps its own runtime afterwards
    dyn.load(foreign, local = TRUE, now = TRUE)
    ctx$unload()
    ns2 <- ctx$load_ns()
    second <- ctx$mocks(ctx$catch(ns2$cuplyr_require_backend()))
    list(first = first, recorded = recorded, second = second)
  }, cache, lock, args = list(foreign = foreign))

  expect_true("cuplyr_error_backend_corrupt" %in% res$first$class)
  expect_null(res$recorded)
  expect_false(is.null(res$second))
  expect_false("cuplyr_error_backend_cudart_conflict" %in% res$second$class)
  expect_true("cuplyr_error_backend_corrupt" %in% res$second$class)
})
