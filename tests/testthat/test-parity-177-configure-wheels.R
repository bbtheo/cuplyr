# configure's opt-in wheel mode (#177): with CUPLYR_WHEEL_PREFIX set, src/ is
# built against a prefix laid out by tools/binding/fetch-wheels --build from the
# PyPI wheels (headers in <prefix>/include, libraries in <prefix>/lib), with the
# CUDA runtime linked dynamically (lib/libcudart.so.13, #313) and nothing taken
# from a conda environment,
# CUDF_HOME or CUDA_HOME. Without the variable configure behaves as before.
#
# configure runs against fake prefixes in a scratch copy of the package that
# holds only configure and src/Makevars.in, so wheel mode must be
# self-contained in configure. No GPU and no real CUDA install needed.

p177_configure_script <- function() {
  normalizePath(file.path(testthat::test_path("..", ".."), "inst", "binding", "configure"),
                mustWork = FALSE)
}

p177_skip_if_no_configure <- function() {
  skip_on_os("windows")
  skip_if_not(file.exists(p177_configure_script()),
              message = "configure not available in this test context")
}

p177_touch <- function(path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  file.create(path)
}

# What fetch-wheels --build lays out, as empty files.
p177_fake_wheel_prefix <- function(root, version = c(26L, 10L, 2L), omit = character()) {
  files <- c(
    "include/cudf/types.hpp",
    "include/rmm/rmm.hpp",
    "include/rapids/cuda/stream_ref",
    "include/cuda_runtime_api.h",
    "lib/libcudf.so",
    "lib/librmm.so",
    "lib/libcudart.so.13"
  )
  for (f in setdiff(files, omit)) p177_touch(file.path(root, f))
  if (!"include/cudf/version_config.hpp" %in% omit) {
    dir.create(file.path(root, "include", "cudf"), recursive = TRUE, showWarnings = FALSE)
    writeLines(c(
      sprintf("#define CUDF_VERSION_MAJOR %d", version[[1]]),
      sprintf("#define CUDF_VERSION_MINOR %02d", version[[2]]),
      sprintf("#define CUDF_VERSION_PATCH %d", version[[3]])
    ), file.path(root, "include", "cudf", "version_config.hpp"))
  }
  root
}

# A complete conda/pixi environment, so a leak from it would show up in
# Makevars (the same layout test-configure.R uses).
p177_fake_conda_prefix <- function(root) {
  p177_touch(file.path(root, "targets", "x86_64-linux", "include", "cuda.h"))
  p177_touch(file.path(root, "targets", "x86_64-linux", "lib", "stubs", "libcuda.so"))
  nvcc <- file.path(root, "bin", "nvcc")
  dir.create(dirname(nvcc), recursive = TRUE, showWarnings = FALSE)
  writeLines(c("#!/usr/bin/env bash",
               "echo 'Cuda compilation tools, release 13.4, V13.4.0'"), nvcc)
  Sys.chmod(nvcc, "0755")
  p177_touch(file.path(root, "lib", "libcudart.so"))
  p177_touch(file.path(root, "include", "cudf", "types.hpp"))
  writeLines(c("#define CUDF_VERSION_MAJOR 26", "#define CUDF_VERSION_MINOR 10",
               "#define CUDF_VERSION_PATCH 2"),
             file.path(root, "include", "cudf", "version_config.hpp"))
  p177_touch(file.path(root, "lib", "libcudf.so"))
  root
}

# Runs configure in a scratch package copy (configure + src/Makevars.in only).
# Returns the exit status, output, Makevars text and its NAME=value lines with
# make's $(NAME) references expanded.
p177_run_configure <- function(env, unset = character(), pkg = NULL) {
  if (is.null(pkg)) {
    pkg <- withr::local_tempdir("cuplyr-configure-", .local_envir = parent.frame())
  }
  dir.create(file.path(pkg, "src"), showWarnings = FALSE)
  file.copy(p177_configure_script(), pkg)
  file.copy(file.path(dirname(p177_configure_script()), "src", "Makevars.in"),
            file.path(pkg, "src"))

  unset <- unique(c(unset, "CUPLYR_WHEEL_PREFIX", "CUDF_HOME", "CUDA_HOME", "CONDA_PREFIX"))
  unset <- setdiff(unset, names(env))
  args <- c(
    if (length(unset)) as.vector(rbind("-u", unset)) else character(),
    sprintf("%s=%s", names(env), env),
    "CUPLYR_ALLOW_CUDA_STUBS=1",
    "bash", "configure"
  )
  output <- withr::with_dir(pkg, suppressWarnings(
    system2("env", args, stdout = TRUE, stderr = TRUE)))
  status <- attr(output, "status")
  if (is.null(status)) status <- 0L

  makevars_file <- file.path(pkg, "src", "Makevars")
  text <- ""
  vars <- character()
  if (file.exists(makevars_file)) {
    lines <- readLines(makevars_file)
    text <- paste(lines, collapse = "\n")
    lines <- grep("^[A-Za-z_][A-Za-z0-9_]*=", lines, value = TRUE)
    vars <- stats::setNames(sub("^[^=]*=", "", lines), sub("=.*", "", lines))
    for (i in seq_len(5)) {
      for (nm in names(vars)) {
        vars <- gsub(paste0("$(", nm, ")"), vars[[nm]], vars, fixed = TRUE)
      }
    }
  }
  list(status = as.integer(status), output = paste(output, collapse = "\n"),
       makevars = text, vars = vars)
}

p177_flag_values <- function(libs, flag) {
  m <- regmatches(libs, gregexpr(paste0("(^| )", flag, "[^ ]+"), libs))[[1]]
  sub(paste0("^ ?", flag), "", m)
}

p177_same_dir <- function(a, b) {
  identical(normalizePath(a, mustWork = FALSE), normalizePath(b, mustWork = FALSE))
}

test_that("CUPLYR_WHEEL_PREFIX builds against the wheel prefix and nothing else", {
  p177_skip_if_no_configure()
  wheel <- p177_fake_wheel_prefix(withr::local_tempdir("wheel-prefix-"))
  conda <- p177_fake_conda_prefix(withr::local_tempdir("conda-env-"))

  res <- p177_run_configure(c(
    CUPLYR_WHEEL_PREFIX = wheel, CONDA_PREFIX = conda, CUDF_HOME = conda, CUDA_HOME = conda
  ))

  expect_equal(res$status, 0L, info = res$output)
  expect_true(p177_same_dir(res$vars[["CUDF_INCLUDE"]], file.path(wheel, "include")),
              info = res$makevars)
  expect_true(p177_same_dir(res$vars[["CUDA_INCLUDE"]], file.path(wheel, "include")),
              info = res$makevars)
  # Nothing from the conda environment, CUDF_HOME or CUDA_HOME (all `conda`).
  expect_false(grepl(conda, res$makevars, fixed = TRUE), info = res$makevars)
  expect_false(grepl(normalizePath(conda), res$makevars, fixed = TRUE), info = res$makevars)
})

test_that("wheel mode links libcudf and the CUDA runtime (libcudart.so.13) from the prefix", {
  p177_skip_if_no_configure()
  wheel <- p177_fake_wheel_prefix(withr::local_tempdir("wheel-prefix-"))

  res <- p177_run_configure(c(CUPLYR_WHEEL_PREFIX = wheel))

  expect_equal(res$status, 0L, info = res$output)
  libs <- res$vars[["PKG_LIBS"]]
  expect_match(libs, "(^| )-lcudf( |$)", info = libs)
  # The shared CUDA runtime of the prefix, by absolute path (NEEDED libcudart.so.13),
  # no static one, and no driver library at link time: the runtime finds
  # libcuda.so.1 when it starts.
  expect_true(grepl(file.path(wheel, "lib", "libcudart.so.13"), libs, fixed = TRUE), info = libs)
  expect_false(grepl("cudart_static", libs, fixed = TRUE), info = libs)
  expect_false(grepl("(^| )-lcudart( |$)", libs), info = libs)
  expect_false(grepl("(^| )-lcuda( |$)", libs), info = libs)

  # Every -L and rpath directory is the prefix's lib/.
  ldirs <- p177_flag_values(libs, "-L")
  expect_gt(length(ldirs), 0L)
  for (d in ldirs) expect_true(p177_same_dir(d, file.path(wheel, "lib")), info = libs)
  rpaths <- unlist(strsplit(p177_flag_values(libs, "-Wl,-rpath,"), ":", fixed = TRUE))
  expect_gt(length(rpaths), 0L)
  for (d in rpaths) expect_true(p177_same_dir(d, file.path(wheel, "lib")), info = libs)

  # DT_RPATH, not DT_RUNPATH: LD_LIBRARY_PATH must not override the prefix.
  expect_match(libs, "--disable-new-dtags", fixed = TRUE, info = libs)
  expect_false(grepl("--enable-new-dtags", libs, fixed = TRUE), info = libs)
})

test_that("wheel mode needs no nvcc and no CUDA toolkit", {
  p177_skip_if_no_configure()
  wheel <- p177_fake_wheel_prefix(withr::local_tempdir("wheel-prefix-"))

  res <- p177_run_configure(c(CUPLYR_WHEEL_PREFIX = wheel,
                              CUDA_HOME = file.path(tempdir(), "no-such-cuda")))

  expect_equal(res$status, 0L, info = res$output)
  expect_false(grepl("no-such-cuda", res$makevars, fixed = TRUE), info = res$makevars)
})

test_that("a relative CUPLYR_WHEEL_PREFIX becomes an absolute path", {
  p177_skip_if_no_configure()
  wheel <- p177_fake_wheel_prefix(withr::local_tempdir("wheel-prefix-"))
  pkg <- withr::local_tempdir("cuplyr-configure-")
  # Both are in the same temporary directory, so the prefix is ../<name> from pkg.
  rel <- file.path("..", basename(wheel))
  expect_true(dir.exists(file.path(pkg, rel)))

  res <- p177_run_configure(c(CUPLYR_WHEEL_PREFIX = rel), pkg = pkg)

  expect_equal(res$status, 0L, info = res$output)
  rpaths <- unlist(strsplit(p177_flag_values(res$vars[["PKG_LIBS"]], "-Wl,-rpath,"), ":",
                            fixed = TRUE))
  expect_gt(length(rpaths), 0L)
  for (d in rpaths) {
    expect_true(startsWith(d, "/"), info = d)
    expect_true(p177_same_dir(d, file.path(wheel, "lib")), info = d)
  }
  expect_true(startsWith(res$vars[["CUDF_INCLUDE"]], "/"), info = res$vars[["CUDF_INCLUDE"]])
})

test_that("wheel mode names a missing libcudart.so.13 and how to get it", {
  p177_skip_if_no_configure()
  wheel <- p177_fake_wheel_prefix(withr::local_tempdir("wheel-prefix-"),
                                  omit = "lib/libcudart.so.13")

  res <- p177_run_configure(c(CUPLYR_WHEEL_PREFIX = wheel))

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "libcudart.so.13", fixed = TRUE)
  expect_match(res$output, "fetch-wheels", fixed = TRUE)
  expect_match(res$output, "--build", fixed = TRUE)
})

test_that("wheel mode names missing cudf headers", {
  p177_skip_if_no_configure()
  wheel <- p177_fake_wheel_prefix(withr::local_tempdir("wheel-prefix-"),
                                  omit = "include/cudf/types.hpp")

  res <- p177_run_configure(c(CUPLYR_WHEEL_PREFIX = wheel))

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "types.hpp", fixed = TRUE)
})

test_that("wheel mode names a prefix that does not exist", {
  p177_skip_if_no_configure()
  missing <- file.path(tempdir(), "no-such-wheel-prefix-177")

  res <- p177_run_configure(c(CUPLYR_WHEEL_PREFIX = missing))

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "no-such-wheel-prefix-177", fixed = TRUE)
})

test_that("wheel mode applies the same libcudf minimum as the default build", {
  p177_skip_if_no_configure()
  wheel <- p177_fake_wheel_prefix(withr::local_tempdir("wheel-prefix-"),
                                  version = c(25L, 12L, 0L))

  res <- p177_run_configure(c(CUPLYR_WHEEL_PREFIX = wheel))

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "26.02", fixed = TRUE)
})

test_that("an empty CUPLYR_WHEEL_PREFIX leaves the default build unchanged", {
  p177_skip_if_no_configure()
  conda <- p177_fake_conda_prefix(withr::local_tempdir("conda-env-"))

  without <- p177_run_configure(c(CONDA_PREFIX = conda))
  empty <- p177_run_configure(c(CONDA_PREFIX = conda, CUPLYR_WHEEL_PREFIX = ""))

  expect_equal(without$status, 0L, info = without$output)
  expect_equal(empty$status, 0L, info = empty$output)
  expect_identical(empty$makevars, without$makevars)
  expect_match(without$vars[["PKG_LIBS"]], "(^| )-lcudart( |$)")
})
