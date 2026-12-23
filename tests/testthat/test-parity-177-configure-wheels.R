# configure's opt-in wheel mode (#177): with CUPLYR_WHEEL_PREFIX set, the binding
# is built against a prefix laid out by tools/binding/fetch-wheels --build
# (headers in <prefix>/include, libraries in <prefix>/lib), with the CUDA runtime
# linked dynamically (#313) and nothing taken from a conda environment, CUDF_HOME
# or CUDA_HOME. Fake prefixes and the scratch run: cfg_*() in helper-cleanup-t6.R.

local_wheel_prefix <- function(..., env = parent.frame()) {
  cfg_wheel_prefix(withr::local_tempdir("wheel-prefix-", .local_envir = env), ...)
}

test_that("CUPLYR_WHEEL_PREFIX builds against the wheel prefix and nothing else", {
  cfg_skip()
  wheel <- local_wheel_prefix()
  conda <- cfg_conda_prefix(withr::local_tempdir("conda-env-"))

  res <- cfg_run(c(
    CUPLYR_WHEEL_PREFIX = wheel, CONDA_PREFIX = conda, CUDF_HOME = conda, CUDA_HOME = conda
  ))

  expect_equal(res$status, 0L, info = res$output)
  vars <- cfg_expand(res$vars)
  expect_true(cfg_same_dir(vars[["CUDF_INCLUDE"]], file.path(wheel, "include")), info = res$output)
  expect_true(cfg_same_dir(vars[["CUDA_INCLUDE"]], file.path(wheel, "include")), info = res$output)
  for (dir in unique(c(conda, normalizePath(conda)))) {
    expect_false(any(grepl(dir, res$makevars, fixed = TRUE)), info = res$output)
  }
})

test_that("wheel mode links libcudf and the CUDA runtime (libcudart.so.13) from the prefix", {
  cfg_skip()
  wheel <- local_wheel_prefix()

  res <- cfg_run(c(CUPLYR_WHEEL_PREFIX = wheel))

  expect_equal(res$status, 0L, info = res$output)
  libs <- cfg_expand(res$vars)[["PKG_LIBS"]]
  expect_match(libs, "(^| )-lcudf( |$)", info = libs)
  # The shared CUDA runtime of the prefix, by absolute path (NEEDED libcudart.so.13),
  # no static one, and no driver library at link time: the runtime finds
  # libcuda.so.1 when it starts.
  expect_match(libs, file.path(wheel, "lib", "libcudart.so.13"), fixed = TRUE, info = libs)
  expect_no_match(libs, "cudart_static", fixed = TRUE, info = libs)
  expect_no_match(libs, "(^| )-lcudart( |$)", info = libs)
  expect_no_match(libs, "(^| )-lcuda( |$)", info = libs)

  # Every -L and rpath directory is the prefix's lib/.
  dirs <- cfg_link_dirs(libs)
  expect_gt(length(dirs$L), 0L)
  expect_gt(length(dirs$rpath), 0L)
  for (d in unlist(dirs)) expect_true(cfg_same_dir(d, file.path(wheel, "lib")), info = libs)

  # DT_RPATH, not DT_RUNPATH: LD_LIBRARY_PATH must not override the prefix.
  expect_match(libs, "--disable-new-dtags", fixed = TRUE, info = libs)
  expect_no_match(libs, "--enable-new-dtags", fixed = TRUE, info = libs)
})

test_that("wheel mode links libcudf.so and librmm.so of the prefix by absolute path", {
  cfg_skip()
  wheel <- local_wheel_prefix()

  res <- cfg_run(c(CUPLYR_WHEEL_PREFIX = wheel))

  expect_equal(res$status, 0L, info = res$output)
  words <- strsplit(res$vars[["PKG_LIBS"]], " ", fixed = TRUE)[[1]]
  for (lib in c("libcudf.so", "librmm.so")) {
    at <- which(basename(words) == lib)
    expect_length(at, 1L)
    expect_true(startsWith(words[at], "/"), info = words[at])
    expect_true(cfg_same_dir(dirname(words[at]), file.path(wheel, "lib")), info = words[at])
    # ahead of -lcudf, so a libcudf found through -L elsewhere is never the one linked
    expect_lt(at, match("-lcudf", words), label = lib)
  }
})

test_that("wheel mode needs no nvcc and no CUDA toolkit", {
  cfg_skip()
  wheel <- local_wheel_prefix()

  res <- cfg_run(c(CUPLYR_WHEEL_PREFIX = wheel, CUDA_HOME = file.path(tempdir(), "no-such-cuda")))

  expect_equal(res$status, 0L, info = res$output)
  expect_false(any(grepl("no-such-cuda", res$makevars, fixed = TRUE)), info = res$output)
})

test_that("a relative CUPLYR_WHEEL_PREFIX becomes an absolute path", {
  cfg_skip()
  wheel <- local_wheel_prefix()
  pkg <- withr::local_tempdir("cuplyr-configure-")
  # Both are in the same temporary directory, so the prefix is ../<name> from pkg.
  rel <- file.path("..", basename(wheel))
  expect_true(dir.exists(file.path(pkg, rel)))

  res <- cfg_run(c(CUPLYR_WHEEL_PREFIX = rel), pkg = pkg)

  expect_equal(res$status, 0L, info = res$output)
  vars <- cfg_expand(res$vars)
  rpaths <- cfg_link_dirs(vars[["PKG_LIBS"]])$rpath
  expect_gt(length(rpaths), 0L)
  for (d in rpaths) {
    expect_true(startsWith(d, "/"), info = d)
    expect_true(cfg_same_dir(d, file.path(wheel, "lib")), info = d)
  }
  expect_true(startsWith(vars[["CUDF_INCLUDE"]], "/"), info = vars[["CUDF_INCLUDE"]])
})

# --- a prefix that is not complete ----------------------------------------------

test_that("wheel mode names a missing file, and how to get it", {
  cfg_skip()
  for (file in c("lib/libcudart.so.13", "lib/librmm.so", "include/cudf/types.hpp")) {
    res <- cfg_run(c(CUPLYR_WHEEL_PREFIX = local_wheel_prefix(omit = file)))

    expect_false(res$status == 0L, info = res$output)
    expect_match(res$output, file, fixed = TRUE)
    expect_match(res$output, "fetch-wheels --build", fixed = TRUE, info = file)
    expect_null(res$makevars, info = file)
  }
})

test_that("wheel mode names a prefix that does not exist", {
  cfg_skip()

  res <- cfg_run(c(CUPLYR_WHEEL_PREFIX = file.path(tempdir(), "no-such-wheel-prefix-177")))

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "no-such-wheel-prefix-177", fixed = TRUE)
})

test_that("wheel mode applies the same libcudf minimum as the default build", {
  cfg_skip()

  res <- cfg_run(c(CUPLYR_WHEEL_PREFIX = local_wheel_prefix(version = c(25, 12, 0))))

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "26.02", fixed = TRUE)
})

test_that("an empty CUPLYR_WHEEL_PREFIX leaves the default build unchanged", {
  cfg_skip()
  conda <- cfg_conda_prefix(withr::local_tempdir("conda-env-"))

  without <- cfg_run(c(CONDA_PREFIX = conda))
  empty <- cfg_run(c(CONDA_PREFIX = conda, CUPLYR_WHEEL_PREFIX = ""))

  expect_equal(without$status, 0L, info = without$output)
  expect_equal(empty$status, 0L, info = empty$output)
  expect_identical(empty$makevars, without$makevars)
  expect_match(without$vars[["PKG_LIBS"]], "(^| )-lcudart( |$)")
})

# --- the template ---------------------------------------------------------------

test_that("a template placeholder wheel mode does not fill fails the run and leaves no Makevars", {
  cfg_skip()

  res <- cfg_run(c(CUPLYR_WHEEL_PREFIX = local_wheel_prefix()),
                 edit = function(lines) c(lines, "NEW_SETTING=@NEW_SETTING@"))

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "@NEW_SETTING@", fixed = TRUE)
  expect_null(res$makevars)
})

test_that("a PKG_LIBS line wheel mode cannot rewrite fails the run and leaves no Makevars", {
  cfg_skip()

  # reformatted as `PKG_LIBS = ...`: the rewrite (^PKG_LIBS=) misses it
  res <- cfg_run(c(CUPLYR_WHEEL_PREFIX = local_wheel_prefix()),
                 edit = function(lines) sub("^PKG_LIBS=", "PKG_LIBS = ", lines))

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "shared CUDA runtime (libcudart.so.13)", fixed = TRUE)
  expect_null(res$makevars)
})

# --- the prefix path's characters -----------------------------------------------

test_that("a prefix path with characters sed or make would misread is refused, naming them", {
  cfg_skip()
  root <- withr::local_tempdir("wheel-chars-")
  says <- c(" " = "space", "&" = "&", "|" = "|", "#" = "#", "$" = "$", "\\" = "\\",
            "\n" = "newline")
  for (char in names(says)) {
    name <- says[[char]]
    wheel <- cfg_wheel_prefix(file.path(root, paste0("cw-prefix-a", char, "b")))
    expect_true(dir.exists(wheel), label = name)

    res <- cfg_run(c(CUPLYR_WHEEL_PREFIX = wheel))

    expect_false(res$status == 0L, label = name, info = res$output)
    # the characters found, named on the error line
    line <- grep("cannot write into src/Makevars: ", res$stderr, fixed = TRUE, value = TRUE)
    expect_length(line, 1L)
    found <- strsplit(sub(".*cannot write into src/Makevars: ", "", line[1]), " ", fixed = TRUE)[[1]]
    expect_true(name %in% found, label = name, info = line[1])
    # the path is named (printf %q quoting, so look for the part before the character)
    expect_match(res$output, "cw-prefix-a", fixed = TRUE, label = name)
    expect_null(res$makevars, label = name)
  }
})

test_that("a relative prefix whose absolute path has a space is refused too", {
  cfg_skip()
  pkg <- file.path(withr::local_tempdir("wheel-chars-"), "pkg dir")
  cfg_wheel_prefix(file.path(pkg, "prefix"))

  res <- cfg_run(c(CUPLYR_WHEEL_PREFIX = "prefix"), pkg = pkg)

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "cannot write into src/Makevars: space", fixed = TRUE)
  expect_match(res$output, "pkg\\ dir/prefix", fixed = TRUE)
  expect_null(res$makevars)
})

test_that("a prefix path of letters, digits and . _ + - @ ~ is accepted", {
  cfg_skip()
  name <- "cw_prefix-1.2+x@host~v"
  wheel <- cfg_wheel_prefix(file.path(withr::local_tempdir("wheel-chars-"), name))

  res <- cfg_run(c(CUPLYR_WHEEL_PREFIX = wheel))

  expect_equal(res$status, 0L, info = res$output)
  expect_match(res$vars[["PKG_LIBS"]], file.path(name, "lib/libcudf.so"), fixed = TRUE)
})
