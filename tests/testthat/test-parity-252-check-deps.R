# #252: check_deps() reports the source-build checks (the CUDA toolkit and
# libcudf) only when they apply. A machine with no runtime gets one failure,
# the GPU binding check, whose fix is cuplyr_install(); a session with any
# binding loaded needs no CUDA toolkit; check_deps(source = TRUE) asks for the
# source-build checks. The binding state is mocked through
# cuplyr_backend_state() (the one state the reports read), so nothing here
# loads, downloads, builds or installs anything, and only the last test needs
# a GPU.

# A binding state as cuplyr_backend_state() returns it.
p252_state <- function(loaded, source = NA_character_, path = NA_character_,
                       problem = NA_character_, class = NA_character_) {
  force(loaded); force(source); force(path); force(problem); force(class)
  function(load = FALSE) {
    list(loaded = loaded, source = source, path = path, problem = problem, class = class)
  }
}

p252_no_runtime_problem <- paste0(
  "cuplyr's GPU runtime is not installed (looked in /tmp/p252-cache). ",
  "Run cuplyr_install() to download it once: about 1234 MB."
)

# An executable nvcc stub under `prefix/bin` that prints a release line.
p252_nvcc_stub <- function(prefix, release = "12.9") {
  dir.create(file.path(prefix, "bin"), recursive = TRUE, showWarnings = FALSE)
  nvcc <- file.path(prefix, "bin", "nvcc")
  writeLines(c(
    "#!/bin/sh",
    sprintf("echo 'Cuda compilation tools, release %s, V%s.86'", release, release)
  ), nvcc)
  Sys.chmod(nvcc, "0755")
  invisible(prefix)
}

# The environment of these tests: a working driver (nvidia-smi mocked), no cuDF
# location configured, a temporary working directory (no .pixi), a temporary
# cache, and a CUDA_HOME whose nvcc stub reports 12.9, so a toolkit check that
# runs is seen to run (value "12.9") and one that doesn't is NA. The libcudf
# search finds nothing: a libcudf check that runs fails.
p252_local_env <- function(env = parent.frame()) {
  base <- withr::local_tempdir("p252-", .local_envir = env)
  home <- p252_nvcc_stub(file.path(base, "cuda"))
  # configure also needs include/cuda.h in a CUDA_HOME toolkit (#334)
  dir.create(file.path(home, "include"))
  file.create(file.path(home, "include", "cuda.h"))
  empty <- file.path(base, "empty")
  dir.create(empty)
  withr::local_envvar(
    CUDA_HOME = home, CUDF_HOME = NA, CONDA_PREFIX = NA,
    PIXI_PROJECT_ROOT = NA, PIXI_ENVIRONMENT_NAME = NA,
    CUPLYR_CACHE_DIR = file.path(base, "cache"), CUPLYR_BACKEND_MIRROR = "",
    .local_envir = env
  )
  withr::local_dir(empty, .local_envir = env)
  testthat::local_mocked_bindings(
    run_nvidia_smi = function(args = character()) "580.65.06",
    loaded_libcudf_path = function(...) NA_character_,
    default_cudf_search_paths = function() empty,
    .env = env
  )
  invisible(list(base = base, home = home, empty = empty))
}

p252_run <- function(...) {
  res <- NULL
  out <- utils::capture.output(res <- check_deps(...))
  list(res = res, out = paste(out, collapse = "\n"))
}

p252_failed <- function(res) {
  names(Filter(function(c) identical(c$ok, FALSE), res$checks))
}

# --- no binding loads, no source build: one failure, cuplyr_install() ----------------------------

test_that("check_deps() with no runtime installed reports one failure, the binding, fixed by cuplyr_install()", {
  p252_local_env()
  local_mocked_bindings(cuplyr_backend_state = p252_state(
    loaded = FALSE, problem = p252_no_runtime_problem, class = "cuplyr_error_backend_not_installed"
  ))

  r <- p252_run()
  res <- r$res

  expect_false(res$ok)
  expect_identical(p252_failed(res), "binding")
  expect_match(res$checks$binding$message, "cuplyr_install()", fixed = TRUE)
  # the seven checks are all still reported
  expect_identical(names(res$checks),
                   c("driver", "cuda", "cudf", "r_version", "r_packages", "binding", "gpu"))
  expect_true(isTRUE(res$checks$driver$ok))
  # the source-build checks are not evaluated (a stub nvcc is in CUDA_HOME: had
  # the toolkit check run, it would have found 12.9)
  expect_true(is.na(res$checks$cuda$ok))
  expect_true(is.na(res$checks$cudf$ok))
  expect_false(identical(res$checks$cuda$value, "12.9"))
  # ... and say how to ask for them
  expect_match(res$checks$cuda$message, "check_deps(source = TRUE)", fixed = TRUE)
  expect_match(res$checks$cudf$message, "check_deps(source = TRUE)", fixed = TRUE)
  # no GPU access to test without a binding: not evaluated, not a second failure
  expect_true(is.na(res$checks$gpu$ok))

  # the printed report shows one fix and none of the source-build failures
  expect_match(r$out, "cuplyr_install()", fixed = TRUE)
  expect_no_match(r$out, "nvcc not found", fixed = TRUE)
  expect_no_match(r$out, "headers/libraries not found", fixed = TRUE)
  expect_no_match(r$out, "GPU not accessible", fixed = TRUE)
  expect_match(r$out, "Some checks failed", fixed = TRUE)
})

test_that("check_deps() with no binding for this R or platform also leaves the source-build checks out", {
  p252_local_env()
  problems <- list(
    cuplyr_error_backend_r_version = paste0(
      "cuplyr has no GPU binding for R 4.6 on linux-x86_64 (none is published for this version of ",
      "cuplyr yet). Use R with a build of cuplyr that has one, install a cuplyr release built for ",
      "R 4.6, or build the binding against your own RAPIDS with cuplyr_install(source = TRUE, prefix = ...)."
    ),
    cuplyr_error_backend_platform = paste0(
      "cuplyr's GPU runtime needs Linux on x86_64 with glibc 2.28 or newer; this machine is ",
      "Linux aarch64, glibc 2.39. Use a supported machine, build the binding against your own RAPIDS ",
      "with cuplyr_install(source = TRUE, prefix = ...), or point CUPLYR_BINDING at one."
    )
  )
  for (cls in names(problems)) {
    local_mocked_bindings(cuplyr_backend_state = p252_state(
      loaded = FALSE, problem = problems[[cls]], class = cls
    ))
    res <- p252_run()$res
    expect_identical(p252_failed(res), "binding", label = cls)
    expect_true(is.na(res$checks$cuda$ok), label = cls)
    expect_true(is.na(res$checks$cudf$ok), label = cls)
  }
})

test_that("check_deps(format = 'json') with no runtime has null for the checks it did not evaluate", {
  p252_local_env()
  local_mocked_bindings(cuplyr_backend_state = p252_state(
    loaded = FALSE, problem = p252_no_runtime_problem, class = "cuplyr_error_backend_not_installed"
  ))
  r <- p252_run(format = "json")
  expect_false(r$res$ok)
  expect_match(r$out, '"ok": false', fixed = TRUE)
  expect_match(r$out, '"cuda_toolkit": {"ok": null', fixed = TRUE)
  expect_match(r$out, '"libcudf": {"ok": null', fixed = TRUE)
  expect_match(r$out, '"gpu_binding": {"ok": false', fixed = TRUE)
  expect_match(r$out, '"gpu_access": {"ok": null', fixed = TRUE)
})

# --- a source build in use, or asked for -------------------------------------------------------

test_that("check_deps() evaluates the source-build checks when the binding to load is a source build", {
  p252_local_env()
  local_mocked_bindings(cuplyr_backend_state = p252_state(
    loaded = FALSE, source = "source",
    path = "/tmp/p252-cache/source-builds-v1/linux-x86_64/r-4.6/abcd/lib/cuplyr.so",
    problem = paste0("the GPU binding /tmp/p252-cache/source-builds-v1/linux-x86_64/r-4.6/abcd/lib/cuplyr.so ",
                     "(from a source build against /opt/rapids) could not be loaded: libcudf.so: cannot ",
                     "open shared object file"),
    class = "cuplyr_error_backend_corrupt"
  ))
  res <- p252_run()$res
  # evaluated: the toolkit in CUDA_HOME is found, libcudf is not
  expect_true(isTRUE(res$checks$cuda$ok), info = res$checks$cuda$message)
  expect_identical(res$checks$cuda$value, "12.9")
  expect_false(res$checks$cudf$ok)
  expect_true("binding" %in% p252_failed(res))
})

test_that("check_deps(source = TRUE) evaluates the source-build checks with no binding loaded", {
  p252_local_env()
  local_mocked_bindings(cuplyr_backend_state = p252_state(
    loaded = FALSE, problem = p252_no_runtime_problem, class = "cuplyr_error_backend_not_installed"
  ))
  res <- p252_run(source = TRUE)$res
  expect_identical(res$checks$cuda$value, "12.9")
  expect_true(isTRUE(res$checks$cuda$ok), info = res$checks$cuda$message)
  expect_false(res$checks$cudf$ok)
  expect_setequal(p252_failed(res), c("cudf", "binding"))
})

test_that("check_deps(source = TRUE) checks the toolkit also when a binding is loaded", {
  p252_local_env()
  local_mocked_bindings(
    cuplyr_backend_state = p252_state(loaded = TRUE, source = "package", path = "/lib/cuplyr/cuplyr.so"),
    check_gpu_access = function(...) list(ok = TRUE, name = "GPU Access", value = "Fake GPU",
                                          message = "GPU accessible: Fake GPU")
  )
  res <- p252_run(source = TRUE)$res
  expect_identical(res$checks$cuda$value, "12.9")
  expect_true(isTRUE(res$checks$cuda$ok), info = res$checks$cuda$message)
})

test_that("check_deps(source = TRUE) with the managed runtime checks the toolkit and a libcudf to build against", {
  e <- p252_local_env()
  # the managed runtime's libcudf: a library with no headers to build against
  runtime_lib <- file.path(e$base, "runtime", "lib", "libcudf.so")
  local_mocked_bindings(
    cuplyr_managed_libcudf_version = function(...) "26.10.02",
    check_gpu_access = function(...) list(ok = TRUE, name = "GPU Access", value = "Fake GPU",
                                          message = "GPU accessible: Fake GPU")
  )
  # loaded, and installed but failed to load
  for (loaded in c(TRUE, FALSE)) {
    lib <- if (loaded) runtime_lib else NA_character_
    local_mocked_bindings(loaded_libcudf_path = function(...) lib)
    local_mocked_bindings(cuplyr_backend_state = p252_state(
      loaded = loaded, source = "managed", path = file.path(e$base, "runtime", "cuplyr.so"),
      problem = if (loaded) NA_character_ else "the managed runtime could not be loaded",
      class = if (loaded) NA_character_ else "cuplyr_error_backend_corrupt"
    ))
    r <- p252_run(source = TRUE)
    res <- r$res
    lbl <- paste0("managed, loaded = ", loaded)
    # the toolkit is searched (the stub in CUDA_HOME is found), not "not needed"
    expect_identical(res$checks$cuda$value, "12.9", label = lbl)
    expect_true(isTRUE(res$checks$cuda$ok), label = lbl)
    expect_no_match(res$checks$cuda$message, "not needed", fixed = TRUE)
    # the runtime's libcudf is no prefix to build against: one with headers is
    # searched for, and there is none here
    expect_false(isTRUE(res$checks$cudf$ok), label = lbl)
    expect_no_match(res$checks$cudf$message, "managed runtime", fixed = TRUE)
    expect_false(res$ok, label = lbl)
    expect_no_match(r$out, "All checks passed", fixed = TRUE)
  }

  # without source = TRUE the managed runtime still needs no toolkit
  local_mocked_bindings(loaded_libcudf_path = function(...) runtime_lib)
  local_mocked_bindings(cuplyr_backend_state = p252_state(
    loaded = TRUE, source = "managed", path = file.path(e$base, "runtime", "cuplyr.so")
  ))
  res <- p252_run()$res
  expect_true(is.na(res$checks$cuda$ok))
  expect_match(res$checks$cuda$message, "not needed", fixed = TRUE)
  expect_true(res$ok)
})

test_that("check_deps(source = TRUE) judges the toolkit of an active conda prefix as the build would", {
  e <- p252_local_env()
  # the build uses CONDA_PREFIX as its prefix; no CUDA_HOME, no system toolkit
  withr::local_envvar(CUDA_HOME = NA)
  local_mocked_bindings(
    cuplyr_configure_cuda_dirs = function() file.path(e$base, c("usr-local-cuda", "opt-cuda")),
    cuplyr_backend_state = p252_state(
      loaded = FALSE, problem = p252_no_runtime_problem, class = "cuplyr_error_backend_not_installed"
    )
  )

  # cuda-nvcc but no cuda-cudart-dev: nvcc is there, cuda.h is not, so the
  # build would fail; the toolkit check fails and names what is missing
  prefix <- p252_nvcc_stub(file.path(e$base, "env-nvcc-only"), release = "13.0")
  withr::local_envvar(CONDA_PREFIX = prefix)
  res <- p252_run(source = TRUE)$res
  expect_false(isTRUE(res$checks$cuda$ok), info = res$checks$cuda$message)
  expect_true("cuda" %in% p252_failed(res))
  expect_match(res$checks$cuda$message, "cuda.h", fixed = TRUE)
  expect_match(res$checks$cuda$message, "cuda-cudart-dev", fixed = TRUE)

  # both packages: the toolkit is fine
  prefix <- p252_nvcc_stub(file.path(e$base, "env-full"), release = "13.0")
  dir.create(file.path(prefix, "targets", "x86_64-linux", "include"), recursive = TRUE)
  file.create(file.path(prefix, "targets", "x86_64-linux", "include", "cuda.h"))
  withr::local_envvar(CONDA_PREFIX = prefix)
  res <- p252_run(source = TRUE)$res
  expect_true(isTRUE(res$checks$cuda$ok), info = res$checks$cuda$message)
  expect_identical(res$checks$cuda$value, "13.0")
})

test_that("check_deps() takes `source` as TRUE or FALSE only", {
  p252_local_env()
  local_mocked_bindings(cuplyr_backend_state = p252_state(
    loaded = FALSE, problem = p252_no_runtime_problem, class = "cuplyr_error_backend_not_installed"
  ))
  expect_no_error(utils::capture.output(check_deps(source = FALSE)))
  expect_error(utils::capture.output(check_deps(source = "yes")))
  expect_error(utils::capture.output(check_deps(source = NA)))
  expect_error(utils::capture.output(check_deps(source = c(TRUE, FALSE))))
})

# --- any binding loaded: no toolkit needed --------------------------------------------------------

test_that("check_deps() with a binding loaded and no nvcc on any searched path needs no toolkit and is ok", {
  e <- p252_local_env()
  # no nvcc in CUDA_HOME, CONDA_PREFIX, the loaded libcudf's environment, a pixi
  # environment or PATH (the fixed system paths are outside a test's reach; the
  # check must not depend on them)
  withr::local_envvar(CUDA_HOME = e$empty, CONDA_PREFIX = e$empty, PATH = e$empty)
  local_mocked_bindings(
    loaded_libcudf_path = function(...) file.path(e$empty, "lib", "libcudf.so"),
    check_gpu_access = function(...) list(ok = TRUE, name = "GPU Access", value = "Fake GPU",
                                          message = "GPU accessible: Fake GPU")
  )
  # the managed runtime, the conda package's own binding, CUPLYR_BINDING, a source build
  for (source in c("managed", "package", "CUPLYR_BINDING", "source")) {
    local_mocked_bindings(cuplyr_backend_state = p252_state(
      loaded = TRUE, source = source, path = file.path(e$base, "cuplyr.so")
    ))
    r <- p252_run()
    res <- r$res
    expect_true(res$ok, label = source)
    expect_length(p252_failed(res), 0L)
    expect_true(is.na(res$checks$cuda$ok), label = source)
    expect_match(res$checks$cuda$message, "not needed", fixed = TRUE)
    expect_match(res$checks$cuda$message, "from source", fixed = TRUE)
    expect_true(isTRUE(res$checks$binding$ok), label = source)
    expect_match(r$out, "All checks passed", fixed = TRUE)
    expect_no_match(r$out, "nvcc not found", fixed = TRUE)
  }
})

test_that("check_deps() in this session (a loaded binding) is ok without a CUDA toolkit check", {
  skip_if_no_gpu()
  skip_if(is.null(run_nvidia_smi()), "nvidia-smi not available")
  empty <- withr::local_tempdir("p252-nocuda-")
  withr::local_envvar(CUDA_HOME = empty, CONDA_PREFIX = NA, CUDF_HOME = NA,
                      PIXI_PROJECT_ROOT = NA, PIXI_ENVIRONMENT_NAME = NA)
  withr::local_dir(empty)
  r <- p252_run()
  res <- r$res
  expect_true(isTRUE(res$checks$binding$ok))
  expect_true(is.na(res$checks$cuda$ok))
  expect_match(res$checks$cuda$message, "not needed", fixed = TRUE)
  expect_true(res$ok, info = r$out)
})
