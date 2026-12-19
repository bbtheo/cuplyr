# #313: the downloaded binding links the CUDA runtime dynamically.
#   - the runtime lock downloads libcudart.so.13 from the nvidia-cuda-runtime
#     wheel (role runtime, made by tools/binding/lock-wheels), and no static
#     runtime is pinned any more;
#   - configure's wheel mode links lib/libcudart.so.13, not libcudart_static.a;
#   - fetch-wheels and cuplyr_install() bundle libcudart.so.13 (the driver and
#     cuFile are still never bundled);
#   - tools/binding/check-elf wants libcudart.so.* among the binding's NEEDED
#     entries, from the runtime;
#   - tools/runtime-check's managed step checks where libcudart is mapped from.
#
# No GPU, no network: fake prefixes, cc-built libraries and file:// URLs. The
# installer writes only into a temporary CUPLYR_CACHE_DIR (helper-parity-179.R).
# Source checkout only (tools/ is not shipped).

p313c_root <- function() {
  root <- testthat::test_path("..", "..")
  if (!file.exists(file.path(root, "DESCRIPTION")) ||
      !dir.exists(file.path(root, "tools", "binding"))) {
    testthat::skip("not in a source checkout; tools/ is not shipped")
  }
  normalizePath(root)
}

p313c_skip_unless <- function(tools) {
  skip_if_not(identical(Sys.info()[["sysname"]], "Linux"), "Linux only")
  for (tool in tools) skip_if(!nzchar(Sys.which(tool)), paste(tool, "not available"))
}

p313c_run <- function(name, args = character(), env = character()) {
  path <- file.path(p313c_root(), "tools", "binding", name)
  if (!file.exists(path)) stop("tools/binding/", name, " does not exist", call. = FALSE)
  out <- tempfile("p313c-out-")
  err <- tempfile("p313c-err-")
  cmd <- paste(c(env, "exec bash", shQuote(path), vapply(args, shQuote, "")), collapse = " ")
  status <- suppressWarnings(system2("bash", c("-c", shQuote(cmd)), stdout = out, stderr = err))
  list(status = as.integer(status), stdout = readLines(out, warn = FALSE),
       stderr = paste(readLines(err, warn = FALSE), collapse = "\n"))
}

p313c_sha <- function(path) sub(" .*$", "", system2("sha256sum", shQuote(path), stdout = TRUE)[[1L]])

p313c_lock <- function() {
  utils::read.delim(file.path(p313c_root(), "inst", "runtime", "linux-x86_64.tsv"),
                    colClasses = "character", quote = "")
}

# --- the lock ----------------------------------------------------------------------

test_that("the runtime lock downloads libcudart.so.13 from the nvidia-cuda-runtime wheel", {
  lock <- p313c_lock()
  row <- lock[lock$package == "nvidia-cuda-runtime", , drop = FALSE]
  expect_identical(nrow(row), 1L)
  expect_identical(row$role, "runtime")
  members <- strsplit(row$members, ",", fixed = TRUE)[[1L]]
  expect_length(members, 1L)
  expect_match(members, "^nvidia/cu13/lib/libcudart\\.so\\.13=[0-9a-f]{64}$")
  if (identical(row$version, "13.3.29")) {
    # the wheel pinned before, now with its shared library as the member
    expect_identical(row$sha256, "e04420616e72f563167a7733272992d7e6df6dc5cb54b2f94f9f1520ea9e30c1")
    expect_identical(row$size, "2339786")
    expect_identical(members, paste0("nvidia/cu13/lib/libcudart.so.13=",
                                     "9f92e4c3f7e14d0fed69ef876a45d4255a2dc88cb552a673a90ce881c26282fe"))
  }
  # no static CUDA runtime is pinned any more
  all_members <- unlist(strsplit(lock$members, ",", fixed = TRUE))
  expect_false(any(grepl("libcudart_static", all_members, fixed = TRUE)))
  # the CUDA runtime is part of the runtime the install downloads (and of its id)
  rt <- cuplyr_runtime_lock(file.path(p313c_root(), "inst", "runtime"), "linux-x86_64")
  expect_true("nvidia-cuda-runtime" %in% rt$runtime_rows$package)
})

test_that("tools/binding/lock-wheels pins the same row, so the lock is made by it", {
  text <- readLines(file.path(p313c_root(), "tools", "binding", "lock-wheels"), warn = FALSE)
  row <- p313c_lock()
  row <- row[row$package == "nvidia-cuda-runtime", , drop = FALSE]
  pin <- paste("runtime", "cuda-runtime", "nvidia-cuda-runtime", row$version,
               "nvidia/cu13/lib/libcudart.so.13", sep = "|")
  expect_true(pin %in% text, info = paste(grep("nvidia-cuda-runtime", text, value = TRUE), collapse = "\n"))
  expect_false(any(grepl("libcudart_static", text, fixed = TRUE)))
})

# --- configure's wheel mode --------------------------------------------------------

p313c_touch <- function(path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  file.create(path)
}

# The prefix fetch-wheels --build lays out, as empty files, with `cudart` in lib/.
p313c_wheel_prefix <- function(root, cudart = "lib/libcudart.so.13") {
  for (f in c("include/cudf/types.hpp", "include/rmm/rmm.hpp", "include/rapids/cuda/stream_ref",
              "include/cuda_runtime_api.h", "lib/libcudf.so", "lib/librmm.so", cudart)) {
    p313c_touch(file.path(root, f))
  }
  writeLines(c("#define CUDF_VERSION_MAJOR 26", "#define CUDF_VERSION_MINOR 10",
               "#define CUDF_VERSION_PATCH 2"), file.path(root, "include", "cudf", "version_config.hpp"))
  root
}

# configure in a scratch package (configure + src/Makevars.in only): status,
# output and the PKG_LIBS line of src/Makevars.
p313c_configure <- function(prefix) {
  pkg <- withr::local_tempdir("p313c-configure-")
  dir.create(file.path(pkg, "src"))
  conf <- file.path(p313c_root(), "inst", "binding", "configure")
  file.copy(conf, pkg)
  file.copy(file.path(dirname(conf), "src", "Makevars.in"), file.path(pkg, "src"))
  output <- withr::with_dir(pkg, suppressWarnings(system2(
    "env", c("-u", "CUDF_HOME", "-u", "CUDA_HOME", "-u", "CONDA_PREFIX",
             paste0("CUPLYR_WHEEL_PREFIX=", prefix), "CUPLYR_ALLOW_CUDA_STUBS=1", "bash", "configure"),
    stdout = TRUE, stderr = TRUE)))
  status <- attr(output, "status")
  mv <- file.path(pkg, "src", "Makevars")
  libs <- if (file.exists(mv)) sub("^PKG_LIBS=", "", grep("^PKG_LIBS=", readLines(mv), value = TRUE)) else ""
  list(status = if (is.null(status)) 0L else as.integer(status),
       output = paste(output, collapse = "\n"), libs = paste(libs, collapse = " "))
}

test_that("configure's wheel mode links the prefix's libcudart.so.13, not a static runtime", {
  p313c_skip_unless("bash")
  prefix <- normalizePath(p313c_wheel_prefix(withr::local_tempdir("p313c-prefix-")))
  res <- p313c_configure(prefix)
  expect_identical(res$status, 0L, info = res$output)
  expect_true(grepl(file.path(prefix, "lib", "libcudart.so.13"), res$libs, fixed = TRUE), info = res$libs)
  expect_false(grepl("cudart_static", res$libs, fixed = TRUE), info = res$libs)
  # still no driver library at link time: libcudart opens libcuda.so.1 when it starts
  expect_false(grepl("(^| )-lcuda( |$)", res$libs), info = res$libs)
})

test_that("configure's wheel mode names a missing libcudart.so.13 and how to get it", {
  p313c_skip_unless("bash")
  # an old prefix, with the static runtime only
  prefix <- p313c_wheel_prefix(withr::local_tempdir("p313c-prefix-"), cudart = "lib/libcudart_static.a")
  res <- p313c_configure(prefix)
  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "libcudart.so.13", fixed = TRUE)
  expect_match(res$output, "fetch-wheels", fixed = TRUE)
})

# --- fetch-wheels ------------------------------------------------------------------

p313c_lock_line <- function(role, component, package, version, whl, members) {
  paste(role, component, package, version, basename(whl), paste0("file://", whl),
        sprintf("%.0f", file.size(whl)), p313c_sha(whl), members, sep = "\t")
}

test_that("fetch-wheels lays out a bundled libcudart.so.13 but still refuses the driver", {
  p313c_skip_unless(c("bash", "cc", "zip", "unzip", "curl", "readelf", "sha256sum"))
  base <- withr::local_tempdir("p313c-fw-")
  cudart <- p179_cc(file.path(base, "libcudart.so.13"), "libcudart.so.13")
  whl <- p179_make_zip(file.path(base, "nvidia_cuda_runtime-13.3.29-py3-none-manylinux_2_28_x86_64.whl"),
                       c("nvidia/cu13/lib/libcudart.so.13" = cudart), "nvidia_cuda_runtime-13.3.29.dist-info")
  header <- paste(c("role", "component", "package", "version", "filename", "url", "size", "sha256", "members"),
                  collapse = "\t")
  lock <- file.path(base, "lock.tsv")
  writeLines(c(header, p313c_lock_line("runtime", "cuda-runtime", "nvidia-cuda-runtime", "13.3.29", whl,
                                        paste0("nvidia/cu13/lib/libcudart.so.13=", p313c_sha(cudart)))), lock)
  dest <- file.path(base, "prefix")
  res <- p313c_run("fetch-wheels", c("--lock", lock, "--cache", file.path(base, "cache"), "--no-patchelf", dest))
  expect_identical(res$status, 0L, info = paste(res$stdout, res$stderr, collapse = "\n"))
  expect_true(file.exists(file.path(dest, "lib", "libcudart.so.13")))
  expect_identical(p313c_sha(file.path(dest, "lib", "libcudart.so.13")), p313c_sha(cudart))

  driver <- p179_cc(file.path(base, "libcuda.so.1"), "libcuda.so.1")
  dwhl <- p179_make_zip(file.path(base, "nvidia_driver-1.0-py3-none-manylinux_2_28_x86_64.whl"),
                        c("nvidia/lib/libcuda.so.1" = driver))
  writeLines(c(header, p313c_lock_line("runtime", "drv", "nvidia-driver", "1.0", dwhl,
                                        paste0("nvidia/lib/libcuda.so.1=", p313c_sha(driver)))), lock)
  bad <- p313c_run("fetch-wheels", c("--lock", lock, "--cache", file.path(base, "cache"), "--no-patchelf",
                                     file.path(base, "prefix2")))
  expect_false(bad$status == 0L)
  expect_match(bad$stderr, "libcuda.so.1", fixed = TRUE)
})

# --- the installer -----------------------------------------------------------------

# The #179 fixture plus a runtime wheel holding libcudart.so.13, and a binding
# that needs it (and libbar.so), zipped with binding.dcf and a licence file.
p313c_fixture <- function(env = parent.frame()) {
  fx <- p179_fixture(env)
  cudart <- p179_cc(file.path(fx$build, "libcudart.so.13"), "libcudart.so.13")
  f_rt <- c("nvidia/cu13/lib/libcudart.so.13" = cudart)
  w_rt <- p179_make_zip(file.path(fx$srv, "nvidia_cuda_runtime-13.3.29-py3-none-manylinux_2_28_x86_64.whl"),
                        f_rt, "nvidia_cuda_runtime-13.3.29.dist-info", "fake licence for nvidia-cuda-runtime")
  rows <- fx$rows[fx$rows$package != "nvidia-cuda-runtime", , drop = FALSE]
  rows <- rbind(rows, p179_row("runtime", "cuda-runtime", "nvidia-cuda-runtime", "13.3.29", w_rt, f_rt, names(f_rt)))

  so <- p179_cc(file.path(fx$build, "cuplyr-cudart.so"), "cuplyr.so", code = p179_binding_code(),
                needed = c("libbar.so", "libcudart.so.13"), libdir = fx$build,
                extra = shQuote(paste0("-I", R.home("include"))))
  stage <- tempfile("p313c-zip-")
  dir.create(stage)
  file.copy(so, file.path(stage, "cuplyr.so"))
  writeLines(c("Package: cuplyr", "Version: 0.3.0"), file.path(stage, "binding.dcf"))
  writeLines("cuplyr: Apache License 2.0; a fake notice for the test", file.path(stage, "THIRD-PARTY-LICENSES.txt"))
  zip <- file.path(fx$srv, "cuplyr-binding-313c-linux-x86_64.zip")
  withr::with_dir(stage, system2("zip", c("-q", "-X", shQuote(zip), "binding.dcf", "cuplyr.so",
                                          "THIRD-PARTY-LICENSES.txt"), stdout = FALSE, stderr = FALSE))
  brow <- p179_binding_row(zip, so)
  brow$members <- paste0("cuplyr.so=", p313c_sha(so), ",THIRD-PARTY-LICENSES.txt=",
                         p313c_sha(file.path(stage, "THIRD-PARTY-LICENSES.txt")))
  list(fx = fx, rows = rows, binding_rows = brow, cudart = cudart)
}

test_that("cuplyr_install() bundles libcudart.so.13 with the runtime and links it next to the binding", {
  p179_skip_unless_tools()
  f <- p313c_fixture()
  ev <- p179_local_env()
  p179_use_lock(p179_lock_dir(f$fx, rows = f$rows, binding_rows = f$binding_rows))

  info <- cuplyr_install(quiet = TRUE)

  expect_true(info$runtime_installed)
  expect_true(info$binding_installed)
  rt_lib <- file.path(info$runtime_path, "lib")
  expect_true("libcudart.so.13" %in% list.files(rt_lib))
  expect_identical(p313c_sha(file.path(rt_lib, "libcudart.so.13")), p313c_sha(f$cudart))
  link <- file.path(info$binding_path, "lib", "libcudart.so.13")
  expect_true(nzchar(Sys.readlink(link)))
  expect_identical(normalizePath(link), normalizePath(file.path(rt_lib, "libcudart.so.13")))
  # its licence is kept with the others
  expect_identical(readLines(file.path(info$runtime_path, "licenses", "nvidia-cuda-runtime", "LICENSE")),
                   "fake licence for nvidia-cuda-runtime")
})

test_that("cuplyr_install() still refuses to bundle the NVIDIA driver", {
  p179_skip_unless_tools()
  f <- p313c_fixture()
  ev <- p179_local_env()
  driver <- p179_cc(file.path(f$fx$build, "libcuda.so.1"), "libcuda.so.1")
  files <- c("nvidia/cu13/lib/libcuda.so.1" = driver)
  whl <- p179_make_zip(file.path(f$fx$srv, "nvidia_driver-1.0-py3-none-manylinux_2_28_x86_64.whl"), files)
  rows <- rbind(f$rows, p179_row("runtime", "drv", "nvidia-driver", "1.0", whl, files, names(files)))
  p179_use_lock(p179_lock_dir(f$fx, rows = rows, binding_rows = f$binding_rows))

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error", regexp = "libcuda.so.1", fixed = TRUE)
  expect_false(cuplyr_backend_info()$runtime_installed)
})

# --- check-elf ---------------------------------------------------------------------

test_that("check-elf wants the binding to need libcudart.so.13 from the runtime", {
  p313c_skip_unless(c("bash", "cc", "readelf"))
  libs <- withr::local_tempdir("p313c-libs-")
  empty <- withr::local_tempdir("p313c-empty-")
  d <- withr::local_tempdir("p313c-elf-")
  p179_cc(file.path(libs, "libcudart.so.13"), "libcudart.so.13")
  dynamic <- p179_cc(file.path(d, "libdyn.so"), "libdyn.so", code = p179_rmm_map_code(),
                     needed = "libcudart.so.13", libdir = libs)
  ok <- p313c_run("check-elf", c("--max-glibc", "2.28", "--libs", libs, dynamic))
  expect_identical(ok$status, 0L, info = ok$stderr)

  # no libcudart among the NEEDED entries: the runtime was linked statically (or not at all)
  static <- p179_cc(file.path(d, "libstatic.so"), "libstatic.so", code = p179_rmm_map_code())
  res <- p313c_run("check-elf", c("--max-glibc", "2.28", "--libs", libs, static))
  expect_false(res$status == 0L)
  expect_match(res$stderr, "libcudart", fixed = TRUE)

  # libcudart.so.13 needed but not in the runtime
  res <- p313c_run("check-elf", c("--max-glibc", "2.28", "--libs", empty, dynamic))
  expect_false(res$status == 0L)
  expect_match(res$stderr, "libcudart.so.13", fixed = TRUE)
})

# --- tools/runtime-check -----------------------------------------------------------

test_that("tools/runtime-check's managed step checks libcudart's mapping and the binding's licence file", {
  path <- file.path(p313c_root(), "tools", "runtime-check")
  lines <- readLines(path, warn = FALSE)
  start <- which(lines == "  cat > \"$out/r/managed.R\" <<'R'")
  expect_length(start, 1L)
  end <- start + which(lines[-seq_len(start)] == "R")[[1L]]
  managed <- paste(lines[(start + 1L):(end - 1L)], collapse = "\n")
  expect_true(grepl("libcudart", managed, fixed = TRUE))
  expect_true(grepl("THIRD-PARTY-LICENSES.txt", managed, fixed = TRUE))
  # it parses
  expect_no_error(parse(text = managed))
})
