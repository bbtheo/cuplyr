# tools/binding/fetch-wheels (#177): downloads the wheels pinned in a lock
# (TSV: role component package version filename url size sha256 members),
# checks each wheel's size and sha256, and lays out a prefix:
#   <dest>/lib/          the runtime libraries, flat, each member's sha256 checked
#   <dest>/include/      with --build: every wheel's include/ tree, merged
#   <dest>/lib/libcudart_static.a and other build members, with --build
#   <dest>/tools/        the `tool` rows' members (patchelf)
#   <dest>/inventory.tsv file, size, sha256 of every file under lib/, written last
# Unless --no-patchelf, every runtime library's RPATH is set to $ORIGIN with
# the pinned patchelf. Every NEEDED entry must resolve inside lib/ or to a
# system library on an allowlist, and no CUDA driver, shared CUDA runtime or
# cuFile library may be bundled.
#
# These tests build tiny real ELF libraries with the C compiler, pack them
# into fake wheels and serve them from file:// URLs, so they need no network
# and no GPU. The last block checks the real lock the prototype ships.

p177_script <- function(name = "fetch-wheels") {
  normalizePath(file.path(testthat::test_path("..", ".."), "tools", "binding", name),
                mustWork = FALSE)
}

# tools/ is not in the built package, so these tests skip there; in a source
# checkout a missing script is a failure, not a skip.
p177_skip_unless_checkout <- function() {
  skip_if_not(dir.exists(file.path(testthat::test_path("..", ".."), "tools")),
              "tools/ is not in this context")
}

p177_skip_unless_tools <- function(...) {
  skip_on_os("windows")
  p177_skip_unless_checkout()
  if (!file.exists(p177_script())) stop("tools/binding/fetch-wheels is missing")
  for (tool in c("bash", "unzip", "sha256sum", "zip", "cc", "readelf", ...)) {
    skip_if(!nzchar(Sys.which(tool)), paste(tool, "not available"))
  }
}

p177_sha256 <- function(path) {
  out <- system2("sha256sum", shQuote(path), stdout = TRUE)
  sub(" .*", "", out[[1]])
}

# A shared library built by cc. `needed` is a library in `libdir` to link to.
p177_cc_lib <- function(path, soname, needed = NULL, libdir = NULL, rpath = NULL) {
  src <- tempfile(fileext = ".c")
  writeLines(sprintf("int %s_fn(void) { return 1; }", gsub("[^a-z]", "", soname)), src)
  args <- c("-shared", "-fPIC", "-o", shQuote(path), shQuote(src),
            shQuote(paste0("-Wl,-soname,", soname)))
  if (!is.null(needed)) {
    args <- c(args, "-Wl,--no-as-needed", shQuote(paste0("-L", libdir)),
              shQuote(paste0("-l:", needed)))
  }
  if (!is.null(rpath)) {
    args <- c(args, "-Wl,--enable-new-dtags", shQuote(paste0("-Wl,-rpath,", rpath)))
  }
  out <- system2("cc", args, stdout = TRUE, stderr = TRUE)
  if (!file.exists(path)) stop("cc failed: ", paste(out, collapse = "\n"))
  path
}

# A zip at `whl` holding `files` (named: path inside the wheel -> source file).
p177_make_wheel <- function(whl, files) {
  stage <- tempfile("wheel-stage-")
  for (inside in names(files)) {
    dest <- file.path(stage, inside)
    dir.create(dirname(dest), recursive = TRUE, showWarnings = FALSE)
    file.copy(files[[inside]], dest)
  }
  info <- file.path(stage, sub("\\.whl$", "", basename(whl)), "RECORD")
  dir.create(dirname(info), recursive = TRUE, showWarnings = FALSE)
  writeLines("RECORD,,", info)
  whl <- normalizePath(whl, mustWork = FALSE)
  withr::with_dir(stage, system2("zip", c("-q", "-r", shQuote(whl), "."),
                                 stdout = FALSE, stderr = FALSE))
  whl
}

p177_text_file <- function(text) {
  f <- tempfile()
  writeLines(text, f)
  f
}

# Fake wheels and their lock rows. Runtime: libbar.so (NEEDED libfoo.so.1,
# RUNPATH an absolute build directory) and libfoo.so.1. Build: a static
# archive and a header. Every row is served from `srv` by file:// URL.
p177_fixture <- function(env = parent.frame()) {
  root <- withr::local_tempdir("fetch-wheels-", .local_envir = env)
  build <- file.path(root, "build")
  srv <- file.path(root, "srv")
  dir.create(build)
  dir.create(srv)
  foo <- p177_cc_lib(file.path(build, "libfoo.so.1"), "libfoo.so.1")
  bar <- p177_cc_lib(file.path(build, "libbar.so"), "libbar.so",
                     needed = "libfoo.so.1", libdir = build, rpath = build)
  static <- p177_text_file("!<arch>\nnot really an archive")
  header_a <- p177_text_file("#pragma once")
  header_foo <- p177_text_file("#pragma once")
  header_cuda <- p177_text_file("#pragma once")

  wheels <- list(
    list(role = "runtime", component = "bar", package = "libbar-cu13", version = "1.0.0",
         filename = "libbar_cu13-1.0.0-py3-none-manylinux_2_28_x86_64.whl",
         files = c("libbar/lib64/libbar.so" = bar, "libbar/include/bar/bar.h" = header_a),
         members = "libbar/lib64/libbar.so"),
    list(role = "runtime", component = "foo", package = "nvidia-foo", version = "13.3.1",
         filename = "nvidia_foo-13.3.1-py3-none-manylinux_2_28_x86_64.whl",
         files = c("nvidia/cu13/lib/libfoo.so.1" = foo, "nvidia/cu13/include/foo.h" = header_foo),
         members = "nvidia/cu13/lib/libfoo.so.1"),
    list(role = "build", component = "cuda-runtime", package = "nvidia-cuda-runtime",
         version = "13.3.1",
         filename = "nvidia_cuda_runtime-13.3.1-py3-none-manylinux_2_28_x86_64.whl",
         files = c("nvidia/cu13/lib/libcudart_static.a" = static,
                   "nvidia/cu13/include/cuda_runtime_api.h" = header_cuda),
         members = "nvidia/cu13/lib/libcudart_static.a")
  )
  rows <- lapply(wheels, function(w) {
    whl <- p177_make_wheel(file.path(srv, w$filename), w$files)
    data.frame(
      role = w$role, component = w$component, package = w$package, version = w$version,
      filename = w$filename, url = paste0("file://", whl),
      size = as.character(file.size(whl)), sha256 = p177_sha256(whl),
      members = paste(paste0(w$members, "=", vapply(w$files[w$members], p177_sha256, "")),
                      collapse = ","),
      stringsAsFactors = FALSE
    )
  })
  list(root = root, srv = srv, build = build, lock = do.call(rbind, rows),
       dest = file.path(root, "out", "prefix"), cache = file.path(root, "cache"),
       foo = foo, bar = bar)
}

p177_write_lock <- function(lock, path = tempfile(fileext = ".tsv")) {
  utils::write.table(lock, path, sep = "\t", quote = FALSE, row.names = FALSE)
  path
}

p177_fetch <- function(fx, lock = fx$lock, args = "--no-patchelf", dest = fx$dest) {
  lock_file <- p177_write_lock(lock)
  cmd <- c(shQuote(p177_script()), "--lock", shQuote(lock_file), "--cache", shQuote(fx$cache),
           args, shQuote(dest))
  out <- suppressWarnings(system2("bash", cmd, stdout = TRUE, stderr = TRUE))
  status <- attr(out, "status")
  list(status = if (is.null(status)) 0L else as.integer(status),
       output = paste(out, collapse = "\n"))
}

p177_dynamic <- function(path) {
  system2("readelf", c("-d", shQuote(path)), stdout = TRUE, stderr = TRUE)
}

p177_dyn_field <- function(lines, tag) {
  sub(".*\\[(.*)\\].*", "\\1", grep(paste0("\\(", tag, "\\)"), lines, value = TRUE))
}

p177_read_inventory <- function(dest) {
  inv <- utils::read.delim(file.path(dest, "inventory.tsv"), colClasses = "character")
  expect_true(all(c("file", "size", "sha256") %in% names(inv)))
  inv
}

# --- download and verification ------------------------------------------------

test_that("a good lock lays out the runtime libraries flat and byte-identical", {
  p177_skip_unless_tools()
  fx <- p177_fixture()

  res <- p177_fetch(fx)

  expect_equal(res$status, 0L, info = res$output)
  lib <- file.path(fx$dest, "lib")
  expect_setequal(list.files(lib), c("libbar.so", "libfoo.so.1"))
  expect_identical(p177_sha256(file.path(lib, "libbar.so")), p177_sha256(fx$bar))
  expect_identical(p177_sha256(file.path(lib, "libfoo.so.1")), p177_sha256(fx$foo))
  # Runtime-only: no headers, no build members.
  expect_false(dir.exists(file.path(fx$dest, "include")))
  expect_false(file.exists(file.path(lib, "libcudart_static.a")))
})

test_that("the inventory lists every library with its size and sha256", {
  p177_skip_unless_tools()
  fx <- p177_fixture()

  res <- p177_fetch(fx)

  expect_equal(res$status, 0L, info = res$output)
  inv <- p177_read_inventory(fx$dest)
  files <- file.path("lib", list.files(file.path(fx$dest, "lib")))
  expect_setequal(inv$file, files)
  for (i in seq_len(nrow(inv))) {
    path <- file.path(fx$dest, inv$file[[i]])
    expect_identical(inv$sha256[[i]], p177_sha256(path), info = inv$file[[i]])
    expect_identical(as.numeric(inv$size[[i]]), as.numeric(file.size(path)), info = inv$file[[i]])
  }
})

test_that("--build adds the merged headers and the build-only members", {
  p177_skip_unless_tools()
  fx <- p177_fixture()

  res <- p177_fetch(fx, args = c("--no-patchelf", "--build"))

  expect_equal(res$status, 0L, info = res$output)
  expect_true(file.exists(file.path(fx$dest, "include", "bar", "bar.h")))
  expect_true(file.exists(file.path(fx$dest, "include", "foo.h")))
  expect_true(file.exists(file.path(fx$dest, "include", "cuda_runtime_api.h")))
  expect_true(file.exists(file.path(fx$dest, "lib", "libcudart_static.a")))
  expect_true(file.exists(file.path(fx$dest, "lib", "libbar.so")))
})

test_that("a wheel whose size differs from the lock is rejected and not kept", {
  p177_skip_unless_tools()
  fx <- p177_fixture()
  lock <- fx$lock
  lock$size[[1]] <- as.character(as.numeric(lock$size[[1]]) + 1)

  res <- p177_fetch(fx, lock = lock)

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "size", ignore.case = TRUE)
  expect_match(res$output, lock$filename[[1]], fixed = TRUE)
  expect_false(dir.exists(fx$dest))
  expect_false(file.exists(file.path(fx$cache, lock$filename[[1]])))
})

test_that("a wheel whose sha256 differs from the lock is rejected and not kept", {
  p177_skip_unless_tools()
  fx <- p177_fixture()
  lock <- fx$lock
  lock$sha256[[2]] <- strrep("0", 64)

  res <- p177_fetch(fx, lock = lock)

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "sha256", ignore.case = TRUE)
  expect_match(res$output, lock$filename[[2]], fixed = TRUE)
  expect_false(dir.exists(fx$dest))
  expect_false(file.exists(file.path(fx$cache, lock$filename[[2]])))
})

test_that("an extracted member whose sha256 differs from the lock is rejected", {
  p177_skip_unless_tools()
  fx <- p177_fixture()
  lock <- fx$lock
  lock$members[[1]] <- sub("=.*$", paste0("=", strrep("a", 64)), lock$members[[1]])

  res <- p177_fetch(fx, lock = lock)

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "libbar.so", fixed = TRUE)
  expect_false(dir.exists(fx$dest))
})

test_that("a member the wheel does not contain is an error", {
  p177_skip_unless_tools()
  fx <- p177_fixture()
  lock <- fx$lock
  lock$members[[2]] <- paste0(lock$members[[2]], ",nvidia/cu13/lib/libgone.so.1=",
                              strrep("b", 64))

  res <- p177_fetch(fx, lock = lock)

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "libgone.so.1", fixed = TRUE)
  expect_false(dir.exists(fx$dest))
})

test_that("plain http URLs are refused", {
  p177_skip_unless_tools()
  fx <- p177_fixture()
  lock <- fx$lock
  lock$url[[1]] <- paste0("http://files.pythonhosted.org/packages/xx/", lock$filename[[1]])

  res <- p177_fetch(fx, lock = lock)

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "https", fixed = TRUE)
  expect_false(dir.exists(fx$dest))
})

test_that("a lock with the wrong columns is refused", {
  p177_skip_unless_tools()
  fx <- p177_fixture()
  lock <- fx$lock
  names(lock)[names(lock) == "sha256"] <- "md5"

  res <- p177_fetch(fx, lock = lock)

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "sha256", fixed = TRUE)
  expect_false(dir.exists(fx$dest))
})

# --- the download cache --------------------------------------------------------

test_that("a verified wheel in the cache is reused without downloading", {
  p177_skip_unless_tools()
  fx <- p177_fixture()
  expect_equal(p177_fetch(fx)$status, 0L)
  lock <- fx$lock
  lock$url <- paste0("file://", file.path(fx$root, "gone"), "/", lock$filename)
  unlink(fx$dest, recursive = TRUE)

  res <- p177_fetch(fx, lock = lock)

  expect_equal(res$status, 0L, info = res$output)
  expect_true(file.exists(file.path(fx$dest, "lib", "libbar.so")))
})

test_that("a corrupted wheel in the cache is downloaded again", {
  p177_skip_unless_tools()
  fx <- p177_fixture()
  expect_equal(p177_fetch(fx)$status, 0L)
  cached <- file.path(fx$cache, fx$lock$filename[[1]])
  expect_true(file.exists(cached))
  writeBin(as.raw(rep(0x41, 64)), cached)
  unlink(fx$dest, recursive = TRUE)

  res <- p177_fetch(fx)

  expect_equal(res$status, 0L, info = res$output)
  expect_identical(p177_sha256(cached), fx$lock$sha256[[1]])
})

test_that("the default cache is a wheels/ directory next to the destination", {
  p177_skip_unless_tools()
  fx <- p177_fixture()
  lock_file <- p177_write_lock(fx$lock)

  out <- suppressWarnings(system2(
    "bash", c(shQuote(p177_script()), "--lock", shQuote(lock_file), "--no-patchelf",
              shQuote(fx$dest)), stdout = TRUE, stderr = TRUE))

  expect_null(attr(out, "status"), info = paste(out, collapse = "\n"))
  expect_true(file.exists(file.path(dirname(fx$dest), "wheels", fx$lock$filename[[1]])))
})

# --- the destination -------------------------------------------------------------

test_that("an existing directory that is not a fetch-wheels prefix is left alone", {
  p177_skip_unless_tools()
  fx <- p177_fixture()
  dir.create(fx$dest, recursive = TRUE)
  keep <- file.path(fx$dest, "keep-me.txt")
  writeLines("mine", keep)

  res <- p177_fetch(fx)

  expect_false(res$status == 0L, info = res$output)
  expect_true(file.exists(keep))
  expect_identical(readLines(keep), "mine")
})

test_that("a previous fetch-wheels prefix is replaced", {
  p177_skip_unless_tools()
  fx <- p177_fixture()
  expect_equal(p177_fetch(fx)$status, 0L)
  stale <- file.path(fx$dest, "lib", "libstale.so")
  writeLines("stale", stale)

  res <- p177_fetch(fx)

  expect_equal(res$status, 0L, info = res$output)
  expect_false(file.exists(stale))
  expect_true(file.exists(file.path(fx$dest, "lib", "libbar.so")))
})

# --- validation of what is bundled ----------------------------------------------

test_that("a NEEDED entry that is neither bundled nor a system library is an error", {
  p177_skip_unless_tools()
  fx <- p177_fixture()
  other <- file.path(fx$build, "other")
  dir.create(other)
  p177_cc_lib(file.path(other, "libmissing.so.9"), "libmissing.so.9")
  baz <- p177_cc_lib(file.path(fx$build, "libbaz.so"), "libbaz.so",
                     needed = "libmissing.so.9", libdir = other)
  whl <- p177_make_wheel(file.path(fx$srv, "libbaz-1.0-py3-none-manylinux_2_28_x86_64.whl"),
                         c("libbaz/lib64/libbaz.so" = baz))
  row <- fx$lock[1, ]
  row$component <- "baz"
  row$package <- "libbaz"
  row$filename <- basename(whl)
  row$url <- paste0("file://", whl)
  row$size <- as.character(file.size(whl))
  row$sha256 <- p177_sha256(whl)
  row$members <- paste0("libbaz/lib64/libbaz.so=", p177_sha256(baz))

  res <- p177_fetch(fx, lock = rbind(fx$lock, row))

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "libmissing.so.9", fixed = TRUE)
  expect_false(dir.exists(fx$dest))
})

test_that("a bundled libcudart.so.13 is laid out (#313), the driver and cuFile are refused", {
  p177_skip_unless_tools()
  fx <- p177_fixture()
  cudart <- p177_cc_lib(file.path(fx$build, "libcudart.so.13"), "libcudart.so.13")
  whl <- p177_make_wheel(file.path(fx$srv, "rt-1.0-py3-none-manylinux_2_28_x86_64.whl"),
                         c("nvidia/cu13/lib/libcudart.so.13" = cudart))
  row <- fx$lock[2, ]
  row$component <- "cudart"
  row$package <- "nvidia-cuda-runtime-shared"
  row$filename <- basename(whl)
  row$url <- paste0("file://", whl)
  row$size <- as.character(file.size(whl))
  row$sha256 <- p177_sha256(whl)
  row$members <- paste0("nvidia/cu13/lib/libcudart.so.13=", p177_sha256(cudart))

  res <- p177_fetch(fx, lock = rbind(fx$lock, row))

  expect_equal(res$status, 0L, info = res$output)
  expect_true(file.exists(file.path(fx$dest, "lib", "libcudart.so.13")))

  for (name in c("libcuda.so.1", "libcufile.so.0")) {
    lib <- p177_cc_lib(file.path(fx$build, name), name)
    w <- p177_make_wheel(file.path(fx$srv, paste0("drv-", name, "-1.0-py3-none-manylinux_2_28_x86_64.whl")),
                         stats::setNames(lib, paste0("nvidia/lib/", name)))
    r <- row
    r$package <- paste0("nvidia-", name)
    r$filename <- basename(w)
    r$url <- paste0("file://", w)
    r$size <- as.character(file.size(w))
    r$sha256 <- p177_sha256(w)
    r$members <- paste0("nvidia/lib/", name, "=", p177_sha256(lib))
    bad <- p177_fetch(fx, lock = rbind(fx$lock, r), dest = file.path(fx$root, paste0("dest-", name)))
    expect_false(bad$status == 0L, info = bad$output)
    expect_match(bad$output, name, fixed = TRUE)
  }
})

# --- patchelf ---------------------------------------------------------------------

# patchelf to pack into a fake `tool` wheel: from PATH, or the one a real
# fetch-wheels prefix holds (CUPLYR_WHEEL_PREFIX, set for wheel-runtime runs).
p177_patchelf_binary <- function() {
  candidates <- unname(Sys.which("patchelf"))
  prefix <- Sys.getenv("CUPLYR_WHEEL_PREFIX")
  if (nzchar(prefix)) {
    candidates <- c(candidates, file.path(prefix, "tools", "patchelf"))
  }
  candidates <- candidates[nzchar(candidates) & file.exists(candidates)]
  if (!length(candidates)) skip("no patchelf binary to pack into a fake tool wheel")
  candidates[[1]]
}

test_that("patchelf from the lock's tool row sets every RPATH to $ORIGIN", {
  p177_skip_unless_tools()
  pe <- p177_patchelf_binary()
  fx <- p177_fixture()
  inside <- "patchelf-0.17.2.4.data/scripts/patchelf"
  whl <- p177_make_wheel(
    file.path(fx$srv, "patchelf-0.17.2.4-py3-none-manylinux_2_5_x86_64.whl"),
    stats::setNames(pe, inside))
  row <- fx$lock[1, ]
  row$role <- "tool"
  row$component <- "patchelf"
  row$package <- "patchelf"
  row$version <- "0.17.2.4"
  row$filename <- basename(whl)
  row$url <- paste0("file://", whl)
  row$size <- as.character(file.size(whl))
  row$sha256 <- p177_sha256(whl)
  row$members <- paste0(inside, "=", p177_sha256(pe))

  res <- p177_fetch(fx, lock = rbind(fx$lock, row), args = character())

  expect_equal(res$status, 0L, info = res$output)
  expect_true(file.exists(file.path(fx$dest, "tools", "patchelf")))
  for (lib in c("libbar.so", "libfoo.so.1")) {
    dyn <- p177_dynamic(file.path(fx$dest, "lib", lib))
    expect_identical(p177_dyn_field(dyn, "RPATH"), "$ORIGIN", info = lib)
    expect_length(p177_dyn_field(dyn, "RUNPATH"), 0L)
  }
  # The inventory records the patched files.
  inv <- p177_read_inventory(fx$dest)
  for (i in seq_len(nrow(inv))) {
    expect_identical(inv$sha256[[i]], p177_sha256(file.path(fx$dest, inv$file[[i]])))
  }
})

test_that("without --no-patchelf a lock with no patchelf tool row is an error", {
  p177_skip_unless_tools()
  fx <- p177_fixture()

  res <- p177_fetch(fx, args = character())

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "patchelf", fixed = TRUE)
  expect_false(dir.exists(fx$dest))
})

# --- the shipped lock ------------------------------------------------------------

p177_real_lock <- function() {
  path <- normalizePath(file.path(testthat::test_path("..", ".."), "inst", "runtime",
                                  "linux-x86_64.tsv"), mustWork = FALSE)
  p177_skip_unless_checkout()
  if (!file.exists(path)) stop("inst/runtime/linux-x86_64.tsv is missing")
  utils::read.delim(path, colClasses = "character", quote = "")
}

test_that("the shipped lock has the documented columns and well-formed pins", {
  lock <- p177_real_lock()

  expect_identical(names(lock), c("role", "component", "package", "version", "filename",
                                  "url", "size", "sha256", "members"))
  expect_true(all(lock$role %in% c("runtime", "build", "tool")))
  expect_true(all(startsWith(lock$url, "https://files.pythonhosted.org/packages/")))
  expect_identical(basename(lock$url), lock$filename)
  expect_true(all(grepl("^[1-9][0-9]*$", lock$size)))
  expect_true(all(grepl("^[0-9a-f]{64}$", lock$sha256)))
  expect_true(all(grepl("x86_64", lock$filename)))
  members <- unlist(strsplit(lock$members, ",", fixed = TRUE))
  expect_true(all(grepl("^[^=,]+=[0-9a-f]{64}$", members)), info = members)
  expect_false(anyDuplicated(lock$package) > 0)
})

test_that("the shipped lock pins the RAPIDS 26.10 / CUDA 13 runtime and nothing more", {
  lock <- p177_real_lock()
  pkg <- function(role) sort(lock$package[lock$role == role])

  # the CUDA runtime is a runtime wheel since #313 (libcudart.so.13, linked dynamically)
  expect_identical(pkg("runtime"), sort(c(
    "libcudf-cu13", "librmm-cu13", "libkvikio-cu13", "rapids-logger",
    "nvidia-libnvcomp-cu13", "nvidia-cuda-nvrtc", "nvidia-nvjitlink", "nvidia-cuda-runtime")))
  expect_identical(pkg("build"), "nvidia-cuda-crt")
  expect_identical(pkg("tool"), "patchelf")

  v <- stats::setNames(lock$version, lock$package)
  expect_identical(v[["libcudf-cu13"]], "26.10.2")
  expect_identical(lock$sha256[lock$package == "libcudf-cu13"],
                   "c57c3f5141a40244fcee1882cdc3c76204bc2b8e60008bf9c1c27d13fe53d431")
  expect_match(v[["librmm-cu13"]], "^26\\.10\\.")
  expect_match(v[["libkvikio-cu13"]], "^26\\.10\\.")
  expect_match(v[["rapids-logger"]], "^0\\.3\\.")
  # libcudf-cu13 26.10.2 requires exactly this nvcomp.
  expect_identical(v[["nvidia-libnvcomp-cu13"]], "5.3.0.16")
  # The CUDA components are the release libcudf 26.10.2 was compiled with
  # (its kernels record CUDA 13.3).
  for (p in c("nvidia-cuda-nvrtc", "nvidia-nvjitlink", "nvidia-cuda-runtime",
              "nvidia-cuda-crt")) {
    expect_match(v[[p]], "^13\\.3\\.", info = p)
  }
})

test_that("the shipped lock's runtime members are the library closure, no more", {
  lock <- p177_real_lock()
  runtime <- unlist(strsplit(lock$members[lock$role == "runtime"], ",", fixed = TRUE))
  libs <- basename(sub("=.*$", "", runtime))

  for (lib in c("libcudf.so", "librmm.so", "libkvikio.so", "librapids_logger.so",
                "libnvcomp.so.5", "libnvrtc.so.13", "libnvJitLink.so.13", "libcudart.so.13")) {
    expect_true(lib %in% libs, info = lib)
  }
  expect_true(any(grepl("^libnvrtc-builtins\\.so\\.13\\.3$", libs)), info = libs)
  expect_true(any(grepl("^libzstd-[0-9a-f]+\\.so", libs)), info = libs)
  # Never bundled: the driver and cuFile (kvikio runs in compatibility mode).
  expect_false(any(grepl("^libcuda\\.so|^libcufile", libs)), info = libs)
  expect_false(any(duplicated(libs)), info = libs)

  build <- unlist(strsplit(lock$members[lock$role == "build"], ",", fixed = TRUE))
  # no static CUDA runtime any more: the build wheel is the crt headers
  expect_false("libcudart_static.a" %in% basename(sub("=.*$", "", build)))
  expect_true("host_config.h" %in% basename(sub("=.*$", "", build)))
  tool <- unlist(strsplit(lock$members[lock$role == "tool"], ",", fixed = TRUE))
  expect_identical(basename(sub("=.*$", "", tool)), "patchelf")
})
