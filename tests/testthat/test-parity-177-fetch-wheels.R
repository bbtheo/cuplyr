# tools/binding/fetch-wheels (#177): downloads the wheels pinned in a lock
# (TSV: role component package version filename url size sha256 members),
# checks each wheel's size and sha256, and lays out a prefix:
#   <dest>/lib/          the runtime libraries, flat, each member's sha256 checked
#   <dest>/include/      with --build: every wheel's include/ tree, merged
#   <dest>/lib/          with --build, also the build members
#   <dest>/tools/        the `tool` rows' members (patchelf)
#   <dest>/inventory.tsv file, size, sha256 of every file under lib/, written last
# Unless --no-patchelf, every runtime library's RPATH is set to $ORIGIN with
# the pinned patchelf. Every NEEDED entry must resolve inside lib/ or to a
# system library on an allowlist, and no CUDA driver or cuFile library may be
# bundled.
#
# These tests build tiny real ELF libraries with the C compiler, pack them
# into fake wheels and serve them from file:// URLs: no network, no GPU. The
# last block checks the lock cuplyr ships.

p177_script <- function() {
  normalizePath(testthat::test_path("..", "..", "tools", "binding", "fetch-wheels"), mustWork = FALSE)
}

# tools/ is not in the built package, so these tests skip there; in a source
# checkout a missing script is a failure, not a skip.
p177_skip_unless_checkout <- function() {
  skip_if_not(dir.exists(testthat::test_path("..", "..", "tools")), "tools/ is not in this context")
}

p177_skip_unless_tools <- function(...) {
  skip_on_os("windows")
  p177_skip_unless_checkout()
  if (!file.exists(p177_script())) stop("tools/binding/fetch-wheels is missing")
  for (tool in c("bash", "unzip", "sha256sum", "zip", "cc", "readelf", ...)) {
    skip_if(!nzchar(Sys.which(tool)), paste(tool, "not available"))
  }
}

p177_text_file <- function(text, fileext = "") {
  f <- tempfile(fileext = fileext)
  writeLines(text, f)
  f
}

# A shared library `path`, its soname the file name. `needed` is a library in the
# same directory or in `libdir` to link to. `rpath` becomes its RUNPATH, or its
# RPATH with `new_dtags = FALSE`.
p177_cc_lib <- function(path, needed = NULL, libdir = dirname(path), rpath = NULL, new_dtags = TRUE) {
  code <- sprintf("int %s_fn(void) { return 1; }", gsub("[^a-z]", "", basename(path)))
  args <- c("-shared", "-fPIC", "-o", path, p177_text_file(code, ".c"),
            paste0("-Wl,-soname,", basename(path)))
  if (!is.null(needed)) {
    args <- c(args, "-Wl,--no-as-needed", paste0("-L", libdir), paste0("-l:", needed))
  }
  if (!is.null(rpath)) {
    dtags <- if (new_dtags) "-Wl,--enable-new-dtags" else "-Wl,--disable-new-dtags"
    args <- c(args, dtags, paste0("-Wl,-rpath,", rpath))
  }
  out <- system2("cc", shQuote(args), stdout = TRUE, stderr = TRUE)
  if (!file.exists(path)) stop("cc failed: ", paste(out, collapse = "\n"))
  path
}

# Packs `files` (named: path inside the wheel -> source file, or a link target
# for the names in `links`) into a wheel in `srv` and returns its lock row. The
# row lists the members `members`, by default the first file.
p177_wheel <- function(srv, package, files, role = "runtime", members = names(files)[[1]],
                       links = character()) {
  stage <- tempfile("wheel-stage-")
  for (inside in names(files)) {
    dest <- file.path(stage, inside)
    dir.create(dirname(dest), recursive = TRUE, showWarnings = FALSE)
    if (inside %in% links) file.symlink(files[[inside]], dest) else file.copy(files[[inside]], dest)
  }
  dir.create(file.path(stage, paste0(package, ".dist-info")))
  writeLines("RECORD,,", file.path(stage, paste0(package, ".dist-info"), "RECORD"))
  filename <- paste0(gsub("-", "_", package), "-1.0-py3-none-manylinux_2_28_x86_64.whl")
  whl <- file.path(srv, filename)
  withr::with_dir(stage, system2("zip", c("-q", "-y", "-r", shQuote(whl), "."),
                                 stdout = FALSE, stderr = FALSE))
  sha256 <- vapply(members, function(m) if (m %in% links) strrep("0", 64) else sha256_of(files[[m]]), "")
  data.frame(role = role, component = package, package = package, version = "1.0",
             filename = filename, url = paste0("file://", whl),
             size = as.character(file.size(whl)), sha256 = sha256_of(whl),
             members = paste(paste0(members, "=", sha256), collapse = ","), stringsAsFactors = FALSE)
}

p177_dirs <- function(env) {
  root <- normalizePath(withr::local_tempdir("fetch-wheels-", .local_envir = env))
  dir.create(file.path(root, "build"))
  dir.create(file.path(root, "srv"))
  list(root = root, srv = file.path(root, "srv"), build = file.path(root, "build"),
       dest = file.path(root, "out", "prefix"), cache = file.path(root, "cache"))
}

# Three wheels. Runtime: libbar.so (NEEDED libfoo.so.1, RUNPATH an absolute build
# directory) and libfoo.so.1. Build: a static archive. Each has a header too.
p177_fixture <- function(env = parent.frame()) {
  fx <- p177_dirs(env)
  fx$foo <- p177_cc_lib(file.path(fx$build, "libfoo.so.1"))
  fx$bar <- p177_cc_lib(file.path(fx$build, "libbar.so"), needed = "libfoo.so.1", rpath = fx$build)
  static <- p177_text_file("!<arch>\nnot really an archive")
  header <- p177_text_file("#pragma once")
  fx$lock <- rbind(
    p177_wheel(fx$srv, "libbar-cu13",
               c("libbar/lib64/libbar.so" = fx$bar, "libbar/include/bar/bar.h" = header)),
    p177_wheel(fx$srv, "nvidia-foo",
               c("nvidia/cu13/lib/libfoo.so.1" = fx$foo, "nvidia/cu13/include/foo.h" = header)),
    p177_wheel(fx$srv, "nvidia-cuda-runtime", role = "build",
               c("nvidia/cu13/lib/libcudart_static.a" = static,
                 "nvidia/cu13/include/cuda_runtime_api.h" = header))
  )
  fx
}

# One runtime wheel, whose library has the search path `rpath`.
p177_fixture_qux <- function(rpath = NULL, new_dtags = TRUE, env = parent.frame()) {
  fx <- p177_dirs(env)
  fx$lib <- p177_cc_lib(file.path(fx$build, "libqux.so"), rpath = rpath, new_dtags = new_dtags)
  fx$lock <- p177_wheel(fx$srv, "libqux", c("libqux/lib64/libqux.so" = fx$lib))
  fx
}

# The lock of `fx` with a tool wheel whose patchelf is the file `patchelf`.
p177_with_patchelf <- function(fx, patchelf) {
  files <- c("patchelf-0.17.2.4.data/scripts/patchelf" = patchelf)
  rbind(fx$lock, p177_wheel(fx$srv, "patchelf", files, role = "tool"))
}

# A patchelf that changes nothing.
p177_noop_patchelf <- function() p177_text_file(c("#!/bin/sh", "exit 0"))

p177_write_lock <- function(lock) {
  path <- tempfile(fileext = ".tsv")
  utils::write.table(lock, path, sep = "\t", quote = FALSE, row.names = FALSE)
  path
}

p177_fetch <- function(fx, lock = fx$lock, args = "--no-patchelf", dest = fx$dest,
                       cache = c("--cache", fx$cache)) {
  cmd <- c(p177_script(), "--lock", p177_write_lock(lock), cache, args, dest)
  out <- suppressWarnings(system2("bash", shQuote(cmd), stdout = TRUE, stderr = TRUE))
  list(status = attr(out, "status") %||% 0L, output = paste(out, collapse = "\n"))
}

# `res` failed, saying each text of `...`, and laid nothing out.
p177_expect_refused <- function(fx, res, ...) {
  expect_false(res$status == 0L, info = res$output)
  for (text in c(...)) expect_match(res$output, text, fixed = TRUE)
  expect_false(dir.exists(fx$dest), info = res$output)
}

# --- download and verification ------------------------------------------------

test_that("a good lock lays out the runtime libraries flat and byte-identical", {
  p177_skip_unless_tools()
  fx <- p177_fixture()

  res <- p177_fetch(fx)

  expect_equal(res$status, 0L, info = res$output)
  lib <- file.path(fx$dest, "lib")
  expect_setequal(list.files(lib), c("libbar.so", "libfoo.so.1"))
  expect_identical(sha256_of(file.path(lib, "libbar.so")), sha256_of(fx$bar))
  expect_identical(sha256_of(file.path(lib, "libfoo.so.1")), sha256_of(fx$foo))
  # Runtime-only: no headers, no build members.
  expect_false(dir.exists(file.path(fx$dest, "include")))
  fw_expect_inventory(fx$dest)
})

test_that("--build adds the merged headers and the build-only members", {
  p177_skip_unless_tools()
  fx <- p177_fixture()

  res <- p177_fetch(fx, args = c("--no-patchelf", "--build"))

  expect_equal(res$status, 0L, info = res$output)
  for (file in c("include/bar/bar.h", "include/foo.h", "include/cuda_runtime_api.h",
                 "lib/libcudart_static.a", "lib/libbar.so")) {
    expect_true(file.exists(file.path(fx$dest, file)), info = file)
  }
})

test_that("a wheel whose size or sha256 differs from the lock is rejected and not kept", {
  p177_skip_unless_tools()
  fx <- p177_fixture()
  bad <- list(size = as.character(as.numeric(fx$lock$size[[1]]) + 1), sha256 = strrep("0", 64))
  wheel <- c(size = 1L, sha256 = 2L)
  for (field in names(bad)) {
    lock <- fx$lock
    k <- wheel[[field]]
    lock[[field]][[k]] <- bad[[field]]

    res <- p177_fetch(fx, lock = lock)

    p177_expect_refused(fx, res, paste("fails the lock's", field), lock$filename[[k]])
    expect_false(file.exists(file.path(fx$cache, lock$filename[[k]])), info = field)
  }
})

test_that("a lock with a wrong member, URL or column is refused", {
  p177_skip_unless_tools()
  fx <- p177_fixture()

  wrong_sha <- fx$lock
  wrong_sha$members[[1]] <- sub("=.*$", paste0("=", strrep("a", 64)), wrong_sha$members[[1]])
  p177_expect_refused(fx, p177_fetch(fx, lock = wrong_sha), "libbar.so")

  missing <- fx$lock
  missing$members[[2]] <- paste0(missing$members[[2]], ",nvidia/cu13/lib/libgone.so.1=", strrep("b", 64))
  p177_expect_refused(fx, p177_fetch(fx, lock = missing), "libgone.so.1")

  http <- fx$lock
  http$url[[1]] <- paste0("http://files.pythonhosted.org/packages/xx/", http$filename[[1]])
  p177_expect_refused(fx, p177_fetch(fx, lock = http), "https")

  columns <- fx$lock
  names(columns)[names(columns) == "sha256"] <- "md5"
  p177_expect_refused(fx, p177_fetch(fx, lock = columns), "sha256")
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
  expect_identical(sha256_of(cached), fx$lock$sha256[[1]])
})

test_that("the default cache is a wheels/ directory next to the destination", {
  p177_skip_unless_tools()
  fx <- p177_fixture()

  res <- p177_fetch(fx, cache = character())

  expect_equal(res$status, 0L, info = res$output)
  expect_true(file.exists(file.path(dirname(fx$dest), "wheels", fx$lock$filename[[1]])))
})

test_that("a signal during a download leaves no partial file behind", {
  p177_skip_unless_tools("setsid", "mkfifo")
  fx <- p177_fixture_qux()
  # a wheel whose URL is a pipe that yields a few bytes and then stalls
  fifo <- file.path(fx$root, "slow.whl")
  system2("mkfifo", shQuote(fifo))
  row <- fx$lock
  row$filename <- "slow-1.0-py3-none-manylinux_2_28_x86_64.whl"
  row$url <- paste0("file://", fifo)
  script <- sprintf(paste(
    "(echo partial; exec sleep 120) > %1$s &",
    "setsid bash %2$s --lock %3$s --cache %4$s --no-patchelf %5$s >/dev/null 2>&1 &",
    "pid=$!",
    "for i in $(seq 120); do",
    "  ls %4$s/*.part.* >/dev/null 2>&1 && break; sleep 0.5; done",
    "echo \"during: $(ls %4$s | grep -c part)\"",
    "kill -TERM -- -$pid; wait $pid",
    "sleep 0.5",
    "echo \"after: $(ls %4$s | grep -c part)\"",
    "kill %%1 2>/dev/null; true", sep = "\n"),
    shQuote(fifo), shQuote(p177_script()), shQuote(p177_write_lock(row)), shQuote(fx$cache),
    shQuote(fx$dest))

  out <- system2("bash", c("-c", shQuote(script)), stdout = TRUE, stderr = TRUE)

  expect_true("during: 1" %in% out, info = paste(out, collapse = "\n"))
  expect_true("after: 0" %in% out, info = paste(out, collapse = "\n"))
  expect_false(dir.exists(fx$dest))
})

# --- the destination -------------------------------------------------------------

test_that("an existing directory that is not a fetch-wheels prefix is left alone", {
  p177_skip_unless_tools()
  fx <- p177_fixture_qux()
  keep <- file.path(fx$dest, "keep-me.txt")
  refused <- function(inventory = NULL) {
    dir.create(fx$dest, recursive = TRUE, showWarnings = FALSE)
    if (!is.null(inventory)) writeLines(inventory, file.path(fx$dest, "inventory.tsv"))
    writeLines("mine", keep)
    res <- p177_fetch(fx)
    expect_false(res$status == 0L, info = res$output)
    expect_match(res$output, "not a fetch-wheels prefix", fixed = TRUE)
    expect_identical(readLines(keep), "mine")
    unlink(fx$dest, recursive = TRUE)
  }

  refused()
  # an inventory.tsv, but no marker
  refused("file\tsize\tsha256")
  # the marker, but a foreign inventory.tsv
  expect_equal(p177_fetch(fx)$status, 0L)
  refused("name,size")
})

test_that("a previous fetch-wheels prefix has the marker and is replaced", {
  p177_skip_unless_tools()
  fx <- p177_fixture()
  marker <- file.path(fx$dest, ".fetch-wheels")
  expect_equal(p177_fetch(fx)$status, 0L)
  expect_match(readLines(marker, n = 1), "fetch-wheels prefix")
  stale <- file.path(fx$dest, "lib", "libstale.so")
  writeLines("stale", stale)

  res <- p177_fetch(fx)

  expect_equal(res$status, 0L, info = res$output)
  expect_false(file.exists(stale))
  expect_true(file.exists(file.path(fx$dest, "lib", "libbar.so")))
  expect_true(file.exists(marker))
})

test_that("a DEST created while the prefix is built is not written into", {
  p177_skip_unless_tools()
  fx <- p177_fixture_qux(rpath = "$ORIGIN", new_dtags = FALSE)
  # a "patchelf" that changes nothing but creates DEST, after the early check
  patchelf <- p177_text_file(c(
    "#!/bin/sh", sprintf("mkdir -p '%s' && echo theirs > '%s/theirs.txt'", fx$dest, fx$dest)
  ))

  res <- p177_fetch(fx, lock = p177_with_patchelf(fx, patchelf), args = character())

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, fx$dest, fixed = TRUE)
  # DEST holds what was put there and nothing else: no stage moved inside it
  expect_identical(list.files(fx$dest, all.files = TRUE, no.. = TRUE), "theirs.txt")
  expect_identical(readLines(file.path(fx$dest, "theirs.txt")), "theirs")
  # and the stage beside DEST is gone
  expect_identical(grep("staging", list.files(dirname(fx$dest), all.files = TRUE), value = TRUE),
                   character(0))
})

# --- validation of what is bundled ----------------------------------------------

test_that("a NEEDED entry that is neither bundled nor a system library is an error", {
  p177_skip_unless_tools()
  fx <- p177_fixture()
  other <- file.path(fx$build, "other")
  dir.create(other)
  p177_cc_lib(file.path(other, "libmissing.so.9"))
  baz <- p177_cc_lib(file.path(fx$build, "libbaz.so"), needed = "libmissing.so.9", libdir = other)
  row <- p177_wheel(fx$srv, "libbaz", c("libbaz/lib64/libbaz.so" = baz))

  p177_expect_refused(fx, p177_fetch(fx, lock = rbind(fx$lock, row)), "libmissing.so.9")
})

test_that("a bundled libcudart.so.13 is laid out (#313), the driver and cuFile are refused", {
  p177_skip_unless_tools()
  fx <- p177_fixture()
  row <- function(name) {
    lib <- p177_cc_lib(file.path(fx$build, name))
    p177_wheel(fx$srv, paste0("nvidia-", name), stats::setNames(lib, paste0("nvidia/lib/", name)))
  }

  for (name in c("libcuda.so.1", "libcufile.so.0")) {
    p177_expect_refused(fx, p177_fetch(fx, lock = rbind(fx$lock, row(name))), name)
  }

  res <- p177_fetch(fx, lock = rbind(fx$lock, row("libcudart.so.13")))
  expect_equal(res$status, 0L, info = res$output)
  expect_true(file.exists(file.path(fx$dest, "lib", "libcudart.so.13")))
})

test_that("a member that is a symlink is refused", {
  p177_skip_unless_tools()
  fx <- p177_fixture_qux()
  real <- p177_cc_lib(file.path(fx$build, "libreal.so.1"))
  link <- "libls/lib64/libreal.so"
  row <- p177_wheel(fx$srv, "libls",
                    stats::setNames(c(real, "libreal.so.1"), c("libls/lib64/libreal.so.1", link)),
                    members = link, links = link)

  p177_expect_refused(fx, p177_fetch(fx, lock = rbind(fx$lock, row)), "libreal.so", "symlink")
})

# --- the header merge -----------------------------------------------------------

# Fetches, with --build, one runtime wheel and a build wheel per element of
# `headers` (files to ship beside the wheel's static archive).
p177_fetch_headers <- function(fx, headers, links = character()) {
  rows <- lapply(names(headers), function(name) {
    archive <- stats::setNames(p177_text_file(paste("!<arch>", name)),
                               paste0("nvidia/cu13/lib/lib", name, ".a"))
    p177_wheel(fx$srv, name, c(archive, headers[[name]]), role = "build", links = links)
  })
  p177_fetch(fx, lock = do.call(rbind, c(list(fx$lock), rows)), args = c("--no-patchelf", "--build"))
}

test_that("two wheels shipping the same include path with different bytes is an error", {
  p177_skip_unless_tools()
  fx <- p177_fixture_qux()

  res <- p177_fetch_headers(fx, list(
    first = c("nvidia/cu13/include/common/shared.h" = p177_text_file("#define V 1")),
    second = c("other/include/common/shared.h" = p177_text_file("#define V 2"))
  ))

  p177_expect_refused(fx, res, "common/shared.h")
})

test_that("an include path two wheels both ship with the same bytes merges", {
  p177_skip_unless_tools()
  fx <- p177_fixture_qux()
  same <- p177_text_file("#define V 1")

  res <- p177_fetch_headers(fx, list(
    first = c("nvidia/cu13/include/common/shared.h" = same),
    second = c("other/include/common/shared.h" = same)
  ))

  expect_equal(res$status, 0L, info = res$output)
  expect_identical(readLines(file.path(fx$dest, "include", "common", "shared.h")), "#define V 1")
})

test_that("a symlink in an include tree is refused", {
  p177_skip_unless_tools()
  fx <- p177_fixture_qux()

  res <- p177_fetch_headers(
    fx,
    list(first = c("nvidia/cu13/include/real.h" = p177_text_file("#define V 1"),
                   "nvidia/cu13/include/alias.h" = "real.h")),
    links = "nvidia/cu13/include/alias.h"
  )

  p177_expect_refused(fx, res, "alias.h", "symlink")
})

# --- RPATH / RUNPATH with --no-patchelf ------------------------------------------

test_that("with --no-patchelf an absolute search path draws a warning, not a failure", {
  p177_skip_unless_tools()
  for (tag in c("RUNPATH", "RPATH")) {
    fx <- p177_fixture_qux(rpath = "/opt/some/build/dir", new_dtags = tag == "RUNPATH")
    expect_identical(fw_dyn_field(fx$lib, tag), "/opt/some/build/dir")

    res <- p177_fetch(fx)

    expect_equal(res$status, 0L, info = res$output)
    expect_match(res$output, "warning", fixed = TRUE, info = tag)
    expect_match(res$output, "libqux.so", fixed = TRUE, info = tag)
    expect_match(res$output, "'/opt/some/build/dir'", fixed = TRUE, info = tag)
  }
})

test_that("with --no-patchelf a search path under $ORIGIN, or ${ORIGIN}, draws no warning", {
  p177_skip_unless_tools()
  for (tag in c("RUNPATH", "RPATH")) {
    for (rpath in c("$ORIGIN/../../libkvikio_cu13.libs", "${ORIGIN}", "${ORIGIN}/../lib")) {
      fx <- p177_fixture_qux(rpath = rpath, new_dtags = tag == "RUNPATH")
      expect_identical(fw_dyn_field(fx$lib, tag), rpath)

      res <- p177_fetch(fx)

      expect_equal(res$status, 0L, info = res$output)
      expect_no_match(res$output, "warning", fixed = TRUE, info = paste(tag, rpath))
    }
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
  patchelf <- p177_patchelf_binary()
  fx <- p177_fixture()

  res <- p177_fetch(fx, lock = p177_with_patchelf(fx, patchelf), args = character())

  expect_equal(res$status, 0L, info = res$output)
  expect_true(file.exists(file.path(fx$dest, "tools", "patchelf")))
  for (lib in file.path(fx$dest, "lib", c("libbar.so", "libfoo.so.1"))) {
    expect_identical(fw_dyn_field(lib, "RPATH"), "$ORIGIN", info = lib)
    expect_length(fw_dyn_field(lib, "RUNPATH"), 0L)
  }
  # The inventory records the patched files.
  fw_expect_inventory(fx$dest)
})

test_that("without --no-patchelf a lock with no patchelf tool row is an error", {
  p177_skip_unless_tools()
  fx <- p177_fixture_qux()

  p177_expect_refused(fx, p177_fetch(fx, args = character()), "patchelf")
})

test_that("a library whose search path is not exactly RPATH $ORIGIN after patchelf is an error", {
  p177_skip_unless_tools()
  cases <- list(
    list(tag = "RUNPATH", rpath = "/opt/some/build/dir"),
    list(tag = "RPATH", rpath = "/opt/some/build/dir"),
    list(tag = "RPATH", rpath = "$ORIGIN/../lib"),
    list(tag = "RPATH", rpath = "$ORIGIN:/opt/some/build/dir")
  )
  for (case in cases) {
    fx <- p177_fixture_qux(rpath = case$rpath, new_dtags = case$tag == "RUNPATH")
    expect_identical(fw_dyn_field(fx$lib, case$tag), case$rpath)
    expect_identical(fw_dyn_field(fx$lib, setdiff(c("RPATH", "RUNPATH"), case$tag)), character(0))

    res <- p177_fetch(fx, lock = p177_with_patchelf(fx, p177_noop_patchelf()), args = character())

    p177_expect_refused(fx, res, "libqux.so", sprintf("%s '%s'", case$tag, case$rpath))
  }
})

test_that("a library with RPATH exactly $ORIGIN and no RUNPATH passes the patched check", {
  p177_skip_unless_tools()
  fx <- p177_fixture_qux(rpath = "$ORIGIN", new_dtags = FALSE)

  res <- p177_fetch(fx, lock = p177_with_patchelf(fx, p177_noop_patchelf()), args = character())

  expect_equal(res$status, 0L, info = res$output)
  expect_true(file.exists(file.path(fx$dest, "lib", "libqux.so")))
})

# --- the shipped lock ------------------------------------------------------------

p177_real_lock <- function() {
  p177_skip_unless_checkout()
  path <- testthat::test_path("..", "..", "inst", "runtime", "linux-x86_64.tsv")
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

  # the CUDA runtime is a runtime wheel: the binding links libcudart.so.13 dynamically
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
  # no static CUDA runtime: the build wheel is the crt headers
  expect_false("libcudart_static.a" %in% basename(sub("=.*$", "", build)))
  expect_true("host_config.h" %in% basename(sub("=.*$", "", build)))
  tool <- unlist(strsplit(lock$members[lock$role == "tool"], ",", fixed = TRUE))
  expect_identical(basename(sub("=.*$", "", tool)), "patchelf")
})
