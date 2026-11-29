# fetch-wheels hardening (#177 round 2): RPATH/RUNPATH validation, the DEST
# marker, header-merge conflicts, symlink refusal, and cleanup on a signal.
# The acceptance file test-parity-177-fetch-wheels.R covers the contract; these
# are the checks added after its review. Like it they use tiny real ELF
# libraries in fake wheels served from file:// URLs: no network, no GPU.

h_script <- function() {
  normalizePath(file.path(testthat::test_path("..", ".."), "tools", "binding", "fetch-wheels"),
                mustWork = FALSE)
}

h_skip <- function(...) {
  skip_on_os("windows")
  skip_if_not(dir.exists(file.path(testthat::test_path("..", ".."), "tools")),
              "tools/ is not in this context")
  if (!file.exists(h_script())) stop("tools/binding/fetch-wheels is missing")
  for (tool in c("bash", "unzip", "sha256sum", "zip", "cc", "readelf", ...)) {
    skip_if(!nzchar(Sys.which(tool)), paste(tool, "not available"))
  }
}

h_sha256 <- function(path) sub(" .*", "", system2("sha256sum", shQuote(path), stdout = TRUE)[[1]])

h_text_file <- function(text) {
  f <- tempfile()
  writeLines(text, f)
  f
}

# A shared library; `rpath` becomes its RUNPATH (the linker's default), or its
# RPATH with `new_dtags = FALSE` (--disable-new-dtags).
h_cc_lib <- function(path, soname, rpath = NULL, new_dtags = TRUE) {
  src <- tempfile(fileext = ".c")
  writeLines(sprintf("int %s_fn(void) { return 1; }", gsub("[^a-z]", "", soname)), src)
  args <- c("-shared", "-fPIC", "-o", shQuote(path), shQuote(src),
            shQuote(paste0("-Wl,-soname,", soname)))
  if (!is.null(rpath)) {
    dtags <- if (new_dtags) "-Wl,--enable-new-dtags" else "-Wl,--disable-new-dtags"
    args <- c(args, dtags, shQuote(paste0("-Wl,-rpath,", rpath)))
  }
  out <- system2("cc", args, stdout = TRUE, stderr = TRUE)
  if (!file.exists(path)) stop("cc failed: ", paste(out, collapse = "\n"))
  path
}

# `files`: path inside the wheel -> source file, or a link target when the name
# is in `links` (stored as a symlink entry, zip -y).
h_make_wheel <- function(whl, files, links = character()) {
  stage <- tempfile("wheel-stage-")
  for (inside in names(files)) {
    dest <- file.path(stage, inside)
    dir.create(dirname(dest), recursive = TRUE, showWarnings = FALSE)
    if (inside %in% links) file.symlink(files[[inside]], dest) else file.copy(files[[inside]], dest)
  }
  whl <- normalizePath(whl, mustWork = FALSE)
  withr::with_dir(stage, system2("zip", c("-q", "-y", "-r", shQuote(whl), "."),
                                 stdout = FALSE, stderr = FALSE))
  whl
}

h_row <- function(whl, role, package, members) {
  data.frame(role = role, component = package, package = package, version = "1.0",
             filename = basename(whl), url = paste0("file://", whl),
             size = as.character(file.size(whl)), sha256 = h_sha256(whl),
             members = members, stringsAsFactors = FALSE)
}

# One runtime wheel holding a library with `rpath` as its search path.
h_fixture <- function(rpath = NULL, new_dtags = TRUE, env = parent.frame()) {
  root <- withr::local_tempdir("fetch-hardening-", .local_envir = env)
  srv <- file.path(root, "srv")
  dir.create(srv)
  lib <- h_cc_lib(file.path(root, "libqux.so"), "libqux.so", rpath = rpath, new_dtags = new_dtags)
  lock <- h_row(
    h_make_wheel(file.path(srv, "libqux-1.0-py3-none-manylinux_2_28_x86_64.whl"),
                 c("libqux/lib64/libqux.so" = lib)),
    "runtime", "libqux", paste0("libqux/lib64/libqux.so=", h_sha256(lib)))
  list(root = root, srv = srv, lib = lib, lock = lock,
       dest = file.path(root, "out", "prefix"), cache = file.path(root, "cache"))
}

# The readelf (RUNPATH)/(RPATH) value of `lib`, so a fixture can be checked
h_dyn_path <- function(lib, tag) {
  dyn <- system2("readelf", c("-d", shQuote(lib)), stdout = TRUE)
  sub(".*\\[(.*)\\].*", "\\1", grep(sprintf("(%s)", tag), dyn, fixed = TRUE, value = TRUE))
}

# fx's lock plus a "patchelf" tool wheel whose script is `lines`
h_with_patchelf <- function(fx, lines) {
  script <- h_text_file(lines)
  inside <- "patchelf-0.17.2.4.data/scripts/patchelf"
  whl <- h_make_wheel(file.path(fx$srv, "patchelf-0.17.2.4-py3-none-manylinux_2_5_x86_64.whl"),
                      stats::setNames(script, inside))
  rbind(fx$lock, h_row(whl, "tool", "patchelf", paste0(inside, "=", h_sha256(script))))
}

h_fetch <- function(fx, lock = fx$lock, args = "--no-patchelf", dest = fx$dest) {
  lock_file <- tempfile(fileext = ".tsv")
  utils::write.table(lock, lock_file, sep = "\t", quote = FALSE, row.names = FALSE)
  out <- suppressWarnings(system2(
    "bash", c(shQuote(h_script()), "--lock", shQuote(lock_file), "--cache", shQuote(fx$cache),
              args, shQuote(dest)), stdout = TRUE, stderr = TRUE))
  status <- attr(out, "status")
  list(status = if (is.null(status)) 0L else as.integer(status), output = paste(out, collapse = "\n"))
}

# The runtime wheel plus one build wheel per entry of `specs` (wheel name ->
# files to ship), each with a static archive as its member; `links` names the
# entries stored as symlinks.
h_header_fixture <- function(specs, links = list(), env = parent.frame()) {
  fx <- h_fixture(env = env)
  rows <- list(fx$lock)
  for (nm in names(specs)) {
    ar <- h_text_file(paste("!<arch>", nm))
    files <- c(specs[[nm]], stats::setNames(ar, paste0("nvidia/cu13/lib/lib", nm, ".a")))
    rows[[length(rows) + 1]] <- h_row(
      h_make_wheel(file.path(fx$srv, paste0(nm, "-1.0-py3-none-manylinux_2_28_x86_64.whl")),
                   files, links = links[[nm]]),
      "build", nm, paste0("nvidia/cu13/lib/lib", nm, ".a=", h_sha256(ar)))
  }
  fx$lock <- do.call(rbind, rows)
  fx
}

# --- RPATH / RUNPATH ---------------------------------------------------------

test_that("with --no-patchelf an absolute search path draws a warning, not a failure", {
  h_skip()
  fx <- h_fixture(rpath = "/opt/some/build/dir")

  res <- h_fetch(fx)

  expect_equal(res$status, 0L, info = res$output)
  expect_match(res$output, "warning", fixed = TRUE)
  expect_match(res$output, "libqux.so", fixed = TRUE)
  expect_match(res$output, "/opt/some/build/dir", fixed = TRUE)
})

test_that("with --no-patchelf a search path under $ORIGIN draws no warning", {
  h_skip()
  fx <- h_fixture(rpath = "$ORIGIN/../../libkvikio_cu13.libs")

  res <- h_fetch(fx)

  expect_equal(res$status, 0L, info = res$output)
  expect_false(grepl("warning", res$output, fixed = TRUE), info = res$output)
})

test_that("a library that is still not RPATH $ORIGIN after patchelf is an error", {
  h_skip()
  fx <- h_fixture(rpath = "/opt/some/build/dir")
  # a "patchelf" that changes nothing
  noop <- h_text_file(c("#!/bin/sh", "exit 0"))
  inside <- "patchelf-0.17.2.4.data/scripts/patchelf"
  whl <- h_make_wheel(file.path(fx$srv, "patchelf-0.17.2.4-py3-none-manylinux_2_5_x86_64.whl"),
                      stats::setNames(noop, inside))
  lock <- rbind(fx$lock, h_row(whl, "tool", "patchelf", paste0(inside, "=", h_sha256(noop))))

  res <- h_fetch(fx, lock = lock, args = character())

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "libqux.so", fixed = TRUE)
  expect_match(res$output, "RUNPATH", fixed = TRUE)
  expect_false(dir.exists(fx$dest))
})

test_that("an RPATH that is set but not exactly $ORIGIN after patchelf is an error", {
  h_skip()
  for (rpath in c("/opt/some/build/dir", "$ORIGIN/../lib", "$ORIGIN:/opt/some/build/dir")) {
    fx <- h_fixture(rpath = rpath, new_dtags = FALSE)
    expect_identical(h_dyn_path(fx$lib, "RPATH"), rpath)
    expect_identical(h_dyn_path(fx$lib, "RUNPATH"), character(0))
    # a "patchelf" that changes nothing, so the RPATH stays what cc wrote
    lock <- h_with_patchelf(fx, c("#!/bin/sh", "exit 0"))

    res <- h_fetch(fx, lock = lock, args = character())

    expect_false(res$status == 0L, label = rpath, info = res$output)
    expect_match(res$output, sprintf("has RPATH '%s'", rpath), fixed = TRUE, label = rpath)
    expect_false(dir.exists(fx$dest))
  }
})

test_that("a library with RPATH exactly $ORIGIN and no RUNPATH passes the patched check", {
  h_skip()
  fx <- h_fixture(rpath = "$ORIGIN", new_dtags = FALSE)
  lock <- h_with_patchelf(fx, c("#!/bin/sh", "exit 0"))

  res <- h_fetch(fx, lock = lock, args = character())

  expect_equal(res$status, 0L, info = res$output)
  expect_true(file.exists(file.path(fx$dest, "lib", "libqux.so")))
})

test_that("with --no-patchelf an absolute RPATH (not RUNPATH) draws a warning", {
  h_skip()
  fx <- h_fixture(rpath = "/opt/some/build/dir", new_dtags = FALSE)
  expect_identical(h_dyn_path(fx$lib, "RPATH"), "/opt/some/build/dir")

  res <- h_fetch(fx)

  expect_equal(res$status, 0L, info = res$output)
  expect_match(res$output, "warning", fixed = TRUE)
  expect_match(res$output, "'/opt/some/build/dir'", fixed = TRUE)
})

test_that("with --no-patchelf the ${ORIGIN} spelling counts as $ORIGIN", {
  h_skip()
  for (new_dtags in c(TRUE, FALSE)) {
    for (rpath in c("${ORIGIN}", "${ORIGIN}/../lib")) {
      fx <- h_fixture(rpath = rpath, new_dtags = new_dtags)
      expect_identical(h_dyn_path(fx$lib, if (new_dtags) "RUNPATH" else "RPATH"), rpath)

      res <- h_fetch(fx)

      expect_equal(res$status, 0L, info = res$output)
      expect_false(grepl("warning", res$output, fixed = TRUE), label = rpath, info = res$output)
    }
  }
})

# --- the DEST guard -----------------------------------------------------------------

test_that("a directory with an inventory.tsv but no marker is not replaced", {
  h_skip()
  fx <- h_fixture()
  dir.create(fx$dest, recursive = TRUE)
  writeLines(c("file\tsize\tsha256"), file.path(fx$dest, "inventory.tsv"))
  keep <- file.path(fx$dest, "keep-me.txt")
  writeLines("mine", keep)

  res <- h_fetch(fx)

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "not a fetch-wheels prefix", fixed = TRUE)
  expect_identical(readLines(keep), "mine")
})

test_that("a directory with the marker but a foreign inventory.tsv is not replaced", {
  h_skip()
  fx <- h_fixture()
  expect_equal(h_fetch(fx)$status, 0L)
  writeLines("name,size", file.path(fx$dest, "inventory.tsv"))
  keep <- file.path(fx$dest, "keep-me.txt")
  writeLines("mine", keep)

  res <- h_fetch(fx)

  expect_false(res$status == 0L, info = res$output)
  expect_identical(readLines(keep), "mine")
})

test_that("a prefix this script wrote has the marker and is replaced", {
  h_skip()
  fx <- h_fixture()
  expect_equal(h_fetch(fx)$status, 0L)
  expect_true(file.exists(file.path(fx$dest, ".fetch-wheels")))
  expect_match(readLines(file.path(fx$dest, ".fetch-wheels"), n = 1), "fetch-wheels prefix")

  res <- h_fetch(fx)

  expect_equal(res$status, 0L, info = res$output)
  expect_true(file.exists(file.path(fx$dest, ".fetch-wheels")))
})

test_that("a DEST created while the prefix is built is not written into", {
  h_skip()
  fx <- h_fixture(rpath = "$ORIGIN", new_dtags = FALSE)
  # a "patchelf" that changes nothing but creates DEST, after the early check
  lock <- h_with_patchelf(fx, c("#!/bin/sh",
                                sprintf("mkdir -p '%s' && echo theirs > '%s/theirs.txt'",
                                        fx$dest, fx$dest)))

  res <- h_fetch(fx, lock = lock, args = character())

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, fx$dest, fixed = TRUE)
  # DEST holds what was put there and nothing else: no stage moved inside it
  expect_identical(list.files(fx$dest, all.files = TRUE, no.. = TRUE), "theirs.txt")
  expect_identical(readLines(file.path(fx$dest, "theirs.txt")), "theirs")
  # and the stage beside DEST is gone
  expect_identical(grep("staging", list.files(dirname(fx$dest), all.files = TRUE), value = TRUE),
                   character(0))
})

# --- the header merge ----------------------------------------------------------------

test_that("two wheels shipping the same include path with different bytes is an error", {
  h_skip()
  fx <- h_header_fixture(list(
    first = c("nvidia/cu13/include/common/shared.h" = h_text_file("#define V 1")),
    second = c("other/include/common/shared.h" = h_text_file("#define V 2"))))

  res <- h_fetch(fx, args = c("--no-patchelf", "--build"))

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "common/shared.h", fixed = TRUE)
  expect_false(dir.exists(fx$dest))
})

test_that("an include path two wheels both ship with the same bytes merges", {
  h_skip()
  same <- h_text_file("#define V 1")
  fx <- h_header_fixture(list(
    first = c("nvidia/cu13/include/common/shared.h" = same),
    second = c("other/include/common/shared.h" = same)))

  res <- h_fetch(fx, args = c("--no-patchelf", "--build"))

  expect_equal(res$status, 0L, info = res$output)
  expect_identical(readLines(file.path(fx$dest, "include", "common", "shared.h")), "#define V 1")
})

# --- symlinks ----------------------------------------------------------------------------

test_that("a symlink in an include tree is refused", {
  h_skip()
  target <- h_text_file("#define V 1")
  fx <- h_header_fixture(
    list(first = c("nvidia/cu13/include/real.h" = target, "nvidia/cu13/include/alias.h" = "real.h")),
    links = list(first = "nvidia/cu13/include/alias.h"))

  res <- h_fetch(fx, args = c("--no-patchelf", "--build"))

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "alias.h", fixed = TRUE)
  expect_match(res$output, "symlink", fixed = TRUE)
  expect_false(dir.exists(fx$dest))
})

test_that("a member that is a symlink is refused", {
  h_skip()
  fx <- h_fixture()
  real <- h_cc_lib(file.path(fx$root, "libreal.so.1"), "libreal.so.1")
  whl <- h_make_wheel(file.path(fx$srv, "libls-1.0-py3-none-manylinux_2_28_x86_64.whl"),
                      c("libls/lib64/libreal.so.1" = real, "libls/lib64/libreal.so" = "libreal.so.1"),
                      links = "libls/lib64/libreal.so")
  lock <- rbind(fx$lock, h_row(whl, "runtime", "libls", paste0("libls/lib64/libreal.so=", strrep("0", 64))))

  res <- h_fetch(fx, lock = lock)

  expect_false(res$status == 0L, info = res$output)
  expect_match(res$output, "libreal.so", fixed = TRUE)
  expect_match(res$output, "symlink", fixed = TRUE)
  expect_false(dir.exists(fx$dest))
})

# --- an interrupt ------------------------------------------------------------------------

test_that("a signal during a download leaves no partial file behind", {
  h_skip("setsid", "mkfifo")
  fx <- h_fixture()
  # a wheel whose URL is a pipe that yields a few bytes and then stalls
  fifo <- file.path(fx$root, "slow.whl")
  system2("mkfifo", shQuote(fifo))
  row <- fx$lock[1, ]
  row$filename <- "slow-1.0-py3-none-manylinux_2_28_x86_64.whl"
  row$url <- paste0("file://", fifo)
  lock_file <- tempfile(fileext = ".tsv")
  utils::write.table(row, lock_file, sep = "\t", quote = FALSE, row.names = FALSE)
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
    shQuote(fifo), shQuote(h_script()), shQuote(lock_file), shQuote(fx$cache), shQuote(fx$dest))

  out <- system2("bash", c("-c", shQuote(script)), stdout = TRUE, stderr = TRUE)

  expect_true("during: 1" %in% out, info = paste(out, collapse = "\n"))
  expect_true("after: 0" %in% out, info = paste(out, collapse = "\n"))
  expect_false(dir.exists(fx$dest))
})
