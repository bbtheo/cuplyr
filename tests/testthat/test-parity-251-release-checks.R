# #251 and #259: the release checks around the first published binding.
#
#   - check-elf refuses a binding whose RMM per-device resource map is not a
#     GNU-unique symbol (`nm` type `u`): with an ordinary global (`B`) the binding
#     and libcudf each get their own memory resource under the managed loader
#   - tools/runtime-check's managed step refuses runtime libraries mapped from
#     outside the cache (mapped_outside_cache() in its managed.R, fed fixtures of
#     /proc/self/maps here)
#   - tools/binding/check-provenance verifies every zip of a draft release with
#     `gh attestation verify` (a stand-in gh here) and ties the zips to the rows
#     of the lockfile pull request; tools/runtime-check --release runs it before
#     it installs anything
#   - RELEASING.md carries the attestation step and the proposed gating of the
#     bot's lockfile pull request
#
# No GPU, no network. Source checkout only (tools/ and .github/ are not shipped).

p251r_root <- function() {
  root <- testthat::test_path("..", "..")
  if (!file.exists(file.path(root, "DESCRIPTION")) ||
      !dir.exists(file.path(root, ".github")) ||
      !dir.exists(file.path(root, "tools", "binding"))) {
    testthat::skip("not in a source checkout; .github/ and tools/ are not shipped")
  }
  normalizePath(root)
}

p251r_skip_unless <- function(tools) {
  skip_if_not(identical(Sys.info()[["sysname"]], "Linux"), "Linux only")
  for (tool in tools) {
    skip_if(!nzchar(Sys.which(tool)), paste(tool, "not available"))
  }
}

p251r_text <- function(path) paste(readLines(path, warn = FALSE), collapse = "\n")

p251r_hash <- function(ch) strrep(ch, 64L)

p251r_sha <- function(path) sub(" .*$", "", system2("sha256sum", shQuote(path), stdout = TRUE)[[1L]])

# Run a bash command line: list(status, stdout, stderr). `env`: "NAME=value" strings.
p251r_sh <- function(cmd, env = character(), dir = NULL) {
  out <- tempfile("p251r-out-")
  err <- tempfile("p251r-err-")
  full <- paste(c(if (!is.null(dir)) paste("cd", shQuote(dir), "&&"), "umask 022;", env, cmd),
                collapse = " ")
  status <- suppressWarnings(system2("bash", c("-c", shQuote(full)), stdout = out, stderr = err))
  list(status = as.integer(status),
       stdout = readLines(out, warn = FALSE),
       stderr = paste(readLines(err, warn = FALSE), collapse = "\n"))
}

p251r_script <- function(name) {
  path <- file.path(p251r_root(), "tools", "binding", name)
  if (!file.exists(path)) stop("tools/binding/", name, " does not exist", call. = FALSE)
  path
}

p251r_run <- function(name, args = character(), env = character()) {
  p251r_sh(paste("exec bash", shQuote(p251r_script(name)), paste(vapply(args, shQuote, ""), collapse = " ")),
           env = env)
}

# --- check-elf: RMM's per-device resource map is GNU-unique ---------------------------

# The mangled names of RMM's per-device resource map (a static local of
# rmm::mr::detail::get_ref_map()) and of its guard variable, in RMM's inline
# namespace `ns` (_RMM_26_10 for RAPIDS 26.10).
p251r_map <- function(ns = "10_RMM_26_10") {
  paste0("_ZZN3rmm", ns, "2mr6detail11get_ref_mapEvE21device_id_to_resource")
}
p251r_guard <- function(ns = "10_RMM_26_10") {
  paste0("_ZGVZN3rmm", ns, "2mr6detail11get_ref_mapEvE21device_id_to_resource")
}

# C source of a library holding the map and its guard as `map` / `guard`:
# "unique" (STB_GNU_UNIQUE, nm `u`, as in librmm and the CI build), "global"
# (nm `B`), "weak" (nm `V`), "undefined" (a reference, nm `U`) or "none".
p251r_rmm_code <- function(map = "unique", guard = "unique", ns = "10_RMM_26_10") {
  decl <- function(sym, kind) {
    switch(kind,
      unique = c(sprintf("char %s[64] = {0};", sym),
                 sprintf("__asm__(\".type %s, @gnu_unique_object\");", sym)),
      global = sprintf("char %s[64] = {0};", sym),
      weak = sprintf("__attribute__((weak)) char %s[64] = {0};", sym),
      undefined = sprintf("extern char %s[64];", sym),
      none = character()
    )
  }
  syms <- c(if (map != "none") p251r_map(ns), if (guard != "none") p251r_guard(ns))
  use <- if (length(syms)) paste(sprintf("%s[0]", syms), collapse = " + ") else "0"
  c(decl(p251r_map(ns), map), decl(p251r_guard(ns), guard),
    sprintf("int use_rmm_map(void) { return %s; }", use))
}

# Every binding needs libcudart.so.13 from the runtime (#313), so the library does,
# and its directory holds one.
p251r_elf <- function(name, ...) {
  d <- tempfile("p251r-elf-")
  dir.create(d)
  p179_cc(file.path(d, "libcudart.so.13"), "libcudart.so.13")
  p179_cc(file.path(d, paste0(name, ".so")), paste0(name, ".so"), code = p251r_rmm_code(...),
          needed = "libcudart.so.13", libdir = d)
}

p251r_check_elf <- function(lib) {
  p251r_run("check-elf", c("--max-glibc", "2.28", "--libs", dirname(lib), lib))
}

p251r_dynsyms <- function(lib) {
  paste(system2("readelf", c("--dyn-syms", "-W", shQuote(lib)), stdout = TRUE), collapse = "\n")
}

test_that("check-elf accepts a binding whose RMM resource map is GNU-unique, or only referenced", {
  p251r_skip_unless(c("bash", "cc", "readelf"))
  good <- p251r_elf("libgood")
  skip_if_not(grepl("UNIQUE", p251r_dynsyms(good), fixed = TRUE),
              "this toolchain does not make GNU-unique symbols")
  res <- p251r_check_elf(good)
  expect_identical(res$status, 0L, info = res$stderr)

  # another RMM release's inline namespace
  res <- p251r_check_elf(p251r_elf("libnewer", ns = "10_RMM_27_02"))
  expect_identical(res$status, 0L, info = res$stderr)

  # a binding that only refers to librmm's map shares it by construction
  res <- p251r_check_elf(p251r_elf("libref", map = "undefined", guard = "none"))
  expect_identical(res$status, 0L, info = res$stderr)
})

test_that("check-elf refuses a binding whose RMM resource map or its guard is an ordinary or weak symbol", {
  p251r_skip_unless(c("bash", "cc", "readelf"))
  skip_if_not(grepl("UNIQUE", p251r_dynsyms(p251r_elf("libprobe")), fixed = TRUE),
              "this toolchain does not make GNU-unique symbols")
  cases <- list(
    global_map = list(map = "global", guard = "unique"),
    weak_map = list(map = "weak", guard = "unique"),
    global_both = list(map = "global", guard = "global"),
    global_guard = list(map = "unique", guard = "global")
  )
  for (case in names(cases)) {
    lib <- do.call(p251r_elf, c(list(paste0("lib", gsub("_", "", case))), cases[[case]]))
    res <- p251r_check_elf(lib)
    expect_false(res$status == 0L, info = case)
    expect_match(res$stderr, "device_id_to_resource", fixed = TRUE, info = case)
    expect_match(res$stderr, "unique", ignore.case = TRUE, info = case)
  }
})

test_that("check-elf refuses a binding with no RMM resource map at all, so a rename can't pass unseen", {
  p251r_skip_unless(c("bash", "cc", "readelf"))
  res <- p251r_check_elf(p251r_elf("libnone", map = "none", guard = "none"))
  expect_false(res$status == 0L)
  expect_match(res$stderr, "device_id_to_resource", fixed = TRUE)
})

# --- tools/runtime-check: runtime libraries mapped from the cache ---------------------

# The R code of a helper tools/runtime-check writes into DIR/r/ (a quoted heredoc).
p251r_heredoc <- function(name) {
  lines <- readLines(file.path(p251r_root(), "tools", "runtime-check"), warn = FALSE)
  start <- which(lines == sprintf("  cat > \"$out/r/%s\" <<'R'", name))
  expect_length(start, 1L)
  end <- start + which(lines[-seq_len(start)] == "R")[[1L]]
  lines[(start + 1L):(end - 1L)]
}

# mapped_outside_cache() as managed.R defines it, evaluated on its own.
p251r_mapped_outside_cache <- function() {
  code <- parse(text = p251r_heredoc("managed.R"), keep.source = FALSE)
  def <- Filter(function(e) {
    is.call(e) && (identical(e[[1L]], as.name("<-")) || identical(e[[1L]], as.name("="))) &&
      identical(e[[2L]], as.name("mapped_outside_cache"))
  }, as.list(code))
  expect_length(def, 1L)
  env <- new.env(parent = baseenv())
  eval(def[[1L]], env)
  env$mapped_outside_cache
}

# /proc/self/maps lines: three mappings of each file, and the anonymous ones.
p251r_maps <- function(paths) {
  i <- 0L
  file_lines <- unlist(lapply(paths, function(p) {
    vapply(c("r--p", "r-xp", "rw-p"), function(perm) {
      i <<- i + 1L
      sprintf("7f%010x-7f%010x %s %08x 103:02 %-8d                   %s",
              i * 4096L, (i + 1L) * 4096L, perm, 0L, 1000000L + i, p)
    }, "")
  }))
  c("55d0c0a00000-55d0c0a21000 rw-p 00000000 00:00 0                          [heap]",
    file_lines,
    "7f0000100000-7f0000200000 rw-p 00000000 00:00 0 ",
    "7ffd5a1f0000-7ffd5a212000 rw-p 00000000 00:00 0                          [stack]",
    "7ffd5a3fc000-7ffd5a3fe000 r-xp 00000000 00:00 0                          [vdso]")
}

p251r_cache <- "/home/someone/R cache/cuplyr"
p251r_runtime_lib <- file.path(p251r_cache, "runtime-v1", "linux-x86_64", "0123456789abcdef", "lib")
p251r_binding_lib <- file.path(p251r_cache, "bindings-v1", "linux-x86_64", "r-4.6", "89abcdef01234567",
                               "0123456789abcdef", "lib")
p251r_libs <- c("libcudf.so", "librmm.so", "libkvikio.so", "libzstd-0d65387f.so.1.5.7",
                "librapids_logger.so", "libnvcomp.so.5", "libnvrtc.so.13", "libnvrtc-builtins.so.13.3",
                "libnvJitLink.so.13", "cuplyr.so")
p251r_system <- c("/usr/lib/libc.so.6", "/usr/lib/libstdc++.so.6", "/usr/lib/R/lib/libR.so",
                  "/usr/lib/libcuda.so.1", "/usr/lib/libzstd.so.1", "/usr/lib/libm.so.6")
p251r_good_paths <- c(file.path(p251r_runtime_lib, setdiff(p251r_libs, "cuplyr.so")),
                      file.path(p251r_binding_lib, "cuplyr.so"))

test_that("mapped_outside_cache() passes a process whose runtime libraries all come from the cache", {
  skip_if_not(file.exists(file.path(p251r_root(), "tools", "runtime-check")))
  f <- p251r_mapped_outside_cache()
  got <- f(p251r_maps(c(p251r_system, p251r_good_paths)), p251r_cache, p251r_libs)
  expect_length(got, 0L)
})

test_that("mapped_outside_cache() names a runtime library mapped from outside the cache", {
  skip_if_not(file.exists(file.path(p251r_root(), "tools", "runtime-check")))
  f <- p251r_mapped_outside_cache()
  check <- function(extra) {
    f(p251r_maps(c(p251r_system, p251r_good_paths, extra)), p251r_cache, p251r_libs)
  }
  # a conda environment's libcudf on LD_LIBRARY_PATH
  expect_setequal(check("/opt/conda/envs/rapids/lib/libcudf.so"), "/opt/conda/envs/rapids/lib/libcudf.so")
  # the same library under another version suffix
  expect_setequal(check("/usr/local/cuda/lib64/libnvrtc.so.12"), "/usr/local/cuda/lib64/libnvrtc.so.12")
  # a development build of the binding
  expect_setequal(check("/home/someone/cuplyr/inst/binding/cuplyr.so"),
                  "/home/someone/cuplyr/inst/binding/cuplyr.so")
  # a directory next to the cache whose name starts like it is not in it
  sibling <- file.path(paste0(p251r_cache, "-old"), "runtime-v1", "linux-x86_64", "fedcba9876543210",
                       "lib", "librmm.so")
  expect_setequal(check(sibling), sibling)
  # several at once
  two <- c("/opt/conda/lib/libkvikio.so", "/opt/conda/lib/libnvJitLink.so.13")
  expect_setequal(check(two), two)
})

test_that("the managed step checks every mapped runtime library with mapped_outside_cache()", {
  skip_if_not(file.exists(file.path(p251r_root(), "tools", "runtime-check")))
  code <- parse(text = p251r_heredoc("managed.R"), keep.source = FALSE)
  # called (not only defined) by the script, on /proc/self/maps
  calls <- Filter(function(e) {
    !(is.call(e) && identical(e[[1L]], as.name("<-")) && identical(e[[2L]], as.name("mapped_outside_cache"))) &&
      "mapped_outside_cache" %in% all.names(e)
  }, as.list(code))
  expect_gte(length(calls), 1L)
  txt <- paste(p251r_heredoc("managed.R"), collapse = "\n")
  expect_match(txt, "/proc/self/maps", fixed = TRUE)
  # the library names come from the installed runtime and binding
  expect_match(txt, "runtime_path", fixed = TRUE)
  expect_match(txt, "binding_path", fixed = TRUE)
})

# --- tools/binding/check-provenance ---------------------------------------------------

p251r_columns <- c("platform", "r_version", "cuplyr_version", "source_sha256", "runtime_id",
                   "filename", "url", "size", "sha256", "members")

# A `gh` that records its arguments in $FAKE_GH_LOG, one call per line, and
# answers only `gh attestation verify`: it fails for a zip whose file name is in
# $FAKE_GH_REFUSE (space-separated) and passes otherwise. Any other command fails.
p251r_fake_gh <- function() {
  shim <- tempfile("p251r-gh-")
  dir.create(shim)
  writeLines(c(
    "#!/bin/sh",
    'echo "$*" >> "$FAKE_GH_LOG"',
    'if [ "$1 $2" != "attestation verify" ]; then echo "fake gh: unexpected command: $*" >&2; exit 3; fi',
    'for a in "$@"; do',
    '  case "$a" in',
    '    *.zip) for r in ${FAKE_GH_REFUSE:-}; do',
    '             if [ "$(basename "$a")" = "$r" ]; then echo "Error: no attestation for $a" >&2; exit 1; fi',
    "           done ;;",
    "  esac",
    "done",
    'echo "Loaded 1 attestation from GitHub API"',
    "exit 0"
  ), file.path(shim, "gh"))
  Sys.chmod(file.path(shim, "gh"), "755")
  shim
}

p251r_tag <- "binding-0.3.0"
p251r_commit <- "0123456789abcdef0123456789abcdef01234567"

# A draft release's zips in a directory of their own, and the lockfile branch's
# binding.tsv that describes them (plus, if asked, a row of another release).
p251r_release <- function(minors = c("4.3", "4.4", "4.5", "4.6"), other_row = FALSE) {
  zips <- tempfile("p251r-zips-")
  dir.create(zips)
  rows <- character()
  for (m in minors) {
    file <- sprintf("cuplyr-binding-0.3.0-r%s-linux-x86_64.zip", m)
    path <- file.path(zips, file)
    writeBin(as.raw(c(0x50, 0x4b, 0x03, 0x04, as.integer(charToRaw(m)), rep(0:255, 2L))), path)
    rows <- c(rows, paste("linux-x86_64", m, "0.3.0", p251r_hash("a"), "0123456789abcdef", file,
                          paste0("https://github.com/o/r/releases/download/", p251r_tag, "/", file),
                          sprintf("%.0f", file.size(path)), p251r_sha(path),
                          paste0("cuplyr.so=", p251r_hash("c")), sep = "\t"))
  }
  if (other_row) {
    file <- "cuplyr-binding-0.3.0-r4.6-linux-aarch64.zip"
    rows <- c(rows, paste("linux-aarch64", "4.6", "0.3.0", p251r_hash("a"), "0123456789abcdef", file,
                          paste0("https://github.com/o/r/releases/download/binding-aarch64-0.3.0/", file),
                          "123", p251r_hash("d"), paste0("cuplyr.so=", p251r_hash("c")), sep = "\t"))
  }
  tsv <- file.path(tempfile("p251r-lock-"), "binding.tsv")
  dir.create(dirname(tsv))
  writeLines(c(paste(p251r_columns, collapse = "\t"), rows), tsv)
  list(zips = zips, rows = tsv)
}

p251r_provenance <- function(rel, refuse = "", args = NULL) {
  gh <- p251r_fake_gh()
  log <- tempfile("p251r-ghlog-")
  file.create(log)
  args <- args %||% c("--repo", "o/r", "--tag", p251r_tag, "--commit", p251r_commit,
                      "--rows", rel$rows, rel$zips)
  res <- p251r_run("check-provenance", args,
                   env = c(paste0("PATH=", shQuote(gh), ":\"$PATH\""), paste0("FAKE_GH_LOG=", shQuote(log)),
                           paste0("FAKE_GH_REFUSE=", shQuote(refuse))))
  res$gh <- readLines(log, warn = FALSE)
  res
}

test_that("check-provenance verifies every zip's attestation against the repository, the workflow, the tag and its commit", {
  p251r_skip_unless(c("bash", "sha256sum"))
  rel <- p251r_release(other_row = TRUE)
  res <- p251r_provenance(rel)
  expect_identical(res$status, 0L, info = paste(res$stdout, res$stderr, sep = "\n"))
  expect_length(res$gh, 4L)
  for (z in list.files(rel$zips, full.names = TRUE)) {
    line <- res$gh[grepl(basename(z), res$gh, fixed = TRUE)]
    expect_length(line, 1L)
    expect_match(line, "^attestation verify ")
    for (flag in c("--repo o/r", "--signer-workflow o/r/.github/workflows/binding.yaml",
                   paste0("--source-ref refs/tags/", p251r_tag), paste0("--source-digest ", p251r_commit))) {
      expect_match(line, flag, fixed = TRUE, info = flag)
    }
  }
})

test_that("check-provenance fails when a zip has no valid attestation, and names it", {
  p251r_skip_unless(c("bash", "sha256sum"))
  rel <- p251r_release()
  res <- p251r_provenance(rel, refuse = "cuplyr-binding-0.3.0-r4.5-linux-x86_64.zip")
  expect_false(res$status == 0L)
  expect_match(res$stderr, "cuplyr-binding-0.3.0-r4.5-linux-x86_64.zip", fixed = TRUE)
})

test_that("check-provenance fails when the zips and the lockfile branch's rows don't match", {
  p251r_skip_unless(c("bash", "sha256sum"))
  # a zip whose bytes are not the ones its row pins
  rel <- p251r_release()
  z <- file.path(rel$zips, "cuplyr-binding-0.3.0-r4.4-linux-x86_64.zip")
  con <- file(z, "ab")
  writeBin(as.raw(0x00), con)
  close(con)
  res <- p251r_provenance(rel)
  expect_false(res$status == 0L)
  expect_match(res$stderr, basename(z), fixed = TRUE)

  # a zip no row describes
  rel <- p251r_release()
  extra <- file.path(rel$zips, "cuplyr-binding-0.3.0-r4.7-linux-x86_64.zip")
  writeBin(as.raw(1:10), extra)
  res <- p251r_provenance(rel)
  expect_false(res$status == 0L)
  expect_match(res$stderr, basename(extra), fixed = TRUE)

  # a row of the release whose zip is not there
  rel <- p251r_release()
  gone <- file.path(rel$zips, "cuplyr-binding-0.3.0-r4.3-linux-x86_64.zip")
  unlink(gone)
  res <- p251r_provenance(rel)
  expect_false(res$status == 0L)
  expect_match(res$stderr, basename(gone), fixed = TRUE)

  # no zips at all
  rel <- p251r_release()
  unlink(list.files(rel$zips, full.names = TRUE))
  expect_false(p251r_provenance(rel)$status == 0L)
})

test_that("check-provenance refuses incomplete or malformed arguments", {
  p251r_skip_unless(c("bash", "sha256sum"))
  rel <- p251r_release()
  base <- c("--repo", "o/r", "--tag", p251r_tag, "--commit", p251r_commit, "--rows", rel$rows, rel$zips)
  drop <- function(opt) {
    i <- which(base == opt)
    base[-c(i, i + 1L)]
  }
  set <- function(opt, value) {
    x <- base
    x[which(x == opt) + 1L] <- value
    x
  }
  cases <- list(no_repo = drop("--repo"), no_tag = drop("--tag"), no_commit = drop("--commit"),
                no_rows = drop("--rows"), no_dir = head(base, -1L),
                short_commit = set("--commit", "0123456"), bad_repo = set("--repo", "not a repo"))
  for (case in names(cases)) {
    res <- p251r_provenance(rel, args = cases[[case]])
    expect_false(res$status == 0L, info = case)
    expect_length(res$gh, 0L)
  }
})

test_that("tools/runtime-check --release checks the provenance after the download and before any install", {
  root <- p251r_root()
  lines <- readLines(file.path(root, "tools", "runtime-check"), warn = FALSE)
  code <- !grepl("^\\s*#", lines)
  download <- which(code & grepl("^\\s*gh release download ", lines))
  provenance <- which(code & grepl("check-provenance", lines, fixed = TRUE))
  install <- which(code & grepl("^\\s*(if\\s+!?\\s*)?\\{?\\s*install_into ", lines))
  expect_length(download, 1L)
  expect_gte(length(provenance), 1L)
  expect_gte(length(install), 1L)
  expect_true(any(provenance > download & provenance < min(install)),
              info = sprintf("download at %s, check-provenance at %s, first install at %s",
                             paste(download, collapse = ","), paste(provenance, collapse = ","), min(install)))
})

test_that("tools/runtime-check --dry-run --release plans the attestation check", {
  root <- p251r_root()
  skip_unless_git_checkout(root)
  p251r_skip_unless(c("bash", "git"))
  out <- file.path(withr::local_tempdir("p251r-out-"), "check")
  res <- p251r_sh(paste("env -u CUPLYR_BINDING bash", shQuote(file.path(root, "tools", "runtime-check")),
                        "--out", shQuote(out), "--release", p251r_tag, "--dry-run"), dir = root)
  expect_identical(res$status, 0L, info = paste(res$stdout, res$stderr, sep = "\n"))
  plan <- res$stdout[startsWith(res$stdout, "provenance ")]
  expect_length(plan, 1L)
  expect_match(plan, "attestation", fixed = TRUE)
  # the GPU steps are unchanged
  steps <- sub(" .*$", "", substring(res$stdout[startsWith(res$stdout, "step ")], 6L))
  expect_identical(steps, c("install", "managed", "suite", "conformance", "perf", "upgrade"))
  expect_false(dir.exists(out))
})

# --- RELEASING.md --------------------------------------------------------------------

p251r_releasing <- function() readLines(file.path(p251r_root(), ".github", "RELEASING.md"), warn = FALSE)

# The text of the section under the heading `heading` (exact line), up to the
# next heading of the same or a higher level.
p251r_section <- function(lines, heading) {
  at <- which(lines == heading)
  expect_length(at, 1L)
  if (length(at) != 1L) return("")
  level <- nchar(sub(" .*$", "", heading))
  heads <- grep(sprintf("^#{1,%d} ", level), lines)
  # headings inside fenced code blocks don't count
  fence <- cumsum(grepl("^\\s*```", lines)) %% 2L == 1L
  heads <- heads[!fence[heads]]
  end <- c(heads[heads > at], length(lines) + 1L)[[1L]]
  paste(lines[at:(end - 1L)], collapse = "\n")
}

test_that("RELEASING.md verifies the zips' attestations as a step of cutting a release", {
  sec <- p251r_section(p251r_releasing(), "## Cutting a binding release")
  expect_match(sec, "gh attestation verify", fixed = TRUE)
  # before the lockfile pull request is merged: in the release check of the draft
  at_verify <- regexpr("gh attestation verify", sec, fixed = TRUE)
  at_check <- regexpr("tools/runtime-check --release binding-0.3.0", sec, fixed = TRUE)
  expect_true(at_verify > 0L && at_check > 0L)
})

test_that("RELEASING.md proposes how the bot's lockfile pull request is gated", {
  lines <- p251r_releasing()
  sec <- p251r_section(lines, "## Gating the lockfile pull request")
  for (needle in c("proposed", "github-actions[bot]", "GPU merge gate", "feat/lock-binding-0.3.0")) {
    expect_match(sec, needle, fixed = TRUE, info = needle)
  }
  # a maintainer re-commits the rows on a branch of their own, cut from main
  expect_match(sec, "origin/main", fixed = TRUE)
  expect_match(sec, "git commit", fixed = TRUE)
  expect_match(sec, "inst/runtime/binding.tsv", fixed = TRUE)
  branches <- regmatches(sec, gregexpr("feat/[A-Za-z0-9._<>-]+", sec))[[1L]]
  expect_true(any(!startsWith(branches, "feat/lock-")),
              info = paste("feat/ branches named:", paste(unique(branches), collapse = ", ")))
  # the release steps point to it
  steps <- p251r_section(lines, "## Cutting a binding release")
  expect_match(steps, "Gating the lockfile pull request", fixed = TRUE)
})
