# #313: the licences of what the downloaded binding is built from.
#   - tools/binding/pack-binding writes a third zip member, THIRD-PARTY-LICENSES.txt,
#     made from cuplyr's licence, inst/COPYRIGHTS and the licence texts in
#     tools/binding/licenses/;
#   - binding-row pins it in the row's members, check-rows checks it;
#   - cuplyr_install() refuses a binding zip whose licence file is missing, empty
#     or a symlink, and copies it into the cache beside the binding;
#   - DESCRIPTION has `Copyright: file inst/COPYRIGHTS`, and the file says what
#     the binding is compiled against;
#   - ?cuplyr_install, the README and NEWS say so.
#
# No GPU, no network. The installer runs against fake wheels and zips served from
# file:// URLs into a temporary CUPLYR_CACHE_DIR (helper-parity-179.R); nothing is
# written outside temporary directories. Everything needs a source checkout
# (tools/ and .github/ are not shipped), so it skips elsewhere.

p313_root <- function() {
  root <- testthat::test_path("..", "..")
  if (!file.exists(file.path(root, "DESCRIPTION")) ||
      !dir.exists(file.path(root, "tools", "binding"))) {
    testthat::skip("not in a source checkout; tools/ is not shipped")
  }
  normalizePath(root)
}

p313_skip_unless <- function(tools) {
  skip_if_not(identical(Sys.info()[["sysname"]], "Linux"), "Linux only")
  for (tool in tools) skip_if(!nzchar(Sys.which(tool)), paste(tool, "not available"))
}

# Run a tools/binding/ script: list(status, stdout, stderr).
p313_run <- function(name, args = character(), env = character(), umask = "022") {
  path <- file.path(p313_root(), "tools", "binding", name)
  if (!file.exists(path)) stop("tools/binding/", name, " does not exist", call. = FALSE)
  out <- tempfile("p313-out-")
  err <- tempfile("p313-err-")
  cmd <- paste(c(sprintf("umask %s;", umask), env, "exec bash", shQuote(path),
                 vapply(args, shQuote, "")), collapse = " ")
  status <- suppressWarnings(system2("bash", c("-c", shQuote(cmd)), stdout = out, stderr = err))
  list(status = as.integer(status), stdout = readLines(out, warn = FALSE),
       stderr = paste(readLines(err, warn = FALSE), collapse = "\n"))
}

p313_sha <- function(path) sub(" .*$", "", system2("sha256sum", shQuote(path), stdout = TRUE)[[1L]])

p313_text <- function(path) paste(readLines(path, warn = FALSE), collapse = "\n")

p313_lic <- "THIRD-PARTY-LICENSES.txt"

p313_epoch <- "SOURCE_DATE_EPOCH=1764547200" # 2025-12-01 00:00:00 UTC

# A pack directory: binding.dcf and cuplyr.so.
p313_pack_dir <- function(mtime = as.POSIXct("2021-03-04 05:06:08", tz = "UTC"),
                          mode_so = "755", mode_dcf = "644") {
  d <- tempfile("p313-pack-")
  dir.create(d)
  writeBin(as.raw(c(0x7f, 0x45, 0x4c, 0x46, rep(0:255, 4L))), file.path(d, "cuplyr.so"))
  writeLines(c("Package: cuplyr", "Version: 0.3.0", "R-Minor: 4.6"), file.path(d, "binding.dcf"))
  Sys.chmod(file.path(d, "cuplyr.so"), mode_so, use_umask = FALSE)
  Sys.chmod(file.path(d, "binding.dcf"), mode_dcf, use_umask = FALSE)
  Sys.setFileTime(file.path(d, c("cuplyr.so", "binding.dcf")), mtime)
  d
}

p313_zip_names <- function(zip) system2("unzip", c("-Z1", shQuote(zip)), stdout = TRUE)

p313_member_text <- function(zip, member) {
  paste(system2("unzip", c("-p", shQuote(zip), shQuote(member)), stdout = TRUE), collapse = "\n")
}

# A zip made with zip(1) from the named files (name inside -> content); `links`:
# name inside -> link target, stored as symlinks (zip -y).
p313_raw_zip <- function(zip, files = list(), links = character()) {
  stage <- tempfile("p313-stage-")
  dir.create(stage)
  for (nm in names(files)) {
    if (is.raw(files[[nm]])) writeBin(files[[nm]], file.path(stage, nm))
    else file.copy(files[[nm]], file.path(stage, nm))
  }
  for (nm in names(links)) file.symlink(links[[nm]], file.path(stage, nm))
  zip <- normalizePath(zip, mustWork = FALSE)
  unlink(zip)
  withr::with_dir(stage, system2("zip", c("-q", "-X", "-y", shQuote(zip), shQuote(c(names(files), names(links)))),
                                 stdout = FALSE, stderr = FALSE))
  unlink(stage, recursive = TRUE)
  if (!file.exists(zip)) stop("zip failed for ", zip)
  zip
}

p313_raw_sha <- function(bytes) {
  f <- tempfile("p313-bytes-")
  writeBin(bytes, f)
  p313_sha(f)
}

# --- pack-binding -------------------------------------------------------------------

test_that("pack-binding writes binding.dcf, cuplyr.so and THIRD-PARTY-LICENSES.txt, the same bytes every time", {
  p313_skip_unless(c("zip", "unzip", "sha256sum"))
  d1 <- p313_pack_dir(as.POSIXct("2020-01-02 03:04:05", tz = "UTC"))
  d2 <- p313_pack_dir(as.POSIXct("2024-06-07 08:09:10", tz = "UTC"), "700", "600")
  z1 <- tempfile(fileext = ".zip")
  z2 <- tempfile(fileext = ".zip")
  r1 <- p313_run("pack-binding", c(z1, d1), env = c(p313_epoch, "TZ=UTC"))
  r2 <- p313_run("pack-binding", c(z2, d2), env = c(p313_epoch, "TZ=Asia/Tokyo"), umask = "077")
  expect_identical(r1$status, 0L, info = r1$stderr)
  expect_identical(r2$status, 0L, info = r2$stderr)
  expect_identical(p313_sha(z1), p313_sha(z2))
  # exactly the three, in this order; the pack directory is left as it was
  expect_identical(p313_zip_names(z1), c("binding.dcf", "cuplyr.so", p313_lic))
  expect_setequal(list.files(d1, all.files = TRUE, no.. = TRUE), c("binding.dcf", "cuplyr.so"))
  info <- system2("unzip", c("-Z", "-T", shQuote(z1)), stdout = TRUE)
  lic_line <- grep(paste0(" ", p313_lic, "$"), info, value = TRUE)
  expect_length(lic_line, 1L)
  expect_match(lic_line, "^-rw-r--r--")
  expect_match(lic_line, " 20251201\\.000000 ")
})

test_that("THIRD-PARTY-LICENSES.txt is cuplyr's licence, then inst/COPYRIGHTS, then the licence texts", {
  p313_skip_unless(c("zip", "unzip", "sha256sum"))
  root <- p313_root()
  z <- tempfile(fileext = ".zip")
  res <- p313_run("pack-binding", c(z, p313_pack_dir()), env = p313_epoch)
  expect_identical(res$status, 0L, info = res$stderr)
  text <- p313_member_text(z, p313_lic)

  own <- p313_text(file.path(root, "LICENSE.md"))
  copyrights <- p313_text(file.path(root, "inst", "COPYRIGHTS"))
  texts <- sort(list.files(file.path(root, "tools", "binding", "licenses"), full.names = TRUE),
                method = "radix")
  expect_gt(length(texts), 0L)
  at <- function(piece) regexpr(piece, text, fixed = TRUE)[[1L]]
  expect_gt(at(own), 0L)
  expect_gt(at(copyrights), at(own))
  last <- at(copyrights)
  for (f in texts) {
    pos <- at(p313_text(f))
    expect_gt(pos, last, label = basename(f))
    last <- pos
  }
  # the licences of the components compiled into the binding
  for (needle in c("Apache License", "LLVM Exceptions", "Redistribution and use in source and binary forms",
                   "Boost Software License", "GNU GENERAL PUBLIC LICENSE", "End User License Agreement")) {
    expect_true(grepl(needle, text, fixed = TRUE), label = needle)
  }
})

test_that("pack-binding refuses a licence file or another extra file in its directory, and a missing cuplyr.so", {
  p313_skip_unless(c("zip", "unzip", "sha256sum"))
  z <- tempfile(fileext = ".zip")
  with_lic <- p313_pack_dir()
  writeLines("not the generated one", file.path(with_lic, p313_lic))
  expect_false(p313_run("pack-binding", c(z, with_lic), env = p313_epoch)$status == 0L)
  expect_false(file.exists(z))

  extra <- p313_pack_dir()
  writeLines("x", file.path(extra, "notes.txt"))
  expect_false(p313_run("pack-binding", c(z, extra), env = p313_epoch)$status == 0L)
  expect_false(file.exists(z))

  missing <- p313_pack_dir()
  unlink(file.path(missing, "cuplyr.so"))
  expect_false(p313_run("pack-binding", c(z, missing), env = p313_epoch)$status == 0L)
  expect_false(file.exists(z))
})

# --- binding-row, check-rows -----------------------------------------------------------

p313_rid <- function() {
  res <- p313_run("runtime-id", file.path(p313_root(), "inst", "runtime", "linux-x86_64.tsv"))
  stopifnot(identical(res$status, 0L))
  res$stdout
}

p313_row_args <- function(zip, minor = "4.6") {
  c("--zip", zip, "--r-version", minor, "--cuplyr-version", "0.3.0", "--source-sha256", strrep("a", 64L),
    "--runtime-id", p313_rid(), "--url-base", "https://example.org/releases/download/binding-0.3.0")
}

test_that("binding-row pins cuplyr.so and THIRD-PARTY-LICENSES.txt, and refuses a zip without the licence", {
  p313_skip_unless(c("zip", "unzip", "sha256sum"))
  d <- p313_pack_dir()
  zip <- file.path(tempfile("p313-zipdir-"), "cuplyr-binding-0.3.0-r4.6-linux-x86_64.zip")
  dir.create(dirname(zip))
  expect_identical(p313_run("pack-binding", c(zip, d), env = p313_epoch)$status, 0L)
  res <- p313_run("binding-row", p313_row_args(zip))
  expect_identical(res$status, 0L, info = res$stderr)
  fields <- strsplit(res$stdout[[1L]], "\t", fixed = TRUE)[[1L]]
  expect_length(fields, 10L)
  out <- tempfile("p313-unz-")
  utils::unzip(zip, exdir = out)
  expect_identical(fields[[10L]], paste0("cuplyr.so=", p313_sha(file.path(out, "cuplyr.so")), ",",
                                         p313_lic, "=", p313_sha(file.path(out, p313_lic))))

  # the old two-member zip
  two <- p313_raw_zip(file.path(dirname(zip), "cuplyr-binding-0.3.0-r4.5-linux-x86_64.zip"),
                      list(binding.dcf = file.path(d, "binding.dcf"), cuplyr.so = file.path(d, "cuplyr.so")))
  bad <- p313_run("binding-row", p313_row_args(two, "4.5"))
  expect_false(bad$status == 0L)
  expect_match(bad$stderr, p313_lic, fixed = TRUE)
})

# One artifact directory (binding-r4.6/{binding.tsv, the zip}) as the build job leaves it.
p313_artifact <- function() {
  dir <- tempfile("p313-art-")
  art <- file.path(dir, "binding-r4.6")
  dir.create(art, recursive = TRUE)
  zip <- file.path(art, "cuplyr-binding-0.3.0-r4.6-linux-x86_64.zip")
  stopifnot(identical(p313_run("pack-binding", c(zip, p313_pack_dir()), env = p313_epoch)$status, 0L))
  row <- p313_run("binding-row", p313_row_args(zip))
  stopifnot(identical(row$status, 0L))
  writeLines(row$stdout, file.path(art, "binding.tsv"))
  list(dir = dir, art = art, zip = zip, row = row$stdout)
}

p313_check_rows <- function(dir) {
  p313_run("check-rows", c("--minors", "4.6", "--source-sha256", strrep("a", 64L),
                           "--runtime-id", p313_rid(), "--artifacts", dir, "--out", tempfile(fileext = ".tsv")))
}

# The row with its zip's size and sha256 brought up to date, and `members` as given.
p313_restamp <- function(row, zip, members) {
  f <- strsplit(row, "\t", fixed = TRUE)[[1L]]
  f[[8L]] <- sprintf("%.0f", file.size(zip))
  f[[9L]] <- p313_sha(zip)
  f[[10L]] <- members
  paste(f, collapse = "\t")
}

test_that("check-rows wants the three members in each zip, and the row's members to be the zip's", {
  p313_skip_unless(c("zip", "unzip", "sha256sum"))
  a <- p313_artifact()
  ok <- p313_check_rows(a$dir)
  expect_identical(ok$status, 0L, info = ok$stderr)

  # a zip without the licence file, its row otherwise right
  b <- p313_artifact()
  stage <- tempfile("p313-two-")
  utils::unzip(b$zip, exdir = stage)
  p313_raw_zip(b$zip, list(binding.dcf = file.path(stage, "binding.dcf"),
                           cuplyr.so = file.path(stage, "cuplyr.so")))
  writeLines(p313_restamp(b$row, b$zip, paste0("cuplyr.so=", p313_sha(file.path(stage, "cuplyr.so")))),
             file.path(b$art, "binding.tsv"))
  res <- p313_check_rows(b$dir)
  expect_false(res$status == 0L)
  expect_match(res$stderr, p313_lic, fixed = TRUE)

  # a row whose members are not the zip's (the licence's sha256 is another file's)
  c3 <- p313_artifact()
  f <- strsplit(c3$row, "\t", fixed = TRUE)[[1L]]
  members <- sub(paste0(p313_lic, "=[0-9a-f]{64}"), paste0(p313_lic, "=", strrep("e", 64L)), f[[10L]])
  writeLines(p313_restamp(c3$row, c3$zip, members), file.path(c3$art, "binding.tsv"))
  res <- p313_check_rows(c3$dir)
  expect_false(res$status == 0L)
  expect_match(res$stderr, p313_lic, fixed = TRUE)
})

# --- the installer ---------------------------------------------------------------------

# A binding zip for the fixture `fx`: cuplyr.so, binding.dcf and the licence file
# as `licence` says: "ok" (a text), "missing", "empty" or "symlink" (an entry
# that is a symlink to cuplyr.so). Returns the binding row (members as the
# installer will find them after unzipping).
p313_binding <- function(fx, licence = "ok") {
  dcf <- tempfile("p313-dcf-")
  writeLines(c("Package: cuplyr", "Version: 0.3.0"), dcf)
  files <- list(binding.dcf = dcf, cuplyr.so = fx$libs$so)
  links <- character()
  lic_sha <- NULL
  if (identical(licence, "ok")) {
    lic <- tempfile("p313-lic-")
    writeLines(c("cuplyr: Apache License 2.0", "", "Third-party components: a fake notice for the test."), lic)
    files[[p313_lic]] <- lic
    lic_sha <- p313_sha(lic)
  } else if (identical(licence, "empty")) {
    files[[p313_lic]] <- raw(0)
    lic_sha <- p313_raw_sha(raw(0))
  } else if (identical(licence, "symlink")) {
    links[[p313_lic]] <- "cuplyr.so"
    # what an extractor that does not make symlinks writes: the link's target
    lic_sha <- p313_raw_sha(charToRaw("cuplyr.so"))
  }
  zip <- p313_raw_zip(file.path(fx$srv, paste0("cuplyr-binding-313-", licence, "-linux-x86_64.zip")),
                      files, links)
  members <- paste0("cuplyr.so=", p313_sha(fx$libs$so))
  if (!is.null(lic_sha)) members <- paste0(members, ",", p313_lic, "=", lic_sha)
  row <- p179_binding_row(zip, fx$libs$so)
  row$members <- members
  list(row = row, zip = zip, licence = if (identical(licence, "ok")) files[[p313_lic]])
}

test_that("cuplyr_install() copies the binding's licence file into the cache beside the binding", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  b <- p313_binding(fx, "ok")
  p179_use_lock(p179_lock_dir(fx, binding_rows = b$row))

  info <- cuplyr_install(quiet = TRUE)

  expect_true(info$binding_installed)
  bdir <- info$binding_path
  copied <- file.path(bdir, p313_lic)
  expect_true(file.exists(copied))
  expect_identical(Sys.readlink(copied), "")
  expect_identical(p313_sha(copied), p313_sha(b$licence))
  # lib/ holds the binding and the runtime's libraries, not the notice
  expect_false(file.exists(file.path(bdir, "lib", p313_lic)))
  inv <- utils::read.delim(file.path(bdir, "inventory.tsv"), colClasses = "character")
  expect_true(p313_lic %in% inv$file)
  audit <- cuplyr_runtime_audit()
  expect_true(normalizePath(copied) %in% normalizePath(audit$path, mustWork = FALSE))
  expect_true(all(audit$status == "ok"), info = paste(audit$path, audit$status, collapse = "\n"))
})

test_that("cuplyr_install() refuses a binding zip without THIRD-PARTY-LICENSES.txt", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  b <- p313_binding(fx, "missing")
  p179_use_lock(p179_lock_dir(fx, binding_rows = b$row))

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error", regexp = p313_lic, fixed = TRUE)
  info <- cuplyr_backend_info()
  expect_true(info$runtime_installed)
  expect_false(info$binding_installed)
  expect_false(any(grepl("^\\.cuplyr-(staging|trash)-", list.files(ev$cache, all.files = TRUE))))

  # the same when the row names the file the zip lacks
  fx2 <- p179_fixture()
  ev2 <- p179_local_env()
  b2 <- p313_binding(fx2, "missing")
  b2$row$members <- paste0(b2$row$members, ",", p313_lic, "=", strrep("e", 64L))
  p179_use_lock(p179_lock_dir(fx2, binding_rows = b2$row))
  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error", regexp = p313_lic, fixed = TRUE)
  expect_false(cuplyr_backend_info()$binding_installed)
})

test_that("cuplyr_install() refuses an empty THIRD-PARTY-LICENSES.txt", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  b <- p313_binding(fx, "empty")
  p179_use_lock(p179_lock_dir(fx, binding_rows = b$row))

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error", regexp = p313_lic, fixed = TRUE)
  expect_false(cuplyr_backend_info()$binding_installed)
})

test_that("cuplyr_install() refuses a THIRD-PARTY-LICENSES.txt that is a symlink in the zip", {
  p179_skip_unless_tools()
  fx <- p179_fixture()
  ev <- p179_local_env()
  b <- p313_binding(fx, "symlink")
  listing <- system2("unzip", c("-Z", shQuote(b$zip)), stdout = TRUE)
  expect_match(grep(p313_lic, listing, value = TRUE, fixed = TRUE), "^l")
  p179_use_lock(p179_lock_dir(fx, binding_rows = b$row))

  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error", regexp = p313_lic, fixed = TRUE)
  expect_false(cuplyr_backend_info()$binding_installed)
})

# --- inst/COPYRIGHTS and DESCRIPTION ---------------------------------------------------

p313_lock_version <- function(package) {
  lock <- utils::read.delim(file.path(p313_root(), "inst", "runtime", "linux-x86_64.tsv"),
                            colClasses = "character", quote = "")
  v <- lock$version[lock$package == package]
  expect_length(v, 1L)
  v
}

test_that("DESCRIPTION points at inst/COPYRIGHTS, which ships with the package", {
  root <- p313_root()
  desc <- read.dcf(file.path(root, "DESCRIPTION"))
  expect_true("Copyright" %in% colnames(desc))
  expect_identical(unname(desc[1L, "Copyright"]), "file inst/COPYRIGHTS")
  path <- file.path(root, "inst", "COPYRIGHTS")
  expect_true(file.exists(path))
  expect_gt(file.size(path), 0)
  # not left out of the source package
  ignore <- readLines(file.path(root, ".Rbuildignore"), warn = FALSE)
  ignore <- ignore[nzchar(ignore)]
  expect_false(any(vapply(ignore, function(p) grepl(p, "inst/COPYRIGHTS", perl = TRUE), NA)))
})

test_that("inst/COPYRIGHTS says the package holds no compiled code and names what the binding is built from", {
  text <- gsub("[[:space:]]+", " ", p313_text(file.path(p313_root(), "inst", "COPYRIGHTS")))
  expect_match(text, "no compiled code", ignore.case = TRUE)
  expect_match(text, "runtime librar", ignore.case = TRUE)
  for (component in c("libcudf", "RMM", "CCCL", "Thrust", "CUB", "NVTX", "rapids-logger", "Rcpp", "CUDA runtime")) {
    expect_true(grepl(component, text, fixed = TRUE), label = component)
  }
  for (licence in c("Apache", "LLVM", "BSD-3-Clause", "Boost", "GPL", "NVIDIA")) {
    expect_true(grepl(licence, text, fixed = TRUE), label = licence)
  }
  expect_true(grepl(p313_lic, text, fixed = TRUE))
  # the versions are the runtime lock's
  for (package in c("libcudf-cu13", "librmm-cu13", "rapids-logger", "nvidia-cuda-runtime")) {
    v <- p313_lock_version(package)
    expect_true(grepl(v, text, fixed = TRUE), label = paste(package, v))
  }
})

test_that("Authors@R no longer names \"RAPIDS Team\" as a copyright holder, and names one", {
  desc <- read.dcf(file.path(p313_root(), "DESCRIPTION"))
  authors <- eval(parse(text = desc[1L, "Authors@R"]))
  names <- vapply(unclass(authors), function(p) paste(c(p$given, p$family), collapse = " "), "")
  expect_false(any(grepl("RAPIDS", names, fixed = TRUE)), info = paste(names, collapse = "; "))
  roles <- unlist(lapply(unclass(authors), `[[`, "role"))
  expect_true("cph" %in% roles)
})

# --- the docs -----------------------------------------------------------------------

p313_flat <- function(lines) gsub("[[:space:]]+", " ", paste(lines, collapse = " "))

test_that("?cuplyr_install says the download carries RAPIDS and NVIDIA software and where the licences are", {
  rd <- file.path(p313_root(), "man", "cuplyr_install.Rd")
  expect_true(file.exists(rd))
  text <- p313_flat(readLines(rd, warn = FALSE))
  expect_match(text, "RAPIDS.{0,40}NVIDIA")
  expect_match(text, "licen[cs]es", ignore.case = TRUE)
  expect_true(grepl("licenses/", text, fixed = TRUE))
  expect_true(grepl(p313_lic, text, fixed = TRUE))
})

test_that("the README's install section says the same", {
  lines <- readLines(file.path(p313_root(), "README.md"), warn = FALSE)
  start <- which(lines == "## Installation")
  expect_length(start, 1L)
  rest <- lines[-seq_len(start)]
  section <- p313_flat(rest[seq_len(c(grep("^## ", rest), length(rest) + 1L)[[1L]] - 1L)])
  expect_match(section, "RAPIDS.{0,40}NVIDIA")
  expect_true(grepl("licenses/", section, fixed = TRUE))
})

test_that("NEWS has the change under the development version, with the issue number", {
  lines <- readLines(file.path(p313_root(), "NEWS.md"), warn = FALSE)
  heads <- grep("^# ", lines)
  expect_match(lines[[heads[[1L]]]], "development version")
  dev <- p313_flat(lines[seq(heads[[1L]], if (length(heads) > 1L) heads[[2L]] - 1L else length(lines))])
  expect_true(grepl("(#313)", dev, fixed = TRUE))
  expect_true(grepl(p313_lic, dev, fixed = TRUE))
  expect_match(dev, "libcudart|CUDA runtime")
})
