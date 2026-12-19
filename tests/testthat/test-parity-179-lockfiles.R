# #179: the runtime lockfiles shipped in inst/runtime/, the lock generator,
# and the "nothing downloads unless cuplyr_install() is called" policy.

p179_inst <- function(...) {
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
  if (dir.exists(file.path(root, "inst"))) file.path(root, "inst", ...) else system.file(..., package = "cuplyr")
}

p179_root_or_skip <- function() {
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
  skip_if_not(dir.exists(file.path(root, "R")) && dir.exists(file.path(root, "tools")),
              "package source tree not available")
  root
}

p179_read_lock <- function(path) {
  utils::read.delim(path, colClasses = "character", quote = "", comment.char = "")
}

test_that("runtime.dcf pins RAPIDS 26.10.2, CUDA 13.3, the driver and glibc floors", {
  dcf <- read.dcf(p179_inst("runtime", "runtime.dcf"))
  expect_identical(nrow(dcf), 1L)
  expect_identical(unname(dcf[1, "Schema"]), "1")
  expect_identical(unname(dcf[1, "RAPIDS"]), "26.10.2")
  expect_identical(unname(dcf[1, "CUDA"]), "13.3")
  expect_identical(unname(dcf[1, "Minimum-glibc"]), "2.28")
  expect_match(unname(dcf[1, "Minimum-Driver"]), "^5[0-9]{2}\\.[0-9]+")
  expect_match(unname(dcf[1, "Platforms"]), "linux-x86_64", fixed = TRUE)
})

test_that("the wheel lock moved to inst/runtime/ with the #177 columns and pins", {
  path <- p179_inst("runtime", "linux-x86_64.tsv")
  expect_true(file.exists(path))
  expect_identical(readLines(path, n = 1L),
                   "role\tcomponent\tpackage\tversion\tfilename\turl\tsize\tsha256\tmembers")
  lock <- p179_read_lock(path)
  runtime <- lock[lock$role == "runtime", ]
  expect_setequal(runtime$package, c("libcudf-cu13", "librmm-cu13", "libkvikio-cu13",
                                     "rapids-logger", "nvidia-libnvcomp-cu13",
                                     "nvidia-cuda-nvrtc", "nvidia-nvjitlink", "nvidia-cuda-runtime"))
  expect_identical(runtime$version[runtime$package == "libcudf-cu13"], "26.10.2")
  expect_identical(lock$package[lock$role == "tool"], "patchelf")
  expect_true(all(lock$role %in% c("runtime", "build", "tool")))
  expect_true(all(startsWith(lock$url, "https://files.pythonhosted.org/")))
  expect_true(all(grepl("^[0-9a-f]{64}$", lock$sha256)))
  expect_true(all(grepl("^[0-9]+$", lock$size)))
  members <- unlist(strsplit(lock$members, ",", fixed = TRUE))
  expect_true(all(grepl("^[^=]+=[0-9a-f]{64}$", members)))
  libs <- basename(sub("=.*$", "", members))
  expect_false(any(grepl("^(libcuda\\.so|libcufile)", libs)))
  # the runtime members #177 found are needed, and only those
  rt_libs <- basename(sub("=.*$", "", unlist(strsplit(runtime$members, ",", fixed = TRUE))))
  expect_setequal(rt_libs, c("libcudf.so", "librmm.so", "libkvikio.so",
                             "libzstd-0d65387f.so.1.5.7", "librapids_logger.so",
                             "libnvcomp.so.5", "libnvrtc.so.13", "libnvrtc-builtins.so.13.3",
                             "libnvJitLink.so.13", "libcudart.so.13"))
})

test_that("binding.tsv exists with the documented columns", {
  path <- p179_inst("runtime", "binding.tsv")
  expect_true(file.exists(path))
  expect_identical(readLines(path, n = 1L),
                   "platform\tr_version\tcuplyr_version\tsource_sha256\truntime_id\tfilename\turl\tsize\tsha256\tmembers")
  lock <- p179_read_lock(path)
  if (nrow(lock) > 0L) {
    expect_true(all(lock$platform == "linux-x86_64"))
    expect_true(all(grepl("^[0-9]+\\.[0-9]+$", lock$r_version)))
    expect_true(all(startsWith(lock$url, "https://")))
    expect_true(all(grepl("^[0-9a-f]{64}$", c(lock$sha256, lock$source_sha256))))
    expect_true(all(grepl("^cuplyr\\.so=[0-9a-f]{64},THIRD-PARTY-LICENSES\\.txt=[0-9a-f]{64}$", lock$members)))
  }
})

test_that("the lock generator and fetch-wheels use the lock in inst/runtime/", {
  root <- p179_root_or_skip()
  expect_false(file.exists(file.path(root, "tools", "binding", "wheels-linux-x86_64.tsv")))
  for (script in c("lock-wheels", "fetch-wheels")) {
    txt <- readLines(file.path(root, "tools", "binding", script), warn = FALSE)
    expect_true(any(grepl("inst/runtime/linux-x86_64.tsv", txt, fixed = TRUE)), info = script)
  }
})

test_that("the four management functions are exported and documented", {
  ns <- getNamespaceExports("cuplyr")
  for (fn in c("cuplyr_install", "cuplyr_backend_info", "cuplyr_runtime_audit", "cuplyr_cache_clean")) {
    expect_true(fn %in% ns, info = fn)
  }
  root <- p179_root_or_skip()
  rd <- readLines(file.path(root, "man", "cuplyr_install.Rd"), warn = FALSE)
  txt <- paste(rd, collapse = " ")
  # the help page says the download happens only on this explicit call
  expect_match(txt, "explicit", ignore.case = TRUE)
  expect_match(txt, "CUPLYR_CACHE_DIR", fixed = TRUE)
  expect_match(txt, "CUPLYR_BACKEND_MIRROR", fixed = TRUE)
  expect_match(txt, "R_user_dir", fixed = TRUE)
  # examples never download (they are not run)
  ex <- sub("^.*\\\\examples\\{", "", txt)
  if (!identical(ex, txt)) {
    expect_match(ex, "\\\\dontrun\\{|if \\(FALSE\\)")
  }
})

test_that("only the installers download, and nothing at load time", {
  root <- p179_root_or_skip()
  files <- list.files(file.path(root, "R"), pattern = "\\.R$", full.names = TRUE)
  uses <- vapply(files, function(f) {
    any(grepl("download\\.file\\(", readLines(f, warn = FALSE)))
  }, logical(1))
  expect_true(all(basename(files[uses]) %in% c("runtime.R", "install.R")),
              info = paste(basename(files[uses]), collapse = ", "))
  zzz <- paste(readLines(file.path(root, "R", "zzz.R"), warn = FALSE), collapse = "\n")
  expect_false(grepl("cuplyr_install|download", zzz))
})
