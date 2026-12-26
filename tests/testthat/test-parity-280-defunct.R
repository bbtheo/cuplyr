# #280: install_cuplyr(), detect_environment() and diagnose_loader() are defunct.
# They stay exported, keep their signatures, and stop at once with lifecycle's
# defunct error naming the replacement, whatever the arguments. No package code
# writes outside the cache and the session's temporary directory. No GPU needed.

# The message of a condition as plain text: no ANSI styling, straight quotes.
p280_msg <- function(cnd) {
  msg <- conditionMessage(cnd)
  if (requireNamespace("cli", quietly = TRUE)) msg <- cli::ansi_strip(msg)
  gsub("[“”]", "\"", gsub("[‘’]", "'", msg))
}

# The old installer's internals. While any of them is in the package, calling
# the three functions would run it (install packages, rename files in a conda
# environment), so the tests fail without calling them.
p280_old_installer <- c(
  "disable_cuda_stubs", "register_library_paths", "configure_cloud_library_paths",
  "patch_makevars_for_cloud", "find_real_driver_lib", "validate_cloud_loader_resolution",
  "install_via_pixi", "install_via_conda", "install_via_system", "get_source_dir",
  "build_and_install_package", "install_environment", "detect_install_method"
)

p280_old_installer_present <- function() {
  intersect(p280_old_installer, ls(asNamespace("cuplyr"), all.names = TRUE))
}

# `expr` is lifecycle's defunct error, with each of `needles` in its message.
p280_expect_defunct <- function(expr, needles) {
  present <- p280_old_installer_present()
  if (length(present) > 0L) {
    fail(paste("not called: the old installer is still in the package:", toString(present)))
    return(invisible())
  }
  msg <- p280_msg(expect_error(expr, class = "defunctError"))
  for (n in needles) {
    expect_true(grepl(n, msg, fixed = TRUE), label = sprintf("the message names %s\n%s", n, msg))
  }
}

p280_install_needles <- c("install_cuplyr()", "cuplyr_install()", "install.packages(\"cuplyr\")",
                          "cuplyr_install(source = TRUE")

# --- the three functions stop --------------------------------------------------

test_that("install_cuplyr() is defunct and names install.packages() and cuplyr_install()", {
  p280_expect_defunct(install_cuplyr(), p280_install_needles)
  p280_expect_defunct(install_cuplyr(dry_run = TRUE), p280_install_needles)
  withr::local_envvar(CUPLYR_ENV = "colab")
  p280_expect_defunct(install_cuplyr(dry_run = TRUE), p280_install_needles)
  p280_expect_defunct(install_cuplyr(method = "system", dry_run = TRUE), p280_install_needles)
  p280_expect_defunct(install_cuplyr(method = "conda", dry_run = TRUE, verbose = TRUE),
                      p280_install_needles)
})

test_that("install_cuplyr() stops before it looks at any argument", {
  # every argument given, an invalid method among them: no match.arg() error,
  # no "unused argument" error, and no argument is evaluated
  p280_expect_defunct(
    install_cuplyr(method = "not-a-method", repo = "https://example.invalid/cuplyr.git", ref = "x",
                   conda_prefix = file.path(tempdir(), "p280-prefix"), configure_args = "--bogus",
                   dry_run = FALSE, verbose = TRUE),
    p280_install_needles
  )
  p280_expect_defunct(install_cuplyr(repo = stop("repo was evaluated")), p280_install_needles)
  p280_expect_defunct(install_cuplyr(conda_prefix = stop("conda_prefix was evaluated")),
                      p280_install_needles)
  expect_false(dir.exists(file.path(tempdir(), "p280-prefix")))
})

test_that("detect_environment() is defunct, also with an override or CUPLYR_ENV", {
  p280_expect_defunct(detect_environment(), "detect_environment()")
  p280_expect_defunct(detect_environment("colab"), "detect_environment()")
  p280_expect_defunct(detect_environment(override = stop("override was evaluated")),
                      "detect_environment()")
  withr::local_envvar(CUPLYR_ENV = "colab")
  p280_expect_defunct(detect_environment(), "detect_environment()")
})

test_that("diagnose_loader() is defunct and names cuplyr_backend_info()", {
  needles <- c("diagnose_loader()", "cuplyr_backend_info()")
  p280_expect_defunct(diagnose_loader(), needles)
  p280_expect_defunct(diagnose_loader(verbose = TRUE), needles)
  withr::local_envvar(CUPLYR_ENV = "colab")
  out <- utils::capture.output(p280_expect_defunct(diagnose_loader(), needles))
  expect_identical(out, character())
})

test_that("a defunct call changes no environment variable", {
  withr::local_envvar(CUPLYR_ENV = "colab")
  vars <- c("LD_LIBRARY_PATH", "R_LD_LIBRARY_PATH", "CONDA_PREFIX", "CUDF_HOME", "CUDA_HOME", "PATH")
  before <- Sys.getenv(vars, unset = NA)
  try(install_cuplyr(dry_run = TRUE), silent = TRUE)
  try(install_cuplyr(method = "system"), silent = TRUE)
  try(detect_environment(), silent = TRUE)
  try(diagnose_loader(), silent = TRUE)
  expect_identical(Sys.getenv(vars, unset = NA), before)
})

test_that("the three functions stay exported with their old signatures", {
  exports <- getNamespaceExports("cuplyr")
  expect_true(all(c("install_cuplyr", "detect_environment", "diagnose_loader") %in% exports))
  ns <- asNamespace("cuplyr")
  expect_identical(names(formals(get("install_cuplyr", ns))),
                   c("method", "repo", "ref", "conda_prefix", "configure_args", "dry_run", "verbose"))
  expect_identical(names(formals(get("detect_environment", ns))), "override")
  expect_identical(names(formals(get("diagnose_loader", ns))), "verbose")
})

# --- the helpers are gone ------------------------------------------------------------

test_that("the installer's system-changing helpers are no longer in the package", {
  expect_identical(p280_old_installer_present(), character())
})

# The value of each R string token in `text`.
p280_str_value <- function(text) {
  vapply(text, function(t) eval(parse(text = t)), character(1), USE.NAMES = FALSE)
}

# The one exception: cuplyr_ldconfig_libs() (R/runtime.R) runs `ldconfig -p`,
# which prints the dynamic linker's cache and writes nothing; it is how
# cuplyr_install() learns that the linker finds a libR.so (#310). The exception
# is pinned to the reviewed code: a top-level expression in a scanned file is
# exempt only when, parsed, it is identical to this copy (whitespace and
# comments make no difference, anything else does). Any other edit to the
# reader, another ldconfig run beside the `-p` one included, makes its ldconfig
# strings hits again, and ldconfig anywhere else is always a hit. Whoever
# changes the reader updates this copy in the same change, where review sees it.
p280_ldconfig_reader_pin <- c(
  'cuplyr_ldconfig_libs <- function() {',
  '  exe <- Sys.which("ldconfig")',
  '  if (!nzchar(exe)) {',
  '    exe <- Sys.glob(c("/sbin/ldconfig", "/usr/sbin/ldconfig"))[1L]',
  '  }',
  '  if (is.na(exe) || !nzchar(exe)) {',
  '    return(character())',
  '  }',
  '  out <- tryCatch(suppressWarnings(system2(exe, "-p", stdout = TRUE, stderr = FALSE)),',
  '                  error = function(e) character())',
  '  if (!is.null(attr(out, "status"))) character() else as.character(out)',
  '}'
)

# Parsed without source references, so that only the code is compared.
p280_parse_code <- function(text) {
  tryCatch(parse(text = text, keep.source = FALSE), error = function(e) NULL)
}

# The parse-data ids of every token inside a top-level expression of `pd` (one
# file's getParseData(), with text) that is the pinned reader; integer() when
# there is none.
p280_ldconfig_reader_ids <- function(pd) {
  pin <- p280_parse_code(p280_ldconfig_reader_pin)
  kids <- split(pd$id, pd$parent)
  descendants <- function(id) {
    out <- todo <- id
    while (length(todo)) {
      todo <- unlist(kids[as.character(todo)], use.names = FALSE)
      out <- c(out, todo)
    }
    out
  }
  ids <- integer()
  for (top in pd$id[pd$parent == 0L & pd$token != "COMMENT"]) {
    text <- pd$text[pd$id == top]
    if (!grepl("cuplyr_ldconfig_libs", text, fixed = TRUE)) next
    if (identical(p280_parse_code(text), pin)) ids <- c(ids, descendants(top))
  }
  ids
}

# The string constants and argument names of R code, comments (roxygen
# included) left out: one row per token, with the file it came from. `reader`
# is TRUE for a token inside the pinned cuplyr_ldconfig_libs().
p280_code_tokens <- function(files) {
  rows <- lapply(files, function(f) {
    pd <- utils::getParseData(parse(f, keep.source = TRUE), includeText = TRUE)
    reader <- p280_ldconfig_reader_ids(pd)
    pd <- pd[pd$token %in% c("STR_CONST", "SYMBOL_SUB"), c("id", "line1", "token", "text")]
    if (nrow(pd) == 0L) return(NULL)
    pd$file <- basename(f)
    pd$reader <- pd$id %in% reader
    pd$value <- pd$text
    str <- pd$token == "STR_CONST"
    pd$value[str] <- p280_str_value(pd$text[str])
    pd
  })
  do.call(rbind, rows)
}

# "file:line: what" for every place in `files` that would change the machine:
# ldconfig, the loader configuration or any other path under /etc (reading
# /etc/os-release is allowed), R CMD INSTALL, a clone, a renamed CUDA stub, or
# setting the loader's search path for the session (an argument named
# LD_LIBRARY_PATH, as in Sys.setenv(LD_LIBRARY_PATH = ...); reading it with
# Sys.getenv() is allowed).
p280_system_writes <- function(files) {
  tok <- p280_code_tokens(files)
  if (is.null(tok)) return(character())
  str <- tok$token == "STR_CONST"
  bad <- (str & (grepl("ldconfig|ld\\.so\\.conf|CMD INSTALL|git clone|\\.disabled\\b", tok$value) |
                   tok$value %in% c("INSTALL", "clone") |
                   (grepl("^/etc/", tok$value) & tok$value != "/etc/os-release"))) |
    (!str & tok$value %in% c("LD_LIBRARY_PATH", "R_LD_LIBRARY_PATH"))
  bad <- bad & !tok$reader
  sprintf("%s:%d: %s", tok$file[bad], tok$line1[bad], tok$value[bad])
}

test_that("the scan finds every kind of system change it looks for", {
  f <- withr::local_tempfile(fileext = ".R")
  writeLines(c(
    "a <- function() {",
    "  writeLines('x', '/etc/ld.so.conf.d/00-cuplyr-rapids.conf')",
    "  system2('ldconfig')",
    "  system2('R', c('CMD', 'INSTALL', '.'))",
    "  system2('git', c('clone', 'https://example.invalid'))",
    "  file.rename('libcuda.so', 'libcuda.so.disabled')",
    "  Sys.setenv(LD_LIBRARY_PATH = 'x', R_LD_LIBRARY_PATH = 'y')",
    "  readLines('/etc/os-release')",
    "  # a comment naming ldconfig and /etc/ld.so.conf.d is not code",
    "}"
  ), f)
  hits <- p280_system_writes(f)
  expect_length(hits, 7L)
  expect_false(any(grepl("os-release", hits, fixed = TRUE)))
  expect_false(any(grepl(":9:", hits, fixed = TRUE)))
})

test_that("the scan lets only the pinned `ldconfig -p` reader name ldconfig", {
  scan_lines <- function(...) {
    f <- withr::local_tempfile(fileext = ".R")
    writeLines(c(...), f)
    p280_system_writes(f)
  }
  pin <- p280_ldconfig_reader_pin
  # The reader as reviewed: nothing flagged.
  expect_identical(scan_lines(pin), character())
  # Whitespace and comments only: still the reviewed code, nothing flagged.
  reflowed <- gsub(" <- ", "  <-  ", sub("^ +", "\t", pin))
  reflowed[[1]] <- paste(reflowed[[1]], "# a comment after the brace")
  reflowed <- append(reflowed, c("", "  # a comment inside the body"), after = 1L)
  expect_identical(scan_lines("# a comment before it", reflowed), character())
  # The reader plus a bare ldconfig run, which rebuilds the cache: hits.
  bare <- append(pin, "  system2(exe)", after = grep("out <- tryCatch", pin, fixed = TRUE) - 1L)
  expect_length(scan_lines(bare), 3L)
  # No -p: a bare ldconfig, so hits.
  expect_length(scan_lines(sub('"-p"', "character()", pin, fixed = TRUE)), 3L)
  # Another argument to ldconfig: hits.
  expect_length(scan_lines(sub('"-p"', 'c("-p", "-X")', pin, fixed = TRUE)), 3L)
  # An argument a caller could set: hits.
  settable <- sub("function()", 'function(args = "-p")', sub('"-p"', "args", pin, fixed = TRUE),
                  fixed = TRUE)
  expect_length(scan_lines(settable), 3L)
  # The same body under another name: hits.
  expect_length(scan_lines(sub("cuplyr_ldconfig_libs", "other_libs", pin, fixed = TRUE)), 3L)
  # ldconfig anywhere else, beside the pinned reader: a hit.
  hits <- scan_lines(pin, "b <- function() system2('ldconfig')")
  expect_length(hits, 1L)
  expect_match(hits, sprintf(":%d: ldconfig$", length(pin) + 1L))
})

test_that("the pinned reader is the one R/runtime.R has", {
  skip_if_no_source_tree()
  code <- parse(file.path(cuplyr_source_root(), "R", "runtime.R"), keep.source = FALSE)
  pin <- p280_parse_code(p280_ldconfig_reader_pin)
  expect_true(any(vapply(code, identical, logical(1), pin[[1]])),
              label = "R/runtime.R defines cuplyr_ldconfig_libs() exactly as pinned")
})

test_that("no R code in the package writes system files, installs packages or changes the loader path", {
  skip_if_no_source_tree()
  files <- list.files(file.path(cuplyr_source_root(), "R"), pattern = "[.][Rr]$", full.names = TRUE)
  expect_gt(length(files), 10L)
  expect_identical(p280_system_writes(files), character())
})

# --- documentation ---------------------------------------------------------------------

p280_read <- function(...) {
  path <- file.path(cuplyr_source_root(), ...)
  skip_if_not(file.exists(path), paste(file.path(...), "not available in this test context"))
  paste(readLines(path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
}

test_that("the help pages say the functions are defunct and name the replacement", {
  skip_if_no_source_tree()
  pages <- list(
    install_cuplyr = c("cuplyr_install()", "install.packages"),
    detect_environment = character(),
    diagnose_loader = "cuplyr_backend_info()"
  )
  for (fn in names(pages)) {
    rd <- p280_read("man", paste0(fn, ".Rd"))
    expect_true(grepl("defunct", rd, ignore.case = TRUE), label = paste0("?", fn, " says defunct"))
    expect_false(grepl("0.4.0", rd, fixed = TRUE), label = paste0("?", fn, " no longer names 0.4.0"))
    expect_false(grepl("lifecycle-deprecated", rd, fixed = TRUE),
                 label = paste0("?", fn, " has no deprecated badge"))
    for (n in pages[[fn]]) {
      expect_true(grepl(n, rd, fixed = TRUE), label = paste0("?", fn, " names ", n))
    }
  }
})

# The bullets of NEWS.md's development section, whitespace collapsed.
p280_dev_bullets <- function() {
  lines <- strsplit(p280_read("NEWS.md"), "\n", fixed = TRUE)[[1]]
  heads <- grep("^# ", lines)
  expect_match(lines[heads[[1]]], "development version", fixed = TRUE)
  sec <- lines[(heads[[1]] + 1L):(heads[[2]] - 1L)]
  starts <- grep("^\\* ", sec)
  ends <- c(starts[-1L] - 1L, length(sec))
  vapply(seq_along(starts), function(i) {
    gsub("\\s+", " ", paste(sec[starts[[i]]:ends[[i]]], collapse = " "))
  }, character(1))
}

test_that("NEWS says the three functions are defunct in 0.3.0, not removed in 0.4.0", {
  skip_if_no_source_tree()
  bullets <- p280_dev_bullets()
  expect_false(any(grepl("removed in 0.4.0", bullets, fixed = TRUE)))
  for (fn in c("`install_cuplyr(", "`detect_environment()`", "`diagnose_loader()`")) {
    mention <- bullets[grepl(fn, bullets, fixed = TRUE)]
    expect_gt(length(mention), 0L)
    # one story per function: every development bullet that names it says it is defunct
    expect_true(all(grepl("defunct", mention, fixed = TRUE)),
                label = paste("every development NEWS bullet naming", fn, "says defunct"))
    expect_false(any(grepl("is deprecated|are deprecated", mention)),
                 label = paste("no development NEWS bullet calls", fn, "deprecated"))
  }
  sh <- bullets[grepl("install.sh", bullets, fixed = TRUE)]
  expect_gt(length(sh), 0L)
  expect_true(any(grepl("no longer installs", sh, fixed = TRUE)))
  expect_true(any(grepl("(#280)", bullets, fixed = TRUE)))
})

test_that("the installation vignette says the helpers stop with an error in 0.3.0", {
  skip_if_no_source_tree()
  for (f in c("installation.Rmd", "installation.Rmd.orig")) {
    txt <- p280_read("vignettes", f)
    expect_true(grepl("defunct", txt, fixed = TRUE), label = paste(f, "says defunct"))
    expect_false(grepl("0.4.0", txt, fixed = TRUE), label = paste(f, "no longer names 0.4.0"))
    for (n in c("install_cuplyr()", "install.sh", "detect_environment()", "diagnose_loader()",
                "cuplyr_backend_info()", "cuplyr_install(source = TRUE")) {
      expect_true(grepl(n, txt, fixed = TRUE), label = paste(f, "names", n))
    }
  }
})

test_that("cran-comments.md says what cuplyr_install() downloads and where it writes", {
  skip_if_no_source_tree()
  txt <- gsub("\\s+", " ", p280_read("cran-comments.md"))
  for (n in c("cuplyr_install()", "CUPLYR_CACHE_DIR", "R_user_dir", "temporary directory")) {
    expect_true(grepl(n, txt, fixed = TRUE), label = paste("cran-comments.md names", n))
  }
})
