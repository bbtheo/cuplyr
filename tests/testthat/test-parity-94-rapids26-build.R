# cuplyr builds against RAPIDS 26.02 and later.
#
# Contract:
# - Supported libcudf range everywhere it is declared (configure, DESCRIPTION,
#   the install docs): >= 26.02, no upper bound; configure rejects older ones
#   before the compiler runs. (A conda binary is pinned to the series it was
#   built against; test-parity-135-conda-recipe.R.)
# - Development and the gates run on RAPIDS 26.10: pixi.toml's default
#   environment pins the 26.10 series (CUDA 13), and a second environment,
#   `rapids2602`, pins the declared minimum 26.02.
# - Every install hint configure prints installs the tested series, 26.10 on
#   CUDA 13, with no channel priority (test-parity-61-version-bounds.R).
# - The C++ uses RMM's resource_ref model only: no legacy MR interface
#   (-DRMM_ENABLE_LEGACY_MR_INTERFACE), no rmm::mr::device_memory_resource, no
#   pointer-returning get_current_device_resource().
# - check_deps() reads the libcudf version it finds and fails below 26.02;
#   diagnostics() warns when the loaded libcudf is older than 26.02.
# - The tools run in a selectable pixi environment: CUPLYR_PIXI_MANIFEST /
#   CUPLYR_PIXI_ENV, or a worktree's untracked .cuplyr-env file; variables in
#   the caller's environment win over the file; the default is the main
#   checkout's pixi.toml and its default environment.
#
# Only the diagnostics test needs a GPU. The configure tests run configure
# against fake prefixes in a scratch copy (run_binding_configure(), helper-cleanup-t1.R).

p94_file <- function(...) {
  file.path(normalizePath(testthat::test_path("..", ".."), mustWork = FALSE), ...)
}

p94_skip_if_no_file <- function(...) {
  skip_if_not(file.exists(p94_file(...)),
              message = paste(file.path(...), "not available in this test context"))
}

# The lines of a C/C++ source without comments (good enough for grepping
# identifiers: // comments, and block-comment lines starting with /* or *), after
# `filter(f, lines)` blanked exempt regions (it sees the raw lines, so it can find
# marker comments).
p94_code_lines <- function(f, filter) {
  lines <- filter(f, readLines(f, warn = FALSE))
  lines[grepl("^\\s*(/\\*|\\*)", lines)] <- ""
  sub("//.*$", "", lines)
}

# Declared ranges

test_that("DESCRIPTION requires libcudf >= 26.02 with no upper bound", {
  p94_skip_if_no_file("DESCRIPTION")
  sysreq <- read.dcf(p94_file("DESCRIPTION"), fields = "SystemRequirements")[[1]]
  sysreq <- gsub("\\s+", " ", sysreq)

  expect_match(sysreq, "libcudf \\(>= ?26\\.02\\)")
  expect_no_match(sysreq, "25\\.12")
  expect_no_match(sysreq, "libcudf[^)]*<")
})

test_that("pixi.toml pins 26.10 for the default environment and 26.02 for rapids2602", {
  p94_skip_if_no_file("pixi.toml")
  lines <- readLines(p94_file("pixi.toml"))
  specs <- function(pkg) {
    hit <- grep(sprintf("^\\s*%s\\s*=", pkg), lines, value = TRUE)
    gsub("\\s|\"|'", "", sub("^[^=]*=", "", hit))
  }

  for (pkg in c("libcudf", "librmm", "libkvikio")) {
    expect_setequal(specs(pkg), c("26.10.*", "26.02.*"))
  }
  expect_true(all(specs("cuda-version") == "13.*"), info = paste(specs("cuda-version"), collapse = ", "))
  expect_gt(length(specs("cuda-version")), 0L)

  # an environment named rapids2602 is declared
  env_start <- grep("^\\s*\\[environments\\]", lines)
  expect_length(env_start, 1L)
  expect_true(any(grepl("^\\s*rapids2602\\s*=", lines[seq(env_start, length(lines))])))
  # nothing still names 25.12
  expect_no_match(paste(lines, collapse = "\n"), "25\\.12")
})

test_that("the README requirements table names 26.02 as the minimum", {
  p94_skip_if_no_file("README.md")
  lines <- readLines(p94_file("README.md"), warn = FALSE)
  row <- grep("^\\|\\s*RAPIDS libcudf\\s*\\|", lines, value = TRUE)

  expect_length(row, 1L)
  expect_match(row, "26\\.02")
  expect_no_match(row, "25\\.12")
  expect_no_match(row, "not supported", ignore.case = TRUE)
})

test_that("the getting-started article's RAPIDS requirement names 26.02 as the minimum", {
  p94_skip_if_no_file("vignettes", "getting-started.Rmd")
  lines <- readLines(p94_file("vignettes", "getting-started.Rmd"), warn = FALSE)
  row <- grep("^\\s*[-*]\\s*RAPIDS", lines, value = TRUE)

  expect_length(row, 1L)
  expect_match(row, "26\\.02")
  expect_no_match(row, "25\\.12")
})

test_that("NEWS records that RAPIDS 25.12 is no longer supported", {
  p94_skip_if_no_file("NEWS.md")
  lines <- readLines(p94_file("NEWS.md"), warn = FALSE)
  heads <- grep("^# ", lines)
  expect_gt(length(heads), 0L)
  start <- grep("^# cuplyr 0\\.2\\.0\\s*$", lines)
  expect_length(start, 1L)
  end <- c(heads[heads > start], length(lines) + 1L)[1] - 1L
  section <- lines[seq(start, end)]

  # One bullet (its wrapped lines joined) names 25.12, 26.02 and #94.
  bullets <- split(section, cumsum(grepl("^\\s*[*-] ", section)))
  text <- vapply(bullets, paste, "", collapse = " ")
  hit <- text[grepl("25\\.12", text)]
  expect_gt(length(hit), 0L)
  expect_true(any(grepl("26\\.02", hit) & grepl("#94", hit, fixed = TRUE)),
              info = paste(hit, collapse = "\n"))
})

# The C++ uses the resource_ref model only

test_that("no build file turns on RMM's legacy memory-resource interface", {
  for (f in c(file.path("inst", "binding", "configure"), file.path("inst", "binding", "src", "Makevars.in"))) {
    p94_skip_if_no_file(f)
    lines <- readLines(p94_file(f), warn = FALSE)
    lines <- lines[!grepl("^\\s*#", lines)]
    expect_false(any(grepl("RMM_ENABLE_LEGACY_MR_INTERFACE", lines, fixed = TRUE)), info = f)
  }
})

test_that("no C++ source uses rmm::mr::device_memory_resource or get_current_device_resource()", {
  skip_if_not(dir.exists(p94_file("inst", "binding", "src")),
              message = "inst/binding/src/ not available in this test context")
  files <- list.files(p94_file("inst", "binding", "src"), pattern = "\\.(c|cc|cpp|cu|cuh|h|hpp)$",
                      recursive = TRUE, full.names = TRUE)
  files <- files[!grepl("RcppExports", files)]
  expect_gt(length(files), 0L)

  # One exemption: libcudf 26.02's cudf::get_current_device_resource_ref()
  # returns RMM's legacy pointer-map resource, so on 26.02 cuplyr's resource must
  # also be installed there. That bridge lives in src/cuplyr_mr.hpp between the
  # marker comments `RMM 26.02 legacy-map bridge: begin` / `: end`, inside
  # `#if !CUPLYR_RMM_NEW_API` (the 26.10 build, which has no
  # device_memory_resource at all, would fail if it leaked out).
  drop_bridge <- function(f, lines) {
    if (basename(f) != "cuplyr_mr.hpp") return(lines)
    b <- grep("RMM 26.02 legacy-map bridge: begin", lines, fixed = TRUE)
    e <- grep("RMM 26.02 legacy-map bridge: end", lines, fixed = TRUE)
    if (length(b) != length(e) || length(b) == 0L) return(lines)
    keep <- rep(TRUE, length(lines))
    for (i in seq_along(b)) {
      expect_lt(b[[i]], e[[i]])
      keep[b[[i]]:e[[i]]] <- FALSE
    }
    lines[!keep] <- ""
    lines
  }

  offenders <- character()
  for (f in files) {
    code <- p94_code_lines(f, drop_bridge)
    hit <- grep(paste0("device_memory_resource|",
                       "get_current_device_resource\\s*\\(|",
                       "RMM_ENABLE_LEGACY_MR_INTERFACE"), code)
    if (length(hit) > 0L) {
      offenders <- c(offenders, sprintf("%s:%d: %s", basename(f), hit, trimws(code[hit])))
    }
  }
  expect_identical(offenders, character())
})

# configure's libcudf version check

# A conda environment holding CUDA 13.4 and libcudf `version`.
p94_fake_prefix <- function(version, env = parent.frame()) {
  root <- withr::local_tempdir("conda-env-", .local_envir = env)
  fake_cudf(root, version = version)
  fake_toolkit(root, release = "13.4", layout = "conda")
  touch_file(file.path(root, "targets", "x86_64-linux", "lib", "stubs", "libcuda.so"))
  touch_file(file.path(root, "lib", "libcudart.so"))
  root
}

# Runs configure with that environment active and no CUDF_HOME or CUDA_HOME.
p94_configure <- function(version) {
  run_binding_configure(c(paste0("CONDA_PREFIX=", p94_fake_prefix(version)), "CUPLYR_ALLOW_CUDA_STUBS=1"))
}

p94_shell_error <- "syntax error|value too great for base|integer expression expected|unbound variable|command not found"

p94_expect_accepted <- function(res) {
  expect_identical(res$status, 0L, info = res$output)
  expect_false(is.null(res$makevars), info = res$output)
  expect_no_match(res$output, p94_shell_error)
  expect_no_match(res$output, "WARNING[^\n]*version", ignore.case = TRUE)
  # the generated Makevars never turns the legacy interface on
  expect_false(any(grepl("RMM_ENABLE_LEGACY_MR_INTERFACE", res$makevars, fixed = TRUE)))
}

# Every conda/mamba command configure prints installs the tested series: 26.10
# on CUDA 13, with no channel priority, the spec quoted for the shell.
p94_expect_install_hint <- function(output) {
  lines <- strsplit(output, "\n", fixed = TRUE)[[1]]
  hint <- grep("(mamba|conda)\\s+install", lines, value = TRUE)
  expect_gt(length(hint), 0L)
  for (h in hint) {
    expect_match(h, "libcudf=26\\.10", info = h)
    expect_match(h, "librmm=26\\.10", info = h)
    expect_match(h, "libkvikio=26\\.10", info = h)
    expect_match(h, "--no-channel-priority", fixed = TRUE, info = h)
    expect_match(h, "[\"']cuda-version>=13,<14[\"']", info = h)
    expect_no_match(h, "25\\.12", info = h)
  }
}

p94_expect_rejected <- function(res, found) {
  expect_false(res$status == 0L, info = res$output)
  expect_null(res$makevars)
  expect_match(res$output, "libcudf", info = res$output)
  expect_match(res$output, found, info = res$output)
  expect_match(res$output, "26\\.02", info = res$output)
  expect_no_match(res$output, p94_shell_error)
  p94_expect_install_hint(res$output)
}

test_that("configure accepts libcudf 26.02, the declared minimum", {
  skip_unless_configure()
  for (v in c("26.02.0", "26.2.1")) {
    res <- p94_configure(v)
    p94_expect_accepted(res)
    expect_match(res$output, "libcudf[^\n]*26\\.02", info = res$output)
  }
})

test_that("configure accepts libcudf 26.10 and later releases (no upper bound)", {
  skip_unless_configure()
  for (v in c("26.10.2", "26.08.0", "27.02.0")) {
    res <- p94_configure(v)
    p94_expect_accepted(res)
  }
})

test_that("configure rejects libcudf 25.12 and older with a message naming 26.02", {
  skip_unless_configure()
  res <- p94_configure("25.12.0")
  p94_expect_rejected(res, "25\\.12")

  res <- p94_configure("25.8.0")
  p94_expect_rejected(res, "25\\.0?8")
})

# check_deps() and diagnostics() know the minimum

test_that("check_deps()'s libcudf check fails below 26.02 and reports the version", {
  old <- p94_fake_prefix("25.12.0")
  res <- find_libcudf_in(old)
  expect_false(res$ok)
  expect_identical(res$version, "25.12.0")
  expect_match(res$message, "25.12.0", fixed = TRUE)
  expect_match(res$message, "26.02", fixed = TRUE)

  for (v in c("26.02.1", "26.10.2")) {
    ok <- p94_fake_prefix(v)
    res <- find_libcudf_in(ok)
    expect_true(res$ok, info = res$message)
    expect_identical(res$version, v)
    expect_match(res$message, v, fixed = TRUE)
  }
})

test_that("check_deps()'s libcudf check of the loaded library uses the same minimum", {
  old <- p94_fake_prefix("25.12.0")
  local_mocked_bindings(loaded_libcudf_path = function(...) file.path(old, "lib", "libcudf.so"))
  res <- check_libcudf()
  expect_false(res$ok)
  expect_identical(res$version, "25.12.0")
  expect_match(res$message, "26.02", fixed = TRUE)

  new <- p94_fake_prefix("26.10.2")
  local_mocked_bindings(loaded_libcudf_path = function(...) file.path(new, "lib", "libcudf.so"))
  res <- check_libcudf()
  expect_true(res$ok, info = res$message)
  expect_identical(res$version, "26.10.2")
})

test_that("diagnostics() warns when the loaded libcudf is older than 26.02", {
  skip_if_no_gpu()
  old <- p94_fake_prefix("25.12.0")
  local_mocked_bindings(loaded_libcudf_path = function(...) file.path(old, "lib", "libcudf.so"))
  txt <- paste(utils::capture.output(diagnostics(redact = FALSE)), collapse = "\n")
  expect_match(txt, "WARNING[^\n]*26\\.02")

  new <- p94_fake_prefix("26.10.2")
  local_mocked_bindings(loaded_libcudf_path = function(...) file.path(new, "lib", "libcudf.so"))
  txt <- paste(utils::capture.output(diagnostics(redact = FALSE)), collapse = "\n")
  expect_no_match(txt, "WARNING[^\n]*26\\.02")
})

# The tools' environment selector (tools/lib.sh)

# A scratch git checkout holding a copy of tools/lib.sh, and a stub `pixi` on
# PATH that records how `pixi shell-hook` was called. Returns a function that
# sources lib.sh in a clean bash with extra environment `env`, runs
# cuplyr_activate_env and returns the recorded arguments.
p94_selector <- function() {
  skip_on_os("windows")
  p94_skip_if_no_file("tools", "lib.sh")
  skip_if(Sys.which("bash") == "" || Sys.which("git") == "", message = "bash/git not available")
  root <- withr::local_tempdir("cuplyr-libsh-", .local_envir = parent.frame())
  dir.create(file.path(root, "tools"))
  file.copy(p94_file("tools", "lib.sh"), file.path(root, "tools", "lib.sh"))
  system2("git", c("init", "-q", shQuote(root)))
  bin <- file.path(root, "fakebin")
  dir.create(bin)
  writeLines(c("#!/usr/bin/env bash",
               "printf 'export P94_ARGS=%q\\n' \"$*\""),
             file.path(bin, "pixi"))
  Sys.chmod(file.path(bin, "pixi"), "0755")
  function(env = character(), file = NULL) {
    if (!is.null(file)) writeLines(file, file.path(root, ".cuplyr-env"))
    else unlink(file.path(root, ".cuplyr-env"))
    script <- sprintf("source %s; cuplyr_activate_env; echo \"$P94_ARGS\"",
                      shQuote(file.path(root, "tools", "lib.sh")))
    args <- c("-u", "CUPLYR_ENV_ACTIVE", "-u", "CUPLYR_PIXI_ENV", "-u", "CUPLYR_PIXI_MANIFEST",
              "-u", "PIXI_PROJECT_MANIFEST", "-u", "PIXI_ENVIRONMENT_NAME",
              sprintf("PATH=%s:%s", bin, Sys.getenv("PATH")), env,
              "bash", "-c", shQuote(script))
    out <- suppressWarnings(system2("env", args, stdout = TRUE, stderr = TRUE))
    list(root = root, out = paste(out, collapse = "\n"), status = attr(out, "status"))
  }
}

p94_env_arg <- function(out) {
  m <- regmatches(out, regexpr("(-e|--environment)[ =][^ ]+", out))
  if (length(m) == 0L) "default" else sub("^(-e|--environment)[ =]", "", m)
}

p94_manifest_arg <- function(out) {
  m <- regmatches(out, regexpr("--manifest-path[ =][^ ]+", out))
  if (length(m) == 0L) NA_character_ else sub("^--manifest-path[ =]", "", m)
}

test_that("the tools default to the main checkout's pixi.toml and default environment", {
  run <- p94_selector()
  res <- run()
  expect_null(res$status)
  expect_identical(normalizePath(p94_manifest_arg(res$out), mustWork = FALSE),
                   normalizePath(file.path(res$root, "pixi.toml"), mustWork = FALSE))
  expect_identical(p94_env_arg(res$out), "default")
})

test_that("CUPLYR_PIXI_ENV and CUPLYR_PIXI_MANIFEST select the environment", {
  run <- p94_selector()
  res <- run(c("CUPLYR_PIXI_ENV=rapids2602"))
  expect_identical(p94_env_arg(res$out), "rapids2602", info = res$out)

  res <- run(c("CUPLYR_PIXI_MANIFEST=/elsewhere/pixi.toml", "CUPLYR_PIXI_ENV=rapids2610"))
  expect_identical(p94_manifest_arg(res$out), "/elsewhere/pixi.toml", info = res$out)
  expect_identical(p94_env_arg(res$out), "rapids2610", info = res$out)
})

test_that("a worktree's .cuplyr-env file selects the environment; the caller's variables win", {
  run <- p94_selector()
  file <- c("CUPLYR_PIXI_MANIFEST=/staging/pixi.toml", "CUPLYR_PIXI_ENV=rapids2610")
  res <- run(file = file)
  expect_identical(p94_manifest_arg(res$out), "/staging/pixi.toml", info = res$out)
  expect_identical(p94_env_arg(res$out), "rapids2610", info = res$out)

  res <- run(c("CUPLYR_PIXI_ENV=rapids2602"), file = file)
  expect_identical(p94_manifest_arg(res$out), "/staging/pixi.toml", info = res$out)
  expect_identical(p94_env_arg(res$out), "rapids2602", info = res$out)
})
