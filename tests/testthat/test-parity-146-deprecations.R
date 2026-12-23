# #146: calls to deprecated declarations (libcudf, RMM or any other non-system
# header) fail a check.
#
# The ordinary build never fails on a deprecation (a new RAPIDS release must
# not break a build). The opt-in switch CUPLYR_WERROR_DEPRECATED=1, read by
# configure, compiles with -Werror=deprecated-declarations, and
# tools/check-deprecations, which the merge gate runs, builds a fresh copy of the
# binding sources with it.
#
# The compile tests build a one-file binding from the real configure, Makefile and
# Makevars.in, so they exercise the binding's flags in a few seconds. They need
# the source tree and the build environment.

# A one-file package: the real build files of the binding, plus `files` (name ->
# lines) in inst/binding/src/.
p146_mini_pkg <- function(files = list(), env = parent.frame()) {
  dir <- withr::local_tempdir("cuplyr146-", .local_envir = env)
  build_files <- c("configure", "Makefile", "src/Makevars.in", "src/cuplyr_compat.hpp")
  dir.create(file.path(dir, "inst", "binding", "src"), recursive = TRUE)
  stopifnot(all(file.copy(file.path(cuplyr_source_root(), "inst", "binding", build_files),
                          file.path(dir, "inst", "binding", build_files))))
  Sys.chmod(file.path(dir, "inst", "binding", "configure"), "755")
  writeLines(c(
    "Package: cuplyrprobe146",
    "Version: 0.0.1",
    "Title: Deprecation Check Probe",
    "Description: Compiles one file with the cuplyr build flags.",
    "License: GPL-3",
    "Encoding: UTF-8"
  ), file.path(dir, "DESCRIPTION"))
  writeLines("# probe", file.path(dir, "NAMESPACE"))
  for (nm in names(files)) writeLines(files[[nm]], file.path(dir, "inst", "binding", "src", nm))
  dir
}

# Runs configure in `dir` with CUPLYR_WERROR_DEPRECATED set to `value` (NA:
# unset); returns the generated src/Makevars lines.
p146_configure <- function(dir, value) {
  withr::with_envvar(c(CUPLYR_WERROR_DEPRECATED = value, CUPLYR_WHEEL_PREFIX = NA), {
    out <- suppressWarnings(system2(
      "bash", c("-c", shQuote(paste("cd", shQuote(file.path(dir, "inst", "binding")), "&& ./configure"))),
      stdout = TRUE, stderr = TRUE
    ))
  })
  status <- attr(out, "status") %||% 0L
  expect_identical(as.integer(status), 0L,
                   label = paste("configure exit status\n", paste(out, collapse = "\n")))
  readLines(file.path(dir, "inst", "binding", "src", "Makevars"), warn = FALSE)
}

p146_werror_lines <- function(makevars) {
  code <- makevars[!grepl("^\\s*#", makevars)]
  grep("-Werror=deprecated-declarations", code, fixed = TRUE, value = TRUE)
}

# Runs tools/check-deprecations --src `dir` with the variables `env`;
# list(status, lines, output).
p146_run_check <- function(dir, env = character()) {
  skip_unless_git_checkout(cuplyr_source_root())
  script <- file.path(cuplyr_source_root(), "tools", "check-deprecations")
  stopifnot(file.exists(script))
  lines <- withr::with_envvar(c(env, CUPLYR_WHEEL_PREFIX = NA), suppressWarnings(
    system2(script, c("--src", shQuote(dir)), stdout = TRUE, stderr = TRUE)
  ))
  list(status = attr(lines, "status") %||% 0L, lines = lines, output = paste(lines, collapse = "\n"))
}

# The check failed, and its verdict line matches `verdict`.
p146_expect_failed <- function(res, verdict = "") {
  expect_false(identical(res$status, 0L), label = paste("check exit status\n", res$output))
  expect_match(res$output, paste0("deprecations: FAIL[^\n]*", verdict), perl = TRUE)
  expect_no_match(res$output, "deprecations: PASS", fixed = TRUE)
}

# The check's summary: the lines between its "--- deprecation ..." marker and
# its "deprecations: PASS|FAIL" verdict. It holds the compiler's diagnostics and
# no compile command lines (which all carry the flag).
p146_summary <- function(res) {
  first <- grep("^--- deprecation", res$lines)
  last <- grep("^deprecations: (PASS|FAIL)", res$lines)
  if (length(first) == 0L || length(last) == 0L || max(last) <= first[1L]) {
    fail(paste("the check prints no summary section\n", res$output))
    return(character())
  }
  summary <- res$lines[seq.int(first[1L] + 1L, length.out = max(last) - first[1L] - 1L)]
  expect_false(any(grepl("-fpic|-c probe\\.cpp", summary)))
  summary
}

# A line of `summary` matches `pattern`.
p146_expect_listed <- function(summary, pattern) {
  expect_true(any(grepl(pattern, summary)),
              label = paste("the summary has", pattern, "\n", paste(summary, collapse = "\n")))
}

p146_old_api <- '[[deprecated("probe146")]] inline int cuplyr_probe_old_api() { return 1; }'

test_that("#146: configure adds -Werror=deprecated-declarations only when asked", {
  skip_if_no_source_tree()
  dir <- p146_mini_pkg()

  for (on in c("1", "true", "yes")) {
    lines <- p146_werror_lines(p146_configure(dir, on))
    expect_true(length(lines) >= 1L, label = paste0("Makevars has the flag with CUPLYR_WERROR_DEPRECATED=", on))
  }
  # Off by default: an ordinary build (and a user's install) never fails on a
  # deprecation.
  for (off in c(NA, "", "0", "false")) {
    expect_identical(p146_werror_lines(p146_configure(dir, off)), character(),
                     label = paste0("Makevars -Werror lines with CUPLYR_WERROR_DEPRECATED=", off))
  }
})

test_that("#146: deprecations are detected, never suppressed", {
  skip_if_no_source_tree()
  makevars_in <- readLines(file.path(cuplyr_source_root(), "inst", "binding", "src", "Makevars.in"),
                           warn = FALSE)
  makevars <- p146_configure(p146_mini_pkg(), "1")
  expect_false(any(grepl("-Wno-deprecated|-Wno-error", c(makevars_in, makevars))))
})

test_that("#146: the check fails on a call to a deprecated API and names the call site", {
  skip_if_no_source_tree()
  # One deprecated call in a header the .cpp includes, one in the .cpp.
  calls <- c(
    '#pragma once',
    '[[deprecated("probe146: use cuplyr_probe_new_api()")]] inline int cuplyr_probe_old_api() { return 1; }',
    'inline int cuplyr_probe_from_header() { return cuplyr_probe_old_api(); }'
  )
  probe <- c(
    '#include "cuplyr_compat.hpp"',
    '#include "probe_calls.hpp"',
    '',
    'extern "C" int cuplyr_probe_self() { return cuplyr_probe_old_api() + cuplyr_probe_from_header(); }',
    '',
    '#if CUPLYR_CUDF_NEW_API',
    '// Deprecated in libcudf 26.10 in favour of apply_retention_mask().',
    'std::unique_ptr<cudf::table> cuplyr_probe_cudf(cudf::table_view const& t,',
    '                                               cudf::column_view const& m) {',
    '  return cudf::apply_boolean_mask(t, m);',
    '}',
    '#endif'
  )
  dir <- p146_mini_pkg(list(probe.cpp = probe, probe_calls.hpp = calls))
  res <- p146_run_check(dir)

  p146_expect_failed(res)
  summary <- p146_summary(res)
  error <- function(file, name) {
    paste0(file, ":[0-9]+:[0-9]+: error: .*", name, ".*\\[-Werror=deprecated-declarations\\]")
  }
  p146_expect_listed(summary, error("probe\\.cpp", "cuplyr_probe_old_api"))
  p146_expect_listed(summary, error("probe_calls\\.hpp", "cuplyr_probe_old_api"))
  if (file.exists(file.path(Sys.getenv("CONDA_PREFIX"), "include/cudf/reduction/distinct_count.hpp"))) {
    p146_expect_listed(summary, error("probe\\.cpp", "apply_boolean_mask"))
  }
  # The sources are compiled in a copy: nothing is written next to them.
  expect_identical(
    c(list.files(file.path(dir, "inst", "binding", "src"), pattern = "(\\.o|\\.so)$|^Makevars$"),
      list.files(file.path(dir, "inst", "binding"), pattern = "\\.so$")),
    character()
  )
})

test_that("#146: code using only current APIs passes the check, header deprecations only warn", {
  skip_if_no_source_tree()
  # A deprecated *header* (as RMM 26.02 includes CCCL's <cuda/stream_ref>)
  # warns with #pragma GCC warning, not a deprecated declaration: it is
  # RAPIDS's own include, not a cuplyr call, and must not fail the check.
  header <- c(
    '#pragma once',
    '#pragma GCC warning "probe146: this header is deprecated"'
  )
  probe <- c(
    '#include "cuplyr_compat.hpp"',
    '#include "probe_old_header.hpp"',
    '',
    'std::unique_ptr<cudf::table> cuplyr_probe_filter(cudf::table_view const& t,',
    '                                                 cudf::column_view const& m) {',
    '  return cuplyr::apply_retention_mask(t, m);',
    '}'
  )
  dir <- p146_mini_pkg(list(probe.cpp = probe, probe_old_header.hpp = header))
  res <- p146_run_check(dir)

  expect_identical(res$status, 0L, label = paste("check exit status\n", res$output))
  expect_match(res$output, "deprecations: PASS", fixed = TRUE)
  # Shown in the summary, not hidden.
  p146_expect_listed(p146_summary(res),
                     "probe_old_header\\.hpp:[0-9]+.*warning: .*probe146: this header is deprecated")
})

test_that("#146: cuplyr's sources never silence a deprecation", {
  skip_if_no_source_tree()
  # The check is only as good as the sources it compiles: a
  # `#pragma GCC diagnostic ignored "-Wdeprecated-declarations"` around a call
  # makes it pass silently (GCC's `ignored` beats -Werror=). No exceptions.
  src <- file.path(cuplyr_source_root(), "inst", "binding", "src")
  files <- list.files(src, pattern = "\\.(c|cc|cpp|h|hpp|cu|cuh)$|^Makevars", full.names = TRUE)
  files <- files[basename(files) != "Makevars"]  # generated; Makevars.in is checked
  pattern <- paste(
    c('diagnostic\\s+(ignored|warning)\\s+\\\\?"-Wdeprecated',  # #pragma and _Pragma("...\\"...")
      "-Wno-deprecated", "-Wno-error", "IGNORE_DEPRECATED", "DISABLE_DEPRECATION",
      "_SILENCE_[A-Z_]*DEPRECAT",
      "pragma\\s+GCC\\s+system_header",    # silences every diagnostic below it
      "(^|[\\s=\"'])-w([\\s\"']|$)",         # drops all warnings
      # CCCL's and libcudf's own wrappers around the same pragma
      # (_CCCL_SUPPRESS_DEPRECATED_PUSH, _CCCL_DIAG_SUPPRESS_GCC("-W..."), ...)
      # and any other string literal naming a deprecation warning.
      "SUPPRESS_DEPRECATED|DIAG_SUPPRESS",
      '\\\\?"-W(no-)?(error=)?deprecated'),
    collapse = "|"
  )
  hits <- unlist(lapply(files, function(f) {
    lines <- readLines(f, warn = FALSE)
    i <- grep(pattern, lines, perl = TRUE)
    if (length(i)) paste0(basename(f), ":", i, ": ", trimws(lines[i])) else character()
  }))
  expect_identical(hits, character())
})

test_that("#146: a POSIXct mean still rounds half away from zero, eager, lazy, grouped and windowed", {
  skip_if_no_gpu()
  # Half-microsecond means either side of the epoch, and at +-2e15 microseconds
  # (2033 / 1906), where the double mean is still exact.
  ties <- tibble::tibble(
    g = rep(1:6, each = 2),
    t = .POSIXct(c(0, 1e-6, -1e-6, 0, 2e-6, 3e-6, -3e-6, -2e-6,
                   2e9, 2e9 + 1e-6, -2e9 - 1e-6, -2e9), tz = "UTC")
  )
  want_us <- c(1, -1, 3, -3, 2e15 + 1, -2e15 - 1)
  # What collect() gives for those microsecond counts.
  want <- as.numeric(collect(tbl_gpu(tibble::tibble(t = .POSIXct(want_us / 1e6, tz = "UTC"))))$t)
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(ties, lazy = lazy)
    got <- collect(summarise(gt, m = mean(t), .by = g))
    expect_identical(as.numeric(got$m), want, label = paste("summarise, lazy =", lazy))
    got <- collect(mutate(gt, m = mean(t), .by = g))
    expect_identical(as.numeric(got$m), rep(want, each = 2), label = paste("mutate, lazy =", lazy))
    got <- collect(summarise(group_by(gt, g), m = median(t)))
    expect_identical(as.numeric(got$m), want, label = paste("median, lazy =", lazy))
  }
  # Equal values in [2^52, 2^53) microseconds (year 2112 on): every mean is an
  # integer and must come back unchanged. floor(|f| + 0.5) would tie an odd
  # count to the even one above it.
  big_us <- 2^52 + c(1, 3, 5, 7, 1001, 123457, 2^51 - 1)
  big <- tibble::tibble(g = rep(seq_along(big_us), each = 2),
                        t = .POSIXct(rep(big_us / 1e6, each = 2), tz = "UTC"))
  for (lazy in c(FALSE, TRUE)) {
    gt <- tbl_gpu(big, lazy = lazy)
    stored <- as.numeric(collect(gt)$t)[c(TRUE, FALSE)]
    got <- collect(summarise(gt, m = mean(t), .by = g))
    expect_identical(as.numeric(got$m), stored, label = paste("mean past 2^52, lazy =", lazy))
    got <- collect(mutate(gt, m = mean(t), .by = g))
    expect_identical(as.numeric(got$m), rep(stored, each = 2),
                     label = paste("windowed mean past 2^52, lazy =", lazy))
    got <- collect(summarise(gt, m = median(t), .by = g))
    expect_identical(as.numeric(got$m), stored, label = paste("median past 2^52, lazy =", lazy))
  }
  # NA and an all-NA group stay NA.
  na <- tibble::tibble(g = c(1L, 1L, 2L), t = .POSIXct(c(1e-6, NA, NA), tz = "UTC"))
  got <- collect(summarise(tbl_gpu(na), m = mean(t, na.rm = TRUE), n = mean(t), .by = g))
  expect_identical(is.na(got$m), c(FALSE, TRUE))
  expect_identical(is.na(got$n), c(TRUE, TRUE))
})

test_that("#146: inst/binding/src/Makevars.in stays portable make (no GNU extensions)", {
  skip_if_no_source_tree()
  # The package check warns on these in src/Makevars(.in) ("checking for GNU
  # extensions in Makefiles").
  lines <- readLines(file.path(cuplyr_source_root(), "inst", "binding", "src", "Makevars.in"), warn = FALSE)
  code <- lines[!grepl("^\\s*#", lines)]
  gnu <- "\\+=|:=|\\?=|!=|^\\s*(ifeq|ifneq|ifdef|ifndef|else|endif)\\b|\\$\\(shell|\\$\\(wildcard|\\.NOTPARALLEL"
  expect_identical(grep(gnu, code, value = TRUE, perl = TRUE), character())
  # Every placeholder sits inside an assignment, never on a line of its own
  # (make is run on Makevars.in for some checks).
  expect_false(any(grepl("^\\s*@[A-Z_]+@\\s*$", code)))
})

test_that("#146: the check fails when the switch does not reach the compiler", {
  skip_if_no_source_tree()
  # A configure or Makevars.in that lost the switch must not pass silently:
  # strip the deprecation placeholder from the probe's Makevars.in.
  probe <- c('#include "cuplyr_compat.hpp"', 'extern "C" int cuplyr_probe_ok() { return 0; }')
  dir <- p146_mini_pkg(list(probe.cpp = probe))
  mi <- file.path(dir, "inst", "binding", "src", "Makevars.in")
  lines <- readLines(mi, warn = FALSE)
  stripped <- gsub("@[A-Z_]*DEPRECAT[A-Z_]*@", "", lines)
  expect_false(identical(stripped, lines), label = "Makevars.in has a deprecation placeholder")
  writeLines(stripped, mi)
  p146_expect_failed(p146_run_check(dir), "-Werror=deprecated-declarations")

  # Not a package: FAIL with a reason, no PASS.
  p146_expect_failed(p146_run_check(withr::local_tempdir("cuplyr146-empty-")), "\\(")
})

test_that("#146: one check run lists the call sites of every file", {
  skip_if_no_source_tree()
  # make -k: porting to a new RAPIDS needs every call site, not the first file's.
  dir <- p146_mini_pkg(list(
    probe_a.cpp = c(p146_old_api, 'extern "C" int cuplyr_probe_a() { return cuplyr_probe_old_api(); }'),
    probe_b.cpp = c(p146_old_api, 'extern "C" int cuplyr_probe_b() { return cuplyr_probe_old_api(); }')
  ))

  res <- p146_run_check(dir)

  expect_false(identical(res$status, 0L))
  summary <- p146_summary(res)
  p146_expect_listed(summary, "probe_a\\.cpp:[0-9]+:[0-9]+: error: ")
  p146_expect_listed(summary, "probe_b\\.cpp:[0-9]+:[0-9]+: error: ")
})

test_that("#146: a user flag that cancels the deprecation error fails the check, named", {
  skip_if_no_source_tree()
  dir <- p146_mini_pkg(list(probe.cpp = c(
    '#include "cuplyr_compat.hpp"', p146_old_api,
    'extern "C" int cuplyr_probe_g() { return cuplyr_probe_old_api(); }'
  )))
  # As a ~/.R/Makevars would: these come after PKG_CXXFLAGS on the compile line.
  makevars <- withr::local_tempfile(lines = "CXX20FLAGS += -Wno-error=deprecated-declarations -w")

  res <- p146_run_check(dir, c(R_MAKEVARS_USER = makevars))

  p146_expect_failed(res, "cancels[^\n]*-Wno-error=deprecated-declarations")
  p146_expect_failed(res, "cancels[^\n]* -w")
})

test_that("#146: the check fails when configure picks a libcudf outside the active environment", {
  skip_if_no_source_tree()
  prefix <- Sys.getenv("CONDA_PREFIX")
  skip_if_not(nzchar(prefix) && file.exists(file.path(prefix, "include", "cudf", "types.hpp")),
              "no libcudf in the active environment")
  # A valid CUDF_HOME that is not CONDA_PREFIX (here a link farm onto the same
  # files, so the build itself works); configure prefers it. An empty user
  # Renviron so a CUDF_HOME set there doesn't replace this one.
  other <- withr::local_tempdir("cuplyr146-cudf-home-")
  for (d in c("include", "lib")) file.symlink(file.path(prefix, d), file.path(other, d))
  renviron <- withr::local_tempfile(lines = character())
  dir <- p146_mini_pkg(list(probe.cpp = c(
    '#include "cuplyr_compat.hpp"', p146_old_api,
    'extern "C" int cuplyr_probe_g() { return 0; }'
  )))

  res <- p146_run_check(dir, c(CUDF_HOME = other, R_ENVIRON_USER = renviron))

  p146_expect_failed(res, "outside the active environment[^\n]*CUDF_HOME")
})

test_that("#146: the merge gate runs the deprecation check", {
  skip_if_no_source_tree()
  gate <- readLines(file.path(cuplyr_source_root(), "tools", "merge-gate"), warn = FALSE)
  gate_code <- gate[!grepl("^\\s*#", gate)]
  expect_true(any(grepl("tools/check-deprecations", gate_code, fixed = TRUE)),
              label = "tools/merge-gate runs tools/check-deprecations")
  expect_true(any(grepl("deprecations: FAIL", gate_code, fixed = TRUE)),
              label = "tools/merge-gate reports a failed deprecation check")
})
