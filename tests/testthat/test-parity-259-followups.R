# #259: follow-ups of the GPU release check (tools/runtime-check, #185).
#   - binding_under_test() (helper-gpu.R): which binding this session runs on,
#     for tests that report it. The development build named by CUPLYR_BINDING, or
#     the managed runtime's binding in the cache (a tools/runtime-check run, where
#     CUPLYR_TEST_MANAGED=1 and CUPLYR_BINDING is unset). Under
#     CUPLYR_TEST_MANAGED=1 anything else is an error, never a skip.
#   - test-parity-180-report.R's four report tests use it, so they assert under
#     the managed binding instead of skipping there. Their managed branch only runs
#     in a real tools/runtime-check run (the suite step).
#   - .github/RELEASING.md: the timing-miss note ("misses there by about as much",
#     more than one development run) and the CRAN section (edit the vignettes'
#     .Rmd.orig sources and re-knit with tools/vignettes-knit, then --check);
#     CONTRIBUTING.md lists tools/vignettes-knit --check with the checks before a
#     release.
#   - tools/run-tests-lib.R: the loader-order comment names the source build
#     (cuplyr_install(source = TRUE)), the tier #254 added.
# No GPU except the last binding_under_test() case; source checkout only.

p259_root <- function() {
  root <- testthat::test_path("..", "..")
  if (!file.exists(file.path(root, "DESCRIPTION")) ||
      !dir.exists(file.path(root, ".github")) ||
      !dir.exists(file.path(root, "tools"))) {
    testthat::skip("not in a source checkout; .github/ and tools/ are not shipped")
  }
  normalizePath(root)
}

p259_read <- function(...) readLines(file.path(p259_root(), ...), warn = FALSE)

# The lines of the section under heading `heading` (exact line), up to the next
# heading of the same or a higher level.
p259_section <- function(lines, heading) {
  at <- which(lines == heading)
  expect_length(at, 1L)
  if (length(at) != 1L) return(character())
  level <- nchar(sub("^(#+).*", "\\1", heading))
  rest <- lines[-seq_len(at)]
  stop_at <- grep(sprintf("^#{1,%d} ", level), rest)
  rest[seq_len(c(stop_at, length(rest) + 1L)[[1L]] - 1L)]
}

# A fake binding file at `path` (directories created); returns its normalized path.
p259_file <- function(path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  writeLines("not a library", path)
  normalizePath(path)
}

p259_info <- function(source, loaded) {
  list(binding_source = source, loaded_binding = loaded, binding_error = NA_character_)
}

# --- binding_under_test() ---------------------------------------------------------------

test_that("binding_under_test() exists in the test helpers", {
  expect_true(exists("binding_under_test", mode = "function"))
})

test_that("binding_under_test(): the development build CUPLYR_BINDING names", {
  skip_if_not(exists("binding_under_test", mode = "function"))
  dir <- withr::local_tempdir("p259-")
  so <- p259_file(file.path(dir, "dev", "inst", "binding", "cuplyr.so"))
  withr::local_envvar(CUPLYR_BINDING = so, CUPLYR_TEST_MANAGED = NA,
                      CUPLYR_CACHE_DIR = file.path(dir, "cache"))
  res <- binding_under_test(p259_info("CUPLYR_BINDING", so))
  expect_identical(res$source, "CUPLYR_BINDING")
  expect_identical(res$path, so)
})

test_that("binding_under_test(): the managed binding in the cache, under a runtime-check run", {
  skip_if_not(exists("binding_under_test", mode = "function"))
  dir <- withr::local_tempdir("p259-")
  cache <- file.path(dir, "cache")
  so <- p259_file(file.path(cache, "bindings", "0.2.0.9000-r4.6-abc", "cuplyr.so"))
  withr::local_envvar(CUPLYR_BINDING = NA, CUPLYR_TEST_MANAGED = "1", CUPLYR_CACHE_DIR = cache)
  res <- binding_under_test(p259_info("managed", so))
  expect_identical(res$source, "managed")
  expect_identical(res$path, so)
})

test_that("binding_under_test(): a managed binding is taken without CUPLYR_TEST_MANAGED too", {
  skip_if_not(exists("binding_under_test", mode = "function"))
  dir <- withr::local_tempdir("p259-")
  cache <- file.path(dir, "cache")
  so <- p259_file(file.path(cache, "bindings", "x", "cuplyr.so"))
  withr::local_envvar(CUPLYR_BINDING = NA, CUPLYR_TEST_MANAGED = NA, CUPLYR_CACHE_DIR = cache)
  res <- binding_under_test(p259_info("managed", so))
  expect_identical(res$source, "managed")
  expect_identical(res$path, so)
})

test_that("binding_under_test(): a managed binding outside the cache is an error, not a skip", {
  skip_if_not(exists("binding_under_test", mode = "function"))
  dir <- withr::local_tempdir("p259-")
  cache <- file.path(dir, "cache")
  dir.create(cache)
  # a sibling whose name starts with the cache's: not inside it
  so <- p259_file(file.path(dir, "cache-other", "bindings", "x", "cuplyr.so"))
  withr::local_envvar(CUPLYR_BINDING = NA, CUPLYR_TEST_MANAGED = "1", CUPLYR_CACHE_DIR = cache)
  err <- expect_error(binding_under_test(p259_info("managed", so)))
  expect_false(inherits(err, "skip"))
  expect_match(conditionMessage(err), so, fixed = TRUE)
})

test_that("binding_under_test(): a managed source with no binding loaded is an error", {
  skip_if_not(exists("binding_under_test", mode = "function"))
  dir <- withr::local_tempdir("p259-")
  withr::local_envvar(CUPLYR_BINDING = NA, CUPLYR_TEST_MANAGED = "1",
                      CUPLYR_CACHE_DIR = file.path(dir, "cache"))
  err <- expect_error(binding_under_test(p259_info("managed", NA_character_)))
  expect_false(inherits(err, "skip"))
})

test_that("binding_under_test(): CUPLYR_TEST_MANAGED=1 on another binding is an error, not a skip", {
  skip_if_not(exists("binding_under_test", mode = "function"))
  dir <- withr::local_tempdir("p259-")
  so <- p259_file(file.path(dir, "dev", "cuplyr.so"))
  withr::local_envvar(CUPLYR_BINDING = so, CUPLYR_TEST_MANAGED = "1",
                      CUPLYR_CACHE_DIR = file.path(dir, "cache"))
  err <- expect_error(binding_under_test(p259_info("CUPLYR_BINDING", so)))
  expect_false(inherits(err, "skip"))
  expect_match(conditionMessage(err), "CUPLYR_TEST_MANAGED", fixed = TRUE)
})

test_that("binding_under_test(): any other session skips", {
  skip_if_not(exists("binding_under_test", mode = "function"))
  dir <- withr::local_tempdir("p259-")
  so <- p259_file(file.path(dir, "dev", "cuplyr.so"))
  other <- p259_file(file.path(dir, "other", "cuplyr.so"))
  withr::local_envvar(CUPLYR_TEST_MANAGED = NA, CUPLYR_CACHE_DIR = file.path(dir, "cache"))
  # nothing named, nothing loaded
  withr::with_envvar(c(CUPLYR_BINDING = NA), {
    expect_condition(binding_under_test(p259_info(NA_character_, NA_character_)), class = "skip")
  })
  # CUPLYR_BINDING names one file, the session loaded another
  withr::with_envvar(c(CUPLYR_BINDING = so), {
    expect_condition(binding_under_test(p259_info("CUPLYR_BINDING", other)), class = "skip")
  })
  # a binding shipped in the package, or a source build: neither of the two
  withr::with_envvar(c(CUPLYR_BINDING = NA), {
    expect_condition(binding_under_test(p259_info("package", other)), class = "skip")
    expect_condition(binding_under_test(p259_info("source", other)), class = "skip")
  })
})

test_that("binding_under_test() in this session names the binding it runs on", {
  skip_if_no_gpu()
  skip_if_not(exists("binding_under_test", mode = "function"))
  res <- binding_under_test()
  info <- cuplyr_backend_info()
  expect_true(res$source %in% c("CUPLYR_BINDING", "managed"))
  expect_identical(res$source, info$binding_source)
  expect_identical(res$path, normalizePath(info$loaded_binding))
})

# --- test-parity-180-report.R ------------------------------------------------------------

test_that("the four report tests of #180 run under the managed binding instead of skipping", {
  lines <- p259_read("tests", "testthat", "test-parity-180-report.R")
  code <- paste(lines, collapse = "\n")
  # the old skip-only guard is gone
  expect_false(any(grepl("CUPLYR_BINDING is unset", lines, fixed = TRUE)))
  # every report test asks the helper which binding it is on
  for (name in c("cuplyr_backend_info() names where the loaded binding came from",
                 "check_deps() has a GPU binding check that names the source and the file",
                 "verify_installation() reports the binding it checked",
                 "diagnostics() shows which binding is loaded and why")) {
    at <- grep(name, lines, fixed = TRUE)
    expect_length(at, 1L)
    if (length(at) != 1L) next
    rest <- lines[-seq_len(at)]
    body <- rest[seq_len(c(grep("^test_that\\(", rest), length(rest) + 1L)[[1L]] - 1L)]
    expect_true(any(grepl("binding_under_test(", body, fixed = TRUE)), info = name)
    # the source it expects is the helper's, not a fixed "CUPLYR_BINDING"
    expect_false(any(grepl('expect_identical\\([^)]*"CUPLYR_BINDING"\\)', body)), info = name)
  }
})

# --- .github/RELEASING.md and CONTRIBUTING.md ------------------------------------------

test_that("RELEASING.md: a timing test that misses on the development build by about as much, over more than one run", {
  lines <- p259_read(".github", "RELEASING.md")
  at <- grep("A timing test of the suite", lines, fixed = TRUE)
  expect_length(at, 1L)
  rest <- lines[at:length(lines)]
  # the bullet: up to the next bullet or blank line
  end <- c(which(grepl("^\\s*- ", rest[-1L]) | !nzchar(trimws(rest[-1L]))), length(rest))[[1L]]
  note <- paste(trimws(rest[seq_len(end)]), collapse = " ")
  expect_match(note, "misses there by about as much", fixed = TRUE)
  expect_false(grepl("misses there too", note, fixed = TRUE))
  expect_match(note, "more than one", fixed = TRUE)
})

test_that("RELEASING.md: the CRAN section says to edit the .Rmd.orig sources, re-knit and check", {
  sec <- paste(p259_section(p259_read(".github", "RELEASING.md"),
                            "## When cuplyr 0.3.0 is on CRAN"), collapse = "\n")
  expect_match(sec, ".Rmd.orig", fixed = TRUE)
  expect_match(sec, "tools/vignettes-knit", fixed = TRUE)
  expect_match(sec, "tools/vignettes-knit --check", fixed = TRUE)
})

test_that("CONTRIBUTING.md lists tools/vignettes-knit --check among the checks before a release", {
  lines <- p259_read(".github", "CONTRIBUTING.md")
  # the paragraph that says what to run before a release
  at <- grep("Before a release", lines, fixed = TRUE)
  expect_true(length(at) >= 1L)
  paras <- vapply(at, function(i) {
    s <- i; while (s > 1L && nzchar(trimws(lines[s - 1L]))) s <- s - 1L
    e <- i; while (e < length(lines) && nzchar(trimws(lines[e + 1L]))) e <- e + 1L
    paste(lines[s:e], collapse = " ")
  }, character(1))
  expect_true(any(grepl("tools/vignettes-knit --check", paras, fixed = TRUE)))
})

# --- tools/run-tests-lib.R ----------------------------------------------------------------

test_that("run-tests-lib.R: the loader-order comment names the source build", {
  lines <- p259_read("tools", "run-tests-lib.R")
  at <- grep("^managed_refusal_before_load <- function", lines)
  expect_length(at, 1L)
  if (length(at) != 1L) return(invisible())
  s <- at - 1L
  while (s > 1L && grepl("^#", lines[s - 1L])) s <- s - 1L
  comment <- paste(lines[s:(at - 1L)], collapse = " ")
  expect_false(grepl("then the tree's own build, then the managed one", comment, fixed = TRUE))
  expect_match(comment, "source = TRUE", fixed = TRUE)
})
