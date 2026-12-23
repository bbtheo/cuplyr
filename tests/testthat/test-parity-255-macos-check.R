# #255 and two items of #195: a clean R CMD check --as-cran on every CI job,
# macOS included.
#
#   - the #180 managed-runtime tests compile a fake ELF library (p179_cc()) and
#     exercise a loader that supports Linux on x86_64 only: on any other machine
#     they skip before the compile, and the platform-independent ones still run
#   - the unsupported-platform message is tested on the macOS job itself
#   - no Rd example uses a package that is only in Suggests without a guard
#   - R's own scanner finds no undeclared CRAN package in the tests
#
# No GPU and no child process: every test here must run on the CI jobs. macOS
# is simulated on Linux by mocking cuplyr_platform(), the package's platform seam.

p255_darwin <- function() list(os = "Darwin", arch = "arm64", glibc = NA_character_)
p255_linux_arm <- function() list(os = "Linux", arch = "aarch64", glibc = "2.35")

p255_file <- function(name) {
  path <- testthat::test_path(name)
  skip_if_not(file.exists(path), paste(name, "not available in this test context"))
  path
}

# A test file's top level: its definitions, evaluated into a new environment as
# the file itself would (its parent is this file's environment, so the helpers
# are found), and its test_that() calls as list(desc, code). gpu_child_r() is
# replaced by a stub that fails: nothing here may start a child.
p255_load <- function(name) {
  exprs <- as.list(parse(p255_file(name), keep.source = FALSE))
  is_test <- vapply(exprs, function(e) is.call(e) && identical(e[[1L]], quote(test_that)), NA)
  env <- new.env(parent = parent.env(environment()))
  for (e in exprs[!is_test]) eval(e, env)
  env$gpu_child_r <- function(...) stop("p255: a child R process was started", call. = FALSE)
  tests <- lapply(exprs[is_test], function(e) {
    m <- match.call(testthat::test_that, e)
    list(desc = m$desc, code = m$code)
  })
  list(env = env, tests = tests)
}

# Names of the functions defined in `env` that call `p179_cc()`, directly or
# through `p180_fake_binding()` or another function defined there.
p255_compilers <- function(env) {
  fns <- Filter(function(n) is.function(env[[n]]), ls(env, all.names = TRUE))
  reach <- character()
  repeat {
    hit <- fns[vapply(fns, function(n) {
      any(c("p179_cc", "p180_fake_binding", reach) %in% all.names(body(env[[n]])))
    }, NA)]
    hit <- setdiff(hit, reach)
    if (!length(hit)) break
    reach <- c(reach, hit)
  }
  sort(reach)
}

# "ran", or "skip: <message>" when `expr` skips.
p255_outcome <- function(expr) {
  tryCatch({
    force(expr)
    "ran"
  }, skip = function(s) paste("skip:", conditionMessage(s)))
}

# A test's code run as the body of a function in `env`, so its local_*() mocks,
# temporary directories and environment variables end with it. With
# `catch_errors`, an error becomes "error: <message>" instead of failing here.
p255_run <- function(code, env, catch_errors = TRUE) {
  f <- function() NULL
  body(f) <- code
  environment(f) <- env
  if (!catch_errors) {
    return(p255_outcome(f()))
  }
  tryCatch(p255_outcome(f()), error = function(e) paste("error:", conditionMessage(e)))
}

# --- the Linux-only fixtures ------------------------------------------------------

test_that("p179_cc() skips on macOS before it compiles anything", {
  out <- file.path(withr::local_tempdir("p255-"), "libp255.so")
  local_mocked_bindings(cuplyr_platform = p255_darwin)
  res <- p255_outcome(p179_cc(out, "libp255.so"))
  expect_match(res, "^skip: .*Linux")
  expect_false(file.exists(out))
})

test_that("every fixture of the #180 managed and report tests that compiles skips on macOS", {
  managed <- p255_load("test-parity-180-managed.R")
  report <- p255_load("test-parity-180-report.R")
  fx_managed <- p255_compilers(managed$env)
  fx_report <- p255_compilers(report$env)
  # the fixtures the managed tests compile with (a test of the call graph too)
  expect_true(all(c("p180m_fake_binding", "p180m_libs", "p180m_cudf_libs") %in% fx_managed),
              info = paste(fx_managed, collapse = ", "))

  local_mocked_bindings(cuplyr_platform = p255_darwin)
  for (n in fx_managed) {
    expect_match(p255_outcome(managed$env[[n]]()), "^skip: .*Linux", label = n)
  }
  for (n in fx_report) {
    expect_match(p255_outcome(report$env[[n]]()), "^skip: .*Linux", label = n)
  }
})

test_that("the managed-runtime fixtures skip on Linux other than x86_64 too", {
  managed <- p255_load("test-parity-180-managed.R")
  local_mocked_bindings(cuplyr_platform = p255_linux_arm)
  for (n in p255_compilers(managed$env)) {
    expect_match(p255_outcome(managed$env[[n]]()), "^skip: .*x86_64", label = n)
  }
})

test_that("on Linux x86_64 the guarded fixtures still compile", {
  info <- Sys.info()
  skip_if_not(identical(info[["sysname"]], "Linux") && info[["machine"]] %in% c("x86_64", "amd64"),
              "needs Linux on x86_64")
  skip_if(!nzchar(Sys.which("cc")), "cc not available")
  out <- file.path(withr::local_tempdir("p255-"), "libp255.so")
  expect_identical(p255_outcome(p179_cc(out, "libp255.so")), "ran")
  expect_true(file.exists(out))

  managed <- p255_load("test-parity-180-managed.R")
  for (n in p255_compilers(managed$env)) {
    made <- NULL
    expect_identical(p255_outcome(made <- managed$env[[n]]()), "ran", label = n)
    expect_true(length(unlist(made)) > 0L && all(file.exists(unlist(made))), label = n)
  }
})

test_that("on macOS every managed-runtime test skips before it compiles or starts a child", {
  managed <- p255_load("test-parity-180-managed.R")
  expect_gt(length(managed$tests), 0L)
  local_mocked_bindings(cuplyr_platform = p255_darwin)
  out <- vapply(managed$tests, function(t) p255_run(t$code, managed$env), "")
  names(out) <- vapply(managed$tests, function(t) as.character(t$desc), "")
  bad <- out[!grepl("^skip: .*Linux", out)]
  expect(length(bad) == 0L,
         paste0("not skipped on macOS:\n", paste0("  ", names(bad), " -> ", bad, collapse = "\n")))
})

test_that("on macOS the report tests that need no GPU run and pass", {
  report <- p255_load("test-parity-180-report.R")
  needs_gpu <- function(t) "skip_if_no_gpu" %in% all.names(t$code)
  free <- Filter(Negate(needs_gpu), report$tests)
  expect_gt(length(free), 0L)
  local_mocked_bindings(cuplyr_platform = p255_darwin)
  for (t in free) {
    expect_identical(p255_run(t$code, report$env, catch_errors = FALSE), "ran", label = t$desc)
  }
})

# --- the platform message, on the macOS job itself ---------------------------------

test_that("on a machine that is not Linux the loader and the installer say so, naming it", {
  p <- cuplyr_platform()
  if (identical(p$os, "Linux")) {
    # macOS for real on the macOS job; simulated here
    local_mocked_bindings(cuplyr_platform = p255_darwin)
    p <- p255_darwin()
  }
  withr::local_envvar(CUPLYR_CACHE_DIR = withr::local_tempdir("p255-cache-"))

  res <- cuplyr_resolve_managed()
  expect_true(is.na(res$path))
  expect_identical(res$problem$class, "cuplyr_error_backend_platform")
  expect_match(res$problem$message, "needs Linux on x86_64", fixed = TRUE)
  expect_match(res$problem$message, paste0("this machine is ", p$os, " ", p$arch), fixed = TRUE)
  expect_match(res$problem$message, "CUPLYR_BINDING", fixed = TRUE)
  # a source build needs Linux too: not offered here
  expect_no_match(res$problem$message, "source = TRUE", fixed = TRUE)

  expect_error(cuplyr_preflight_platform(), paste0("supports Linux only; this is ", p$os),
               fixed = TRUE)
})

# --- examples and declared packages (#195) ------------------------------------------

p255_desc_field <- function(name) {
  desc <- read.dcf(system.file("DESCRIPTION", package = "cuplyr"))
  if (!name %in% colnames(desc)) return(character())
  v <- trimws(sub("\\(.*$", "", trimws(strsplit(desc[1L, name], ",")[[1L]])))
  v[nzchar(v)]
}

# Packages an `if` condition checks for: requireNamespace("p"), require("p"),
# rlang::is_installed("p").
p255_checked <- function(cond) {
  found <- character()
  walk <- function(x) {
    if (!is.call(x)) return(invisible())
    head <- x[[1L]]
    name <- if (is.symbol(head)) as.character(head) else if (is.call(head) && length(head) == 3L) {
      as.character(head[[3L]])
    } else ""
    if (name %in% c("requireNamespace", "require", "is_installed") && length(x) >= 2L &&
        is.character(x[[2L]])) {
      found <<- c(found, x[[2L]])
    }
    for (i in seq_along(x)) if (!identical(x[[i]], quote(expr = ))) walk(x[[i]])
  }
  walk(cond)
  found
}

# The packages `exprs` reach with `pkg::`/`pkg:::` outside the branch of an `if`
# that checks for that package.
p255_unguarded <- function(exprs) {
  found <- character()
  walk <- function(x, guarded) {
    if (is.call(x)) {
      head <- x[[1L]]
      if (identical(head, as.name("::")) || identical(head, as.name(":::"))) {
        pkg <- as.character(x[[2L]])
        if (!pkg %in% guarded) found <<- c(found, pkg)
        return(invisible())
      }
      if (identical(head, as.name("if"))) {
        walk(x[[2L]], guarded)
        walk(x[[3L]], c(guarded, p255_checked(x[[2L]])))
        if (length(x) > 3L) walk(x[[4L]], guarded)
        return(invisible())
      }
      for (i in seq_along(x)) if (!identical(x[[i]], quote(expr = ))) walk(x[[i]], guarded)
    } else if (is.expression(x) || is.list(x)) {
      for (el in as.list(x)) walk(el, guarded)
    }
  }
  walk(exprs, character())
  unique(found)
}

p255_rd_db <- function() {
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
  if (dir.exists(file.path(root, "man")) && file.exists(file.path(root, "DESCRIPTION"))) {
    return(tools::Rd_db(dir = root))
  }
  db <- tryCatch(tools::Rd_db("cuplyr"), error = function(e) NULL)
  skip_if(is.null(db) || !length(db), "the Rd files are not available in this test context")
  db
}

p255_example_code <- function(rd) {
  tf <- tempfile(fileext = ".R")
  on.exit(unlink(tf))
  tools::Rd2ex(rd, tf)
  if (!file.exists(tf)) return(NULL)
  parse(tf, keep.source = FALSE)
}

test_that("the unguarded-package scanner sees through if (requireNamespace()) only", {
  ex <- parse(text = c(
    "a::f()",
    "if (requireNamespace('b', quietly = TRUE)) b::g() else c::h()",
    "if (requireNamespace('d')) (if (TRUE) withAutoprint else force)({ d::x(); e::y() })",
    "if (rlang::is_installed('f')) f::z()"
  ), keep.source = FALSE)
  expect_setequal(p255_unguarded(ex), c("a", "c", "e", "rlang"))
})

test_that("no example uses a package that is only in Suggests without checking for it", {
  suggests <- setdiff(p255_desc_field("Suggests"),
                      c(p255_desc_field("Depends"), p255_desc_field("Imports")))
  expect_true("withr" %in% suggests)
  db <- p255_rd_db()
  bad <- character()
  for (nm in names(db)) {
    code <- p255_example_code(db[[nm]])
    if (is.null(code)) next
    hit <- intersect(p255_unguarded(code), suggests)
    if (length(hit)) bad <- c(bad, paste0(nm, ": ", paste(hit, collapse = ", ")))
  }
  expect(length(bad) == 0L,
         paste0("examples use Suggests packages without a guard:\n  ", paste(bad, collapse = "\n  ")))
})

test_that("the ?cuplyr-options example runs", {
  db <- p255_rd_db()
  nm <- grep("^cuplyr-options[.]Rd$", names(db), value = TRUE)
  expect_length(nm, 1L)
  code <- p255_example_code(db[[nm]])
  expect_false(is.null(code))
  withr::local_options(cuplyr.fallback = NULL)
  withr::local_envvar(CUPLYR_EXEC_MODE = NA)
  env <- new.env(parent = globalenv())
  expect_no_error(utils::capture.output(for (e in code) eval(e, env)))
})

test_that("R CMD check's own scanner finds no undeclared CRAN package in the tests", {
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
  skip_if_not(file.exists(file.path(root, "DESCRIPTION")) && dir.exists(file.path(root, "tests")),
              "package source tree not available in this test context")
  tools_ns <- asNamespace("tools")
  skip_if_not(exists(".check_packages_used_helper", envir = tools_ns, inherits = FALSE) &&
                exists(".read_description", envir = tools_ns, inherits = FALSE),
              "this R has no tools:::.check_packages_used_helper()")
  db <- get(".read_description", envir = tools_ns)(file.path(root, "DESCRIPTION"))
  withr::local_dir(file.path(root, "tests"))
  # what --as-cran reads (_R_CHECK_PACKAGES_USED_IN_TESTS_USE_SUBDIRS_=true)
  files <- c(list.files(".", pattern = "\\.[rR]$"),
             list.files("testthat", pattern = "\\.[rR]$", full.names = TRUE))
  res <- get(".check_packages_used_helper", envir = tools_ns)(db, files)
  found <- unique(c(res$others, res$imports, res$data))
  # Not CRAN packages, so R CMD check drops them (it keeps only names in CRAN's
  # index): placeholders in quoted test code, and polars, whose tests skip
  # without it. The same list as test-parity-182-cran-check.R.
  not_on_cran <- c("pkg", "mypkg", "my-pkg", "a.b", ".a", "polars")
  extra <- setdiff(found, not_on_cran)
  expect(length(extra) == 0L,
         paste0("used in tests but not declared: ", paste(sort(extra), collapse = ", ")))
})
