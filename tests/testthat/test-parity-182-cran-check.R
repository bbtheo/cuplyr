# 182: every pull request gets a network-free `R CMD check --as-cran` on Linux
# (R release and R devel) and macOS, with nothing native installed: no CUDA,
# no RAPIDS, no binding. It replaces the old install-matrix workflow, which
# built against RAPIDS.
#
# Static checks: no GPU, no network. They read the source checkout
# (.github/, DESCRIPTION, README.md, cran-comments.md) and skip in an installed
# package, where none of that is shipped. The CI runs themselves are the rest
# of the acceptance.

p182_root <- function() {
  root <- testthat::test_path("..", "..")
  if (!file.exists(file.path(root, "DESCRIPTION")) ||
      !dir.exists(file.path(root, ".github"))) {
    testthat::skip("not in a source checkout; .github/ is not shipped")
  }
  normalizePath(root)
}

p182_workflow_path <- function() {
  file.path(p182_root(), ".github", "workflows", "R-CMD-check.yaml")
}

# Workflow text with YAML comment lines and trailing comments removed, so a
# comment such as "no CUDA here" doesn't count as using it.
p182_workflow_code <- function(path = p182_workflow_path()) {
  lines <- readLines(path, warn = FALSE)
  lines <- lines[!grepl("^\\s*#", lines)]
  lines <- sub("\\s+#.*$", "", lines)
  paste(lines, collapse = "\n")
}

p182_workflow <- function() {
  testthat::skip_if_not_installed("yaml")
  yaml::read_yaml(p182_workflow_path())
}

# The matrix entries of every job, each flattened to a named character vector.
# Accepts `matrix: config: [...]` (the tidyverse layout) and `matrix: include:`.
p182_matrix_entries <- function(wf) {
  out <- list()
  for (job in wf$jobs) {
    m <- job$strategy$matrix
    if (is.null(m)) next
    for (key in c("config", "include")) {
      for (e in m[[key]]) out[[length(out) + 1L]] <- unlist(e)
    }
  }
  out
}

p182_has_entry <- function(entries, os, r) {
  any(vapply(entries, function(e) {
    isTRUE(grepl(os, e[["os"]] %||% "", ignore.case = TRUE)) &&
      identical(unname(e[["r"]] %||% ""), r)
  }, logical(1)))
}

p182_check_log_env <- function() {
  path <- file.path(p182_root(), ".github", "scripts", "check-log.R")
  expect_true(file.exists(path), label = ".github/scripts/check-log.R exists")
  env <- new.env(parent = baseenv())
  sys.source(path, envir = env)
  expect_true(is.function(env$check_log_problems),
              label = "check-log.R defines check_log_problems()")
  env
}

# --- Check-log fixtures (as R 4.6 prints them, with and without UTF-8 quotes) ---

p182_lq <- "‘"
p182_rq <- "’"

p182_q <- function(x, ascii = FALSE) {
  if (ascii) paste0("'", x, "'") else paste0(p182_lq, x, p182_rq)
}

p182_binding_error <- paste0(
  "cuplyr's GPU binding is not available: no binding was found. Set ",
  "CUPLYR_BINDING to the path of cuplyr.so, or install a build of cuplyr ",
  "that ships binding/cuplyr.so."
)

p182_ffc_entry <- function(sym, call_lines, ascii = FALSE) {
  c(
    paste0("  Evaluating ", p182_q(paste0(".cuplyr_native$`", sym, "`"), ascii),
           " during check gives error"),
    paste0(p182_q(p182_binding_error, ascii), ":"),
    call_lines
  )
}

p182_incoming_note <- function(extra = character(), ascii = FALSE) {
  c(
    "* checking CRAN incoming feasibility ... NOTE",
    paste0("Maintainer: ", p182_q("Theo Blauberg <theo.blauberg@outlook.com>", ascii)),
    "",
    extra,
    "Version contains large components (0.2.0.9000)"
  )
}

p182_ffc_note <- function(extra = character(), ascii = FALSE) {
  c(
    "* checking foreign function calls ... NOTE",
    "Registration problems:",
    p182_ffc_entry("_cuplyr_cuplyr_build_versions",
                   "   .Call(.cuplyr_native$`_cuplyr_cuplyr_build_versions`)", ascii),
    p182_ffc_entry("_cuplyr_df_to_gpu",
                   "   .Call(.cuplyr_native$`_cuplyr_df_to_gpu`, df)", ascii),
    p182_ffc_entry("_cuplyr_factor_from_codes_cpp",
                   c("   .Call(.cuplyr_native$`_cuplyr_factor_from_codes_cpp`, codes, ",
                     "       levels, ordered)"), ascii),
    extra,
    paste0("See chapter ", p182_q("System and foreign language interfaces", ascii),
           " in the ", p182_q("Writing R", ascii)),
    paste0("Extensions", p182_rq, " manual.")
  )
}

p182_log <- function(incoming = p182_incoming_note(), ffc = p182_ffc_note(),
                     middle = character(), done = TRUE, status = "Status: 2 NOTEs") {
  c(
    "* using log directory /tmp/check/cuplyr.Rcheck",
    "* using R version 4.6.1 (2026-06-24)",
    "* using platform: x86_64-pc-linux-gnu",
    "* using session charset: UTF-8",
    "* using options --no-manual --as-cran",
    "* checking for file cuplyr/DESCRIPTION ... OK",
    "* this is package cuplyr version 0.2.0.9000",
    "* package encoding: UTF-8",
    incoming,
    "* checking package namespace information ... OK",
    "* checking package dependencies ... INFO",
    "Packages suggested but not available for checking:",
    "  'bench', 'arrow'",
    "* checking installed package size ... INFO",
    "  installed size is  5.2Mb",
    "* checking S3 generic/method consistency ... OK",
    ffc,
    "* checking R code for possible problems ... [20s/20s] OK",
    middle,
    "* checking tests ...",
    "  Running 'testthat.R' [101s/112s]",
    " [101s/112s] OK",
    "* checking re-building of vignette outputs ... OK",
    if (done) c("* DONE", "", status)
  )
}

# --- The workflow ---

test_that("the install-matrix workflow is gone and no workflow but binding.yaml builds against RAPIDS", {
  root <- p182_root()
  wf_dir <- file.path(root, ".github", "workflows")
  expect_false(file.exists(file.path(wf_dir, "install-matrix.yml")))
  files <- dir(wf_dir, pattern = "[.]ya?ml$", full.names = TRUE)
  expect_true(length(files) >= 1L)
  for (f in files) {
    code <- p182_workflow_code(f)
    words <- c("pixi", "conda", "install.sh", "cuda", "rapids", "cudf", "nvidia", "CUPLYR_BINDING")
    # binding.yaml builds the binding against the locked RAPIDS and CUDA wheels
    # on purpose (#181), and names them in its release notes; it still uses no
    # pixi, conda or install.sh
    if (basename(f) == "binding.yaml") {
      words <- setdiff(words, c("cuda", "rapids", "cudf", "nvidia"))
    }
    for (word in words) {
      expect_false(grepl(word, code, ignore.case = TRUE, fixed = FALSE),
                   label = sprintf("%s mentions '%s'", basename(f), word))
    }
  }
})

test_that("R-CMD-check.yaml runs on every pull request, drafts included, and on main", {
  expect_true(file.exists(p182_workflow_path()))
  wf <- p182_workflow()
  # YAML 1.1 reads the bare key `on` as TRUE.
  on <- wf[["on"]] %||% wf[["TRUE"]]
  expect_false(is.null(on), label = "the workflow has an `on:` section")
  triggers <- if (is.character(on)) on else names(on)
  expect_true("pull_request" %in% triggers)
  expect_true("push" %in% triggers)
  if (is.list(on) && is.list(on$push) && !is.null(on$push$branches)) {
    expect_true("main" %in% unlist(on$push$branches))
  }
  # Drafts are not skipped: the checks are meant to be required on main.
  expect_false(grepl("draft", p182_workflow_code(), ignore.case = TRUE))
})

test_that("the matrix covers Linux with R release and R devel, and macOS", {
  entries <- p182_matrix_entries(p182_workflow())
  expect_true(length(entries) >= 3L)
  expect_true(p182_has_entry(entries, "ubuntu", "release"),
              label = "an ubuntu / R release entry")
  expect_true(p182_has_entry(entries, "ubuntu", "devel"),
              label = "an ubuntu / R devel entry")
  expect_true(p182_has_entry(entries, "macos", "release"),
              label = "a macOS / R release entry")
})

test_that("the check is R CMD check --as-cran with the network cut on both systems", {
  code <- p182_workflow_code()
  expect_match(code, "--as-cran", fixed = TRUE)
  expect_match(code, "R CMD check", fixed = TRUE)
  # Linux: a network namespace. macOS: a sandbox profile without network.
  expect_match(code, "unshare", fixed = TRUE)
  expect_match(code, "sandbox-exec", fixed = TRUE)
  # The build and the check themselves run inside the cut: every command line
  # (with its backslash continuations) that runs R CMD build or R CMD check
  # goes through offline.sh.
  cmd_lines <- strsplit(gsub("\\\\\n\\s*", " ", code), "\n", fixed = TRUE)[[1]]
  cmd_lines <- cmd_lines[!grepl("^\\s*(-\\s+)?name:", cmd_lines)]
  runs <- grep("R CMD (build|check)\\b", cmd_lines, value = TRUE)
  expect_true(any(grepl("R CMD build", runs, fixed = TRUE)))
  expect_true(any(grepl("R CMD check", runs, fixed = TRUE)))
  for (l in runs) {
    expect_match(l, "offline.sh", fixed = TRUE,
                 label = sprintf("`%s` runs through offline.sh", trimws(l)))
  }
  # The check-log step judges the result.
  expect_match(code, "check-log.R", fixed = TRUE)
  # Dependencies come from pak, not from a native toolchain.
  expect_match(code, "pak::", fixed = TRUE)
})

test_that("the dependency cache follows new CRAN releases", {
  code <- p182_workflow_code()
  # Resolved versions decide the cache key; a stale library is upgraded.
  expect_match(code, "pak::lockfile_create", fixed = TRUE)
  expect_match(code, "pak::lockfile_install", fixed = TRUE)
  expect_match(code, "hashFiles('.github/pkg.lock", fixed = TRUE)
  expect_false(grepl("hashFiles('DESCRIPTION')", code, fixed = TRUE))
  expect_false(grepl("upgrade\\s*=\\s*FALSE", code))
})

test_that("the job names to require on main don't depend on runs-on", {
  wf <- p182_workflow()
  job <- wf$jobs[[1]]
  expect_false(grepl("matrix.config.os", job$name %||% "", fixed = TRUE))
  names_seen <- vapply(p182_matrix_entries(wf), function(e) unname(e[["name"]] %||% NA_character_),
                       character(1))
  expect_setequal(names_seen, c("ubuntu-latest (release)", "ubuntu-latest (devel)",
                                "macos-latest (release)"))
})

test_that("the moved links CRAN's URL check reported are gone", {
  root <- p182_root()
  files <- c(file.path(root, "README.md"),
             dir(file.path(root, "man"), pattern = "[.]Rd$", full.names = TRUE))
  txt <- unlist(lapply(files, readLines, warn = FALSE))
  for (old in c("https://github.com/rapidsai/cudf", "https://pixi.sh",
                "https://rapids.ai")) {
    expect_false(any(grepl(old, txt, fixed = TRUE)), label = sprintf("%s is still linked", old))
  }
})

test_that("the README badge points at the R CMD check workflow", {
  readme <- readLines(file.path(p182_root(), "README.md"), warn = FALSE)
  expect_false(any(grepl("install-matrix", readme, fixed = TRUE)))
  expect_true(any(grepl("actions/workflows/R-CMD-check.yaml/badge.svg", readme, fixed = TRUE)))
})

# --- The check-log judge ---

test_that("a log with only the two expected NOTEs passes", {
  env <- p182_check_log_env()
  expect_identical(length(env$check_log_problems(p182_log())), 0L)
  # ASCII quotes, as R prints them outside a UTF-8 locale.
  ascii <- p182_log(incoming = p182_incoming_note(ascii = TRUE),
                    ffc = p182_ffc_note(ascii = TRUE))
  expect_identical(length(env$check_log_problems(ascii)), 0L)
  # A release version has no version NOTE; a first submission says so.
  inc <- p182_incoming_note(extra = c("New submission", ""))
  expect_identical(length(env$check_log_problems(p182_log(incoming = inc))), 0L)
  inc_no_version <- head(p182_incoming_note(), -1L)
  expect_identical(length(env$check_log_problems(p182_log(incoming = inc_no_version))), 0L)
})

test_that("a log without the expected NOTEs passes too", {
  env <- p182_check_log_env()
  clean <- p182_log(incoming = "* checking CRAN incoming feasibility ... OK",
                    ffc = "* checking foreign function calls ... OK",
                    status = "Status: OK")
  expect_identical(length(env$check_log_problems(clean)), 0L)
})

test_that("any WARNING or ERROR fails", {
  env <- p182_check_log_env()
  warn <- p182_log(middle = c(
    "* checking for unstated dependencies in 'tests' ... WARNING",
    "'::' or ':::' imports not declared from:",
    "  'purrr'"
  ), status = "Status: 1 WARNING, 2 NOTEs")
  expect_true(length(env$check_log_problems(warn)) >= 1L)
  err <- p182_log(middle = c(
    "* checking examples ... ERROR",
    "Running examples in 'cuplyr-Ex.R' failed"
  ), status = "Status: 1 ERROR, 2 NOTEs")
  expect_true(length(env$check_log_problems(err)) >= 1L)
  timed_warn <- p182_log(middle = "* checking R code for possible problems ... [5s/5s] WARNING")
  expect_true(length(env$check_log_problems(timed_warn)) >= 1L)
})

test_that("an unexplained NOTE fails, with its check named in the problem", {
  env <- p182_check_log_env()
  other <- p182_log(middle = c(
    "* checking for non-standard things in the check directory ... NOTE",
    "Found the following files/directories:",
    "  'foo.csv'"
  ), status = "Status: 3 NOTEs")
  probs <- env$check_log_problems(other)
  expect_true(length(probs) >= 1L)
  expect_true(any(grepl("non-standard things", probs, fixed = TRUE)))
  timed <- p182_log(middle = c(
    "* checking R code for possible problems ... [20s/20s] NOTE",
    "foo: no visible binding for global variable 'x'"
  ))
  expect_true(length(env$check_log_problems(timed)) >= 1L)
})

test_that("an expected NOTE with something else in it fails", {
  env <- p182_check_log_env()
  # Another item in the incoming-feasibility NOTE.
  spell <- p182_incoming_note(extra = c(
    "Possibly misspelled words in DESCRIPTION:",
    "  libcudf (3:40)",
    ""
  ))
  expect_true(length(env$check_log_problems(p182_log(incoming = spell))) >= 1L)
  # A foreign call into another package.
  other_pkg <- p182_ffc_note(extra = c(
    "Foreign function call to a different package:",
    "  .Call(\"foo\", ..., PACKAGE = \"bar\")"
  ))
  expect_true(length(env$check_log_problems(p182_log(ffc = other_pkg))) >= 1L)
  # A registration problem that is not one of the binding's wrappers.
  other_sym <- p182_ffc_note(extra = c(
    paste0("  Evaluating ", p182_q("my_symbol"), " during check gives error"),
    paste0(p182_q("object 'my_symbol' not found"), ":"),
    "   .Call(my_symbol, x)"
  ))
  expect_true(length(env$check_log_problems(p182_log(ffc = other_sym))) >= 1L)
  unregistered <- p182_ffc_note(extra = c(
    paste0("  symbol ", p182_q("foo"), " not in namespace:"),
    "   .Call(\"foo\", x, PACKAGE = \"cuplyr\")"
  ))
  expect_true(length(env$check_log_problems(p182_log(ffc = unregistered))) >= 1L)
})

test_that("the 00check.log layout of the tests step is read too", {
  env <- p182_check_log_env()
  # In 00check.log the status sits on the header line, then the runner line.
  tests_ok <- c("* checking tests ... [85s/85s] OK", "  Running 'testthat.R' [85s/85s]")
  lg <- p182_log()
  i <- which(lg == "* checking tests ...")
  log_layout <- c(lg[seq_len(i - 1L)], tests_ok, lg[-seq_len(i + 2L)])
  expect_identical(length(env$check_log_problems(log_layout)), 0L)
  tests_err <- c(
    "* checking tests ... [85s/85s] ERROR",
    "  Running 'testthat.R' [85s/85s]",
    "Running the tests in 'tests/testthat.R' failed.",
    "Last 13 lines of output:",
    "  [ FAIL 1 | WARN 0 | SKIP 10 | PASS 100 ]"
  )
  log_err <- c(lg[seq_len(i - 1L)], tests_err, lg[-seq_len(i + 2L)])
  log_err[length(log_err)] <- "Status: 1 ERROR, 2 NOTEs"
  probs <- env$check_log_problems(log_err)
  expect_true(length(probs) >= 1L)
  expect_true(any(grepl("tests", probs, fixed = TRUE)))
})

test_that("a Status line that counts more than the log shows fails", {
  env <- p182_check_log_env()
  # The headers say 2 allowed NOTEs, the summary disagrees: something was missed.
  expect_true(length(env$check_log_problems(p182_log(status = "Status: 1 WARNING, 2 NOTEs"))) >= 1L)
  expect_true(length(env$check_log_problems(p182_log(status = "Status: 1 ERROR, 2 NOTEs"))) >= 1L)
  expect_true(length(env$check_log_problems(p182_log(status = "Status: 3 NOTEs"))) >= 1L)
  expect_identical(length(env$check_log_problems(p182_log(status = "Status: 2 NOTEs"))), 0L)
  # Singular, as R prints one NOTE.
  one <- p182_log(incoming = "* checking CRAN incoming feasibility ... OK",
                  status = "Status: 1 NOTE")
  expect_identical(length(env$check_log_problems(one)), 0L)
  # A release version: the incoming check passes with a note to the CRAN
  # maintainers, which is not a NOTE.
  rel <- c("* checking CRAN incoming feasibility ... [3s/3s] Note_to_CRAN_maintainers",
           paste0("Maintainer: ", p182_q("Theo Blauberg <theo.blauberg@outlook.com>")))
  expect_identical(length(env$check_log_problems(p182_log(incoming = rel, status = "Status: 1 NOTE"))), 0L)
})

test_that("a truncated or empty log fails", {
  env <- p182_check_log_env()
  expect_true(length(env$check_log_problems(p182_log(done = FALSE))) >= 1L)
  expect_true(length(env$check_log_problems(character())) >= 1L)
})

# --- Package metadata the check reads ---

# Packages the test files use through `pkg::`/`pkg:::` or library(),
# require(), requireNamespace(), loadNamespace() with a literal name, the
# calls R CMD check's "unstated dependencies in tests" looks at.
p182_used_packages <- function(exprs) {
  found <- character()
  # Empty arguments (a formal without default) can't be bound to a variable.
  walk_all <- function(xs) {
    for (i in seq_along(xs)) {
      if (!identical(xs[[i]], quote(expr = ))) walk(xs[[i]])
    }
  }
  walk <- function(x) {
    if (is.call(x)) {
      fn <- x[[1L]]
      if (is.symbol(fn)) {
        f <- as.character(fn)
        if (f %in% c("::", ":::") && length(x) >= 2L) {
          found <<- c(found, as.character(x[[2L]]))
        } else if (f %in% c("library", "require", "requireNamespace", "loadNamespace") &&
                   length(x) >= 2L) {
          arg <- x[[2L]]
          char_only <- isTRUE(tryCatch(eval(x$character.only, baseenv()),
                                       error = function(e) FALSE))
          if (is.character(arg) && length(arg) == 1L) {
            found <<- c(found, arg)
          } else if (is.symbol(arg) && f %in% c("library", "require") && !char_only) {
            found <<- c(found, as.character(arg))
          }
        }
      }
      walk_all(as.list(x))
    } else if (is.expression(x) || is.list(x) || is.pairlist(x)) {
      walk_all(as.list(x))
    }
  }
  walk(exprs)
  unique(found)
}

test_that("the dependency scanner finds the calls R CMD check looks at", {
  ex <- parse(text = c(
    "a::f()", "b:::g()", "library(c)", "require('d')",
    "requireNamespace(\"e\", quietly = TRUE)", "loadNamespace('f')",
    "library(pkg, character.only = TRUE)", "x <- 'z::y'",
    "function() h::i(j::k)"
  ), keep.source = FALSE)
  expect_setequal(p182_used_packages(ex), c("a", "b", "c", "d", "e", "f", "h", "j"))
})

test_that("DESCRIPTION declares every package the tests use", {
  root <- p182_root()
  desc <- read.dcf(file.path(root, "DESCRIPTION"))
  field <- function(name) {
    if (!name %in% colnames(desc)) return(character())
    v <- strsplit(desc[1, name], ",")[[1]]
    v <- trimws(sub("\\(.*$", "", trimws(v)))
    v[nzchar(v)]
  }
  declared <- c(field("Depends"), field("Imports"), field("Suggests"),
                field("LinkingTo"))
  base_pkgs <- c("base", "compiler", "datasets", "grDevices", "graphics",
                 "grid", "methods", "parallel", "splines", "stats", "stats4",
                 "tcltk", "tools", "utils", "cuplyr")
  # Names that are not CRAN packages. R CMD check keeps only the undeclared
  # names it finds in CRAN's package index, so these never reach its report
  # (the network-free CI check has to give it that index offline):
  # placeholders in quoted test code (`quote(mypkg::c(1, 2))`) and polars,
  # which is not on CRAN and whose tests skip when it is absent.
  not_on_cran <- c("pkg", "mypkg", "my-pkg", "a.b", ".a", "polars")
  files <- dir(file.path(root, "tests"), pattern = "[.][Rr]$", recursive = TRUE,
               full.names = TRUE)
  used <- character()
  for (f in files) used <- c(used, p182_used_packages(parse(f, keep.source = FALSE)))
  missing_pkgs <- setdiff(unique(used), c(declared, base_pkgs, not_on_cran))
  expect(
    length(missing_pkgs) == 0L,
    paste0("used in tests but not in DESCRIPTION: ",
           paste(sort(missing_pkgs), collapse = ", "))
  )
})

test_that("cran-comments.md exists, is not built into the package, and explains both NOTEs", {
  root <- p182_root()
  path <- file.path(root, "cran-comments.md")
  expect_true(file.exists(path))
  txt <- paste(readLines(path, warn = FALSE), collapse = "\n")
  expect_match(txt, "foreign function calls", fixed = TRUE)
  expect_match(txt, "large components", fixed = TRUE)
  expect_match(txt, "R CMD check", fixed = TRUE)
  ignore <- readLines(file.path(root, ".Rbuildignore"), warn = FALSE)
  ignore <- ignore[nzchar(ignore)]
  expect_true(any(vapply(ignore, function(p) grepl(p, "cran-comments.md", perl = TRUE),
                         logical(1))),
              label = ".Rbuildignore drops cran-comments.md")
})
