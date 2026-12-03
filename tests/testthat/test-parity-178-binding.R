# Acceptance tests for #178: the C++ sources move out of the package into
# inst/binding/ and are built separately as cuplyr.so (the "binding"). The
# package itself is pure R (NeedsCompilation: no). It loads the binding with
# dyn.load() from CUPLYR_BINDING (the tools/ wrappers point it at this
# worktree's build), checks its registered routines against the shipped
# manifest inst/native-symbols.tsv, and calls it through the generated
# wrappers in R/native.R, which read cached NativeSymbolInfo objects from the
# environment `.cuplyr_native`. inst/binding-source.sha256 records the hash of
# the binding sources, so a C++ change can't ship without the record (and,
# later, the published binding) changing with it.
#
# This file covers the source tree and a loaded session;
# test-parity-178-tarball.R covers the built and installed package.

# The package source tree these tests run in, or NULL in an installed-package
# context (R CMD check runs the tests from <pkg>.Rcheck/tests/testthat). Not
# keyed on src/ or inst/binding/: the layout is what is under test.
p178_root <- function() {
  root <- normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
  if (file.exists(file.path(root, "DESCRIPTION")) && dir.exists(file.path(root, "R")) &&
      file.exists(file.path(root, "NAMESPACE"))) {
    root
  } else {
    NULL
  }
}

p178_skip_if_no_source <- function() {
  root <- p178_root()
  skip_if(is.null(root), "package source tree not available in this test context")
  root
}

# A file shipped from inst/: from the source tree when there is one, else from
# the installed package.
p178_inst <- function(...) {
  root <- p178_root()
  if (!is.null(root)) {
    file.path(root, "inst", ...)
  } else {
    system.file(..., package = "cuplyr")
  }
}

p178_read_manifest <- function(path) {
  m <- utils::read.delim(path, colClasses = "character", quote = "", comment.char = "")
  m$nargs <- as.integer(m$nargs)
  m
}

# The `{"_cuplyr_x", (DL_FUNC) &_cuplyr_x, n}` rows of RcppExports.cpp.
p178_call_entries <- function(path) {
  txt <- readLines(path, warn = FALSE)
  re <- '^\\s*\\{"(_cuplyr_[A-Za-z0-9_]+)",\\s*\\(DL_FUNC\\)\\s*&[A-Za-z0-9_]+,\\s*([0-9]+)\\}'
  hit <- regmatches(txt, regexec(re, txt))
  hit <- Filter(length, hit)
  data.frame(symbol = vapply(hit, `[`, "", 2L),
             nargs = as.integer(vapply(hit, `[`, "", 3L)),
             stringsAsFactors = FALSE)
}

# The source hash of a binding directory (the algorithm in the issue's design):
# every non-hidden file except build outputs (*.o, *.so, *.d, src/Makevars),
# relative paths in C-locale order, "<sha256>  <path>\n" per file, and the
# sha256 of that text.
p178_source_hash <- function(dir) {
  files <- list.files(dir, recursive = TRUE)
  files <- files[!grepl("\\.(o|so|d)$", files) & files != "src/Makevars"]
  files <- files[order(files, method = "radix")]
  sums <- unname(tools::sha256sum(file.path(dir, files)))
  txt <- paste0(sums, "  ", files, "\n", collapse = "")
  tmp <- tempfile("p178-hash-")
  on.exit(unlink(tmp), add = TRUE)
  writeBin(charToRaw(txt), tmp)
  unname(tools::sha256sum(tmp))
}

p178_skip_if_no_sha256 <- function() {
  skip_if_not(exists("sha256sum", envir = asNamespace("tools"), inherits = FALSE),
              "tools::sha256sum() needs R >= 4.5")
}

# The loaded DLLs named cuplyr (the binding), as a plain list.
p178_cuplyr_dlls <- function() {
  dlls <- unclass(getLoadedDLLs())
  dlls[names(dlls) == "cuplyr"]
}

# The binding this worktree built (what the tools export as CUPLYR_BINDING).
p178_dev_binding <- function() {
  b <- Sys.getenv("CUPLYR_BINDING")
  if (!nzchar(b)) {
    root <- p178_root()
    if (!is.null(root)) b <- file.path(root, "inst", "binding", "cuplyr.so")
  }
  skip_if(!nzchar(b) || !file.exists(b), "no built binding (run tools/build)")
  normalizePath(b)
}

# The child's loader: this source tree, with no compile.
p178_load_source <- function(root) {
  suppressMessages(pkgload::load_all(root, quiet = TRUE, compile = FALSE, export_all = TRUE,
                                     helpers = FALSE, attach_testthat = FALSE))
}

# --- layout and metadata -----------------------------------------------------------

test_that("the C++ sources live in inst/binding/ and the package root has nothing to compile", {
  root <- p178_skip_if_no_source()
  expect_false(dir.exists(file.path(root, "src")), label = "a src/ directory at the package root")
  expect_false(file.exists(file.path(root, "configure")), label = "a configure script at the package root")
  expect_false(file.exists(file.path(root, "cleanup")), label = "a cleanup script at the package root")

  binding <- file.path(root, "inst", "binding")
  for (f in c("configure", "Makefile", "src/RcppExports.cpp", "src/Makevars.in")) {
    expect_true(file.exists(file.path(binding, f)), label = paste0("inst/binding/", f, " exists"))
  }
  cpp <- list.files(file.path(binding, "src"), pattern = "\\.cpp$")
  expect_gt(length(cpp), 20L)

  expect_false(file.exists(file.path(root, "R", "RcppExports.R")), label = "R/RcppExports.R exists")
  expect_true(file.exists(file.path(root, "R", "native.R")), label = "R/native.R exists")
  expect_true(file.exists(file.path(root, "inst", "native-symbols.tsv")),
              label = "inst/native-symbols.tsv exists")
  expect_true(file.exists(file.path(root, "inst", "binding-source.sha256")),
              label = "inst/binding-source.sha256 exists")
})

test_that("DESCRIPTION and NAMESPACE declare a package without compiled code", {
  root <- p178_skip_if_no_source()
  desc <- read.dcf(file.path(root, "DESCRIPTION"))
  fields <- colnames(desc)
  expect_identical(unname(desc[1, "NeedsCompilation"]), "no")
  expect_true("OS_type" %in% fields)
  if ("OS_type" %in% fields) expect_identical(unname(desc[1, "OS_type"]), "unix")
  expect_false("LinkingTo" %in% fields, label = "a LinkingTo field")
  # The binding is Rcpp code: Rcpp's own library has to be loaded before it.
  expect_match(unname(desc[1, "Imports"]), "\\bRcpp\\b")

  ns <- readLines(file.path(root, "NAMESPACE"), warn = FALSE)
  expect_false(any(grepl("^\\s*useDynLib", ns)), label = "a useDynLib() directive in NAMESPACE")
})

# --- generated files ---------------------------------------------------------------

test_that("the manifest lists exactly the routines RcppExports.cpp registers, with their arity", {
  root <- p178_skip_if_no_source()
  path <- file.path(root, "inst", "native-symbols.tsv")
  expect_identical(readLines(path, n = 1L, warn = FALSE), "symbol\tnargs")
  m <- p178_read_manifest(path)
  entries <- p178_call_entries(file.path(root, "inst", "binding", "src", "RcppExports.cpp"))

  expect_gt(nrow(entries), 50L)
  expect_false(anyDuplicated(m$symbol) > 0L, label = "a duplicated manifest symbol")
  expect_false(anyNA(m$nargs), label = "an unreadable nargs in the manifest")
  m <- m[order(m$symbol, method = "radix"), c("symbol", "nargs")]
  entries <- entries[order(entries$symbol, method = "radix"), ]
  rownames(m) <- rownames(entries) <- NULL
  expect_identical(m, entries)
})

test_that("R/native.R calls each routine through its cached symbol in .cuplyr_native", {
  root <- p178_skip_if_no_source()
  path <- file.path(root, "R", "native.R")
  head <- readLines(path, n = 3L, warn = FALSE)
  expect_true(any(grepl("do not edit by hand", head, fixed = TRUE)), label = "the generated-file header")
  expect_true(any(grepl("tools/document", head, fixed = TRUE)), label = "the header naming tools/document")

  m <- p178_read_manifest(file.path(root, "inst", "native-symbols.tsv"))
  exprs <- parse(path, keep.source = FALSE)

  # Every .Call() inside an expression.
  find_calls <- function(e) {
    if (!is.call(e)) return(list())
    here <- if (identical(e[[1]], as.name(".Call"))) list(e) else list()
    c(here, unlist(lapply(as.list(e)[-1], find_calls), recursive = FALSE))
  }

  seen <- character()
  for (e in exprs) {
    is_wrapper <- is.call(e) && identical(e[[1]], as.name("<-")) && is.name(e[[2]]) &&
      is.call(e[[3]]) && identical(e[[3]][[1]], as.name("function"))
    expect_true(is_wrapper, label = paste("a top-level expression that is not a wrapper:", deparse(e)[1]))
    if (!is_wrapper) next
    name <- as.character(e[[2]])
    fn <- eval(e[[3]], baseenv())
    calls <- find_calls(body(fn))
    expect_length(calls, 1L)
    if (length(calls) != 1L) next
    cl <- calls[[1]]
    expect_false("PACKAGE" %in% names(cl), label = paste(name, "passes PACKAGE ="))
    target <- cl[[2]]
    ok <- is.call(target) && identical(target[[1]], as.name("$")) &&
      identical(target[[2]], as.name(".cuplyr_native")) && is.name(target[[3]])
    expect_true(ok, label = paste(name, "reads its symbol as .cuplyr_native$<symbol>"))
    if (!ok) next
    sym <- as.character(target[[3]])
    expect_identical(name, sub("^_cuplyr_", "", sym))
    expect_true(sym %in% m$symbol, label = paste(sym, "is in the manifest"))
    nargs <- m$nargs[match(sym, m$symbol)]
    expect_identical(length(formals(fn)), nargs, label = paste(name, "formals vs manifest nargs"))
    expect_identical(length(cl) - 2L, nargs, label = paste(name, ".Call() arguments vs manifest nargs"))
    seen <- c(seen, sym)
  }
  expect_setequal(seen, m$symbol)
})

test_that("inst/binding-source.sha256 records the hash of the binding sources", {
  p178_skip_if_no_sha256()
  rec_path <- p178_inst("binding-source.sha256")
  dir <- p178_inst("binding")
  expect_true(nzchar(rec_path) && file.exists(rec_path), label = "inst/binding-source.sha256 exists")
  expect_true(nzchar(dir) && dir.exists(dir), label = "inst/binding/ exists")
  skip_if(!file.exists(rec_path) || !dir.exists(dir), "nothing to compare")

  recorded <- trimws(readLines(rec_path, n = 1L, warn = FALSE))
  expect_match(recorded, "^[0-9a-f]{64}$")
  expect_identical(
    recorded, p178_source_hash(dir),
    info = "inst/binding/ changed since the hash was recorded: run tools/document"
  )
})

# --- the binding in this session ---------------------------------------------------

test_that("under the tools, the session runs on this worktree's build, named by CUPLYR_BINDING", {
  root <- p178_skip_if_no_source()
  # the managed runner leaves CUPLYR_TEST_BUILT unset too: say why it skips
  skip_if_managed_binding()
  skip_if(!nzchar(Sys.getenv("CUPLYR_TEST_BUILT")), "not run by the tools/ test runner")
  b <- Sys.getenv("CUPLYR_BINDING")
  expect_true(nzchar(b), label = "CUPLYR_BINDING is set by the tools")
  skip_if(!nzchar(b), "CUPLYR_BINDING is unset")
  # a runner that points CUPLYR_BINDING at a managed runtime's binding (the
  # cache's bindings-v1/) has no worktree build to check; any other path must
  # be this worktree's
  managed <- normalizePath(file.path(cuplyr_cache_dir(), "bindings-v1"), mustWork = FALSE)
  skip_if(startsWith(normalizePath(b, mustWork = FALSE), paste0(managed, "/")),
          "CUPLYR_BINDING is a managed runtime's binding")
  expect_identical(normalizePath(b, mustWork = FALSE),
                   normalizePath(file.path(root, "inst", "binding", "cuplyr.so"), mustWork = FALSE))
  # the backend loads on first use
  cuplyr_require_backend()
  dlls <- p178_cuplyr_dlls()
  expect_length(dlls, 1L)
  if (length(dlls) == 1L) {
    expect_identical(normalizePath(unclass(dlls[[1]])[["path"]]), normalizePath(b))
  }
})

test_that("the loaded binding registers exactly the manifest's routines, cached in .cuplyr_native", {
  # the backend loads on first use
  skip_if_no_binding()
  tryCatch(cuplyr_require_backend(), error = function(e) NULL)
  dlls <- p178_cuplyr_dlls()
  skip_if(length(dlls) == 0L, "no cuplyr binding is loaded")
  m <- p178_read_manifest(p178_inst("native-symbols.tsv"))
  routines <- getDLLRegisteredRoutines(dlls[[length(dlls)]])$.Call
  got <- data.frame(symbol = names(routines),
                    nargs = vapply(routines, function(r) as.integer(r$numParameters), 1L),
                    stringsAsFactors = FALSE)
  got <- got[order(got$symbol, method = "radix"), ]
  m <- m[order(m$symbol, method = "radix"), c("symbol", "nargs")]
  rownames(got) <- rownames(m) <- NULL
  expect_identical(got, m)

  cache <- get(".cuplyr_native", envir = asNamespace("cuplyr"), inherits = FALSE)
  expect_true(is.environment(cache))
  for (s in m$symbol) {
    expect_s3_class(get(s, envir = cache, inherits = FALSE), "NativeSymbolInfo")
  }
})

# --- fresh sessions ---------------------------------------------------------------

test_that("CUPLYR_BINDING chooses the binding a fresh session loads", {
  skip_if_no_gpu()
  root <- p178_skip_if_no_source()
  dev <- p178_dev_binding()
  dir <- withr::local_tempdir("p178-binding-")
  copy <- file.path(dir, "cuplyr.so")
  expect_true(file.copy(dev, copy))
  # A managed binding finds its libraries through $ORIGIN, next to itself: link
  # what sits beside the original so the copy resolves them too.
  beside <- setdiff(list.files(dirname(dev), all.files = TRUE, no.. = TRUE), "cuplyr.so")
  for (f in beside) file.symlink(file.path(dirname(dev), f), file.path(dir, f))

  res <- gpu_child_r(function(root, loader) {
    loader(root)
    dlls <- unclass(getLoadedDLLs())
    dlls <- dlls[names(dlls) == "cuplyr"]
    list(paths = vapply(dlls, function(d) unclass(d)[["path"]], ""),
         gpu = has_gpu(),
         n = nrow(dplyr::collect(tbl_gpu(mtcars))))
  }, args = list(root = root, loader = p178_load_source), env = c(CUPLYR_BINDING = copy))

  expect_identical(normalizePath(unname(res$paths)), normalizePath(copy))
  expect_true(res$gpu)
  expect_identical(res$n, 32L)
})

test_that("a CUPLYR_BINDING that names no file leaves the package loadable and says why", {
  root <- p178_skip_if_no_source()
  missing <- file.path(withr::local_tempdir("p178-none-"), "cuplyr.so")

  res <- gpu_child_r(function(root, loader) {
    loaded <- tryCatch({
      loader(root)
      NA_character_
    }, error = function(e) conditionMessage(e))
    err <- tryCatch({
      cuplyr_build_versions()
      NA_character_
    }, error = function(e) conditionMessage(e))
    list(loaded = loaded,
         gpu = has_gpu(),
         dll = "cuplyr" %in% names(getLoadedDLLs()),
         err = err)
  }, args = list(root = root, loader = p178_load_source), env = c(CUPLYR_BINDING = missing))

  expect_identical(res$loaded, NA_character_)
  expect_false(res$gpu)
  expect_false(res$dll)
  expect_match(res$err, "binding", ignore.case = TRUE)
  expect_match(res$err, missing, fixed = TRUE)
})

test_that("reloading or unloading the package reuses the one binding already loaded", {
  skip_if_no_gpu()
  root <- p178_skip_if_no_source()
  dev <- p178_dev_binding()

  res <- gpu_child_r(function(root, loader) {
    handle <- function() unclass(getLoadedDLLs()[["cuplyr"]])[["handle"]]
    loader(root)
    h1 <- handle()
    g <- tbl_gpu(mtcars, lazy = FALSE)
    loader(root)
    pkgload::unload("cuplyr")
    still_loaded <- "cuplyr" %in% names(getLoadedDLLs())
    loader(root)
    h2 <- handle()
    n_old <- nrow(dplyr::collect(g))
    n_new <- nrow(dplyr::collect(tbl_gpu(mtcars)))
    rm(g)
    invisible(gc())
    dlls <- unclass(getLoadedDLLs())
    dlls <- dlls[names(dlls) == "cuplyr"]
    list(paths = vapply(dlls, function(d) unclass(d)[["path"]], ""),
         still_loaded = still_loaded, same_handle = identical(h1, h2),
         n_old = n_old, n_new = n_new, gpu = has_gpu())
  }, args = list(root = root, loader = p178_load_source), env = c(CUPLYR_BINDING = dev))

  expect_length(res$paths, 1L)
  expect_identical(normalizePath(unname(res$paths)), dev)
  expect_true(res$still_loaded, label = "the binding is still loaded after pkgload::unload()")
  expect_true(res$same_handle, label = "the reloaded package uses the same DLL handle")
  expect_identical(res$n_old, 32L)
  expect_identical(res$n_new, 32L)
  expect_true(res$gpu)
})

test_that("with CUPLYR_BINDING unset, load_all() uses the tree's own build in inst/binding/", {
  skip_if_no_gpu()
  root <- p178_skip_if_no_source()
  built <- file.path(root, "inst", "binding", "cuplyr.so")
  skip_if(!file.exists(built), "no built binding (run tools/build)")

  res <- gpu_child_r(function(root, loader) {
    loader(root)
    dlls <- unclass(getLoadedDLLs())
    dlls <- dlls[names(dlls) == "cuplyr"]
    list(paths = vapply(dlls, function(d) unclass(d)[["path"]], ""), gpu = has_gpu())
  }, args = list(root = root, loader = p178_load_source), env = c(CUPLYR_BINDING = ""))

  expect_identical(normalizePath(unname(res$paths)), normalizePath(built))
  expect_true(res$gpu)
})

test_that("a session keeps the binding it loaded when CUPLYR_BINDING changes, and says so", {
  skip_if_no_gpu()
  root <- p178_skip_if_no_source()
  dev <- p178_dev_binding()
  other <- file.path(withr::local_tempdir("p178-switch-"), "cuplyr.so")
  expect_true(file.copy(dev, other))

  res <- gpu_child_r(function(root, loader, other) {
    loader(root)
    # the backend loads on first use: this is the binding the session keeps
    invisible(has_gpu())
    Sys.setenv(CUPLYR_BINDING = other)
    msgs <- character()
    n <- withCallingHandlers({
      pkgload::load_all(root, quiet = FALSE, compile = FALSE, export_all = TRUE,
                        helpers = FALSE, attach_testthat = FALSE)
      # the reloaded package reaches its binding at the first GPU call
      nrow(dplyr::collect(tbl_gpu(mtcars)))
    },
    message = function(m) {
      msgs <<- c(msgs, conditionMessage(m))
      invokeRestart("muffleMessage")
    })
    dlls <- unclass(getLoadedDLLs())
    dlls <- dlls[names(dlls) == "cuplyr"]
    list(paths = vapply(dlls, function(d) unclass(d)[["path"]], ""),
         msgs = msgs, n = n)
  }, args = list(root = root, loader = p178_load_source, other = other),
  env = c(CUPLYR_BINDING = dev))

  expect_identical(normalizePath(unname(res$paths)), dev)
  expect_identical(res$n, 32L)
  said <- paste(res$msgs, collapse = "\n")
  expect_match(said, dev, fixed = TRUE)
  expect_match(said, "restart", ignore.case = TRUE)
})
