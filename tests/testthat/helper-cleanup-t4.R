# Forms of the dplyr oracle (helper-oracle.R) that many parity files need.

# `pipeline` on a tbl_gpu, eager and lazy, against dplyr on the same tibble.
# Returns what the two comparisons return.
oracle_both <- function(df, pipeline, ...) {
  invisible(list(
    eager = expect_same_as_dplyr(df, pipeline, ...),
    lazy = expect_same_as_dplyr_lazy(df, pipeline, ...)
  ))
}

# The same, with every CPU fallback an error.
oracle_native <- function(df, pipeline, ...) {
  withr::local_options(cuplyr.fallback = "error")
  oracle_both(df, pipeline, ...)
}

# Each of `pipelines` on a lazy tbl_gpu against dplyr.
oracle_lazy_each <- function(df, pipelines) {
  for (i in seq_along(pipelines)) {
    expect_same_as_dplyr_lazy(df, pipelines[[i]], info = paste("pipeline", i))
  }
}

# One pipeline, or a list of them, on each route `cuplyr.topk_path` can force.
oracle_topk <- function(df, pipelines, paths = c("auto", "topk", "sort")) {
  for (path in paths) {
    withr::local_options(cuplyr.topk_path = path)
    for (pipeline in c(pipelines)) oracle_both(df, pipeline)
  }
}

# oracle_both(), and the same grouping structure: .drop and what each group
# metadata function gives, on the tbl_gpu and on its collected copy.
oracle_grouping <- function(df, pipeline, ...) {
  oracle_both(df, pipeline, ...)
  # from here on a tibble, so that the keys of an ungrouped result are one on every side
  df <- tibble::as_tibble(df)
  want <- pipeline(df)
  metadata <- list(
    .drop = dplyr::group_by_drop_default, keys = dplyr::group_keys, size = dplyr::group_size,
    count = dplyr::n_groups, indices = dplyr::group_indices,
    rows = function(x) lapply(dplyr::group_rows(x), as.integer)
  )
  for (lazy in c(FALSE, TRUE)) {
    gpu <- pipeline(tbl_gpu(df, lazy = lazy))
    tables <- list(tbl_gpu = gpu, collected = collect(gpu))
    for (side in names(tables)) {
      for (part in names(metadata)) {
        expect_equal(metadata[[part]](tables[[side]]), metadata[[part]](want),
                     info = paste0("lazy = ", lazy, ", ", side, ", ", part, ": ", deparse1(body(pipeline))))
      }
    }
  }
}

# `pipeline` fails on both sides with an error that matches `regexp` and `class`,
# on a tbl_gpu (eager and lazy) at the verb or when it is collected.
oracle_both_error <- function(df, pipeline, regexp = NULL, class = NULL) {
  label <- deparse1(body(pipeline))
  expect_error(suppressWarnings(pipeline(tibble::as_tibble(df))), regexp, class = class,
               info = paste("dplyr:", label))
  for (lazy in c(FALSE, TRUE)) {
    expect_error(suppressWarnings(collect(pipeline(tbl_gpu(df, lazy = lazy)))), regexp, class = class,
                 info = paste0("lazy = ", lazy, ": ", label))
  }
}

# The same, with dplyr's own message.
oracle_same_error <- function(df, pipeline, class = NULL) {
  oracle_both_error(df, pipeline, class = class)
  message_of <- function(expr) conditionMessage(rlang::catch_cnd(suppressWarnings(expr), "error"))
  want <- message_of(pipeline(tibble::as_tibble(df)))
  for (lazy in c(FALSE, TRUE)) {
    expect_identical(message_of(collect(pipeline(tbl_gpu(df, lazy = lazy)))), want,
                     info = paste0("lazy = ", lazy, ": ", deparse1(body(pipeline))))
  }
}

# `df` on the side of `d`: a tbl_gpu of d's mode when `d` is one, else a tibble.
on_side_of <- function(d, df) {
  if (is_tbl_gpu(d)) tbl_gpu(df, lazy = identical(d$exec_mode, "lazy")) else tibble::as_tibble(df)
}

# The value of `expr` and the messages of its warnings, muffled.
with_warnings <- function(expr) {
  warned <- character()
  value <- withCallingHandlers(expr, warning = function(w) {
    warned <<- c(warned, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  list(value = value, warnings = warned)
}

# Run `code` with every CPU fallback an error.
no_fallback <- function(code) {
  withr::with_options(list(cuplyr.fallback = "error"), code)
}

# `fn` on the tables in `...` as tbl_gpus, eager and lazy, against `fn` on the
# tables as given (a plain data.frame stays one). `fn` returns a table or a
# column. Column attributes are compared, exact column types are not.
oracle_tables <- function(fn, ...) {
  tables <- list(...)
  expected <- fn(...)
  for (lazy in c(FALSE, TRUE)) {
    got <- do.call(fn, lapply(tables, tbl_gpu, lazy = lazy))
    if (is_tbl_gpu(got)) got <- collect(got)
    expect_equal(got, expected, info = paste0("lazy = ", lazy, ": ", deparse1(body(fn))))
  }
}

# --- the binding and its loader (test-parity-178-*.R, test-parity-180-*.R) ------

# The binding this worktree built (what the tools export as CUPLYR_BINDING).
built_binding <- function() {
  b <- Sys.getenv("CUPLYR_BINDING")
  if (!nzchar(b) && !is.null(cuplyr_source_root())) {
    b <- file.path(cuplyr_source_root(), "inst", "binding", "cuplyr.so")
  }
  skip_if(!nzchar(b) || !file.exists(b), "no built binding (run tools/build)")
  normalizePath(b)
}

read_native_manifest <- function(path) {
  m <- utils::read.delim(path, colClasses = "character", quote = "", comment.char = "")
  m$nargs <- as.integer(m$nargs)
  m
}

# The source hash of a binding directory, computed without the package's code:
# every non-hidden file except build outputs (*.o, *.so, *.d, src/Makevars),
# relative paths in C-locale order, "<sha256>  <path>\n" per file, and the
# sha256 of that text.
binding_dir_hash <- function(dir) {
  skip_if_not(exists("sha256sum", envir = asNamespace("tools"), inherits = FALSE),
              "tools::sha256sum() needs R >= 4.5")
  files <- list.files(dir, recursive = TRUE)
  files <- files[!grepl("\\.(o|so|d)$", files) & files != "src/Makevars"]
  files <- files[order(files, method = "radix")]
  sums <- unname(tools::sha256sum(file.path(dir, files)))
  tmp <- withr::local_tempfile()
  writeBin(charToRaw(paste0(sums, "  ", files, "\n", collapse = "")), tmp)
  unname(tools::sha256sum(tmp))
}

# A lock directory like inst/runtime/: runtime.dcf, linux-x86_64.tsv with two
# runtime rows (420 MB) and binding.tsv with one 35 MB row per R minor in
# `r_versions`, for this package's binding sources.
p180_lock <- function(dir, r_versions = p179_r_minor(), rapids = "26.10.2", cuda = "13.3") {
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  hex <- function(ch) strrep(ch, 64L)
  write_rows <- function(rows, file) {
    utils::write.table(rows, file.path(dir, file), sep = "\t", quote = FALSE, row.names = FALSE)
  }
  writeLines(c("Schema: 1", paste0("RAPIDS: ", rapids), paste0("CUDA: ", cuda),
               "Minimum-Driver: 580.65.06", "Minimum-glibc: 2.28", "Platforms: linux-x86_64"),
             file.path(dir, "runtime.dcf"))
  rows <- data.frame(
    role = "runtime", component = c("libcudf", "librmm"), package = c("libcudf-cu13", "librmm-cu13"),
    version = c(rapids, "26.10.0"), filename = c("libcudf.whl", "librmm.whl"),
    url = c("file:///nonexistent/libcudf.whl", "file:///nonexistent/librmm.whl"),
    size = c("400000000", "20000000"), sha256 = c(hex("a"), hex("b")),
    members = c(paste0("libcudf/lib64/libcudf.so=", hex("c")), paste0("librmm/lib64/librmm.so=", hex("d")))
  )
  write_rows(rows, "linux-x86_64.tsv")
  write_rows(data.frame(
    platform = "linux-x86_64", r_version = r_versions, cuplyr_version = "0.0.0",
    source_sha256 = cuplyr_source_hash(), runtime_id = p179_runtime_id(rows),
    filename = "cuplyr-binding.zip", url = "file:///nonexistent/cuplyr-binding.zip", size = "35000000",
    sha256 = hex("e"), members = paste0("cuplyr.so=", hex("f"))
  ), "binding.tsv")
  dir
}

# A lock (`...` goes to p180_lock()) and a cache under a new directory `root`.
# With `install`, the cache holds what cuplyr_install() leaves: runtime/{lib/,
# COMPLETE} and binding/{lib/cuplyr.so, COMPLETE}. `so` is copied in as the
# binding (NULL: bytes that are not a library), `libs` (named by file) into the
# runtime's lib/, and `empty_libs` are 0-byte files there.
p180_managed <- function(so = NULL, libs = character(), empty_libs = character(), install = TRUE,
                         binding_complete = TRUE, ..., env = parent.frame()) {
  force(so)
  force(libs)
  root <- normalizePath(withr::local_tempdir("p180-", .local_envir = env))
  lock_dir <- p180_lock(file.path(root, "lock"), ...)
  cache <- file.path(root, "cache")
  lock <- cuplyr_runtime_lock(lock_dir, "linux-x86_64")
  row <- cuplyr_binding_row(lock, p179_r_minor())
  runtime <- cuplyr_runtime_dir(cache, lock)
  binding <- if (!is.null(row)) cuplyr_binding_dir(cache, lock, row, p179_r_minor())
  if (install) {
    dir.create(file.path(runtime, "lib"), recursive = TRUE)
    dir.create(file.path(binding, "lib"), recursive = TRUE)
    file.copy(unlist(libs), file.path(runtime, "lib", names(libs)))
    file.create(file.path(runtime, "lib", empty_libs))
    writeLines("cuplyr runtime", file.path(runtime, "COMPLETE"))
    installed <- file.path(binding, "lib", "cuplyr.so")
    if (is.null(so)) writeLines("this is not a shared library", installed) else file.copy(so, installed)
    if (binding_complete) writeLines("cuplyr binding", file.path(binding, "COMPLETE"))
  }
  list(root = root, lock_dir = lock_dir, cache = cache, runtime = runtime, binding = binding)
}

# A fake cuplyr.so in a new temporary directory. It registers the manifest's
# routines minus `drop`, reports the versions given (by default those of a
# managed binding for p180_lock()) and a driver of CUDA version `driver`
# (1000 * major + 10 * minor).
p180_fake_binding <- function(libcudf = "26.10.2", r = as.character(getRversion()), cuda = "13.3",
                              driver = 13000L, drop = character(), env = parent.frame()) {
  p179_skip_unless_tools()
  dir <- withr::local_tempdir("p180-fake-", .local_envir = env)
  versions <- c(libcudf = libcudf, rmm = "26.10.0", cuda_runtime = cuda, r = r)
  code <- p183_loadable_code(versions, driver)
  for (symbol in drop) code <- code[!grepl(paste0("{\"", symbol, "\""), code, fixed = TRUE)]
  p179_cc(file.path(dir, "cuplyr.so"), "cuplyr.so", code = code,
          extra = shQuote(paste0("-I", R.home("include"))))
}

# What a child of p180_run() works with.
p180_kit <- list(
  # NULL, or the error's class and message
  catch = function(expr) {
    tryCatch({
      force(expr)
      NULL
    }, error = function(e) list(class = class(e), message = conditionMessage(e)))
  },
  # the value (of class p180_error when there was an error), with everything
  # printed, messaged or warned on the way
  quiet = function(expr) {
    msgs <- character()
    warns <- character()
    out <- utils::capture.output(value <- withCallingHandlers(
      tryCatch(expr, error = function(e) structure(list(message = conditionMessage(e)), class = "p180_error")),
      message = function(m) {
        msgs <<- c(msgs, conditionMessage(m))
        invokeRestart("muffleMessage")
      },
      warning = function(w) {
        warns <<- c(warns, conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    ))
    list(value = value, output = out, messages = msgs, warnings = warns)
  },
  # paths of the loaded DLLs named cuplyr
  dlls = function() {
    d <- unclass(getLoadedDLLs())
    d <- d[names(d) == "cuplyr"]
    unname(vapply(d, function(x) unclass(x)[["path"]], ""))
  }
)

# A function that returns `value` whatever it is called with, free of this
# session's environments: a seam for p180_run()'s `mocks`.
p180_constant <- function(value) {
  f <- function(...) NULL
  body(f) <- value
  environment(f) <- globalenv()
  f
}

# What the first GPU call says, and has_gpu(): the default case of p180_run().
p180_require <- function(ns, kit) {
  list(req = kit$catch(ns$cuplyr_require_backend()), gpu = kit$quiet(ns$has_gpu()), dlls = kit$dlls())
}

# Run `func(ns, kit, ...)` (`args`) in a fresh R process: `ns` is this source
# tree's namespace, loaded with nothing compiled and not attached (so no
# .onAttach). The loader's seams are replaced before anything else runs: the
# lock and the cache are those of `m` (p180_managed()), the package has no
# binding of its own unless `package_binding`, and `mocks` names functions of
# cuplyr to replace. CUPLYR_BINDING is empty and the GPU switch off, unless `env`
# says otherwise. `func` and the mocks are re-homed to the global environment.
p180_run <- function(func = p180_require, m = NULL, args = list(), env = character(), mocks = list(),
                     package_binding = FALSE) {
  force(m)
  skip_if_no_source_tree()
  skip_if_not_installed("pkgload")
  seams <- list()
  if (!is.null(m)) seams$cuplyr_runtime_lock_dir <- p180_constant(m$lock_dir)
  if (!package_binding) seams$cuplyr_package_binding_path <- p180_constant("")
  seams[names(mocks)] <- mocks
  rehome <- function(f) {
    environment(f) <- globalenv()
    f
  }
  env <- c(env, CUPLYR_BINDING = "", CUPLYR_CACHE_DIR = m$cache, CUPLYR_DISABLE_GPU = "")
  gpu_child_r(
    function(root, kit, seams, func, args) {
      suppressMessages(pkgload::load_all(root, quiet = TRUE, compile = FALSE, attach = FALSE,
                                         export_all = TRUE, helpers = FALSE, attach_testthat = FALSE))
      if (length(seams)) {
        do.call(testthat::local_mocked_bindings, c(seams, list(.package = "cuplyr", .env = environment())))
      }
      do.call(func, c(list(asNamespace("cuplyr"), kit), args))
    },
    args = list(root = cuplyr_source_root(), kit = p180_kit, seams = lapply(seams, rehome),
                func = rehome(func), args = args),
    # callr takes the first of duplicated names, so the caller's values win
    env = env[!duplicated(names(env))]
  )
}

# `problem` (a condition, or a list with `class` and `message`) is of `class`; its
# message has every text of `...` and none of `not`.
p180_expect_problem <- function(problem, class, ..., not = character()) {
  is_condition <- inherits(problem, "condition")
  classes <- if (is_condition) base::class(problem) else problem$class
  message <- if (is_condition) conditionMessage(problem) else problem$message
  for (cl in class) {
    expect_true(cl %in% classes, label = paste0("class ", cl, " in c(", paste(classes, collapse = ", "), ")"))
  }
  for (text in c(...)) expect_match(message, text, fixed = TRUE)
  for (text in not) expect_no_match(message, text, fixed = TRUE)
}

# A result of p180_require(): the GPU call fails with the error `class`, whose
# message has every text of `...` and none of `not`, and has_gpu() is FALSE
# without a word.
p180_expect_refused <- function(res, class, ..., not = character()) {
  p180_expect_problem(res$req, c(class, "cuplyr_binding_error"), ..., not = not)
  expect_false(res$gpu$value)
  expect_length(c(res$gpu$output, res$gpu$messages, res$gpu$warnings), 0L)
}
