# Helpers shared by several test files.

# --- parity with dplyr on both schedules ---------------------------------------

# `pipeline` eager and lazy against dplyr. Returns the eager pair of tables.
expect_dplyr_both <- function(df, pipeline, ...) {
  res <- expect_same_as_dplyr(df, pipeline, ...)
  expect_same_as_dplyr_lazy(df, pipeline, ...)
  invisible(res)
}

# The same, and a CPU fallback is an error.
expect_dplyr_native <- function(df, pipeline, ...) {
  withr::local_options(cuplyr.fallback = "error")
  expect_dplyr_both(df, pipeline, ...)
}

# `df` as the kind of table `d` is (for a pipeline's second table): a tibble in
# the oracle, a tbl_gpu in `d`'s exec mode on the GPU.
table_like <- function(d, df) {
  if (!is_tbl_gpu(d)) {
    return(tibble::as_tibble(df))
  }
  tbl_gpu(df, lazy = identical(d$exec_mode, "lazy"))
}

# A new temporary directory that lasts for the session (withr::local_tempdir() is
# removed when its caller returns, so a helper can't hand one back).
new_tempdir <- function() {
  dir <- tempfile("cuplyr-test-")
  dir.create(dir)
  dir
}

# Bind dplyr functions in the calling test file: the test process does not attach
# dplyr, so a bare `lag` would be stats::lag().
bind_dplyr <- function(...) {
  for (f in c(...)) assign(f, getExportedValue("dplyr", f), envir = parent.frame())
}

# --- warnings -------------------------------------------------------------------

# The value of `expr` and the messages of its warnings, which are muffled.
value_and_warnings <- function(expr) {
  messages <- character()
  value <- withCallingHandlers(expr, warning = function(w) {
    messages <<- c(messages, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  list(value = value, warnings = messages)
}

# --- the memory-resource switches -----------------------------------------------

# Unset every option and environment variable that memory_resource_config() reads.
local_memory_switches_unset <- function(env = parent.frame()) {
  withr::local_options(
    cuplyr.memory_resource = NULL, cuplyr.memory_pool = NULL,
    cuplyr.pool_initial = NULL, cuplyr.release_threshold = NULL,
    .local_envir = env
  )
  withr::local_envvar(
    CUPLYR_MEMORY_RESOURCE = NA, CUPLYR_MEMORY_POOL = NA,
    CUPLYR_POOL_INITIAL = NA, CUPLYR_RELEASE_THRESHOLD = NA,
    .local_envir = env
  )
}

# A gpu_mr_install() that creates every resource but the kinds in `fail`. Returns an
# environment that records the calls: `kinds` and `enabled`.
local_mock_mr_install <- function(fail = character(), env = parent.frame()) {
  calls <- new.env()
  calls$kinds <- character()
  calls$enabled <- logical()
  local_mocked_bindings(
    gpu_mr_exists = function() FALSE,
    gpu_mr_install = function(enabled, kind, initial, release_threshold) {
      calls$kinds <- c(calls$kinds, kind)
      calls$enabled <- c(calls$enabled, enabled)
      # as the real one: switched off (and none to reuse) creates nothing
      if (!enabled) return("cuda")
      if (kind %in% fail) stop("could not create the ", kind, " memory resource: not supported")
      kind
    },
    .env = env
  )
  calls
}

# --- the source checkout --------------------------------------------------------

# A path in tools/; skips where tools/ is absent (it is not in the built package).
repo_tool <- function(...) {
  dir <- normalizePath(testthat::test_path("..", "..", "tools"), mustWork = FALSE)
  if (!dir.exists(dir)) {
    testthat::skip("tools/ is not present (build-ignored); the test needs a checkout")
  }
  file.path(dir, ...)
}

# The functions of tools/<name>, read once.
repo_tool_cache <- new.env(parent = emptyenv())
repo_tool_lib <- function(name) {
  path <- repo_tool(name)
  if (is.null(repo_tool_cache[[name]])) {
    env <- new.env(parent = globalenv())
    sys.source(path, envir = env)
    repo_tool_cache[[name]] <- env
  }
  repo_tool_cache[[name]]
}

# --- the sorted fast paths -----------------------------------------------------

# Every sorted route's row threshold at 0 until the caller returns.
p16_sorted_on <- function(env = parent.frame()) {
  old <- gpu_sorted_min_rows(0L)
  withr::defer(gpu_sorted_min_rows(old), envir = env)
  invisible(old)
}

# How often `code` took the route `site`.
p16_hits <- function(site, code) {
  before <- gpu_sorted_hits()[[site]]
  force(code)
  gpu_sorted_hits()[[site]] - before
}

# Parity on both schedules, with each schedule's hits of `site`.
p16_both <- function(df, pipeline, site, ...) {
  c(
    eager = p16_hits(site, expect_same_as_dplyr(df, pipeline, ...)),
    lazy = p16_hits(site, expect_same_as_dplyr_lazy(df, pipeline, ...))
  )
}

p16_sorted_df <- function(n = 40L) {
  set.seed(16)
  data.frame(
    k = rep(1:8, each = n / 8L),
    v = round(runif(n) * 100, 2),
    w = sample.int(1000L, n),
    s = sprintf("s%03d", sample.int(999L, n)),
    stringsAsFactors = FALSE
  )
}

# --- the runtime installer (with helper-parity-179.R) --------------------------

# How an installer test starts: the fake runtime, a temporary cache and, unless
# `lock = FALSE`, a lock with the fixture's rows in use. Returns the fields of
# p179_fixture() and p179_local_env() in one list.
p179_start <- function(lock = TRUE, env = parent.frame()) {
  p179_skip_unless_tools()
  fx <- c(p179_fixture(env), p179_local_env(env))
  if (lock) p179_use_lock(p179_lock_dir(fx, env = env), env)
  fx
}

# No scratch directory, no lock and no installed marker left in the cache.
p179_expect_nothing_installed <- function(cache) {
  left <- p179_tree(cache)
  expect_false(any(grepl("^\\.cuplyr-(staging|trash)-|install\\.lock|COMPLETE", left)),
               info = paste(left, collapse = ", "))
}

# cuplyr_install() stops with the installer's error and leaves nothing behind.
p179_expect_refused <- function(fx, regexp, fixed = FALSE) {
  expect_error(cuplyr_install(quiet = TRUE), class = "cuplyr_install_error",
               regexp = regexp, fixed = fixed)
  p179_expect_nothing_installed(fx$cache)
}

# The fixture's wheel rows with another libbar version: another runtime id.
p179_old_rows <- function(fx, version = "0.9.0") {
  rows <- fx$rows
  rows$version[rows$package == "libbar-cu13"] <- version
  rows
}

# A lock whose URLs lead nowhere: only a mirror serves its files.
p179_unreachable_lock <- function(fx, env = parent.frame()) {
  rows <- fx$rows
  rows$url <- paste0("https://files.invalid/x/", rows$filename)
  brows <- fx$binding_rows
  brows$url <- paste0("https://files.invalid/y/", brows$filename)
  p179_lock_dir(fx, rows = rows, binding_rows = brows, env = env)
}

# Make `dir` read-only until the caller returns; root can write anyway, so skip then.
p179_read_only <- function(dir, env = parent.frame()) {
  Sys.chmod(dir, "555")
  withr::defer(Sys.chmod(dir, "755"), envir = env)
  skip_if(file.access(dir, 2L) == 0L, "the directory is writable anyway (running as root?)")
}

# Replace the libbar wheel by one holding `lib` as libbar/lib64/libbar.so.
p179_swap_bar <- function(fx, lib) {
  files <- c("libbar/lib64/libbar.so" = lib)
  whl <- p179_make_zip(file.path(fx$srv, "libbar_cu13-1.0.0-py3-none-manylinux_2_28_x86_64.whl"),
                       files, "libbar_cu13-1.0.0.dist-info", "fake licence for libbar")
  rows <- fx$rows
  rows[1, ] <- p179_row("runtime", "bar", "libbar-cu13", "1.0.0", whl, files, "libbar/lib64/libbar.so")
  rows
}

# The process id of a process that has ended.
p179_dead_pid <- function() as.integer(system("sh -c 'echo $$'", intern = TRUE))

# Write the owner file of an install lock directory held by process `pid`.
p179_own_lock <- function(lock, pid = Sys.getpid(), extra = character()) {
  dir.create(lock, recursive = TRUE, showWarnings = FALSE)
  writeLines(c(paste("PID:", pid), paste("Host:", Sys.info()[["nodename"]]), extra),
             file.path(lock, "owner"))
}

# --- tools/binding/ and .github/workflows/binding.yaml -------------------------

# The source checkout: .github/ and tools/ are not in the built package.
b181_root <- function() {
  root <- testthat::test_path("..", "..")
  if (!file.exists(file.path(root, "DESCRIPTION")) ||
      !dir.exists(file.path(root, ".github")) ||
      !dir.exists(file.path(root, "tools", "binding"))) {
    testthat::skip("not in a source checkout; .github/ and tools/ are not shipped")
  }
  normalizePath(root)
}

b181_skip_unless <- function(tools) {
  skip_if_not(identical(Sys.info()[["sysname"]], "Linux"), "Linux only")
  for (tool in tools) {
    skip_if(!nzchar(Sys.which(tool)), paste(tool, "not available"))
  }
}

b181_script <- function(name) {
  path <- file.path(b181_root(), "tools", "binding", name)
  if (!file.exists(path)) {
    stop("tools/binding/", name, " does not exist", call. = FALSE)
  }
  path
}

b181_text <- function(path) paste(readLines(path, warn = FALSE), collapse = "\n")

b181_hash <- function(ch) strrep(ch, 64L)

# Run a bash command line: list(status, stdout (lines), stderr (text), output (both,
# text)). `env`: "NAME=value" strings; `dir`: the working directory.
b181_sh <- function(cmd, env = character(), dir = NULL, umask = "022") {
  out <- tempfile("b181-out-")
  err <- tempfile("b181-err-")
  full <- paste(c("unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE;",
                  if (!is.null(dir)) paste("cd", shQuote(dir), "|| exit 1;"),
                  sprintf("umask %s;", umask), env, cmd), collapse = " ")
  status <- suppressWarnings(system2("bash", c("-c", shQuote(full)), stdout = out, stderr = err))
  stdout <- readLines(out, warn = FALSE)
  stderr <- paste(readLines(err, warn = FALSE), collapse = "\n")
  list(status = as.integer(status), stdout = stdout, stderr = stderr,
       output = paste(c(stdout, stderr), collapse = "\n"))
}

# Run a tools/binding/ bash script.
b181_run <- function(name, args = character(), env = character(), umask = "022") {
  b181_sh(paste("exec bash", shQuote(b181_script(name)),
                paste(vapply(args, shQuote, ""), collapse = " ")),
          env = env, umask = umask)
}

# The run failed, with every string of `...` on stderr.
b181_expect_refused <- function(res, ..., info = NULL) {
  expect_false(res$status == 0L, info = info)
  for (text in c(...)) expect_match(res$stderr, text, fixed = TRUE, info = info)
}

# The workflow, parsed. YAML 1.1 reads the key `on` as TRUE; it is renamed back.
b181_workflow <- function() {
  skip_if_not_installed("yaml")
  wf <- yaml::read_yaml(file.path(b181_root(), ".github", "workflows", "binding.yaml"))
  names(wf)[names(wf) == "TRUE"] <- "on"
  wf
}

# A binding.tsv row for R minor `r`, and a lock file holding `rows`.
b181_row <- function(r, src = b181_hash("a"), version = "0.3.0", sha = NULL,
                     platform = "linux-x86_64", rid = "0123456789abcdef") {
  file <- sprintf("cuplyr-binding-%s-r%s-%s.zip", version, r, platform)
  sha <- sha %||% substr(strrep(gsub("\\.", "", r), 64L), 1L, 64L)
  paste(platform, r, version, src, rid, file,
        paste0("https://github.com/bbtheo/cuplyr/releases/download/binding-", version, "/", file),
        "123456", sha, paste0("cuplyr.so=", b181_hash("c")), sep = "\t")
}

b181_header <- function() paste(cuplyr:::cuplyr_binding_columns, collapse = "\t")

b181_lock <- function(rows = character()) {
  path <- file.path(tempfile("b181-merge-"), "binding.tsv")
  dir.create(dirname(path))
  writeLines(c(b181_header(), rows), path)
  path
}

# tools/binding/check-elf on `lib`, whose NEEDED libraries are in `libs`.
b181_check_elf <- function(lib, libs, max_glibc = "2.28") {
  b181_run("check-elf", c("--max-glibc", max_glibc, "--libs", libs, lib))
}

# A directory with a fake libcudart.so.13, which every binding must need (#313).
b181_cudart_dir <- function() {
  dir <- new_tempdir()
  p179_cc(file.path(dir, "libcudart.so.13"), "libcudart.so.13")
  dir
}

# The symbol versions a library needs, as readelf prints them.
b181_versions <- function(lib) {
  paste(system2("readelf", c("-V", "-W", shQuote(lib)), stdout = TRUE), collapse = "\n")
}
