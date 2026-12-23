# The release tools: tools/binding/, tools/runtime-check, .github/workflows/binding.yaml and
# the wheel libraries.

release_source_root <- function() {
  root <- testthat::test_path("..", "..")
  if (!file.exists(file.path(root, "DESCRIPTION")) ||
      !dir.exists(file.path(root, ".github")) ||
      !dir.exists(file.path(root, "tools", "binding"))) {
    testthat::skip("not in a source checkout; .github/ and tools/ are not shipped")
  }
  normalizePath(root)
}

skip_unless_linux_with <- function(tools) {
  skip_if_not(identical(Sys.info()[["sysname"]], "Linux"), "Linux only")
  for (tool in tools) {
    skip_if(!nzchar(Sys.which(tool)), paste(tool, "not available"))
  }
}

# A bash command line: list(status, stdout (lines), stderr (text), output (both,
# text)). `env`: "NAME=value" strings; `dir`: the working directory.
run_bash <- function(cmd, env = character(), dir = NULL, umask = "022") {
  out <- tempfile("bash-out-")
  err <- tempfile("bash-err-")
  full <- paste(c("unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE;",
                  if (!is.null(dir)) paste("cd", shQuote(dir), "|| exit 1;"),
                  sprintf("umask %s;", umask), env, cmd), collapse = " ")
  status <- suppressWarnings(system2("bash", c("-c", shQuote(full)), stdout = out, stderr = err))
  stdout <- readLines(out, warn = FALSE)
  stderr <- paste(readLines(err, warn = FALSE), collapse = "\n")
  list(status = as.integer(status), stdout = stdout, stderr = stderr,
       output = paste(c(stdout, stderr), collapse = "\n"))
}

# The same for a script of tools/binding/.
run_binding_script <- function(name, args = character(), env = character(), umask = "022") {
  run_bash(paste("exec bash", shQuote(b181_script(name)),
                 paste(vapply(args, shQuote, ""), collapse = " ")),
           env = env, umask = umask)
}

# The code of a script tools/runtime-check writes into DIR/r/ (a quoted heredoc).
runtime_check_heredoc <- function(name) {
  lines <- readLines(file.path(release_source_root(), "tools", "runtime-check"), warn = FALSE)
  start <- which(lines == sprintf("  cat > \"$out/r/%s\" <<'R'", name))
  expect_length(start, 1L)
  end <- start + which(lines[-seq_len(start)] == "R")[[1L]]
  lines[(start + 1L):(end - 1L)]
}

# A 64-digit stand-in for a sha256.
fake_sha256 <- function(ch) strrep(ch, 64L)

sha256_of <- function(path) sub(" .*$", "", system2("sha256sum", shQuote(path), stdout = TRUE)[[1L]])

# mapped_outside_cache() as managed.R defines it, evaluated on its own.
runtime_check_mapped_outside_cache <- function() {
  code <- parse(text = runtime_check_heredoc("managed.R"), keep.source = FALSE)
  def <- Filter(function(e) {
    is.call(e) && identical(e[[1L]], as.name("<-")) && identical(e[[2L]], as.name("mapped_outside_cache"))
  }, as.list(code))
  expect_length(def, 1L)
  env <- new.env(parent = baseenv())
  eval(def[[1L]], env)
  env$mapped_outside_cache
}

b181_script <- function(name) {
  path <- file.path(release_source_root(), "tools", "binding", name)
  if (!file.exists(path)) {
    stop("tools/binding/", name, " does not exist", call. = FALSE)
  }
  path
}

b181_text <- function(path) paste(readLines(path, warn = FALSE), collapse = "\n")

# The run failed, with every string of `...` on stderr.
b181_expect_refused <- function(res, ..., info = NULL) {
  expect_false(res$status == 0L, info = info)
  for (text in c(...)) expect_match(res$stderr, text, fixed = TRUE, info = info)
}

# The workflow, parsed. YAML 1.1 reads the key `on` as TRUE; it is renamed back.
b181_workflow <- function() {
  skip_if_not_installed("yaml")
  wf <- yaml::read_yaml(file.path(release_source_root(), ".github", "workflows", "binding.yaml"))
  names(wf)[names(wf) == "TRUE"] <- "on"
  wf
}

# A binding.tsv row for R minor `r`, and a lock file holding `rows`.
b181_row <- function(r, src = fake_sha256("a"), version = "0.3.0", sha = NULL,
                     platform = "linux-x86_64", rid = "0123456789abcdef") {
  file <- sprintf("cuplyr-binding-%s-r%s-%s.zip", version, r, platform)
  sha <- sha %||% substr(strrep(gsub("\\.", "", r), 64L), 1L, 64L)
  paste(platform, r, version, src, rid, file,
        paste0("https://github.com/bbtheo/cuplyr/releases/download/binding-", version, "/", file),
        "123456", sha, paste0("cuplyr.so=", fake_sha256("c")), sep = "\t")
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
  run_binding_script("check-elf", c("--max-glibc", max_glibc, "--libs", libs, lib))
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

# The values of the dynamic-section entries `tag` (NEEDED, RPATH, ...) of `lib`.
fw_dyn_field <- function(lib, tag) {
  lines <- system2("readelf", c("-d", shQuote(lib)), stdout = TRUE, stderr = TRUE)
  sub(".*\\[(.*)\\].*", "\\1", grep(sprintf("(%s)", tag), lines, fixed = TRUE, value = TRUE))
}

# Each row of a prefix's inventory.tsv has the size and sha256 of its file.
# Returns the inventory.
fw_expect_inventory <- function(prefix) {
  inventory <- utils::read.delim(file.path(prefix, "inventory.tsv"), colClasses = "character")
  expect_true(all(c("file", "size", "sha256") %in% names(inventory)))
  expect_setequal(inventory$file, file.path("lib", list.files(file.path(prefix, "lib"))))
  for (i in seq_len(nrow(inventory))) {
    path <- file.path(prefix, inventory$file[[i]])
    expect_identical(inventory$sha256[[i]], sha256_of(path), info = path)
    expect_identical(as.numeric(inventory$size[[i]]), as.numeric(file.size(path)), info = path)
  }
  inventory
}
