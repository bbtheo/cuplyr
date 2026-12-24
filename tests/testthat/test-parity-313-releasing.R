# #313 carries four text gaps of #251 in .github/RELEASING.md's "Gating the
# lockfile pull request" (the procedure a maintainer follows to put a release's
# binding.tsv rows on main):
#   1. the "undoes main" check read `git diff` output, which colour or an external
#      diff tool turns into a false all-clear: every parsed diff needs
#      --no-color --no-ext-diff;
#   2. it compared only main's net change since the publish job: a newer
#      release's row that was on main already when the bot's branch was cut was
#      replaced without a warning, and commits that cancel out were invisible;
#   3. the text said to close the bot's pull request on an empty diff before it
#      said what a failing merge-rows means (which also leaves the diff empty);
#   4. it suggested pushing to the bot's pull request to start its checks, which
#      moves the branch the release check read.
# The commands run against a local bare origin, as in test-parity-251-followups.R.
# No GPU, no network; source checkout only.

p313r_root <- function() {
  root <- testthat::test_path("..", "..")
  if (!file.exists(file.path(root, ".github", "RELEASING.md")) ||
      !file.exists(file.path(root, "tools", "binding", "merge-rows"))) {
    testthat::skip("not in a source checkout; .github/ and tools/ are not shipped")
  }
  normalizePath(root)
}

p313r_skip_unless <- function(tools) {
  skip_if_not(identical(Sys.info()[["sysname"]], "Linux"), "Linux only")
  for (tool in tools) skip_if(!nzchar(Sys.which(tool)), paste(tool, "not available"))
}

# Run a bash script text in `dir`, with a git identity and no user git config
# (plus `git_config`: name = value pairs given to git through GIT_CONFIG_COUNT):
# list(status, out), stdout and stderr together.
p313r_bash <- function(script, dir, git_config = character()) {
  file <- tempfile("p313r-", fileext = ".sh")
  cfg <- character()
  if (length(git_config)) {
    keys <- names(git_config)
    cfg <- c(sprintf("export GIT_CONFIG_COUNT=%d", length(keys)),
             sprintf("export GIT_CONFIG_KEY_%d=%s GIT_CONFIG_VALUE_%d=%s", seq_along(keys) - 1L,
                     shQuote(keys), seq_along(keys) - 1L, shQuote(unname(git_config))))
  }
  writeLines(c("exec 2>&1", "unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE",
               "export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1",
               "export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@example.org",
               "export GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@example.org",
               cfg, paste("cd", shQuote(dir), "|| exit 1"), script), file)
  out <- tempfile("p313r-out-")
  status <- suppressWarnings(system2("bash", shQuote(file), stdout = out))
  list(status = as.integer(status), out = readLines(out, warn = FALSE))
}

p313r_ok <- function(script, dir) {
  res <- p313r_bash(script, dir)
  if (!identical(res$status, 0L)) stop(paste(c(script, res$out), collapse = "\n"))
  invisible(res$out)
}

p313r_header <- "platform\tr_version\tcuplyr_version\tsource_sha256\truntime_id\tfilename\turl\tsize\tsha256\tmembers"
p313r_src <- strrep("a", 64L)
p313r_rid <- "0123456789abcdef"

p313r_row <- function(platform, minor, tag = "binding-0.3.0", sha = strrep("c", 64L)) {
  file <- sprintf("cuplyr-binding-0.3.0-%s-r%s.zip", platform, minor)
  paste(platform, minor, "0.3.0", p313r_src, p313r_rid, file,
        sprintf("https://github.com/o/r/releases/download/%s/%s", tag, file),
        "10", sha, paste0("cuplyr.so=", strrep("d", 64L), ",THIRD-PARTY-LICENSES.txt=", strrep("b", 64L)),
        sep = "\t")
}

p313r_append <- function(rows, path = "inst/runtime/binding.tsv") {
  sprintf("printf '%%s\\n' %s >> %s", paste(shQuote(rows), collapse = " "), path)
}

# A bare origin whose main holds the binding source, the runtime lock, a
# binding.tsv with `main_rows` and merge-rows, the tag binding-0.3.0, and the
# branch feat/lock-binding-0.3.0 made the way the publish job makes it.
p313r_origin <- function(main_rows = character(), env = parent.frame()) {
  base <- withr::local_tempdir("p313r-git-", .local_envir = env)
  seed <- file.path(base, "seed")
  dir.create(file.path(seed, "inst", "runtime"), recursive = TRUE)
  dir.create(file.path(seed, "tools", "binding"), recursive = TRUE)
  file.copy(file.path(p313r_root(), "tools", "binding", "merge-rows"), file.path(seed, "tools", "binding"))
  Sys.chmod(file.path(seed, "tools", "binding", "merge-rows"), "755")
  writeLines(p313r_src, file.path(seed, "inst", "binding-source.sha256"))
  writeLines("a lock row", file.path(seed, "inst", "runtime", "linux-x86_64.tsv"))
  writeLines("Minimum-glibc: 2.28", file.path(seed, "inst", "runtime", "runtime.dcf"))
  writeLines(c(p313r_header, main_rows), file.path(seed, "inst", "runtime", "binding.tsv"))
  writeLines(p313r_row("linux-x86_64", c("4.4", "4.5")), file.path(base, "rows.tsv"))
  # one command per line under `set -e` (which ignores a failing command that is
  # not the last of an && list), so a failing step stops the fixture
  p313r_ok(paste(sep = "\n", "set -e",
    "git init -q -b main", "git add -A", "git commit -q -m init", "git tag binding-0.3.0",
    "git init -q --bare -b main ../origin.git", "git remote add origin ../origin.git",
    "git push -q origin main binding-0.3.0",
    "git checkout -q -b feat/lock-binding-0.3.0",
    "tools/binding/merge-rows inst/runtime/binding.tsv ../rows.tsv > /dev/null",
    "git commit -q -am rows", "git push -q origin feat/lock-binding-0.3.0",
    "git checkout -q main"), seed)
  rows <- p313r_ok("git rev-parse feat/lock-binding-0.3.0", seed)
  list(base = base, seed = seed, origin = file.path(base, "origin.git"), rows = rows)
}

p313r_on_main <- function(o, script, message = "change") {
  p313r_ok(paste("set -e", script, "git add -A", sprintf("git commit -q -m %s", shQuote(message)),
                 "git push -q origin main", sep = "\n"), o$seed)
}

p313r_section <- function() {
  lines <- readLines(file.path(p313r_root(), ".github", "RELEASING.md"), warn = FALSE)
  at <- which(lines == "## Gating the lockfile pull request")
  expect_length(at, 1L)
  rest <- lines[-seq_len(at)]
  rest[seq_len(c(grep("^## ", rest), length(rest) + 1L)[[1L]] - 1L)]
}

# The fenced sh blocks of the gating section, in order.
p313r_blocks <- function() {
  sec <- p313r_section()
  open <- which(sec == "```sh")
  close <- which(sec == "```")
  lapply(open, function(o) sec[(o + 1L):(min(close[close > o]) - 1L)])
}

# The section's text outside the code blocks, as one line.
p313r_prose <- function() {
  sec <- p313r_section()
  fence <- cumsum(grepl("^```", sec)) %% 2L == 1L | grepl("^```", sec)
  gsub("[[:space:]]+", " ", paste(sec[!fence], collapse = " "))
}

# The maintainer's steps in a fresh clone: every sh block up to the one that
# commits, in one shell, with the commit the release check printed; then, with
# `commit`, the committing block from the top of the clone, stopping at the
# first failing command.
p313r_gate <- function(o, commit = TRUE, git_config = character()) {
  blocks <- p313r_blocks()
  is_commit <- vapply(blocks, function(b) any(grepl("git commit", b, fixed = TRUE)), NA)
  expect_identical(sum(is_commit), 1L)
  k <- which(is_commit)
  before <- unlist(blocks[seq_len(k - 1L)])
  placeholder <- grepl("^rows=<.*>$", before)
  expect_identical(sum(placeholder), 1L)
  before[placeholder] <- paste0("rows=", o$rows)
  clone <- tempfile("clone-", tmpdir = o$base)
  p313r_ok(paste("git clone -q", shQuote(o$origin), shQuote(clone)), o$base)
  merge <- p313r_bash(paste(before, collapse = "\n"), clone, git_config = git_config)
  done <- if (commit) p313r_bash(paste(c("set -e", blocks[[k]]), collapse = "\n"), clone)
  list(merge = merge$out, commit = done)
}

p313r_lock_of <- function(o, ref) {
  res <- p313r_bash(paste0("git --git-dir=", shQuote(o$origin), " show ", ref, ":inst/runtime/binding.tsv"), o$base)
  if (res$status == 0L) res$out
}

p313r_info <- function(res) paste(c(res$merge, res$commit$out), collapse = "\n")

p313r_undoes <- function(res) grep("^UNDOES MAIN", res$merge, value = TRUE)

# --- 1. colour and external diff tools -------------------------------------------------

test_that("every git diff of the gating commands is plain: --no-color and --no-ext-diff", {
  code <- unlist(p313r_blocks())
  diffs <- grep("git diff", code, fixed = TRUE, value = TRUE)
  diffs <- diffs[!grepl("--quiet", diffs, fixed = TRUE)]
  expect_gt(length(diffs), 0L)
  for (d in diffs) {
    expect_true(grepl("--no-color", d, fixed = TRUE), info = d)
    expect_true(grepl("--no-ext-diff", d, fixed = TRUE), info = d)
  }
})

test_that("the undoes-main check still sees a dropped row with color.ui=always and an external diff tool", {
  p313r_skip_unless(c("bash", "git", "awk"))
  o <- p313r_origin()
  newer <- p313r_row("linux-x86_64", "4.4", tag = "binding-0.3.1", sha = strrep("e", 64L))
  p313r_on_main(o, p313r_append(newer))
  tool <- file.path(o$base, "extdiff.sh")
  writeLines(c("#!/bin/sh", "echo 'external diff: nothing to see'"), tool)
  Sys.chmod(tool, "755")
  for (cfg in list(c(color.ui = "always"), c(diff.external = tool),
                   c(color.ui = "always", diff.external = tool))) {
    res <- p313r_gate(o, commit = FALSE, git_config = cfg)
    hit <- p313r_undoes(res)
    expect_gt(length(hit), 0L, label = paste(names(cfg), collapse = "+"))
    expect_true(any(grepl(newer, hit, fixed = TRUE)), info = p313r_info(res))
    expect_false("keeps what main changed" %in% res$merge, info = paste(names(cfg), collapse = "+"))
  }
})

# --- 2. what the check compares ---------------------------------------------------------

test_that("a newer release's row that main held before the publish job is flagged, not silently replaced", {
  p313r_skip_unless(c("bash", "git", "awk"))
  # binding-0.3.1, same source and runtime, already on main when the bot's branch was cut
  newer <- p313r_row("linux-x86_64", "4.4", tag = "binding-0.3.1", sha = strrep("e", 64L))
  o <- p313r_origin(main_rows = newer)
  # the bot's merge replaced it, so main's net change since then is nothing
  expect_false(newer %in% p313r_lock_of(o, o$rows))
  res <- p313r_gate(o, commit = FALSE)
  for (msg in c("branch unchanged", "source current", "runtime lock unchanged")) {
    expect_true(msg %in% res$merge, info = p313r_info(res))
  }
  hit <- p313r_undoes(res)
  expect_gt(length(hit), 0L)
  expect_true(any(grepl("binding-0.3.1", hit, fixed = TRUE)), info = p313r_info(res))
  expect_false("keeps what main changed" %in% res$merge, info = p313r_info(res))
})

test_that("an older release's row is replaced without a stop", {
  p313r_skip_unless(c("bash", "git", "awk"))
  older <- p313r_row("linux-x86_64", "4.4", tag = "binding-0.2.9")
  o <- p313r_origin(main_rows = older)
  res <- p313r_gate(o)
  expect_length(p313r_undoes(res), 0L)
  expect_identical(res$commit$status, 0L, info = p313r_info(res))
  expect_identical(p313r_lock_of(o, "feat/binding-rows-0.3.0"),
                   c(p313r_header, p313r_row("linux-x86_64", c("4.4", "4.5"))))
})

test_that("the gating commands list main's commits to binding.tsv since the publish job, also ones that cancel out", {
  p313r_skip_unless(c("bash", "git", "awk"))
  o <- p313r_origin()
  mac <- p313r_row("macos-arm64", "4.4", tag = "binding-0.3.0-macos")
  p313r_on_main(o, p313r_append(mac), message = "add the macos row")
  p313r_on_main(o, "grep -v '^macos-arm64' inst/runtime/binding.tsv > x && mv x inst/runtime/binding.tsv",
                message = "drop the macos row")
  res <- p313r_gate(o, commit = FALSE)
  expect_true(any(grepl(" add the macos row$", res$merge)), info = p313r_info(res))
  expect_true(any(grepl(" drop the macos row$", res$merge)), info = p313r_info(res))
})

# --- 3. a failing merge-rows -------------------------------------------------------------

test_that("a failing merge-rows says so plainly, and the text says what to do before it mentions an empty diff", {
  p313r_skip_unless(c("bash", "git", "awk"))
  o <- p313r_origin()
  p313r_on_main(o, "echo junk >> inst/runtime/binding.tsv")
  res <- p313r_gate(o)
  expect_true(any(startsWith(res$merge, "MERGE FAILED")), info = p313r_info(res))
  expect_false(res$commit$status == 0L)
  expect_null(p313r_lock_of(o, "feat/binding-rows-0.3.0"))

  prose <- p313r_prose()
  failed <- regexpr("MERGE FAILED", prose, fixed = TRUE)[[1L]]
  empty <- regexpr("shows nothing", prose, fixed = TRUE)[[1L]]
  expect_gt(failed, 0L)
  expect_gt(empty, 0L)
  expect_lt(failed, empty)
})

# --- 4. starting the bot's checks --------------------------------------------------------

test_that("nothing suggests pushing to the bot's pull request to start its checks", {
  root <- p313r_root()
  releasing <- gsub("[[:space:]]+", " ", paste(readLines(file.path(root, ".github", "RELEASING.md"), warn = FALSE),
                                               collapse = " "))
  expect_false(grepl("push a commit to it", releasing, fixed = TRUE))
  expect_false(grepl("a commit to start its checks", releasing, fixed = TRUE))
  expect_match(releasing, "close and reopen", ignore.case = TRUE)
  workflow <- gsub("[[:space:]]+", " ", paste(readLines(file.path(root, ".github", "workflows", "binding.yaml"),
                                                        warn = FALSE), collapse = " "))
  expect_false(grepl("push to it", workflow, fixed = TRUE))
  expect_match(workflow, "Close and reopen it", fixed = TRUE)
})
