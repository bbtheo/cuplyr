# #251 follow-ups. No GPU, no network; source checkout only.
#   - mapped_outside_cache() (tools/runtime-check's managed step) on a library
#     whose file was deleted after it was mapped, which /proc/self/maps marks
#     with a trailing " (deleted)";
#   - tools/runtime-check records the commit of the lock branch whose rows it
#     checked;
#   - the commands of RELEASING.md's "Gating the lockfile pull request", run
#     against a local origin: main unchanged, main changed binding.tsv after the
#     publish job (another platform's row, a newer release's row, a row removed,
#     a blank line and a CRLF row), stale rows, a changed lock (also from a
#     subdirectory), a moved branch.

p251f_runtime_check <- function() {
  path <- file.path(testthat::test_path("..", ".."), "tools", "runtime-check")
  if (!file.exists(path)) testthat::skip("not in a source checkout; tools/ is not shipped")
  path
}

# mapped_outside_cache() as the managed.R helper of tools/runtime-check defines it,
# evaluated on its own.
p251f_mapped_outside_cache <- function() {
  lines <- readLines(p251f_runtime_check(), warn = FALSE)
  start <- which(lines == "  cat > \"$out/r/managed.R\" <<'R'")
  expect_length(start, 1L)
  end <- start + which(lines[-seq_len(start)] == "R")[[1L]]
  code <- parse(text = lines[(start + 1L):(end - 1L)], keep.source = FALSE)
  def <- Filter(function(e) {
    is.call(e) && identical(e[[1L]], as.name("<-")) && identical(e[[2L]], as.name("mapped_outside_cache"))
  }, as.list(code))
  expect_length(def, 1L)
  env <- new.env(parent = baseenv())
  eval(def[[1L]], env)
  env$mapped_outside_cache
}

p251f_map_line <- function(path) {
  sprintf("7f0000001000-7f0000002000 r-xp 00000000 103:02 1000001                   %s", path)
}

test_that("mapped_outside_cache() reports a deleted library outside the cache, without the marker", {
  f <- p251f_mapped_outside_cache()
  cache <- "/home/someone/cache/cuplyr"
  libs <- c("libcudf.so", "librmm.so", "cuplyr.so")
  outside <- "/opt/conda/envs/rapids/lib/libcudf.so"
  inside <- file.path(cache, "runtime-v1", "linux-x86_64", "0123456789abcdef", "lib", "librmm.so")
  unrelated <- "/usr/lib/libc.so.6"

  maps <- p251f_map_line(c(paste(outside, "(deleted)"), paste(inside, "(deleted)"), unrelated))
  expect_identical(f(maps, cache, libs), outside)

  # a deleted library inside the cache is not an escape either
  expect_length(f(p251f_map_line(paste(inside, "(deleted)")), cache, libs), 0L)
  # and the marker changes nothing for a live mapping
  expect_identical(f(p251f_map_line(outside), cache, libs), outside)
})

# --- tools/runtime-check: the commit of the lock branch it read ---------------------

test_that("tools/runtime-check records the lock-branch commit whose rows check-provenance read", {
  lines <- readLines(p251f_runtime_check(), warn = FALSE)
  code <- !grepl("^\\s*#", lines)
  at <- function(pattern) which(code & grepl(pattern, lines, fixed = TRUE))
  # the rows come from the per-run ref of the lock branch ...
  archive <- at('archive --format=tar "$tmp_refs/lock-$release" inst/runtime')
  provenance <- at('"$WT/tools/binding/check-provenance"')
  # ... and the commit recorded is resolved from that same ref
  resolve <- at('lock_commit="$(git -C "$WT" rev-parse "$tmp_refs/lock-$release^{commit}")"')
  printed <- at('say "provenance: ')
  recorded <- at("record provenance PASS ")
  for (x in list(archive, provenance, resolve, printed, recorded)) expect_length(x, 1L)
  expect_true(archive < provenance && provenance < resolve && resolve < printed && printed < recorded)
  expect_match(lines[printed], "$lock_commit", fixed = TRUE)
  # the first commit in summary.tsv's detail is the lock branch's, the second the tag's
  detail <- lines[recorded]
  at_lock <- regexpr("$lock_commit", detail, fixed = TRUE)
  expect_true(at_lock > 0L && at_lock < regexpr("$tag_commit", detail, fixed = TRUE))
})

# --- RELEASING.md: the gating commands, run against a local origin -------------------

p251f_root <- function() {
  root <- testthat::test_path("..", "..")
  if (!file.exists(file.path(root, ".github", "RELEASING.md")) ||
      !file.exists(file.path(root, "tools", "binding", "merge-rows"))) {
    testthat::skip("not in a source checkout; .github/ and tools/ are not shipped")
  }
  normalizePath(root)
}

p251f_skip_unless <- function(tools) {
  skip_if_not(identical(Sys.info()[["sysname"]], "Linux"), "Linux only")
  for (tool in tools) skip_if(!nzchar(Sys.which(tool)), paste(tool, "not available"))
}

# Run a bash script text in `dir`, with a git identity and no user git config:
# list(status, out), stdout and stderr together.
p251f_bash <- function(script, dir) {
  file <- tempfile("p251f-", fileext = ".sh")
  writeLines(c("exec 2>&1", "unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE",
               "export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1",
               "export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@example.org",
               "export GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@example.org",
               paste("cd", shQuote(dir), "|| exit 1"), script), file)
  out <- tempfile("p251f-out-")
  status <- suppressWarnings(system2("bash", shQuote(file), stdout = out))
  list(status = as.integer(status), out = readLines(out, warn = FALSE))
}

p251f_ok <- function(script, dir) {
  res <- p251f_bash(script, dir)
  if (!identical(res$status, 0L)) stop(paste(c(script, res$out), collapse = "\n"))
  invisible(res$out)
}

p251f_header <- "platform\tr_version\tcuplyr_version\tsource_sha256\truntime_id\tfilename\turl\tsize\tsha256\tmembers"
p251f_src <- strrep("a", 64L)
p251f_rid <- "0123456789abcdef"

# Rows of binding.tsv: the zips of `platform` for the R `minor`s, released under `tag`.
p251f_row <- function(platform, minor, tag = "binding-0.3.0", src = p251f_src, rid = p251f_rid,
                      sha = strrep("c", 64L)) {
  file <- sprintf("cuplyr-binding-0.3.0-%s-r%s.zip", platform, minor)
  paste(platform, minor, "0.3.0", src, rid, file,
        sprintf("https://github.com/o/r/releases/download/%s/%s", tag, file),
        "10", sha, paste0("cuplyr.so=", strrep("d", 64L)), sep = "\t")
}

# Append `rows` to the file at `path` in a script.
p251f_append <- function(rows, path = "inst/runtime/binding.tsv") {
  sprintf("printf '%%s\\n' %s >> %s", paste(shQuote(rows), collapse = " "), path)
}

# A bare origin whose main holds the binding source, the runtime lock, a
# binding.tsv with `main_rows` and merge-rows, the tag binding-0.3.0 on it, and
# the branch feat/lock-binding-0.3.0 made the way the publish job makes it
# (merge-rows of the release's rows into main's file). `rows`: the branch's
# commit, the one the release check prints.
p251f_origin <- function(main_rows = character(), env = parent.frame()) {
  base <- withr::local_tempdir("p251f-git-", .local_envir = env)
  seed <- file.path(base, "seed")
  dir.create(file.path(seed, "inst", "runtime"), recursive = TRUE)
  dir.create(file.path(seed, "tools", "binding"), recursive = TRUE)
  file.copy(file.path(p251f_root(), "tools", "binding", "merge-rows"), file.path(seed, "tools", "binding"))
  Sys.chmod(file.path(seed, "tools", "binding", "merge-rows"), "755")
  writeLines(p251f_src, file.path(seed, "inst", "binding-source.sha256"))
  writeLines("a lock row", file.path(seed, "inst", "runtime", "linux-x86_64.tsv"))
  writeLines("Minimum-glibc: 2.28", file.path(seed, "inst", "runtime", "runtime.dcf"))
  writeLines(c(p251f_header, main_rows), file.path(seed, "inst", "runtime", "binding.tsv"))
  writeLines(p251f_row("linux-x86_64", c("4.4", "4.5")), file.path(base, "rows.tsv"))
  # one command per line: `set -e` ignores a failing command that is not the
  # last of an && list, so a step of such a list could fail unnoticed
  p251f_ok(paste(sep = "\n", "set -e",
    "git init -q -b main", "git add -A", "git commit -q -m init", "git tag binding-0.3.0",
    "git init -q --bare -b main ../origin.git", "git remote add origin ../origin.git",
    "git push -q origin main binding-0.3.0",
    "git checkout -q -b feat/lock-binding-0.3.0",
    "tools/binding/merge-rows inst/runtime/binding.tsv ../rows.tsv > /dev/null",
    "git commit -q -am rows", "git push -q origin feat/lock-binding-0.3.0",
    "git checkout -q main"), seed)
  rows <- p251f_ok("git rev-parse feat/lock-binding-0.3.0", seed)
  list(base = base, seed = seed, origin = file.path(base, "origin.git"), rows = rows)
}

# A commit on origin's main (made in the seed, which tracks it); `script` edits the files.
p251f_on_main <- function(o, script) {
  p251f_ok(paste("set -e", script, "git add -A", "git commit -q -m change", "git push -q origin main",
                 sep = "\n"), o$seed)
}

# The fenced sh blocks of the gating section, in order.
p251f_gating_blocks <- function() {
  lines <- readLines(file.path(p251f_root(), ".github", "RELEASING.md"), warn = FALSE)
  at <- which(lines == "## Gating the lockfile pull request")
  expect_length(at, 1L)
  rest <- lines[-seq_len(at)]
  sec <- rest[seq_len(c(grep("^## ", rest), length(rest) + 1L)[[1L]] - 1L)]
  open <- which(sec == "```sh")
  close <- which(sec == "```")
  lapply(open, function(o) sec[(o + 1L):(min(close[close > o]) - 1L)])
}

# The maintainer's steps in a fresh clone of the origin, in one shell: the branch
# check (block 1, with the commit the release check printed), the checks (2) and
# the merge (3), the first `upto` of them, run in `subdir` of the clone when
# given; then, when `commit` is TRUE, the commit block (4) from the top of the
# clone, stopping at the first failing command as a maintainer would. Returns
# the output of the first blocks (`merge`) and the result of the last (`commit`).
p251f_gate <- function(o, upto = 3L, commit = TRUE, subdir = NULL) {
  blocks <- p251f_gating_blocks()
  expect_length(blocks, 4L)
  placeholder <- grepl("^rows=<.*>$", blocks[[1L]])
  expect_identical(sum(placeholder), 1L)
  blocks[[1L]][placeholder] <- paste0("rows=", o$rows)
  clone <- tempfile("clone-", tmpdir = o$base)
  p251f_ok(paste("git clone -q", shQuote(o$origin), shQuote(clone)), o$base)
  dir <- if (is.null(subdir)) clone else file.path(clone, subdir)
  merge <- p251f_bash(paste(unlist(blocks[seq_len(upto)]), collapse = "\n"), dir)
  done <- if (commit) p251f_bash(paste(c("set -e", blocks[[4L]]), collapse = "\n"), clone)
  list(merge = merge$out, commit = done)
}

p251f_keeps <- "keeps what main changed"

# inst/runtime/binding.tsv of `ref` in the origin (NULL when there is no such ref).
p251f_lock_of <- function(o, ref) {
  res <- p251f_bash(paste0("git --git-dir=", shQuote(o$origin), " show ", ref, ":inst/runtime/binding.tsv"), o$base)
  if (res$status == 0L) res$out
}

p251f_info <- function(res) paste(c(res$merge, res$commit$out), collapse = "\n")

test_that("the gating commands commit the release's rows when main is unchanged since the publish job", {
  p251f_skip_unless(c("bash", "git", "awk"))
  o <- p251f_origin()
  res <- p251f_gate(o)
  for (msg in c("branch unchanged", "2 row(s) of binding-0.3.0", "source current", "runtime lock unchanged",
                p251f_keeps)) {
    expect_true(msg %in% res$merge, info = p251f_info(res))
  }
  expect_false(any(grepl("STALE|CHANGED|MOVED|UNDOES|error", res$merge)), info = p251f_info(res))
  expect_identical(res$commit$status, 0L, info = p251f_info(res))
  # the file committed is the one the release check read ...
  pushed <- p251f_lock_of(o, "feat/binding-rows-0.3.0")
  expect_identical(pushed, p251f_lock_of(o, o$rows))
  expect_identical(pushed, c(p251f_header, p251f_row("linux-x86_64", c("4.4", "4.5"))))
  # ... so only the first diff (against main) shows anything
  expect_length(grep("^diff --git", res$merge), 1L)
})

test_that("the gating commands keep a row main gained after the publish job", {
  p251f_skip_unless(c("bash", "git", "awk"))
  o <- p251f_origin()
  mac <- p251f_row("macos-arm64", "4.4", tag = "binding-0.3.0-macos", rid = "fedcba9876543210")
  p251f_on_main(o, p251f_append(mac))
  res <- p251f_gate(o)
  expect_identical(res$commit$status, 0L, info = p251f_info(res))
  expect_identical(p251f_lock_of(o, "feat/binding-rows-0.3.0"),
                   c(p251f_header, p251f_row("linux-x86_64", c("4.4", "4.5")), mac))
  # the bot's file lacks it: taking that file whole would have dropped the row
  expect_false(mac %in% p251f_lock_of(o, o$rows))
  # the second diff (what main changed since the publish job cut the branch)
  # shows it as a row main gained, and the merge keeps it
  expect_true(paste0("+", mac) %in% res$merge, info = p251f_info(res))
  expect_true(p251f_keeps %in% res$merge, info = p251f_info(res))
})

test_that("the gating commands flag a newer release's row that main gained for the release's platform and R minor", {
  p251f_skip_unless(c("bash", "git", "awk"))
  o <- p251f_origin()
  # binding-0.3.1, rebuilt from the same source against the same runtime
  newer <- p251f_row("linux-x86_64", "4.4", tag = "binding-0.3.1", sha = strrep("e", 64L))
  p251f_on_main(o, p251f_append(newer))
  res <- p251f_gate(o, commit = FALSE)
  # the checks pass: only the last command tells the row would be replaced
  for (msg in c("branch unchanged", "source current", "runtime lock unchanged")) {
    expect_true(msg %in% res$merge, info = p251f_info(res))
  }
  expect_true(paste0("UNDOES MAIN: drops ", newer) %in% res$merge, info = p251f_info(res))
  expect_false(p251f_keeps %in% res$merge)
  # the second diff shows the row main gained; the first, that the merge drops it
  expect_true(paste0("+", newer) %in% res$merge, info = p251f_info(res))
  expect_true(paste0("-", newer) %in% res$merge, info = p251f_info(res))
})

test_that("the gating commands drop only the rows merge-rows drops when main's rows conflict", {
  p251f_skip_unless(c("bash", "git", "awk"))
  old <- c(p251f_row("linux-x86_64", "4.4", tag = "binding-0.2.9"),                           # the release's replaces it
           p251f_row("linux-x86_64", "4.3", tag = "binding-0.2.9", rid = "1111111111111111"),  # another runtime id
           p251f_row("linux-x86_64", "4.2", tag = "binding-0.2.9", src = strrep("b", 64L)))    # another source
  # on main when the publish job cut its branch
  o <- p251f_origin(main_rows = old)
  res <- p251f_gate(o)
  expect_identical(res$commit$status, 0L, info = p251f_info(res))
  expect_identical(p251f_lock_of(o, "feat/binding-rows-0.3.0"),
                   c(p251f_header, p251f_row("linux-x86_64", c("4.4", "4.5"))))
  # the first diff shows them removed; main changed nothing since
  expect_true(all(paste0("-", old) %in% res$merge), info = p251f_info(res))
  expect_length(grep("^diff --git", res$merge), 1L)
  expect_true(p251f_keeps %in% res$merge, info = p251f_info(res))
})

test_that("the gating commands leave out a row main removed after the publish job, though the bot's file has it", {
  p251f_skip_unless(c("bash", "git", "awk"))
  mac <- p251f_row("macos-arm64", "4.4", tag = "binding-0.3.0-macos", rid = "fedcba9876543210")
  o <- p251f_origin(main_rows = mac)
  expect_true(mac %in% p251f_lock_of(o, o$rows))
  p251f_on_main(o, "grep -v '^macos-arm64' inst/runtime/binding.tsv > x && mv x inst/runtime/binding.tsv")
  res <- p251f_gate(o)
  expect_identical(res$commit$status, 0L, info = p251f_info(res))
  # only the release's rows are taken from the bot's file
  expect_identical(p251f_lock_of(o, "feat/binding-rows-0.3.0"),
                   c(p251f_header, p251f_row("linux-x86_64", c("4.4", "4.5"))))
  # the second diff shows the removal, which the merge keeps
  expect_true(paste0("-", mac) %in% res$merge, info = p251f_info(res))
  expect_true(p251f_keeps %in% res$merge, info = p251f_info(res))
})

test_that("the gating commands commit nothing when main's binding.tsv is malformed or holds the rows already", {
  p251f_skip_unless(c("bash", "git", "awk"))
  o <- p251f_origin()
  p251f_on_main(o, "echo junk >> inst/runtime/binding.tsv")
  res <- p251f_gate(o)
  expect_true(any(startsWith(res$merge, "merge-rows: error:")), info = p251f_info(res))
  expect_false(res$commit$status == 0L)
  expect_null(p251f_lock_of(o, "feat/binding-rows-0.3.0"))

  o <- p251f_origin()
  p251f_on_main(o, paste("git checkout", o$rows, "-- inst/runtime/binding.tsv"))
  res <- p251f_gate(o)
  # the first diff shows nothing (the second, the rows main gained), and there
  # is nothing to commit
  expect_length(grep("^diff --git", res$merge), 1L)
  expect_true(all(paste0("+", p251f_row("linux-x86_64", c("4.4", "4.5"))) %in% res$merge), info = p251f_info(res))
  expect_true(p251f_keeps %in% res$merge, info = p251f_info(res))
  expect_false(res$commit$status == 0L)
  expect_null(p251f_lock_of(o, "feat/binding-rows-0.3.0"))
})

test_that("the gating checks report stale rows and a changed lock", {
  p251f_skip_unless(c("bash", "git", "awk"))
  o <- p251f_origin()
  p251f_on_main(o, sprintf("echo %s > inst/binding-source.sha256", strrep("e", 64L)))
  res <- p251f_gate(o, commit = FALSE)
  expect_true("STALE: cut a new release" %in% res$merge, info = p251f_info(res))
  expect_true("runtime lock unchanged" %in% res$merge)

  o <- p251f_origin()
  p251f_on_main(o, "echo 'another lock row' > inst/runtime/linux-x86_64.tsv")
  res <- p251f_gate(o, commit = FALSE)
  expect_true("source current" %in% res$merge, info = p251f_info(res))
  expect_true("LOCK CHANGED: cut a new release" %in% res$merge)
  # from a subdirectory of the clone as well (the paths are from the top)
  res <- p251f_gate(o, upto = 2L, commit = FALSE, subdir = "inst")
  expect_true("LOCK CHANGED: cut a new release" %in% res$merge, info = p251f_info(res))
  expect_false("runtime lock unchanged" %in% res$merge)
})

test_that("the gating commands stop at a moved branch, and take the rows from the commit the check read", {
  p251f_skip_unless(c("bash", "git", "awk"))
  # someone pushed to the bot's pull request after the release check, changing a row
  o <- p251f_origin()
  tip <- c(p251f_row("linux-x86_64", "4.4", sha = strrep("f", 64L)), p251f_row("linux-x86_64", "4.5"))
  p251f_ok(paste("git checkout -q feat/lock-binding-0.3.0",
                 sprintf("printf '%%s\\n' %s > inst/runtime/binding.tsv",
                         paste(shQuote(c(p251f_header, tip)), collapse = " ")),
                 "git commit -q -am again && git push -q origin feat/lock-binding-0.3.0 && git checkout -q main",
                 sep = "\n"), o$seed)
  expect_identical(p251f_lock_of(o, "feat/lock-binding-0.3.0"), c(p251f_header, tip))
  # the branch check says to stop, and prints nothing else
  res <- p251f_gate(o, upto = 1L, commit = FALSE)
  expect_identical(res$merge, "BRANCH MOVED: stop here")

  # had the maintainer gone on, the rows would still be those the check read,
  # not the tip's
  res <- p251f_gate(o)
  expect_identical(res$commit$status, 0L, info = p251f_info(res))
  expect_identical(p251f_lock_of(o, "feat/binding-rows-0.3.0"), p251f_lock_of(o, o$rows))
  expect_false(tip[[1L]] %in% p251f_lock_of(o, "feat/binding-rows-0.3.0"))
})

test_that("the gating check never runs text from a row of main, and flags a row whose release it cannot read", {
  p251f_skip_unless(c("bash", "git", "awk"))
  # a row of main for the release's platform and R minor 4.4 whose release name would
  # run a command if it were put into a shell command (merge-rows takes no space in a URL,
  # hence ${IFS}), and one for 4.5 whose URL has no release
  evil <- p251f_row("linux-x86_64", "4.4", tag = "binding-0.3.1$(touch${IFS}p251f_marker)", sha = strrep("e", 64L))
  odd <- sub("/releases/download/[^/]+/", "/", p251f_row("linux-x86_64", "4.5", sha = strrep("e", 64L)))
  expect_false(identical(odd, p251f_row("linux-x86_64", "4.5", sha = strrep("e", 64L))))
  # on main already when the publish job cut its branch, which replaced both:
  # main changed nothing since, so only the check of main's current file for a
  # newer release's row can flag them
  o <- p251f_origin(main_rows = c(evil, odd))
  res <- p251f_gate(o, commit = FALSE)
  expect_true("branch unchanged" %in% res$merge, info = p251f_info(res))
  expect_length(grep("^diff --git", res$merge), 1L)
  expect_true(paste0("UNDOES MAIN: drops ", evil) %in% res$merge, info = p251f_info(res))
  expect_true(paste0("UNDOES MAIN: drops ", odd) %in% res$merge, info = p251f_info(res))
  expect_false(p251f_keeps %in% res$merge)
  expect_length(list.files(o$base, pattern = "p251f_marker", recursive = TRUE, all.files = TRUE), 0L)
})

test_that("the gating check prints the all-clear only after a merge, and says when it did not run", {
  p251f_skip_unless(c("bash", "git", "awk"))
  o <- p251f_origin()
  p251f_on_main(o, "echo junk >> inst/runtime/binding.tsv")
  res <- p251f_gate(o, commit = FALSE)
  expect_true(any(startsWith(res$merge, "MERGE FAILED")), info = p251f_info(res))
  expect_true(any(startsWith(res$merge, "NOT CHECKED")), info = p251f_info(res))
  expect_false(p251f_keeps %in% res$merge, info = p251f_info(res))
  expect_false("rows merged" %in% res$merge, info = p251f_info(res))

  o <- p251f_origin()
  res <- p251f_gate(o, commit = FALSE)
  expect_true(all(c("rows merged", p251f_keeps) %in% res$merge), info = p251f_info(res))
  expect_false(any(startsWith(res$merge, "NOT CHECKED") | startsWith(res$merge, "MERGE FAILED")))
})

test_that("the gating check flags a row main removed after the publish job that the merge brings back", {
  p251f_skip_unless(c("bash", "git", "awk"))
  mine <- p251f_row("linux-x86_64", c("4.4", "4.5"))
  # main already holds the release's 4.4 row when the publish job cuts its branch
  # (which adds the 4.5 row), then removes it
  o <- p251f_origin(main_rows = mine[[1L]])
  p251f_on_main(o, "awk -F'\\t' '$2 != \"4.4\"' inst/runtime/binding.tsv > x && mv x inst/runtime/binding.tsv")
  res <- p251f_gate(o, commit = FALSE)
  expect_true("branch unchanged" %in% res$merge, info = p251f_info(res))
  expect_true(paste0("UNDOES MAIN: brings back ", mine[[1L]]) %in% res$merge, info = p251f_info(res))
  expect_false(p251f_keeps %in% res$merge)
})

test_that("the gating check reads main's file as merge-rows does: a blank line and a CRLF row are not rows it drops", {
  p251f_skip_unless(c("bash", "git", "awk"))
  mac <- p251f_row("macos-arm64", "4.4", tag = "binding-0.3.0-macos", rid = "fedcba9876543210")
  o <- p251f_origin()
  # after the publish job, main gains a blank line and another platform's row
  # with a CRLF line ending; merge-rows skips the one and keeps the other
  p251f_on_main(o, sprintf("printf '\\n%%s\\r\\n' %s >> inst/runtime/binding.tsv", shQuote(mac)))
  # (readLines() takes CRLF for a line end: count the CRs in the bytes)
  crlf <- p251f_bash(paste0("git --git-dir=", shQuote(o$origin),
                            " show main:inst/runtime/binding.tsv | grep -c $'\\r$'"), o$base)
  expect_identical(crlf$out, "1")
  res <- p251f_gate(o)
  expect_true(all(c("rows merged", p251f_keeps) %in% res$merge), info = p251f_info(res))
  expect_false(any(startsWith(res$merge, "UNDOES MAIN")), info = p251f_info(res))
  expect_identical(res$commit$status, 0L, info = p251f_info(res))
  expect_identical(p251f_lock_of(o, "feat/binding-rows-0.3.0"),
                   c(p251f_header, p251f_row("linux-x86_64", c("4.4", "4.5")), mac))
})

# Negative controls for the test above (#359): CRLF rows the check must flag. A
# check that read nothing, or that compared rows with their CR, would pass the
# test above and fail these.
test_that("the gating check flags a CRLF row of a newer release that main gained after the publish job", {
  p251f_skip_unless(c("bash", "git", "awk"))
  newer <- p251f_row("linux-x86_64", "4.4", tag = "binding-0.3.1", sha = strrep("e", 64L))
  o <- p251f_origin()
  p251f_on_main(o, sprintf("printf '%%s\\r\\n' %s >> inst/runtime/binding.tsv", shQuote(newer)))
  crlf <- p251f_bash(paste0("git --git-dir=", shQuote(o$origin),
                            " show main:inst/runtime/binding.tsv | grep -c $'\\r$'"), o$base)
  expect_identical(crlf$out, "1")
  res <- p251f_gate(o, commit = FALSE)
  expect_true("rows merged" %in% res$merge, info = p251f_info(res))
  expect_true(paste0("UNDOES MAIN: drops ", newer) %in% res$merge, info = p251f_info(res))
  expect_false(p251f_keeps %in% res$merge, info = p251f_info(res))
})

test_that("the gating check flags a CRLF row of a newer release main held before the publish job", {
  p251f_skip_unless(c("bash", "git", "awk"))
  newer <- p251f_row("linux-x86_64", "4.4", tag = "binding-0.3.1", sha = strrep("e", 64L))
  o <- p251f_origin(main_rows = paste0(newer, "\r"))
  res <- p251f_gate(o, commit = FALSE)
  expect_true("branch unchanged" %in% res$merge, info = p251f_info(res))
  expect_true(paste0("UNDOES MAIN: drops ", newer) %in% res$merge, info = p251f_info(res))
  expect_false(p251f_keeps %in% res$merge, info = p251f_info(res))
})

test_that("the gating check flags a CRLF row main removed after the publish job that the merge brings back", {
  p251f_skip_unless(c("bash", "git", "awk"))
  mine <- p251f_row("linux-x86_64", c("4.4", "4.5"))
  # main holds the release's 4.4 row with a CRLF line ending when the publish
  # job cuts its branch, then removes it: the diff's removed line ends in CR
  o <- p251f_origin(main_rows = paste0(mine[[1L]], "\r"))
  p251f_on_main(o, "awk -F'\\t' '$2 != \"4.4\"' inst/runtime/binding.tsv > x && mv x inst/runtime/binding.tsv")
  res <- p251f_gate(o, commit = FALSE)
  expect_true("branch unchanged" %in% res$merge, info = p251f_info(res))
  expect_true(paste0("UNDOES MAIN: brings back ", mine[[1L]]) %in% res$merge, info = p251f_info(res))
  expect_false(p251f_keeps %in% res$merge, info = p251f_info(res))
})
