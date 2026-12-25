# The publish side of the binding workflow (#181): check-rows, the publish job's own
# steps run against a local git origin and a stand-in `gh`, and the parts of the
# workflow's and RELEASING.md's text that no run can check. The build side is in
# test-parity-181-binding-ci.R, the b181_*() helpers in helper-release.R. No GPU,
# network or container; source checkout only.

# The `run:` text of the step of `job` whose name contains `pattern`.
b181_step_run <- function(job, pattern) {
  steps <- b181_workflow()$jobs[[job]]$steps
  hit <- Filter(function(s) is.character(s$name) && grepl(pattern, s$name, fixed = TRUE), steps)
  expect_length(hit, 1L)
  hit[[1L]]$run
}

b181_job_runs <- function(job) {
  paste(unlist(lapply(b181_workflow()$jobs[[job]]$steps, function(s) s$run)), collapse = "\n")
}

# --- the artifacts of a run, made with the real scripts ------------------------------

# The runtime lock of the fixtures (a copy of the shipped one) and its id, which
# the rows' runtime_id and check-rows' --runtime-id are.
b181_lock_file <- function() file.path(release_source_root(), "inst", "runtime", "linux-x86_64.tsv")
b181_rid <- function() {
  res <- run_binding_script("runtime-id", b181_lock_file())
  stopifnot(identical(res$status, 0L))
  res$stdout
}

.b181_cache <- new.env()

# A directory of the downloaded artifacts: binding-r<minor>/{binding.tsv,
# binding.dcf, the zip}, built by pack-binding and binding-row. Built once per
# (minors, source) and copied, so a test can break its copy.
b181_artifacts <- function(minors = c("4.3", "4.4", "4.5", "4.6"), src = fake_sha256("a"),
                           version = "0.3.0") {
  key <- paste(c(minors, src, version), collapse = "|")
  if (is.null(.b181_cache[[key]])) {
    dir <- new_tempdir()
    for (m in minors) {
      art <- file.path(dir, paste0("binding-r", m))
      pack <- file.path(art, "pack")
      dir.create(pack, recursive = TRUE)
      writeBin(as.raw(c(0x7f, 0x45, 0x4c, 0x46, as.integer(charToRaw(m)), rep(0:255, 4L))),
               file.path(pack, "cuplyr.so"))
      writeLines(c("Package: cuplyr", paste0("Version: ", version), paste0("R-Minor: ", m),
                   "GLIBC-Max: 2.26"), file.path(pack, "binding.dcf"))
      zip <- file.path(art, sprintf("cuplyr-binding-%s-r%s-linux-x86_64.zip", version, m))
      packed <- run_binding_script("pack-binding", c(zip, pack), env = "SOURCE_DATE_EPOCH=1764547200")
      stopifnot(identical(packed$status, 0L))
      row <- run_binding_script("binding-row", c("--zip", zip, "--r-version", m, "--cuplyr-version", version,
                                       "--source-sha256", src, "--runtime-id", b181_rid(),
                                       "--url-base", paste0("https://example.org/releases/download/binding-", version)))
      stopifnot(identical(row$status, 0L))
      writeLines(row$stdout, file.path(art, "binding.tsv"))
      file.copy(file.path(pack, "binding.dcf"), file.path(art, "binding.dcf"))
      unlink(pack, recursive = TRUE)
    }
    .b181_cache[[key]] <- dir
  }
  copy <- new_tempdir()
  file.copy(list.files(.b181_cache[[key]], full.names = TRUE), copy, recursive = TRUE)
  copy
}

b181_rows_in <- function(dir) {
  files <- Sys.glob(file.path(dir, "*", "binding.tsv"))
  unlist(lapply(files, readLines, warn = FALSE))
}

b181_minors <- "4.3 4.4 4.5 4.6"

b181_check_rows <- function(dir, src = fake_sha256("a"), minors = b181_minors, extra = character()) {
  out <- tempfile("b181-rows-", fileext = ".tsv")
  res <- run_binding_script("check-rows", c("--minors", minors, "--source-sha256", src,
                                  "--runtime-id", b181_rid(), "--artifacts", dir, "--out", out, extra))
  res$out <- out
  res
}

# --- check-rows ----------------------------------------------------------------------

test_that("check-rows accepts four good artifacts and writes their rows sorted by R minor", {
  skip_unless_linux_with(c("zip", "unzip", "sha256sum"))
  art <- b181_artifacts()
  res <- b181_check_rows(art)
  expect_identical(res$status, 0L, info = res$stderr)
  expect_setequal(readLines(res$out), b181_rows_in(art))
  got <- strsplit(readLines(res$out), "\t", fixed = TRUE)
  expect_identical(vapply(got, `[[`, "", 2L), c("4.3", "4.4", "4.5", "4.6"))
  expect_true(all(lengths(got) == 10L))

  # to stdout when there is no --out
  res2 <- run_binding_script("check-rows", c("--minors", b181_minors, "--source-sha256", fake_sha256("a"),
                                   "--runtime-id", b181_rid(), "--artifacts", art))
  expect_identical(res2$status, 0L, info = res2$stderr)
  expect_identical(res2$stdout, readLines(res$out))
})

test_that("check-rows orders R minors as numbers", {
  skip_unless_linux_with(c("zip", "unzip", "sha256sum"))
  art <- b181_artifacts(c("4.10", "4.9"))
  res <- b181_check_rows(art, minors = "4.9 4.10")
  expect_identical(res$status, 0L, info = res$stderr)
  expect_identical(vapply(strsplit(readLines(res$out), "\t", fixed = TRUE), `[[`, "", 2L),
                   c("4.9", "4.10"))
})

test_that("check-rows' rows go straight into merge-rows", {
  skip_unless_linux_with(c("zip", "unzip", "sha256sum"))
  art <- b181_artifacts()
  res <- b181_check_rows(art)
  expect_identical(res$status, 0L, info = res$stderr)
  lock <- tempfile("b181-lock-", fileext = ".tsv")
  writeLines(b181_header(), lock)
  merged <- run_binding_script("merge-rows", c(lock, res$out))
  expect_identical(merged$status, 0L, info = merged$stderr)
  expect_identical(readLines(lock)[-1L], readLines(res$out))
})

test_that("check-rows refuses a wrong set of R minors", {
  skip_unless_linux_with(c("zip", "unzip", "sha256sum"))
  art <- b181_artifacts()
  missing <- b181_artifacts()
  unlink(file.path(missing, "binding-r4.5"), recursive = TRUE)
  res <- b181_check_rows(missing)
  b181_expect_refused(res, "expected one row each for R 4.3 4.4 4.5 4.6, found R 4.3 4.4 4.6")
  expect_false(file.exists(res$out))

  # an artifact of a minor that was not asked for
  res <- b181_check_rows(b181_artifacts(c("4.3", "4.4", "4.5", "4.6", "4.7")))
  b181_expect_refused(res, "found R 4.3 4.4 4.5 4.6 4.7")

  # a minor twice (a second artifact for 4.6)
  twice <- b181_artifacts()
  expect_identical(run_bash(paste("cp -r", shQuote(file.path(twice, "binding-r4.6")),
                                 shQuote(file.path(twice, "binding-r4.6b"))))$status, 0L)
  b181_expect_refused(b181_check_rows(twice), "a second row for R 4.6")

  b181_expect_refused(b181_check_rows(art, minors = "4.3 4.4 4.5"), "found R 4.3 4.4 4.5 4.6")
})

test_that("check-rows refuses rows for another source, platform or cuplyr version", {
  skip_unless_linux_with(c("zip", "unzip", "sha256sum"))
  art <- b181_artifacts()
  b181_expect_refused(b181_check_rows(art, src = fake_sha256("b")), "the row is for binding source")

  edit_row <- function(minor, field, value) {
    d <- b181_artifacts()
    f <- file.path(d, paste0("binding-r", minor), "binding.tsv")
    cols <- strsplit(readLines(f), "\t", fixed = TRUE)[[1L]]
    cols[[field]] <- value
    writeLines(paste(cols, collapse = "\t"), f)
    d
  }
  b181_expect_refused(b181_check_rows(edit_row("4.4", 3L, "0.3.1")), "different cuplyr versions")
  b181_expect_refused(b181_check_rows(edit_row("4.4", 1L, "linux-aarch64")), "platform 'linux-aarch64'")
  res <- b181_check_rows(edit_row("4.4", 4L, fake_sha256("c")))
  expect_false(res$status == 0L)
})

test_that("check-rows refuses a zip that is not the one its row describes", {
  skip_unless_linux_with(c("zip", "unzip", "sha256sum"))
  zip_of <- function(d, minor) {
    file.path(d, paste0("binding-r", minor), sprintf("cuplyr-binding-0.3.0-r%s-linux-x86_64.zip", minor))
  }
  # changed content: same name, other size and hash
  d <- b181_artifacts()
  cat("x", file = zip_of(d, "4.5"), append = TRUE)
  res <- b181_check_rows(d)
  b181_expect_refused(res, "bytes", "sha256")
  expect_false(file.exists(res$out))

  # same size, other bytes: only the hash tells
  d <- b181_artifacts()
  z <- zip_of(d, "4.5")
  bytes <- readBin(z, "raw", file.size(z))
  bytes[[length(bytes) - 30L]] <- as.raw(bitwXor(as.integer(bytes[[length(bytes) - 30L]]), 1L))
  writeBin(bytes, z)
  res <- b181_check_rows(d)
  b181_expect_refused(res, "has sha256")
  expect_false(grepl("bytes, it is", res$stderr, fixed = TRUE))

  # a file that is no zip at all, of the zip's size: the sha256 differs and the
  # members cannot be listed; both are reasons on stderr, and the exit status is 1
  d <- b181_artifacts()
  z <- zip_of(d, "4.5")
  writeBin(as.raw(rep(c(0x68L, 0x65L), length.out = file.size(z))), z)
  res <- b181_check_rows(d)
  expect_identical(res$status, 1L)
  expect_match(res$stderr, "has sha256", fixed = TRUE)
  expect_match(res$stderr, "binding-r4.5: cannot list cuplyr-binding-0.3.0-r4.5-linux-x86_64.zip", fixed = TRUE)
  expect_false(file.exists(res$out))

  # the zip is missing, or has another name
  d <- b181_artifacts()
  file.rename(zip_of(d, "4.3"), file.path(d, "binding-r4.3", "other.zip"))
  b181_expect_refused(b181_check_rows(d), "which is not in the artifact")

  # a zip no row describes
  d <- b181_artifacts()
  file.copy(zip_of(d, "4.3"), file.path(d, "binding-r4.3", "spare.zip"))
  b181_expect_refused(b181_check_rows(d), "5 zips for 4 rows")
})

test_that("check-rows records a member it cannot extract beside the earlier reasons, and writes nothing", {
  skip_unless_linux_with(c("zip", "unzip", "sha256sum"))
  d <- b181_artifacts()
  z <- file.path(d, "binding-r4.5", "cuplyr-binding-0.3.0-r4.5-linux-x86_64.zip")
  bytes <- readBin(z, "raw", file.size(z))
  # the licence member's local header; its data follows the 30 bytes of the
  # header, the name and the extra field
  name <- charToRaw("THIRD-PARTY-LICENSES.txt")
  at <- Filter(function(i) {
    identical(bytes[i + 0:3], as.raw(c(0x50, 0x4b, 0x03, 0x04))) &&
      identical(bytes[i + 30L + seq_along(name) - 1L], name)
  }, seq_len(length(bytes) - 30L - length(name)))
  expect_length(at, 1L)
  u16 <- function(o) as.integer(bytes[[o]]) + 256L * as.integer(bytes[[o + 1L]])
  data <- at + 30L + u16(at + 26L) + u16(at + 28L)
  bytes[[data + 10L]] <- as.raw(bitwXor(as.integer(bytes[[data + 10L]]), 0xff))
  writeBin(bytes, z)
  # the central directory still lists the three members; the licence's data is corrupt
  expect_setequal(system2("unzip", c("-Z1", shQuote(z)), stdout = TRUE),
                  c("binding.dcf", "cuplyr.so", "THIRD-PARTY-LICENSES.txt"))
  expect_false(suppressWarnings(system2("unzip", c("-p", shQuote(z), "THIRD-PARTY-LICENSES.txt"),
                                        stdout = FALSE, stderr = FALSE)) == 0L)
  res <- b181_check_rows(d)
  expect_identical(res$status, 1L)
  # the reason recorded before the members are read (the zip's sha256 is no
  # longer the row's), and the member it cannot extract
  expect_match(res$stderr, "binding-r4.5: the row says cuplyr-binding-0.3.0-r4.5-linux-x86_64.zip has sha256",
               fixed = TRUE)
  expect_match(res$stderr,
               "binding-r4.5: cannot extract THIRD-PARTY-LICENSES.txt from cuplyr-binding-0.3.0-r4.5-linux-x86_64.zip",
               fixed = TRUE)
  expect_false(file.exists(res$out))
})

test_that("check-rows refuses an artifact whose row file is not exactly one row", {
  skip_unless_linux_with(c("zip", "unzip", "sha256sum"))
  d <- b181_artifacts()
  f <- file.path(d, "binding-r4.4", "binding.tsv")
  writeLines(c(readLines(f), readLines(f)), f)
  b181_expect_refused(b181_check_rows(d), "each artifact holds exactly one")
  d <- b181_artifacts()
  f <- file.path(d, "binding-r4.4", "binding.tsv")
  writeLines(sub("\t[^\t]*$", "", readLines(f)), f)
  b181_expect_refused(b181_check_rows(d), "ten tab-separated fields")
  # nothing to look at
  empty <- withr::local_tempdir()
  expect_false(b181_check_rows(empty)$status == 0L)
})

test_that("check-rows refuses an empty field, and does not take a run of tabs for one tab", {
  skip_unless_linux_with(c("zip", "unzip", "sha256sum"))
  edit_row <- function(fun) {
    d <- b181_artifacts()
    f <- file.path(d, "binding-r4.4", "binding.tsv")
    fields <- strsplit(readLines(f), "\t", fixed = TRUE)[[1L]]
    writeLines(paste(fun(fields), collapse = "\t"), f)
    b181_check_rows(d)
  }
  # the good rows pass as they are
  expect_identical(edit_row(identity)$status, 0L)
  # ten fields, the URL empty
  b181_expect_refused(edit_row(function(x) replace(x, 7L, "")), "field(s) 7 of the row are empty")
  # eleven fields, one of them empty: split at runs of tabs, that is ten good ones
  b181_expect_refused(edit_row(function(x) append(x, "", after = 6L)), "ten tab-separated fields (it has 11)")
  # a trailing tab is an empty eleventh field
  res <- edit_row(function(x) c(x, ""))
  b181_expect_refused(res, "(it has 11)")
  expect_false(file.exists(res$out))
})

# --- merge-rows on an awk with no interval expressions ---------------------------

test_that("merge-rows does not use interval expressions in its awk program", {
  lines <- readLines(b181_script("merge-rows"), warn = FALSE)
  code <- lines[!grepl("^\\s*#", lines)]
  expect_false(any(grepl("\\{[0-9]+(,[0-9]*)?\\}", code)), info = paste(grep("\\{[0-9]+(,[0-9]*)?\\}", code, value = TRUE), collapse = "\n"))
})

# An `awk` first on PATH that is mawk where it is installed,
# else gawk in its traditional mode (which only older gawks take as "no
# interval expressions"; the static test above is what catches `{64}` here).
b181_awk_shim <- function() {
  shim <- new_tempdir()
  mawk <- Sys.which("mawk")
  gawk <- Sys.which("gawk")
  if (nzchar(mawk)) {
    cmd <- shQuote(mawk)
  } else if (nzchar(gawk)) {
    cmd <- paste(shQuote(gawk), "--traditional")
  } else {
    skip("neither mawk nor gawk is available")
  }
  writeLines(c("#!/bin/sh", paste("exec", cmd, '"$@"')), file.path(shim, "awk"))
  Sys.chmod(file.path(shim, "awk"), "755")
  shim
}

test_that("merge-rows works with an awk that has no interval expressions, and still checks the hashes", {
  skip_unless_linux_with("sort")
  shim <- b181_awk_shim()
  env <- paste0("PATH=", shQuote(shim), ":$PATH")
  # the shim is the awk merge-rows gets
  expect_match(run_bash("command -v awk", env = env)$stdout, shim, fixed = TRUE)

  lock <- b181_lock(b181_row("4.2", src = fake_sha256("a")))
  rows <- tempfile(fileext = ".tsv")
  writeLines(c(b181_row("4.6"), b181_row("4.4"), b181_row("4.5")), rows)
  res <- run_binding_script("merge-rows", c(lock, rows), env = env)
  expect_identical(res$status, 0L, info = res$stderr)
  got <- readLines(lock)
  expect_identical(vapply(strsplit(got[-1L], "\t", fixed = TRUE), `[[`, "", 2L),
                   c("4.2", "4.4", "4.5", "4.6"))

  bad <- list(
    short = sub(fake_sha256("a"), strrep("a", 63L), b181_row("4.3"), fixed = TRUE),
    long = sub(fake_sha256("a"), strrep("a", 65L), b181_row("4.3"), fixed = TRUE),
    upper = sub(fake_sha256("a"), strrep("A", 64L), b181_row("4.3"), fixed = TRUE),
    members = sub(paste0("cuplyr.so=", fake_sha256("c")), paste0("cuplyr.so=", strrep("c", 63L)),
                  b181_row("4.3"), fixed = TRUE),
    nomember_name = sub("cuplyr.so=", "=", b181_row("4.3"), fixed = TRUE)
  )
  for (case in names(bad)) {
    lock <- b181_lock(b181_row("4.2"))
    before <- sha256_of(lock)
    badrows <- tempfile(fileext = ".tsv")
    writeLines(bad[[case]], badrows)
    res <- run_binding_script("merge-rows", c(lock, badrows), env = env)
    expect_false(res$status == 0L, info = case)
    expect_identical(sha256_of(lock), before, info = case)
  }
})

# --- the publish job's steps, run against a local origin and a stand-in gh ----------

b181_git_env <- function(extra = character()) {
  c("GIT_CONFIG_GLOBAL=/dev/null", "GIT_CONFIG_NOSYSTEM=1",
    "GIT_AUTHOR_NAME=t", "GIT_AUTHOR_EMAIL=t@example.org",
    "GIT_COMMITTER_NAME=t", "GIT_COMMITTER_EMAIL=t@example.org", extra)
}

# A bare origin whose main holds what the publish job reads (the binding source,
# the runtime lock, an empty binding.tsv and the two scripts it runs) and the tag
# binding-0.3.0 on that commit.
b181_origin <- function(src = fake_sha256("a")) {
  base <- new_tempdir()
  origin <- file.path(base, "origin.git")
  seed <- file.path(base, "seed")
  dir.create(file.path(seed, "inst", "runtime"), recursive = TRUE)
  dir.create(file.path(seed, "tools", "binding"), recursive = TRUE)
  for (script in c("check-rows", "merge-rows", "runtime-id")) {
    file.copy(b181_script(script), file.path(seed, "tools", "binding"))
  }
  writeLines(src, file.path(seed, "inst", "binding-source.sha256"))
  file.copy(b181_lock_file(), file.path(seed, "inst", "runtime", "linux-x86_64.tsv"))
  writeLines("Minimum-glibc: 2.28", file.path(seed, "inst", "runtime", "runtime.dcf"))
  writeLines(b181_header(), file.path(seed, "inst", "runtime", "binding.tsv"))
  res <- run_bash(paste(
    "git init -q -b main &&", "git add -A &&", "git commit -q -m init &&", "git tag binding-0.3.0 &&",
    "git init -q --bare -b main", shQuote(origin), "&&",
    "git push -q", shQuote(origin), "main binding-0.3.0"),
    env = b181_git_env(), dir = seed)
  stopifnot(identical(res$status, 0L))
  list(origin = origin, base = base, seed = seed)
}

# A fresh clone of the origin on the tag's commit, like the publish job's checkout.
b181_checkout <- function(o, tag = "binding-0.3.0") {
  dest <- tempfile("clone-", tmpdir = o$base)
  res <- run_bash(paste("git clone -q", shQuote(o$origin), shQuote(dest), "&&",
                       "git -C", shQuote(dest), "checkout -q --detach", shQuote(tag)),
                 env = b181_git_env())
  stopifnot(identical(res$status, 0L))
  dest
}

# A commit on main (from the seed repository, which tracks it).
b181_commit_on_main <- function(o, file, text) {
  writeLines(text, file.path(o$seed, file))
  res <- run_bash(paste("git add -A &&", "git commit -q -m change &&",
                       "git push -q", shQuote(o$origin), "main"),
                 env = b181_git_env(), dir = o$seed)
  stopifnot(identical(res$status, 0L))
}

b181_publish_env <- function(dir, extra = character()) {
  runner_temp <- new_tempdir()
  c(b181_git_env(), "TAG=binding-0.3.0", paste0("MINORS=", shQuote(b181_minors)),
    paste0("GITHUB_SHA=$(git -C ", shQuote(dir), " rev-parse HEAD)"),
    paste0("RUNNER_TEMP=", shQuote(runner_temp)), "GH_TOKEN=unused",
    "GITHUB_SERVER_URL=https://example.org", "GITHUB_REPOSITORY=o/r", "GITHUB_RUN_ID=1", extra)
}

# Run a step's `run:` text the way the runner does (bash -e -o pipefail).
b181_run_step <- function(run, dir, env) {
  script <- tempfile("b181-step-", fileext = ".sh")
  writeLines(run, script)
  run_bash(paste("exec bash -e -o pipefail", shQuote(script)), env = env, dir = dir)
}

# The publish job's check step in a fresh checkout of the tag, with the artifacts
# `art` downloaded: the run, plus `rows`, the path of the rows.tsv it writes.
b181_check_step <- function(o, art = b181_artifacts()) {
  dir <- b181_checkout(o)
  dest <- file.path(dir, "artifacts")
  dir.create(dest)
  file.copy(list.files(art, full.names = TRUE), dest, recursive = TRUE)
  res <- b181_run_step(b181_step_run("publish", "Check the tag against main"), dir, b181_publish_env(dir))
  res$rows <- file.path(dir, "rows.tsv")
  res
}

test_that("the publish job's check step passes on a tag that matches main, and writes rows.tsv", {
  skip_unless_linux_with(c("git", "zip", "unzip", "sha256sum"))
  res <- b181_check_step(b181_origin())
  expect_identical(res$status, 0L, info = res$output)
  expect_length(readLines(res$rows), 4L)
})

test_that("the publish job stops, before a release, when main's binding source is not the tag's", {
  skip_unless_linux_with(c("git", "zip", "unzip", "sha256sum"))
  o <- b181_origin()
  b181_commit_on_main(o, file.path("inst", "binding-source.sha256"), fake_sha256("f"))
  res <- b181_check_step(o)
  expect_false(res$status == 0L)
  expect_match(res$output, "main holds", fixed = TRUE)
  expect_false(file.exists(res$rows))
})

test_that("the publish job stops when main's runtime lock differs from the tag's", {
  skip_unless_linux_with(c("git", "zip", "unzip", "sha256sum"))
  for (file in c("linux-x86_64.tsv", "runtime.dcf")) {
    o <- b181_origin()
    b181_commit_on_main(o, file.path("inst", "runtime", file), "a newer lock")
    res <- b181_check_step(o)
    expect_false(res$status == 0L, info = file)
    expect_match(res$output, "runtime lock", fixed = TRUE, info = file)
    expect_false(file.exists(res$rows), info = file)
  }
  # other files changing on main is fine
  o <- b181_origin()
  b181_commit_on_main(o, "NEWS.md", "something")
  res <- b181_check_step(o)
  expect_identical(res$status, 0L, info = res$output)
})

test_that("the publish job stops on bad rows, with the reason in the log", {
  skip_unless_linux_with(c("git", "zip", "unzip", "sha256sum"))
  art <- b181_artifacts()
  unlink(file.path(art, "binding-r4.6"), recursive = TRUE)
  res <- b181_check_step(b181_origin(), art)
  b181_expect_refused(res, "expected one row each for R 4.3 4.4 4.5 4.6")
  expect_match(res$output, "do not check out", fixed = TRUE)
})

test_that("the publish job stops, before a release, on a row merge-rows refuses (URL, members)", {
  skip_unless_linux_with(c("git", "zip", "unzip", "sha256sum"))
  cases <- list(
    url = function(row) sub("\thttps://", "\thttp://", row, fixed = TRUE),
    members = function(row) sub("\tcuplyr.so=[0-9a-f]+,", "\tcuplyr.so=xyz,", row)
  )
  for (case in names(cases)) {
    art <- b181_artifacts()
    f <- file.path(art, "binding-r4.5", "binding.tsv")
    row <- readLines(f)
    bad <- cases[[case]](row)
    expect_false(identical(bad, row), info = case)
    writeLines(bad, f)
    # check-rows alone does not look at the URL; it compares the members with the zip's
    expect_identical(b181_check_rows(art)$status == 0L, case == "url", info = case)
    res <- b181_check_step(b181_origin(), art)
    expect_false(res$status == 0L, info = case)
    if (identical(case, "url")) {
      expect_match(res$output, "merge-rows: error:", fixed = TRUE, info = case)
      expect_match(res$output, "do not merge into main's inst/runtime/binding.tsv", fixed = TRUE, info = case)
    } else {
      expect_match(res$output, "check-rows: binding-r4.5: the row's members", fixed = TRUE, info = case)
    }
  }
})

# A `gh` that records its arguments; `gh pr list` prints $FAKE_GH_PR_LIST and
# `gh pr create` exits with $FAKE_GH_CREATE_STATUS.
b181_fake_gh <- function() {
  shim <- new_tempdir()
  writeLines(c(
    "#!/bin/sh",
    'echo "$@" >> "$FAKE_GH_LOG"',
    'case "$1 $2" in',
    '  "pr list") printf "%s" "${FAKE_GH_PR_LIST:-}" ;;',
    '  "pr create") exit "${FAKE_GH_CREATE_STATUS:-0}" ;;',
    "esac"
  ), file.path(shim, "gh"))
  Sys.chmod(file.path(shim, "gh"), "755")
  shim
}

b181_branch_head <- function(o, branch = "feat/lock-binding-0.3.0") {
  res <- run_bash(paste("git rev-parse --verify -q", shQuote(paste0("refs/heads/", branch))),
                 dir = o$origin, env = b181_git_env())
  if (res$status == 0L) res$stdout else NA_character_
}

b181_branch_file <- function(o, file, branch = "feat/lock-binding-0.3.0") {
  run_bash(paste("git show", shQuote(paste0(branch, ":", file))), dir = o$origin,
          env = b181_git_env())$stdout
}

# Runs the "Open the lockfile pull request" step in a fresh checkout of the tag
# with rows.tsv from four good artifacts.
b181_open_pr <- function(o, gh, log, date, list = "", create_status = 0L) {
  dir <- b181_checkout(o)
  art <- b181_artifacts()
  res <- b181_check_rows(art)
  stopifnot(identical(res$status, 0L))
  file.copy(res$out, file.path(dir, "rows.tsv"))
  b181_run_step(
    b181_step_run("publish", "Open the lockfile pull request"), dir,
    b181_publish_env(dir, c(paste0("PATH=", shQuote(gh), ":$PATH"), paste0("FAKE_GH_LOG=", shQuote(log)),
                            paste0("FAKE_GH_PR_LIST=", shQuote(list)),
                            paste0("FAKE_GH_CREATE_STATUS=", create_status),
                            paste0("GIT_COMMITTER_DATE=", shQuote(date)))))
}

test_that("the lockfile pull request step opens the pull request, and a re-run neither fails nor opens another", {
  skip_unless_linux_with(c("git", "zip", "unzip", "sha256sum"))
  gh <- b181_fake_gh()
  log <- tempfile("b181-ghlog-")
  o <- b181_origin()

  first <- b181_open_pr(o, gh, log, "2026-12-02T10:00:00Z")
  expect_identical(first$status, 0L, info = first$output)
  calls <- readLines(log)
  expect_length(grep("^pr create ", calls), 1L)
  expect_match(grep("^pr create ", calls, value = TRUE), "--head feat/lock-binding-0.3.0", fixed = TRUE)
  head1 <- b181_branch_head(o)
  expect_false(is.na(head1))
  rows <- b181_branch_file(o, "inst/runtime/binding.tsv")
  expect_length(rows, 5L)
  expect_identical(rows[[1L]], b181_header())

  # re-run: the branch exists (another commit time, so the push is not a
  # fast-forward) and its pull request is open
  second <- b181_open_pr(o, gh, log, "2026-12-02T11:00:00Z", list = "7")
  expect_identical(second$status, 0L, info = second$output)
  expect_length(grep("^pr create ", readLines(log)), 1L)
  expect_match(second$output, "open already", fixed = TRUE)
  head2 <- b181_branch_head(o)
  expect_false(identical(head1, head2))
  expect_length(b181_branch_file(o, "inst/runtime/binding.tsv"), 5L)

  # the branch exists, but its pull request was closed: a new one is opened
  third <- b181_open_pr(o, gh, log, "2026-12-02T12:00:00Z", list = "")
  expect_identical(third$status, 0L, info = third$output)
  expect_length(grep("^pr create ", readLines(log)), 2L)
})

test_that("the lockfile pull request step does nothing when main already holds the rows", {
  skip_unless_linux_with(c("git", "zip", "unzip", "sha256sum"))
  gh <- b181_fake_gh()
  log <- tempfile("b181-ghlog-")
  o <- b181_origin()
  first <- b181_open_pr(o, gh, log, "2026-12-02T10:00:00Z")
  expect_identical(first$status, 0L, info = first$output)
  head1 <- b181_branch_head(o)
  # the pull request is merged: main gets the branch
  merged <- run_bash(paste("git fetch -q", shQuote(o$origin), "feat/lock-binding-0.3.0 &&",
                          "git merge -q --ff-only FETCH_HEAD &&", "git push -q", shQuote(o$origin), "main"),
                    dir = o$seed, env = b181_git_env())
  expect_identical(merged$status, 0L, info = merged$stderr)
  before <- length(readLines(log))
  again <- b181_open_pr(o, gh, log, "2026-12-02T13:00:00Z")
  expect_identical(again$status, 0L, info = again$output)
  expect_match(again$output, "already holds these rows", fixed = TRUE)
  expect_length(readLines(log), before)
  expect_identical(b181_branch_head(o), head1)
})

test_that("the lockfile pull request step names the setting when the pull request is refused", {
  skip_unless_linux_with(c("git", "zip", "unzip", "sha256sum"))
  gh <- b181_fake_gh()
  log <- tempfile("b181-ghlog-")
  o <- b181_origin()
  res <- b181_open_pr(o, gh, log, "2026-12-02T10:00:00Z", create_status = 1L)
  expect_false(res$status == 0L)
  expect_match(res$output, "Allow GitHub Actions to create and approve pull requests", fixed = TRUE)
  expect_match(res$output, "feat/lock-binding-0.3.0", fixed = TRUE)
  # the branch is pushed, so it can be opened by hand
  expect_false(is.na(b181_branch_head(o)))
})

# --- check-elf: non-numbered glibc needs and executable stacks -----------------------

test_that("check-elf refuses a GLIBC_ need that is not a number, by name", {
  skip_unless_linux_with(c("cc", "readelf"))
  d <- b181_cudart_dir()
  lib <- tryCatch(p179_cc(file.path(d, "librelr.so"), "librelr.so", code = p179_rmm_map_code(),
                          needed = "libcudart.so.13", libdir = d, extra = "-Wl,-z,pack-relative-relocs"),
                  error = function(e) NULL)
  skip_if(is.null(lib), "this toolchain has no -z pack-relative-relocs")
  skip_if_not(grepl("GLIBC_ABI_DT_RELR", b181_versions(lib), fixed = TRUE),
              "this toolchain does not record GLIBC_ABI_DT_RELR")
  b181_expect_refused(b181_check_elf(lib, d), "GLIBC_ABI_DT_RELR")
  # even where the floor is high: the name cannot be compared with it
  expect_false(b181_check_elf(lib, d, "9.99")$status == 0L)
})

test_that("check-elf refuses an executable stack and accepts a non-executable one", {
  skip_unless_linux_with(c("cc", "readelf"))
  d <- b181_cudart_dir()
  good <- p179_cc(file.path(d, "libnoexec.so"), "libnoexec.so", code = p179_rmm_map_code(),
                  needed = "libcudart.so.13", libdir = d, extra = "-Wl,-z,noexecstack")
  expect_identical(b181_check_elf(good, d)$status, 0L)
  rwe <- p179_cc(file.path(d, "librwe.so"), "librwe.so", code = p179_rmm_map_code(),
                 needed = "libcudart.so.13", libdir = d, extra = "-Wl,-z,execstack")
  stack <- grep("GNU_STACK", system2("readelf", c("-lW", shQuote(rwe)), stdout = TRUE), value = TRUE)
  skip_if_not(any(grepl("RWE", stack)), "this linker does not honour -z execstack")
  b181_expect_refused(b181_check_elf(rwe, d), "executable stack")
})

# --- pack-binding ----------------------------------------------------------------------

test_that("pack-binding ignores ZIPOPT and ZIP in the environment", {
  skip_unless_linux_with(c("zip", "unzip", "sha256sum"))
  d <- withr::local_tempdir()
  # compressible, so that the level shows in the zip
  writeBin(as.raw(rep(c(0x7f, 0x45, 0x4c, 0x46, 0:60), 400L)), file.path(d, "cuplyr.so"))
  writeLines(rep("Package: cuplyr", 50L), file.path(d, "binding.dcf"))
  epoch <- "SOURCE_DATE_EPOCH=1764547200"
  plain <- tempfile(fileext = ".zip")
  opts <- tempfile(fileext = ".zip")
  both <- tempfile(fileext = ".zip")
  expect_identical(run_binding_script("pack-binding", c(plain, d), env = epoch)$status, 0L)
  expect_identical(run_binding_script("pack-binding", c(opts, d), env = c(epoch, "ZIPOPT=-9"))$status, 0L)
  expect_identical(run_binding_script("pack-binding", c(both, d), env = c(epoch, "ZIPOPT='-0 -j'", "ZIP=-9"))$status, 0L)
  expect_identical(sha256_of(opts), sha256_of(plain))
  expect_identical(sha256_of(both), sha256_of(plain))
  # and the level is stated: every entry says "normal" (defN, -6), not "maximum" (defX, -9)
  info <- grep("^-r", system2("unzip", c("-Z", shQuote(plain)), stdout = TRUE), value = TRUE)
  expect_length(info, 3L)
  expect_true(all(grepl(" defN ", info)), info = paste(info, collapse = "\n"))
})

test_that("pack-binding takes a relative output path, and refuses one whose directory is missing", {
  skip_unless_linux_with(c("zip", "unzip", "sha256sum"))
  base <- tempfile("b181-rel-")
  d <- file.path(base, "pack")
  dir.create(file.path(base, "out"), recursive = TRUE)
  dir.create(d)
  writeBin(as.raw(c(0x7f, 0x45, 0x4c, 0x46, 1:200)), file.path(d, "cuplyr.so"))
  writeLines("Package: cuplyr", file.path(d, "binding.dcf"))
  epoch <- "SOURCE_DATE_EPOCH=1764547200"
  abs <- file.path(base, "abs.zip")
  expect_identical(run_binding_script("pack-binding", c(abs, d), env = epoch)$status, 0L)
  pack <- function(out) {
    run_bash(paste("exec bash", shQuote(b181_script("pack-binding")), shQuote(out), "pack"),
            env = epoch, dir = base)
  }
  for (out in c("rel.zip", "out/rel.zip", "./out/../rel2.zip")) {
    res <- pack(out)
    expect_identical(res$status, 0L, info = paste(out, res$stderr))
    expect_true(file.exists(file.path(base, out)), info = out)
    expect_identical(sha256_of(file.path(base, out)), sha256_of(abs), info = out)
  }
  # no .part file is left anywhere
  expect_length(list.files(base, pattern = "[.]part[.]", recursive = TRUE, all.files = TRUE), 0L)
  b181_expect_refused(pack("missing/rel.zip"), "does not exist")
})

# With CDPATH exported, a plain `cd out` goes to the first CDPATH entry holding
# an out/ and prints it, which would send the zip elsewhere (or garble its path).
test_that("pack-binding writes a relative output path where it names, whatever CDPATH holds", {
  skip_unless_linux_with(c("zip", "unzip", "sha256sum"))
  base <- tempfile("b181-cdpath-")
  decoy <- tempfile("b181-decoy-")
  d <- file.path(base, "pack")
  dir.create(file.path(base, "out"), recursive = TRUE)
  dir.create(file.path(decoy, "out"), recursive = TRUE)
  dir.create(d)
  writeBin(as.raw(c(0x7f, 0x45, 0x4c, 0x46, 1:200)), file.path(d, "cuplyr.so"))
  writeLines("Package: cuplyr", file.path(d, "binding.dcf"))
  res <- run_bash(paste("exec bash", shQuote(b181_script("pack-binding")), "out/rel.zip pack"),
                 env = c("SOURCE_DATE_EPOCH=1764547200", paste0("CDPATH=", shQuote(decoy))),
                 dir = base)
  expect_identical(res$status, 0L, info = res$stderr)
  expect_true(file.exists(file.path(base, "out", "rel.zip")))
  expect_length(list.files(decoy, recursive = TRUE, all.files = TRUE), 0L)
  expect_identical(res$stdout, paste("pack-binding: wrote", file.path(base, "out", "rel.zip")))
})

# --- the scripts' own help and syntax ------------------------------------------------

b181_bash_scripts <- function() {
  files <- list.files(file.path(release_source_root(), "tools", "binding"), full.names = TRUE)
  files <- files[!dir.exists(files)]  # not tools/binding/licenses/
  files[vapply(files, function(f) grepl("^#!.*bash", readLines(f, n = 1L, warn = FALSE)), logical(1))]
}

test_that("every binding script parses, and --help prints only its header comment", {
  skip_unless_linux_with("bash")
  for (f in b181_bash_scripts()) {
    expect_identical(run_bash(paste("bash -n", shQuote(f)))$status, 0L, info = basename(f))
  }
  for (name in c("binding-row", "check-elf", "check-rows", "ci-build", "merge-rows", "pack-binding",
                 "stub-libcuda", "runtime-id", "check-provenance")) {
    res <- run_binding_script(name, "--help")
    expect_identical(res$status, 0L, info = name)
    expect_gt(length(res$stdout), 5L)
    expect_match(res$stdout[[1L]], name, fixed = TRUE)
    # no code line: the last line of the help is prose, and none starts like code
    expect_false(any(grepl("^(set -|die\\(\\)|here=|root=|case \")", res$stdout)), info = name)
    expect_false(any(grepl("pipefail", res$stdout, fixed = TRUE)), info = name)
  }
})

test_that("ci-build's pack phase declares every variable it assigns as local", {
  lines <- readLines(b181_script("ci-build"), warn = FALSE)
  start <- grep("^phase_pack\\(\\)", lines)
  expect_length(start, 1L)
  body <- lines[start:length(lines)]
  decl <- grep("^\\s*local ", body, value = TRUE)
  expect_length(decl, 1L)
  words <- strsplit(trimws(sub("^\\s*local ", "", decl)), " +")[[1L]]
  expect_false("imageglibc_max" %in% words)
  for (v in c("image", "glibc_max", "glibcxx_max", "rcpp_sha", "version", "epoch")) {
    expect_true(v %in% words, info = v)
  }
})

test_that("the smoke test shows the stub driver was loaded (or no driver at all was mapped) after the first GPU call", {
  txt <- b181_text(b181_script("smoke-test.R"))
  # the stub's own log, not /proc/self/maps: the CUDA runtime dlcloses a failing driver
  expect_match(txt, "CUPLYR_STUB_LOG", fixed = TRUE)
  expect_match(txt, "was never loaded by the first GPU call", fixed = TRUE)
  expect_match(txt, "libcuda[.]so[.]1", fixed = TRUE)
  expect_match(txt, "a libcuda.so.1 is mapped, but none was offered", fixed = TRUE)
  expect_false(grepl("is not mapped after has_gpu()", txt, fixed = TRUE))
  # with no driver offered, a stub log means the stub was reached (and maybe closed again)
  expect_match(txt, "if (file.exists(args[[5L]]))", fixed = TRUE)
  expect_match(txt, "the stub driver was reached, but none was offered", fixed = TRUE)
  # both children get the log variable, so the stub would write it in either
  expect_match(txt, "paste0(\"CUPLYR_STUB_LOG=\", shQuote(stub_log))", fixed = TRUE)
})

test_that("the stub driver logs its load, its unload and its calls to CUPLYR_STUB_LOG, and only then", {
  skip_unless_linux_with(c("cc", "nm"))
  d <- withr::local_tempdir()
  writeLines(c("extern int cuMemAlloc_v2(void *, unsigned long);",
               "int use(void) { return cuMemAlloc_v2(0, 0); }"), file.path(d, "user.c"))
  expect_identical(run_bash(paste("cc -shared -fPIC -o", shQuote(file.path(d, "libuser.so")),
                                 shQuote(file.path(d, "user.c"))))$status, 0L)
  res <- run_binding_script("stub-libcuda", c(file.path(d, "stub"), file.path(d, "libuser.so")))
  expect_identical(res$status, 0L, info = res$stderr)
  # a driver client: dlopen the library by its SONAME through the search path, ask for
  # a symbol the way the CUDA runtime does, call another, and dlclose it
  writeLines(c(
    "#include <dlfcn.h>",
    "#include <stdio.h>",
    "int main(void) {",
    "  void *h = dlopen(\"libcuda.so.1\", RTLD_NOW);",
    "  if (!h) { puts(dlerror()); return 2; }",
    "  int (*lookup)(const char *, void **, int, unsigned long long) = dlsym(h, \"cuGetProcAddress\");",
    "  int (*init)(unsigned) = dlsym(h, \"cuInit\");",
    "  void *fn = 0;",
    "  int a = lookup(\"cuMemAlloc\", &fn, 12000, 0);",
    "  int b = init(0);",
    "  printf(\"%d %d\\n\", a, b);",
    "  return dlclose(h);",
    "}"), file.path(d, "client.c"))
  expect_identical(run_bash(paste("cc -o", shQuote(file.path(d, "client")), shQuote(file.path(d, "client.c")),
                                 "-ldl"))$status, 0L)
  log <- file.path(d, "stub.log")
  run <- function(env) {
    run_bash(shQuote(file.path(d, "client")), env = c(paste0("LD_LIBRARY_PATH=", shQuote(file.path(d, "stub"))), env))
  }
  # no log requested: the stub works and writes nothing
  res <- run(character())
  expect_identical(res$status, 0L, info = res$stderr)
  expect_identical(res$stdout, "34 34")
  expect_false(file.exists(log))
  # a log requested: loaded, the calls with the symbol asked for, unloaded
  res <- run(paste0("CUPLYR_STUB_LOG=", shQuote(log)))
  expect_identical(res$status, 0L, info = res$stderr)
  expect_identical(res$stdout, "34 34")
  expect_identical(readLines(log), c("loaded", "cuGetProcAddress cuMemAlloc", "cuInit", "unloaded"))
  # the log is appended to, not truncated (a second client run adds its lines)
  run(paste0("CUPLYR_STUB_LOG=", shQuote(log)))
  expect_length(readLines(log), 8L)
})

# --- the workflow's text ---------------------------------------------------------------

test_that("the pull_request trigger also watches the R code the smoke test exercises", {
  paths <- unlist(b181_workflow()$on$pull_request$paths)
  for (p in c("R/runtime.R", "R/binding.R", "R/gpu.R", "R/zzz.R", "DESCRIPTION",
              ".github/workflows/binding.yaml", "tools/binding/**", "inst/binding/**", "inst/runtime/**")) {
    expect_true(p %in% paths, info = p)
  }
})

test_that("publish-dry-run runs the publish checks on every pull request, with no write permission", {
  wf <- b181_workflow()
  dry <- wf$jobs[["publish-dry-run"]]
  expect_false(is.null(dry))
  expect_true("build" %in% unlist(dry$needs))
  expect_match(dry[["if"]], "pull_request", fixed = TRUE)
  expect_identical(dry$`runs-on`, "ubuntu-latest")
  expect_null(dry$container)
  expect_null(dry$permissions)
  expect_false(any(unlist(wf$permissions) == "write"))
  runs <- b181_job_runs("publish-dry-run")
  expect_match(runs, "tools/binding/check-rows", fixed = TRUE)
  expect_match(runs, "tools/binding/merge-rows", fixed = TRUE)
  expect_match(runs, "--minors \"$MINORS\"", fixed = TRUE)
  # the rows are checked against the checked-out source record, not against main
  expect_match(runs, "inst/binding-source.sha256", fixed = TRUE)
  expect_false(grepl("origin/main", runs, fixed = TRUE))
  # on a copy of the lock
  expect_match(runs, "cp inst/runtime/binding.tsv", fixed = TRUE)
  # nothing that writes
  expect_false(grepl("gh release|gh pr|git push|git commit|secrets\\.", runs))
  expect_false(any(grepl("secrets\\.", unlist(dry$env))))
  # MINORS is the matrix's minors
  minors <- sub("^([0-9]+\\.[0-9]+)\\..*$", "\\1", unlist(wf$jobs$build$strategy$matrix$r))
  expect_identical(strsplit(wf$env$MINORS, " ")[[1L]], minors)
})

test_that("the publish job releases only after the checks against main's lock, as a draft that is not 'latest'", {
  runs <- b181_job_runs("publish")
  expect_match(runs, "git diff --quiet \"$GITHUB_SHA\" origin/main -- inst/runtime/linux-x86_64.tsv inst/runtime/runtime.dcf",
               fixed = TRUE)
  expect_match(runs, "tools/binding/check-rows", fixed = TRUE)
  expect_match(runs, "gh release create[^\n]*--latest=false")
  # the checks come before the release
  expect_lt(regexpr("check-rows", runs, fixed = TRUE)[[1L]], regexpr("gh release create", runs, fixed = TRUE)[[1L]])
  expect_lt(regexpr("git diff --quiet \"$GITHUB_SHA\"", runs, fixed = TRUE)[[1L]],
            regexpr("gh release create", runs, fixed = TRUE)[[1L]])
  # merge-rows checks every field of the rows against main's lock in the check step
  check <- b181_step_run("publish", "Check the tag against main")
  expect_match(check, "git show origin/main:inst/runtime/binding.tsv", fixed = TRUE)
  expect_match(check, "tools/binding/merge-rows", fixed = TRUE)
  # a re-run
  expect_match(runs, "git push --force-with-lease origin", fixed = TRUE)
  expect_false(grepl("git push origin", runs, fixed = TRUE))
  expect_match(runs, "gh pr list --head", fixed = TRUE)
  expect_match(runs, "git diff --quiet -- inst/runtime/binding.tsv", fixed = TRUE)
  expect_match(runs, "feat/lock-$TAG", fixed = TRUE)
  expect_false(grepl("binding-lock", runs, fixed = TRUE))
})

test_that("the release notes carry no instruction to maintainers, and the R range comes from MINORS", {
  run <- b181_step_run("publish", "Create the draft release")
  expect_false(grepl("publish it after", run, ignore.case = TRUE))
  expect_false(grepl("#185", run, fixed = TRUE))
  expect_false(grepl("R 4.3 to 4.6", run, fixed = TRUE))
  expect_match(run, "${MINORS%% *}", fixed = TRUE)
  expect_match(run, "${MINORS##* }", fixed = TRUE)
})

test_that("the R RPMs are checked against recorded hashes before they are installed", {
  wf <- b181_workflow()
  runs <- b181_job_runs("build")
  expect_match(runs, "tools/binding/r-rpms.sha256", fixed = TRUE)
  expect_match(runs, "sha256sum --check", fixed = TRUE)
  expect_false(grepl("dnf install -y \"https", runs, fixed = TRUE))
  expect_lt(regexpr("sha256sum --check", runs, fixed = TRUE)[[1L]],
            regexpr("dnf install -y \"/tmp/$rpm\"", runs, fixed = TRUE)[[1L]])
  sums <- readLines(file.path(release_source_root(), "tools", "binding", "r-rpms.sha256"), warn = FALSE)
  r <- unlist(wf$jobs$build$strategy$matrix$r)
  expect_identical(sums, sprintf("%s  R-%s-1-1.x86_64.rpm", substr(sums, 1L, 64L), r))
  expect_true(all(grepl("^[0-9a-f]{64}  ", sums)))
  expect_false(anyDuplicated(substr(sums, 1L, 64L)) > 0L)
})

test_that("the binding's provenance records the Rcpp file's hash", {
  txt <- b181_text(b181_script("ci-build"))
  expect_match(txt, "Rcpp-SHA256", fixed = TRUE)
  # a missing list stops with a message, not silently under set -e
  expect_match(txt, "[ -f \"$RPKGS/SHA256SUMS\" ] || die", fixed = TRUE)
  expect_lt(regexpr("[ -f \"$RPKGS/SHA256SUMS\" ]", txt, fixed = TRUE)[[1L]],
            regexpr("rcpp_sha=\"$(sed", txt, fixed = TRUE)[[1L]])
  expect_match(b181_text(b181_script("install-r-packages.R")), "SHA256SUMS", fixed = TRUE)
  expect_match(b181_job_runs("build"), "install-r-packages.R \"$P3M_DATE\" \"$OUT/rpkgs\"", fixed = TRUE)
})

# --- RELEASING.md ----------------------------------------------------------------------

b181_releasing <- function() b181_text(file.path(release_source_root(), ".github", "RELEASING.md"))

test_that("RELEASING.md says the lockfile pull request merges through the GPU gate, and keeps internal names out", {
  txt <- b181_releasing()
  expect_match(txt, "gpu-gate", fixed = TRUE)
  expect_match(txt, "GPU merge gate", fixed = TRUE)
  expect_match(txt, "github-actions[bot]", fixed = TRUE)
  expect_false(grepl("the merge gate\nneeds them|merge gate needs", txt))
  for (internal in c("merge-queue", "scratchpad", ".commit.txt", ".protected", "orchestrator")) {
    expect_false(grepl(internal, txt, fixed = TRUE), info = internal)
  }
})

test_that("RELEASING.md runs the GPU release check with tools/runtime-check, and gives no suite command", {
  txt <- b181_releasing()
  expect_match(txt, "Do not publish the draft until the GPU release check for the\\s+downloaded runtime \\(#185\\) has passed on it")
  expect_false(grepl("Run the GPU release check (#185)", txt, fixed = TRUE))
  # #185: the release check exists now, and step 5 gives its command on the
  # draft release, with the upgrade from the previous release
  expect_false(grepl("until it exists", txt, fixed = TRUE))
  expect_match(txt, "tools/runtime-check --release binding-0.3.0", fixed = TRUE)
  expect_match(txt, "--previous-ref", fixed = TRUE)
  # no command sequence for a GPU check by hand: the suite is written for the
  # development build, and tools/runtime-check is the one way to run it against
  # a downloaded binding
  for (piece in c("testthat::test_local", "test_local(", "devtools::test", "test_dir(", "tools/test",
                  "run-tests.R", "check by hand", "CUPLYR_BACKEND_MIRROR=", "export CUPLYR_BINDING",
                  "Rscript", "gh release download", "git switch")) {
    expect_false(grepl(piece, txt, fixed = TRUE), info = piece)
  }
  # the replaced /proc/self/maps description of the smoke test is gone
  expect_false(grepl("the `libcuda.so.1` the process\\s+mapped", txt))
  expect_match(txt, "the stand-in writes no log", fixed = TRUE)
  # the publish job's merge-rows check is described
  expect_match(txt, "merge\\s+into a copy of `main`'s `inst/runtime/binding.tsv`")
})

test_that("RELEASING.md says a test-tag run is never published, and how to clean one up", {
  txt <- b181_releasing()
  expect_match(txt, "A test-tag run is never\\s+published")
  for (cmd in c("gh release delete binding-test-1 --cleanup-tag --yes",
                "gh pr close feat/lock-binding-test-1 --delete-branch",
                "git tag -d binding-test-1",
                "git push origin --delete feat/lock-binding-test-1")) {
    expect_match(txt, cmd, fixed = TRUE, info = cmd)
  }
  # no publishing command names the test tag
  expect_false(grepl("gh release edit binding-test", txt, fixed = TRUE))
})

test_that("RELEASING.md covers the latest flag, the branch name, tagging origin/main, re-runs and the setting", {
  txt <- b181_releasing()
  expect_match(txt, "gh release edit binding-0.3.0 --draft=false --latest=false", fixed = TRUE)
  expect_match(txt, "git fetch origin main", fixed = TRUE)
  expect_match(txt, "git tag binding-0.3.0 origin/main", fixed = TRUE)
  expect_match(txt, "git tag binding-test-1 origin/main", fixed = TRUE)
  expect_false(grepl("git tag binding-test-1 main", txt, fixed = TRUE))
  expect_match(txt, "feat/lock-binding-0.3.0", fixed = TRUE)
  expect_false(grepl("binding-lock", txt, fixed = TRUE))
  expect_match(txt, "### Re-running", fixed = TRUE)
  expect_match(txt, "--force-with-lease", fixed = TRUE)
  expect_match(txt, "also lets workflows approve pull requests", fixed = TRUE)
  expect_match(txt, "no setting is needed for that", fixed = TRUE)
})

# The stale-rows check of step 6, run for real: the fenced block that prints
# "rows current".
b181_stale_snippet <- function() {
  lines <- readLines(file.path(release_source_root(), ".github", "RELEASING.md"), warn = FALSE)
  fences <- grep("^\\s*```", lines)
  at <- grep("rows current", lines, fixed = TRUE)
  expect_length(at, 1L)
  open <- max(fences[fences < at])
  close <- min(fences[fences > at])
  sub("^   ", "", lines[(open + 1L):(close - 1L)])
}

test_that("the stale-rows check in RELEASING.md tells current rows from stale ones", {
  skip_unless_linux_with(c("git", "zip", "unzip", "sha256sum"))
  snippet <- b181_stale_snippet()
  script <- tempfile(fileext = ".sh")
  writeLines(snippet, script)
  run_in <- function(o) {
    clone <- b181_checkout(o)
    res <- run_bash(paste("bash", shQuote(script)), dir = clone, env = b181_git_env())
    res$output
  }
  # a lockfile branch made the way the publish job makes it
  make_branch <- function(o) {
    clone <- b181_checkout(o)
    art <- b181_artifacts()
    rows <- b181_check_rows(art)
    file.copy(rows$out, file.path(clone, "rows.tsv"))
    res <- run_bash(paste(
      "git checkout -q -b feat/lock-binding-0.3.0 origin/main &&",
      "bash tools/binding/merge-rows inst/runtime/binding.tsv rows.tsv >/dev/null &&",
      "git add inst/runtime/binding.tsv && git commit -q -m rows &&",
      "git push -q origin feat/lock-binding-0.3.0"), dir = clone, env = b181_git_env())
    stopifnot(identical(res$status, 0L))
  }

  o <- b181_origin()
  make_branch(o)
  out <- run_in(o)
  expect_match(out, "rows current", fixed = TRUE)
  expect_match(out, "runtime lock unchanged", fixed = TRUE)

  b181_commit_on_main(o, file.path("inst", "binding-source.sha256"), fake_sha256("e"))
  out <- run_in(o)
  expect_match(out, "STALE", fixed = TRUE)
  expect_match(out, "runtime lock unchanged", fixed = TRUE)

  o <- b181_origin()
  make_branch(o)
  b181_commit_on_main(o, file.path("inst", "runtime", "runtime.dcf"), "Minimum-glibc: 2.31")
  out <- run_in(o)
  expect_match(out, "rows current", fixed = TRUE)
  expect_match(out, "LOCK CHANGED", fixed = TRUE)
})
