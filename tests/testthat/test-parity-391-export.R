# #391: the tools/ scripts in a copy of the sources that is not a git repository.
#
# tools/runtime-check tests a release candidate in a `git archive` export, with
# GIT_CEILING_DIRECTORIES keeping git from finding a checkout around it. There
# tools/lib.sh must load (the tests that source it, or run tools/gpu-run under
# the lock runtime-check already holds, need it), while the machine's GPU lock
# keeps protecting the device:
# - a checkout (a `.git` directory or file at the tree's root) behaves as
#   before, and a git that fails there still stops lib.sh;
# - an export takes no lock of its own: tools/gpu-run runs a command only under
#   a lock some caller already holds, and refuses otherwise;
# - the tools whose state lives in the main checkout or on GitHub refuse to run
#   in an export, and nothing writes outside it.
#
# Every script runs from a temporary copy, with stubs for gh, pixi, R, Rscript
# and flock that only log their call, and a git that refuses anything but
# rev-parse. The real lock directory and scratchpad/ are never touched.

p391_skip <- function() {
  s315_skip()
  skip_if(.Platform$OS.type != "unix", "bash tools")
}

# A temporary directory holding a copy of tools/ in tree/ (no .git anywhere),
# a bin/ of logging stubs, and a decoy directory the inherited CUPLYR_* paths
# point at.
p391_export <- function(frame = parent.frame()) {
  base <- normalizePath(withr::local_tempdir("cuplyr391-", .local_envir = frame))
  tree <- file.path(base, "parent", "tree")
  dir.create(tree, recursive = TRUE)
  stopifnot(file.copy(file.path(s315_root(), "tools"), tree, recursive = TRUE, copy.mode = TRUE))
  stopifnot(file.copy(file.path(s315_root(), "DESCRIPTION"), tree))
  # a stray build or env pin of the worktree copied along would change what lib.sh does
  unlink(file.path(tree, ".cuplyr-env"))
  decoy <- file.path(base, "decoy")
  dir.create(file.path(decoy, "scratchpad", "parity"), recursive = TRUE)
  log <- file.path(base, "calls.log")
  bin <- file.path(base, "bin")
  real_git <- Sys.which("git")
  for (b in c("gh", "pixi", "R", "Rscript", "flock")) {
    s315_exec(base, file.path("bin", b), c(
      "#!/usr/bin/env bash",
      sprintf('printf "%s %%s\\n" "$*" >> %s', b, shQuote(log)),
      "exit 1"))
  }
  s315_exec(base, "bin/git", c(
    "#!/usr/bin/env bash",
    sprintf('printf "git %%s\\n" "$*" >> %s', shQuote(log)),
    'for a in "$@"; do',
    '  case "$a" in -C) skip=1; continue ;; esac',
    '  if [[ -n "${skip:-}" ]]; then skip=; continue; fi',
    sprintf('  [[ "$a" == rev-parse ]] && exec %s "$@"', shQuote(real_git)),
    "  break",
    "done",
    "exit 1"))
  list(base = base, parent = dirname(tree), tree = tree, decoy = decoy, log = log, bin = bin)
}

# Everything under the temporary directory except the stubs' log, with sizes.
p391_snapshot <- function(ex) {
  f <- list.files(ex$base, recursive = TRUE, all.files = TRUE, include.dirs = TRUE,
                  no.. = TRUE)
  f <- sort(setdiff(f, "calls.log"))
  paste(f, file.size(file.path(ex$base, f)))
}

p391_calls <- function(ex) {
  if (!file.exists(ex$log)) return(character())
  readLines(ex$log, warn = FALSE)
}

# Run `bash <args>` from the export's root with the stubs first on PATH, no lock
# held, no environment active, and the inherited CUPLYR_* paths at the decoy.
p391_bash <- function(ex, args, env = character(), wd = ex$tree) {
  vars <- c(
    PATH = paste(ex$bin, Sys.getenv("PATH"), sep = .Platform$path.sep),
    GIT_CEILING_DIRECTORIES = ex$base,
    GIT_DIR = NA, GIT_WORK_TREE = NA, GIT_COMMON_DIR = NA,
    CUPLYR_GPU_LOCK_HELD = NA, CUPLYR_ENV_ACTIVE = NA,
    PIXI_PROJECT_MANIFEST = NA, PIXI_ENVIRONMENT_NAME = NA,
    CUPLYR_PIXI_MANIFEST = NA, CUPLYR_PIXI_ENV = NA,
    CUPLYR_CHECK_NO_BINDING = NA, CUPLYR_DISABLE_GPU = NA,
    CUPLYR_MAIN = ex$decoy,
    CUPLYR_LOCK_DIR = file.path(ex$decoy, "locks"),
    CUPLYR_PARITY_DIR = file.path(ex$decoy, "scratchpad", "parity"),
    CUPLYR_WT_PARENT = file.path(ex$decoy, "wt"),
    CUPLYR_PERF_BASELINE = NA
  )
  vars[names(env)] <- env
  out <- withr::with_dir(wd, withr::with_envvar(vars, suppressWarnings(
    system2("bash", args, stdout = TRUE, stderr = TRUE, timeout = 60))))
  list(status = as.integer(attr(out, "status") %||% 0L), output = as.character(out))
}

p391_info <- function(r, ex = NULL) {
  paste(c(r$output, if (!is.null(ex)) c("-- calls --", p391_calls(ex))), collapse = "\n")
}

# The value of each variable after sourcing lib.sh, as NAME=value or NAME<unset>.
p391_source_lib <- function(ex, vars, env = character(), lib = file.path(ex$tree, "tools", "lib.sh")) {
  show <- paste(sprintf('if [[ -v %1$s ]]; then printf "%1$s=%%s\\n" "$%1$s"; else printf "%1$s<unset>\\n"; fi',
                        vars), collapse = "; ")
  p391_bash(ex, c("-c", shQuote(paste0('source "$1"; ', show)), "p391", shQuote(lib)), env = env)
}

p391_vars <- c("CUPLYR_MAIN", "CUPLYR_LOCK_DIR", "CUPLYR_PARITY_DIR", "CUPLYR_WT_PARENT")

# ---- an export ---------------------------------------------------------------

test_that("#391: tools/lib.sh loads in a copy of the sources that is not a git repository", {
  p391_skip()
  ex <- p391_export()
  before <- p391_snapshot(ex)
  r <- p391_source_lib(ex, c("CUPLYR_WT_ROOT", "CUPLYR_DISABLE_GPU", "CUPLYR_BINDING", "CUPLYR_TRUNK"),
                       env = c(CUPLYR_DISABLE_GPU = "true"))
  info <- p391_info(r, ex)
  expect_identical(r$status, 0L, info = info)
  expect_false(any(grepl("not a git repository", r$output, fixed = TRUE)), info = info)
  expect_true(paste0("CUPLYR_WT_ROOT=", ex$tree) %in% r$output, info = info)
  # the switch is cleared and the binding named, as in a checkout (#315)
  expect_true("CUPLYR_DISABLE_GPU<unset>" %in% r$output, info = info)
  expect_true(paste0("CUPLYR_BINDING=", file.path(ex$tree, "inst", "binding", "cuplyr.so")) %in% r$output,
              info = info)
  expect_true("CUPLYR_TRUNK=main" %in% r$output, info = info)
  # nothing was created: no lock directory beside or inside the copy, nothing in the decoy
  expect_identical(p391_snapshot(ex), before)
  # git is not asked about an export at all
  expect_false(any(grepl("^(git|pixi|gh|R|Rscript|flock) ", p391_calls(ex))), info = info)
})

test_that("#391: an export inside some other git repository never borrows its lock directory", {
  # no GIT_CEILING_DIRECTORIES: git would find the outer repository
  p391_skip()
  ex <- p391_export()
  outer <- file.path(ex$base, "outer")
  dir.create(file.path(outer, "sub"), recursive = TRUE)
  s315_git_init(outer)
  stopifnot(file.copy(ex$tree, file.path(outer, "sub"), recursive = TRUE, copy.mode = TRUE))
  lib <- file.path(outer, "sub", "tree", "tools", "lib.sh")
  r <- p391_source_lib(ex, c("CUPLYR_CHECKOUT", p391_vars), lib = lib, env = c(GIT_CEILING_DIRECTORIES = NA))
  info <- p391_info(r, ex)
  expect_identical(r$status, 0L, info = info)
  expect_identical(r$output, c("CUPLYR_CHECKOUT=0", paste0(p391_vars, "<unset>")), info = info)
  expect_false(dir.exists(file.path(outer, ".git", "cuplyr-locks")))
  expect_false(any(grepl("^git ", p391_calls(ex))), info = info)
})

test_that("#391: under a held lock with no environment active, an export with no pixi manifest refuses", {
  # pixi.toml is tracked, so an export has one at its root: it must not be
  # taken as the default (pixi would build a whole environment in the export)
  p391_skip()
  ex <- p391_export()
  writeLines("[workspace]", file.path(ex$tree, "pixi.toml"))
  marker <- file.path(ex$base, "ran")
  before <- p391_snapshot(ex)
  r <- p391_bash(ex, c(shQuote(file.path(ex$tree, "tools", "gpu-run")), "--label", "p391", "--",
                       "touch", shQuote(marker)),
                 env = c(CUPLYR_GPU_LOCK_HELD = "1"))
  info <- p391_info(r, ex)
  expect_false(identical(r$status, 0L), info = info)
  expect_true(any(grepl("no pixi manifest", r$output, fixed = TRUE)), info = info)
  expect_false(file.exists(marker))
  expect_identical(p391_snapshot(ex), before)
  expect_false(any(grepl("^(pixi|flock|R|Rscript) ", p391_calls(ex))), info = info)
})

test_that("#391: in an export the main checkout's paths are unset, whatever the caller inherited", {
  p391_skip()
  ex <- p391_export()
  vars <- c("CUPLYR_MAIN", "CUPLYR_LOCK_DIR", "CUPLYR_PARITY_DIR", "CUPLYR_WT_PARENT")
  r <- p391_source_lib(ex, vars)
  info <- p391_info(r, ex)
  expect_identical(r$status, 0L, info = info)
  expect_identical(r$output, paste0(vars, "<unset>"), info = info)
})

test_that("#391: lib.sh sourced twice in an export keeps tools/check --no-gpu's switch", {
  p391_skip()
  ex <- p391_export()
  lib <- file.path(ex$tree, "tools", "lib.sh")
  read <- function(env) {
    p391_bash(ex, c("-c", shQuote('source "$1"; source "$1"; printf "%s" "${CUPLYR_DISABLE_GPU-<unset>}"'),
                    "p391", shQuote(lib)), env = env)
  }
  kept <- read(c(CUPLYR_DISABLE_GPU = "true", CUPLYR_CHECK_NO_BINDING = "1"))
  expect_identical(kept$status, 0L, info = p391_info(kept))
  expect_identical(kept$output, "true", info = p391_info(kept))
  cleared <- read(c(CUPLYR_DISABLE_GPU = "true"))
  expect_identical(cleared$status, 0L, info = p391_info(cleared))
  expect_identical(cleared$output, "<unset>", info = p391_info(cleared))
})

test_that("#391: tools/gpu-run in an export runs the command under a lock a caller already holds", {
  # tools/runtime-check runs its steps inside one hold of the real lock: a nested
  # gpu-run in the exported tree passes through and must not wait for that hold.
  p391_skip()
  ex <- p391_export()
  before <- p391_snapshot(ex)
  gpu_run <- file.path(ex$tree, "tools", "gpu-run")
  r <- p391_bash(ex, c(shQuote(gpu_run), "--label", "p391", "--", "bash", "-c",
                       shQuote('printf "ran DISABLE=%s\\n" "${CUPLYR_DISABLE_GPU-<unset>}"; exit 3')),
                 env = c(CUPLYR_GPU_LOCK_HELD = "1", CUPLYR_ENV_ACTIVE = "1",
                         CUPLYR_DISABLE_GPU = "true", CUPLYR_CHECK_NO_BINDING = "1"))
  info <- p391_info(r, ex)
  expect_identical(r$status, 3L, info = info)
  expect_identical(r$output, "ran DISABLE=true", info = info)
  expect_identical(p391_snapshot(ex), before)
  expect_false(any(grepl("^(pixi|flock) ", p391_calls(ex))), info = info)
})

test_that("#391: tools/gpu-run in an export refuses when no lock is held, before pixi or the command", {
  p391_skip()
  ex <- p391_export()
  before <- p391_snapshot(ex)
  marker <- file.path(ex$base, "ran")
  gpu_run <- file.path(ex$tree, "tools", "gpu-run")
  for (active in c(NA, "1")) {
    r <- p391_bash(ex, c(shQuote(gpu_run), "--label", "p391", "--", "touch", shQuote(marker)),
                   env = c(CUPLYR_ENV_ACTIVE = active))
    info <- p391_info(r, ex)
    expect_false(identical(r$status, 0L), info = info)
    expect_true(any(grepl("git checkout", r$output, fixed = TRUE)), info = info)
    expect_false(file.exists(marker))
  }
  expect_identical(p391_snapshot(ex), before)
  expect_false(any(grepl("^(pixi|flock|R|Rscript) ", p391_calls(ex))), info = p391_info(r, ex))
})

test_that("#391: a GPU tool in an export refuses through gpu-run when no lock is held", {
  p391_skip()
  ex <- p391_export()
  before <- p391_snapshot(ex)
  r <- p391_bash(ex, c(shQuote(file.path(ex$tree, "tools", "r")), shQuote("1 + 1")),
                 env = c(CUPLYR_ENV_ACTIVE = "1"))
  info <- p391_info(r, ex)
  expect_false(identical(r$status, 0L), info = info)
  expect_true(any(grepl("git checkout", r$output, fixed = TRUE)), info = info)
  expect_identical(p391_snapshot(ex), before)
  expect_false(any(grepl("^(pixi|flock|R|Rscript) ", p391_calls(ex))), info = info)
})

test_that("#391: the tools that keep state in the main checkout or on GitHub refuse to run in an export", {
  p391_skip()
  ex <- p391_export()
  out <- file.path(ex$base, "out")
  cases <- list(
    `merge-queue` = c("--no-merge", "demo"),
    `merge-gate` = out,
    `wt-new` = "demo",
    `parity-init` = character(),
    `perf-ratchet` = c("--observations", file.path(ex$base, "obs.tsv"), "--summary",
                       file.path(ex$base, "summary.txt"), "--out", out),
    `perf-baseline-set` = "a=1",
    board = "list",
    fuzz = c("--seeds", "1"),
    perf = character(),
    `runtime-check` = c("--out", out, "--lock", file.path(ex$base, "lock")),
    `site-publish` = "--no-push"
  )
  before <- p391_snapshot(ex)
  for (tool in names(cases)) {
    for (active in c(NA, "1")) {
      unlink(ex$log)
      r <- p391_bash(ex, c(shQuote(file.path(ex$tree, "tools", tool)), shQuote(cases[[tool]])),
                     env = c(CUPLYR_ENV_ACTIVE = active))
      info <- paste0("tools/", tool, " (CUPLYR_ENV_ACTIVE=", active, ")\n", p391_info(r, ex))
      expect_false(identical(r$status, 0L), info = info)
      expect_true(any(grepl(paste0("tools/", tool), r$output, fixed = TRUE)) &&
                    any(grepl("git checkout", r$output, fixed = TRUE)), info = info)
      # it stopped before using git, GitHub, pixi, R or a lock
      expect_identical(grep("^git (-C \\S+ )?rev-parse ", p391_calls(ex), invert = TRUE, value = TRUE),
                       character(),
                       info = info)
      expect_identical(p391_snapshot(ex), before, info = info)
    }
  }
})

# ---- a checkout ----------------------------------------------------------------

# A git repository of its own holding a copy of tools/, and a worktree of it.
p391_checkout <- function(frame = parent.frame()) {
  ex <- p391_export(frame)
  main <- file.path(ex$base, "main")
  dir.create(main)
  stopifnot(file.copy(file.path(ex$tree, "tools"), main, recursive = TRUE, copy.mode = TRUE))
  s315_git_init(main)
  s315_commit(main, "tools")
  wt <- file.path(ex$base, "wt", "feature")
  s315_git(main, "worktree", "add", "-q", "-b", "feat/x", shQuote(wt))
  c(ex, list(main = normalizePath(main), wt = normalizePath(wt)))
}

test_that("#391: in a checkout and its worktree, lib.sh finds the main checkout and its lock as before", {
  p391_skip()
  co <- p391_checkout()
  expect_main <- function(r, where) {
    info <- paste0(where, "\n", p391_info(r))
    expect_identical(r$status, 0L, info = info)
    expect_identical(r$output, c(
      paste0("CUPLYR_MAIN=", co$main),
      paste0("CUPLYR_LOCK_DIR=", file.path(co$main, ".git", "cuplyr-locks")),
      paste0("CUPLYR_PARITY_DIR=", file.path(co$main, "scratchpad", "parity")),
      paste0("CUPLYR_WT_PARENT=", file.path(dirname(co$main), "cuplr-wt"))
    ), info = info)
  }
  r_main <- p391_source_lib(co, p391_vars, lib = file.path(co$main, "tools", "lib.sh"))
  expect_main(r_main, "main checkout")
  r_wt <- p391_source_lib(co, p391_vars, lib = file.path(co$wt, "tools", "lib.sh"))
  expect_main(r_wt, "worktree")
  expect_true(dir.exists(file.path(co$main, ".git", "cuplyr-locks")))
  expect_false(file.exists(file.path(co$wt, "cuplyr-locks")))
})

test_that("#391: in a checkout without a lock held, tools/gpu-run takes the main checkout's lock", {
  p391_skip()
  co <- p391_checkout()
  # flock and pixi are logging stubs that fail: reaching flock on the checkout's
  # lock is enough, and the command must not run without it
  marker <- file.path(co$base, "ran")
  r <- p391_bash(co, c(shQuote(file.path(co$wt, "tools", "gpu-run")), "--label", "p391", "--",
                       "touch", shQuote(marker)),
                 env = c(CUPLYR_ENV_ACTIVE = "1"), wd = co$wt)
  info <- p391_info(r, co)
  expect_false(identical(r$status, 0L), info = info)
  expect_true(any(grepl("^flock ", p391_calls(co))), info = info)
  expect_false(file.exists(marker))
  expect_false(any(grepl("git checkout", r$output, fixed = TRUE)), info = info)
})

test_that("#391: a checkout git can't read still stops lib.sh, with no lock made elsewhere", {
  p391_skip()
  check_stops <- function(co, root, why) {
    before <- p391_snapshot(co)
    r <- p391_source_lib(co, p391_vars, lib = file.path(root, "tools", "lib.sh"))
    info <- paste0(why, "\n", p391_info(r, co))
    expect_false(identical(r$status, 0L), info = info)
    expect_false(any(grepl("cuplyr-locks", r$output, fixed = TRUE)), info = info)
    after <- p391_snapshot(co)
    expect_identical(after[!grepl("^main/\\.git/", after)], before[!grepl("^main/\\.git/", before)],
                     info = info)
    expect_false(any(grepl("cuplyr-locks", setdiff(after, before), fixed = TRUE)), info = info)
  }

  # a worktree whose main checkout is gone: its .git file names a missing directory
  co <- p391_checkout()
  unlink(file.path(co$main, ".git", "worktrees"), recursive = TRUE)
  check_stops(co, co$wt, "worktree whose main checkout is gone")

  # a broken repository: an empty .git directory
  co <- p391_checkout()
  broken <- file.path(co$base, "broken")
  dir.create(file.path(broken, ".git"), recursive = TRUE)
  stopifnot(file.copy(file.path(co$tree, "tools"), broken, recursive = TRUE, copy.mode = TRUE))
  check_stops(co, broken, "empty .git directory")

  # a dangling .git link
  co <- p391_checkout()
  dangling <- file.path(co$base, "dangling")
  dir.create(dangling)
  stopifnot(file.copy(file.path(co$tree, "tools"), dangling, recursive = TRUE, copy.mode = TRUE))
  file.symlink(file.path(co$base, "gone"), file.path(dangling, ".git"))
  check_stops(co, dangling, "dangling .git link")

  # a git that can't run at all
  co <- p391_checkout()
  s315_exec(co$base, "bin/git", c("#!/usr/bin/env bash", "echo 'git: cannot run' >&2", "exit 1"))
  check_stops(co, co$wt, "git that can't run")
})
