# #315, the parts the acceptance files don't pin (round 2): the queue's reading
# of main's known-failure list, a failed record write, the commit stored beside
# the suite record and the reclassification against it, perf ids retired with a
# renamed or removed benchmark (tools/perf-gate.R, tools/perf, the ratchet),
# zero check runs, gh retries, the trap that resets a standing success, the
# comment that keeps its size, and the hooks that guard the suite record.
# Round 3: only an id removed from the benchmarks file is retired, tools/perf
# measures a stale branch against its merge base, the queue refuses a copy of
# itself that isn't origin/main's, the trap leaves a merged success alone,
# stale known-skips rows are named, and tools/check --no-gpu's exports.
#
# Everything runs on throwaway copies of tools/ in temporary git repositories,
# with a fake `gh`, `sleep` and `Rscript` first on PATH and a gpu-run that only
# runs its command (the layout of test-parity-315-gate-sandbox.R, copied here,
# not sourced). Nothing reaches GitHub, the GPU, the real scratchpad or a real
# baseline. Every child process is bounded by a timeout.

# Fixed when the file is read: some helpers run inside withr::with_dir(), where
# test_path() would resolve against another directory.
e315_root_dir <- normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
e315_root <- function() e315_root_dir

e315_skip <- function() {
  root <- e315_root()
  skip_if_not(file.exists(file.path(root, "DESCRIPTION")) &&
                file.exists(file.path(root, "tools", "lib.sh")),
              "source tree not available in this test context")
  for (b in c("bash", "git", "jq", "flock")) {
    skip_if(!nzchar(Sys.which(b)), paste(b, "not found"))
  }
  skip_if_not_installed("jsonlite")
}

e315_exec <- function(path, lines) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  writeLines(lines, path)
  Sys.chmod(path, "755")
}

e315_git <- function(dir, ...) {
  out <- suppressWarnings(system2("git", c("-C", shQuote(dir), ...), stdout = TRUE, stderr = TRUE,
                                  timeout = 120))
  if (!is.null(attr(out, "status")) && attr(out, "status") != 0L) {
    stop("git ", paste(c(...), collapse = " "), " failed: ", paste(out, collapse = "\n"), call. = FALSE)
  }
  out
}

# --- the fakes -----------------------------------------------------------------

# The fake gh of the sandbox test, with these additions: <t>/gh/fail-first
# holds a count of gh api calls that fail (HTTP 502) before the answers come;
# <t>/gh/kill-on-merge makes `gh pr merge` send SIGTERM to its parent (the
# queue) and fail; <t>/gh/kill-after-merge makes it merge, then send SIGTERM;
# `gh pr view` says MERGED once a merge went through.
e315_fake_gh <- c(
  "#!/usr/bin/env bash",
  "# Fake gh for test-parity-315-extra.R. Never reaches GitHub.",
  "set -u",
  'd="$S315_GH"',
  '{ printf "gh"; for a in "$@"; do printf " [%s]" "$a"; done; printf "\\n"; } >> "$d/calls.log"',
  'args=("$@")',
  'jqexpr=""; method=""; fields=(); body_file=""; body=""',
  'for ((i = 0; i < ${#args[@]}; i++)); do',
  '  case "${args[$i]}" in',
  '    --jq|-q) jqexpr="${args[$((i + 1))]}"; i=$((i + 1)) ;;',
  '    -X|--method) method="${args[$((i + 1))]}"; i=$((i + 1)) ;;',
  '    -f|-F|--field|--raw-field) fields+=("${args[$((i + 1))]}"); i=$((i + 1)) ;;',
  '    --body-file) body_file="${args[$((i + 1))]}"; i=$((i + 1)) ;;',
  '    --body|-b) body="${args[$((i + 1))]}"; i=$((i + 1)) ;;',
  '  esac',
  'done',
  'answer() { if [[ -n "$jqexpr" ]]; then jq -r "$jqexpr" <<<"$1"; else printf "%s\\n" "$1"; fi; }',
  'field() { local f; for f in "${fields[@]+"${fields[@]}"}"; do [[ "$f" == "$1="* ]] && { printf "%s" "${f#"$1="}"; return; }; done; }',
  'seq_json() {',
  '  local base="$1" n k',
  '  n=$(( $(cat "$d/$base.count" 2>/dev/null || echo 0) + 1 ))',
  '  echo "$n" > "$d/$base.count"',
  '  for ((k = n; k >= 1; k--)); do [[ -f "$d/$base-$k.json" ]] && { cat "$d/$base-$k.json"; return; }; done',
  '  if [[ -f "$d/$base.json" ]]; then cat "$d/$base.json"; else printf "%s" "$2"; fi',
  '}',
  'case "${1:-} ${2:-}" in',
  '  "pr list") answer \'[{"number": 42}]\' ;;',
  '  "pr view")',
  '    head="$(git -C "$S315_MAIN" rev-parse feat/demo)"; state=OPEN; [[ ! -f "$d/merges.log" ]] || state=MERGED',
  '    answer "{\\"number\\": 42, \\"isDraft\\": false, \\"state\\": \\"$state\\", \\"headRefName\\": \\"feat/demo\\", \\"baseRefName\\": \\"main\\", \\"headRefOid\\": \\"$head\\", \\"mergeStateStatus\\": \\"CLEAN\\"}" ;;',
  '  "pr comment")',
  '    n=$(( $(ls "$d"/comment-*.md 2>/dev/null | wc -l) + 1 ))',
  '    if [[ "$body_file" == "-" ]]; then cat > "$d/comment-$n.md"',
  '    elif [[ -n "$body_file" ]]; then cat "$body_file" > "$d/comment-$n.md"',
  '    else printf "%s\\n" "$body" > "$d/comment-$n.md"; fi ;;',
  '  "pr merge")',
  '    if [[ -f "$d/refuse-merge" ]]; then echo "GraphQL: the merge was refused (fake)" >&2; exit 1; fi',
  '    if [[ -f "$d/kill-on-merge" ]]; then kill -TERM "$PPID"; exit 1; fi',
  '    c="$d/merge-clone"; rm -rf "$c"',
  '    git clone -q "$S315_ORIGIN" "$c" &&',
  '      git -C "$c" -c user.name=s315 -c user.email=s315@example.invalid merge -q --squash origin/feat/demo &&',
  '      git -C "$c" -c user.name=s315 -c user.email=s315@example.invalid commit -q -m "squash (#42)" &&',
  '      git -C "$c" push -q origin HEAD:main || exit 1',
  '    echo merged >> "$d/merges.log"',
  '    if [[ -f "$d/kill-after-merge" ]]; then kill -TERM "$PPID"; fi ;;',
  '  api\\ *)',
  '    [[ -f "$d/api-fail" ]] && { echo "HTTP 502: Bad Gateway (fake)" >&2; exit 1; }',
  '    if [[ -f "$d/fail-first" ]]; then',
  '      n=$(cat "$d/fail-first")',
  '      if (( n > 0 )); then echo $((n - 1)) > "$d/fail-first"; echo "HTTP 502: Bad Gateway (fake)" >&2; exit 1; fi',
  '    fi',
  '    path=""',
  '    for a in "${args[@]:1}"; do case "$a" in repos/*|/repos/*) path="$a"; break ;; esac; done',
  '    case "$path" in',
  '      */commits/*/check-runs*) answer "$(seq_json check-runs \'{"total_count": 0, "check_runs": []}\')" ;;',
  '      */commits/*/status*) answer "$(seq_json status \'{"state": "success", "statuses": []}\')" ;;',
  '      */statuses/*)',
  '        printf "%s\\t%s\\t%s\\t%s\\n" "${path##*/}" "$(field state)" "$(field context)" "$(field description)" >> "$d/statuses.tsv"',
  '        answer \'{"id": 1}\' ;;',
  '      *) echo "fake gh: unhandled api path: $path" >&2; exit 1 ;;',
  '    esac ;;',
  '  *) echo "fake gh: unhandled command: $*" >&2; exit 1 ;;',
  'esac'
)

e315_fake_sleep <- c(
  "#!/usr/bin/env bash",
  'echo "${1:-}" >> "$S315_GH/sleep.log"'
)

e315_fake_rscript <- c(
  "#!/usr/bin/env bash",
  'fix="$S315_FIX"',
  'case "${1:-}" in',
  '  tools/run-tests.R)',
  '    mode="$2"; shift 2; out=""',
  '    while [[ $# -gt 0 ]]; do if [[ "$1" == --out ]]; then out="$2"; shift; fi; shift; done',
  '    echo "$mode" >> "$fix/runs.log"',
  '    if [[ -n "$out" && -f "$fix/$mode.tsv" ]]; then cp "$fix/$mode.tsv" "$out"; fi',
  '    if [[ "$mode" == perf && -n "${CUPLYR_PERF_OBSERVATIONS:-}" && -f "$fix/perf_observations.tsv" ]]; then',
  '      cp "$fix/perf_observations.tsv" "$CUPLYR_PERF_OBSERVATIONS"',
  '    fi',
  '    if [[ -f "$fix/$mode.log" ]]; then cat "$fix/$mode.log"; fi',
  '    exit "$(cat "$fix/$mode.rc" 2>/dev/null || echo 0)" ;;',
  '  tools/run-dplyr-conformance.R)',
  '    shift; ids=""',
  '    while [[ $# -gt 0 ]]; do if [[ "$1" == --ids ]]; then ids="$2"; shift; fi; shift; done',
  '    if [[ -n "$ids" ]]; then cp "$fix/conformance.tsv" "$ids"; fi',
  '    echo "fixture conformance run"; exit 0 ;;',
  '  tools/conformance-gate.R)',
  '    echo "conformance: PASS (fixture)"; exit 0 ;;',
  '  *) exec "$S315_RSCRIPT" "$@" ;;',
  'esac'
)

e315_gpu_run_stub <- c(
  "#!/usr/bin/env bash",
  'while [[ $# -gt 0 && "$1" != "--" ]]; do shift; done',
  "shift",
  'exec "$@"'
)

# The queue tests' gate: the fixture's verdict and artifacts; perf_retired.txt
# from the fixture when there is one (what tools/perf-gate.R would have written).
e315_gate_stub <- c(
  "#!/usr/bin/env bash",
  'out="$1"; mkdir -p "$out"',
  'fix="$S315_FIX"',
  'cp "$fix/gate-summary.txt" "$out/summary.txt"',
  'cp "$fix/suite.tsv" "$out/suite.tsv"',
  'cp "$fix/conformance.tsv" "$out/conformance.tsv"',
  '[[ ! -f "$fix/perf_retired.txt" ]] || cp "$fix/perf_retired.txt" "$out/perf_retired.txt"',
  'printf "id\\tcalibration\\tcurrent_s\\traw_scale\\tscale\\tobserved_s\\titerations\\treps\\n" > "$out/perf_observations.tsv"',
  'cat "$out/summary.txt"',
  'exit "$(cat "$fix/gate.rc" 2>/dev/null || echo 0)"'
)

e315_suite_rows <- data.frame(
  file = c("test-a.R", "test-a.R", "test-b.R", "test-a.R@sorted0"),
  test = c("a1", "a2", "b1", "a1"),
  status = c("pass", "pass", "skip", "pass"),
  seconds = "0.1", file_seconds = "1", shard = c("1", "1", "2", "sorted0"),
  stringsAsFactors = FALSE
)

e315_write_tsv <- function(df, path) {
  utils::write.table(df, path, sep = "\t", quote = FALSE, row.names = FALSE)
}

e315_read_tsv <- function(path) {
  utils::read.delim(path, sep = "\t", quote = "", stringsAsFactors = FALSE,
                    colClasses = "character", na.strings = character(), comment.char = "")
}

e315_write_perf_baseline <- function(path, ids) {
  entry <- list(median_s = 0.01, recorded_at = "x", commit = "x", iterations = 5)
  b <- stats::setNames(lapply(ids, function(i) entry), ids)
  b[["_calibration"]] <- entry
  b[["_calibration_transfer"]] <- entry
  writeLines(jsonlite::toJSON(b, auto_unbox = TRUE, pretty = TRUE, digits = NA), path)
}

# gate = "stub": tools/merge-gate is the stub (queue tests); "real": the
# worktree's own (gate tests). Returns paths and the environment to run with.
e315_sandbox <- function(gate = c("stub", "real"), frame = parent.frame()) {
  gate <- match.arg(gate)
  t <- normalizePath(withr::local_tempdir("cuplyr315e-", .local_envir = frame))
  bin <- file.path(t, "bin")
  gh <- file.path(t, "gh")
  fix <- file.path(t, "fix")
  for (d in c(bin, gh, fix, file.path(t, "ghconfig"))) dir.create(d)
  e315_exec(file.path(bin, "gh"), e315_fake_gh)
  e315_exec(file.path(bin, "sleep"), e315_fake_sleep)
  e315_exec(file.path(bin, "Rscript"), e315_fake_rscript)

  origin <- file.path(t, "origin.git")
  main <- file.path(t, "cuplr")
  e315_git(t, "init", "-q", "--bare", "-b", "main", shQuote(origin))
  dir.create(main)
  e315_git(main, "init", "-q", "-b", "main")
  e315_git(main, "config", "user.name", "s315")
  e315_git(main, "config", "user.email", "s315@example.invalid")
  e315_git(main, "config", "commit.gpgsign", "false")

  tools_src <- list.files(file.path(e315_root(), "tools"), full.names = TRUE)
  tools_src <- tools_src[!dir.exists(tools_src)]
  dir.create(file.path(main, "tools"))
  stopifnot(all(file.copy(tools_src, file.path(main, "tools"), copy.mode = TRUE)))
  e315_exec(file.path(main, "tools", "gpu-run"), e315_gpu_run_stub)
  e315_exec(file.path(main, "tools", "check-deprecations"),
            c("#!/usr/bin/env bash",
              # the gate also runs it with --compile-only, which has its own verdict (#373)
              'for a in "$@"; do if [[ "$a" == --compile-only ]]; then echo "build: PASS (fixture)"; exit 0; fi; done',
              'echo "deprecations: PASS (fixture)"'))
  e315_exec(file.path(main, "tools", "perf-ratchet"),
            c("#!/usr/bin/env bash", 'echo "perf-ratchet $*" >> "$S315_FIX/ratchet.log"'))
  if (gate == "stub") e315_exec(file.path(main, "tools", "merge-gate"), e315_gate_stub)
  dir.create(file.path(main, "tests", "testthat"), recursive = TRUE)
  writeLines('test_that("a1", { expect_true(TRUE) })', file.path(main, "tests", "testthat", "test-a.R"))
  writeLines('test_that("b1", { expect_true(TRUE) })', file.path(main, "tests", "testthat", "test-b.R"))
  writeLines('test_that("perf: bench_a", { expect_true(TRUE) })',
             file.path(main, "tests", "testthat", "test-perf-regression.R"))
  writeLines("scratchpad/", file.path(main, ".gitignore"))
  e315_git(main, "add", "-A")
  e315_git(main, "commit", "-q", "-m", "base")
  e315_git(main, "remote", "add", "origin", shQuote(origin))
  e315_git(main, "push", "-q", "origin", "main")

  e315_git(main, "checkout", "-q", "-b", "feat/demo")
  writeLines("a feature", file.path(main, "feature.txt"))
  e315_git(main, "add", "feature.txt")
  e315_git(main, "commit", "-q", "-m", shQuote("feat: demo"))
  feat_sha <- e315_git(main, "rev-parse", "HEAD")
  e315_git(main, "push", "-q", "origin", "feat/demo")
  e315_git(main, "checkout", "-q", "--detach", "main")

  integ <- file.path(t, "cuplr-wt", "_integration")
  if (gate == "stub") {
    dir.create(dirname(integ))
    e315_git(main, "worktree", "add", "-q", shQuote(integ), "main")
  }

  parity <- file.path(main, "scratchpad", "parity")
  dir.create(file.path(parity, "features"), recursive = TRUE)
  writeLines(c("feat: demo", "", "A demo feature."), file.path(parity, "features", "demo.commit.txt"))
  writeLines(feat_sha, file.path(parity, "features", "demo.protected"))
  writeLines(c("file\ttest\tstatus", "test-x.R\tx\tpass"), file.path(parity, "conformance_baseline.tsv"))
  writeLines(c("file\ttest\tstatus", "test-x.R\tx\tpass"), file.path(fix, "conformance.tsv"))

  e315_write_tsv(e315_suite_rows, file.path(fix, "suite.tsv"))
  writeLines(c("suite: 2 files in 2 parallel shard(s)", "", "RESULT: 3 pass, 0 fail, 0 error, 1 skip"),
             file.path(fix, "suite.log"))
  writeLines(c("deprecations: PASS (fixture)", "suite: PASS", "RESULT: 3 pass, 0 fail, 0 error, 1 skip",
               "perf: PASS", "conformance: PASS (fixture)"),
             file.path(fix, "gate-summary.txt"))
  e315_write_tsv(data.frame(
    file = "test-perf-regression.R",
    test = c("perf: bench_a", "perf: bench_b", "perf: brand_new"),
    status = c("pass", "pass", "skip"), seconds = "1", file_seconds = "3", shard = "1",
    stringsAsFactors = FALSE), file.path(fix, "perf.tsv"))
  writeLines("RESULT: 2 pass, 0 fail, 0 error, 1 skip", file.path(fix, "perf.log"))
  writeLines(c("id\tcalibration\tcurrent_s\traw_scale\tscale\tobserved_s\titerations\treps",
               "bench_a\tkernel\t0.01\t1\t1\t0.01\t5\t1",
               "bench_b\tkernel\t0.01\t1\t1\t0.01\t5\t1"),
             file.path(fix, "perf_observations.tsv"))
  e315_write_perf_baseline(file.path(main, "scratchpad", "perf_baseline.json"), c("bench_a", "bench_b"))

  env <- c(
    PATH = paste(bin, R.home("bin"), Sys.getenv("PATH"), sep = .Platform$path.sep),
    S315_GH = gh, S315_FIX = fix, S315_MAIN = main, S315_ORIGIN = origin,
    S315_RSCRIPT = file.path(R.home("bin"), "Rscript"),
    GH_TOKEN = "s315-not-a-token", GITHUB_TOKEN = "s315-not-a-token",
    GH_ENTERPRISE_TOKEN = NA, GH_HOST = NA,
    GH_CONFIG_DIR = file.path(t, "ghconfig"), GH_PROMPT_DISABLED = "1",
    GIT_TERMINAL_PROMPT = "0", CUPLYR_ENV_ACTIVE = "1",
    CUPLYR_CI_WAIT_SECONDS = "60", CUPLYR_CI_POLL_SECONDS = "30",
    CUPLYR_CI_RETRIES = NA, CUPLYR_CI_RETRY_SECONDS = "1",
    CUPLYR_GPU_LOCK_HELD = NA, CUPLYR_SUITE_RECORD_INIT = NA, CUPLYR_QUEUE_ANY_VERSION = NA,
    CUPLYR_PERF_BASELINE = NA, CUPLYR_PERF_OBSERVATIONS = NA, CUPLYR_PERF_RECORD = NA
  )
  list(t = t, main = main, integ = integ, origin = origin, gh = gh, fix = fix,
       parity = parity, feat_sha = feat_sha, env = env)
}

e315_run <- function(sb, script, args = character(), env = character(), wd = sb$main) {
  vars <- sb$env
  vars[names(env)] <- env
  out <- withr::with_dir(wd, withr::with_envvar(vars, suppressWarnings(system2(
    "bash", c(shQuote(file.path(sb$main, script)), vapply(args, shQuote, "")),
    stdout = TRUE, stderr = TRUE, timeout = 300))))
  list(status = as.integer(attr(out, "status") %||% 0L), output = as.character(out))
}

e315_info <- function(r) paste(r$output, collapse = "\n")

e315_statuses <- function(sb) {
  p <- file.path(sb$gh, "statuses.tsv")
  if (!file.exists(p)) {
    return(data.frame(sha = character(), state = character(), context = character(),
                      description = character(), stringsAsFactors = FALSE))
  }
  x <- utils::read.delim(p, sep = "\t", quote = "", header = FALSE, stringsAsFactors = FALSE,
                         colClasses = "character", na.strings = character(), comment.char = "")
  names(x) <- c("sha", "state", "context", "description")[seq_len(ncol(x))]
  x[x$context == "gpu-gate", , drop = FALSE]
}

e315_calls <- function(sb) {
  p <- file.path(sb$gh, "calls.log")
  if (file.exists(p)) readLines(p, warn = FALSE) else character()
}

e315_merged <- function(sb) file.exists(file.path(sb$gh, "merges.log"))

e315_run_obj <- function(name, status = "completed", conclusion = "success") {
  list(name = name, status = status, conclusion = if (is.null(conclusion)) NULL else conclusion)
}

e315_check_runs <- function(...) {
  runs <- list(...)
  as.character(jsonlite::toJSON(list(total_count = length(runs), check_runs = runs),
                                auto_unbox = TRUE, null = "null"))
}

e315_set_checks <- function(sb, json, n = NULL) {
  f <- if (is.null(n)) "check-runs.json" else sprintf("check-runs-%d.json", n)
  writeLines(json, file.path(sb$gh, f))
}

e315_green <- function() {
  e315_check_runs(e315_run_obj("ubuntu-latest (release)"),
                  e315_run_obj("macos-latest (release)", conclusion = "skipped"))
}

e315_red <- function() {
  e315_check_runs(e315_run_obj("ubuntu-latest (release)"),
                  e315_run_obj("macos-latest (release)", conclusion = "failure"))
}

e315_main_sha <- function(sb) e315_git(sb$origin, "rev-parse", "main")

e315_ci <- function(sb, args = character(), env = character()) {
  e315_run(sb, "tools/ci-checks", c(args, sb$feat_sha), env = env)
}

e315_queue <- function(sb, args = "demo", env = character()) {
  e315_run(sb, "tools/merge-queue", args, env = env)
}

e315_record <- function(sb) file.path(sb$parity, "suite_baseline.tsv")
e315_record_commit <- function(sb) file.path(sb$parity, "suite_baseline.commit")

# A commit on the pull request's branch (the sandbox main checkout is detached
# on main again afterwards).
e315_commit_on_feature <- function(sb, path, lines) {
  e315_git(sb$main, "checkout", "-q", "feat/demo")
  writeLines(lines, file.path(sb$main, path))
  e315_git(sb$main, "add", path)
  e315_git(sb$main, "commit", "-q", "-m", shQuote(paste("feature changes", path)))
  e315_git(sb$main, "push", "-q", "origin", "feat/demo")
  e315_git(sb$main, "checkout", "-q", "--detach", "main")
}

# =============================================================================
# tools/ci-checks
# =============================================================================

test_that("#315 extra, ci-checks: no check run at all is pending, then counts once runs exist", {
  e315_skip()
  sb <- e315_sandbox()  # the fake answers an empty list until told otherwise
  r <- e315_ci(sb, env = c(CUPLYR_CI_WAIT_SECONDS = "0"))
  expect_identical(r$status, 2L, info = e315_info(r))
  expect_true(any(grepl("no check runs", r$output, fixed = TRUE)), info = e315_info(r))

  # a workflow that registers after the first look
  sb2 <- e315_sandbox()
  e315_set_checks(sb2, e315_check_runs(), n = 1L)
  e315_set_checks(sb2, e315_green(), n = 2L)
  r2 <- e315_ci(sb2)
  expect_identical(r2$status, 0L, info = e315_info(r2))
  expect_true(file.exists(file.path(sb2$gh, "sleep.log")))

  # and one that never does is not a pass after the wait
  sb3 <- e315_sandbox()
  r3 <- e315_ci(sb3)
  expect_identical(r3$status, 2L, info = e315_info(r3))
})

test_that("#315 extra, ci-checks: a failed gh call is tried again, a counted number of times", {
  e315_skip()
  sb <- e315_sandbox()
  e315_set_checks(sb, e315_green())
  writeLines("2", file.path(sb$gh, "fail-first"))  # two failures, the third call answers
  r <- e315_ci(sb)
  expect_identical(r$status, 0L, info = e315_info(r))
  slept <- readLines(file.path(sb$gh, "sleep.log"), warn = FALSE)
  expect_length(slept, 2L)

  # more failures than retries: can't decide
  sb2 <- e315_sandbox()
  e315_set_checks(sb2, e315_green())
  writeLines("3", file.path(sb2$gh, "fail-first"))
  r2 <- e315_ci(sb2)
  expect_identical(r2$status, 3L, info = e315_info(r2))
  expect_length(readLines(file.path(sb2$gh, "sleep.log"), warn = FALSE), 2L)

  # no retries asked: the first failure decides
  sb3 <- e315_sandbox()
  e315_set_checks(sb3, e315_green())
  writeLines("1", file.path(sb3$gh, "fail-first"))
  r3 <- e315_ci(sb3, env = c(CUPLYR_CI_RETRIES = "0"))
  expect_identical(r3$status, 3L, info = e315_info(r3))
  expect_false(file.exists(file.path(sb3$gh, "sleep.log")))
})

test_that("#315 extra, ci-checks: a truncated list of commit statuses can't decide", {
  e315_skip()
  sb <- e315_sandbox()
  e315_set_checks(sb, e315_green())
  writeLines(as.character(jsonlite::toJSON(
    list(state = "success", total_count = 3L, statuses = list(list(context = "ci/a", state = "success"))),
    auto_unbox = TRUE)), file.path(sb$gh, "status.json"))
  r <- e315_ci(sb)
  expect_identical(r$status, 3L, info = e315_info(r))
})

# =============================================================================
# tools/merge-queue
# =============================================================================

test_that("#315 extra, queue: the known-failure list that counts is main's, not the candidate's", {
  e315_skip()
  known <- c("name\treason", "macos-latest (release)\tthe macOS job fails on main")
  # the pull request lists its own failure: that must not vouch for itself
  sb <- e315_sandbox()
  e315_set_checks(sb, e315_red())
  e315_commit_on_feature(sb, "tools/ci-known-failures.tsv", known)
  main_before <- e315_main_sha(sb)
  r <- e315_queue(sb)
  expect_identical(r$status, 9L, info = e315_info(r))
  expect_identical(e315_main_sha(sb), main_before)
  expect_false(e315_merged(sb))
  expect_true(any(grepl("macos-latest (release)", r$output, fixed = TRUE)), info = e315_info(r))
  st <- e315_statuses(sb)
  expect_false(any(st$state == "success"))

  # main's own list does accept it; the acceptance reaches the comment
  sb2 <- e315_sandbox()
  e315_set_checks(sb2, e315_red())
  writeLines(known, file.path(sb2$integ, "tools", "ci-known-failures.tsv"))
  e315_git(sb2$integ, "add", "tools/ci-known-failures.tsv")
  e315_git(sb2$integ, "commit", "-q", "-m", shQuote("known failure"))
  e315_git(sb2$integ, "push", "-q", "origin", "main")
  r2 <- e315_queue(sb2)
  expect_identical(r2$status, 0L, info = e315_info(r2))
  expect_true(e315_merged(sb2))
  comments <- list.files(sb2$gh, pattern = "^comment-.*[.]md$", full.names = TRUE)
  expect_gte(length(comments), 1L)
  text <- paste(unlist(lapply(comments, readLines, warn = FALSE)), collapse = "\n")
  expect_true(grepl("accepted macos-latest (release)", text, fixed = TRUE), info = text)
})

test_that("#315 extra, queue: a failed suite record write exits 6 and leaves the record, with the merge's success standing", {
  e315_skip()
  sb <- e315_sandbox()
  e315_set_checks(sb, e315_green())
  # a suite.tsv without a status column can't become a record
  e315_write_tsv(e315_suite_rows[, c("file", "test")], file.path(sb$fix, "suite.tsv"))
  writeLines(c("file\ttest\tstatus", "test-old.R\told\tpass"), e315_record(sb))
  writeLines("0123456789abcdef0123456789abcdef01234567", e315_record_commit(sb))
  record_before <- readLines(e315_record(sb))
  commit_before <- readLines(e315_record_commit(sb))
  r <- e315_queue(sb)
  expect_identical(r$status, 6L, info = e315_info(r))
  expect_true(e315_merged(sb))
  expect_identical(readLines(e315_record(sb)), record_before)
  expect_identical(readLines(e315_record_commit(sb)), commit_before)
  expect_length(list.files(sb$parity, pattern = "[.]tmp[.]"), 0L)
  # the perf ratchet still ran, and the merge's success is the last word
  expect_true(file.exists(file.path(sb$fix, "ratchet.log")))
  st <- e315_statuses(sb)
  expect_identical(st$state, "success")
})

test_that("#315 extra, queue: the record's commit is stored beside it, and only a merged gate writes it", {
  e315_skip()
  sb <- e315_sandbox()
  e315_set_checks(sb, e315_green())
  r <- e315_queue(sb)
  expect_identical(r$status, 0L, info = e315_info(r))
  expect_true(file.exists(e315_record_commit(sb)))
  expect_identical(trimws(readLines(e315_record_commit(sb))), e315_main_sha(sb))
  # a normal run posts exactly one status: the trap leaves a merged success alone
  expect_identical(e315_statuses(sb)$state, "success")

  # a gate that fails writes neither file
  sb2 <- e315_sandbox()
  e315_set_checks(sb2, e315_green())
  writeLines("1", file.path(sb2$fix, "gate.rc"))
  r2 <- e315_queue(sb2)
  expect_identical(r2$status, 1L, info = e315_info(r2))
  expect_false(file.exists(e315_record(sb2)))
  expect_false(file.exists(e315_record_commit(sb2)))
})

test_that("#315 extra, queue: a queue killed between the success and the merge resets gpu-gate to pending", {
  e315_skip()
  sb <- e315_sandbox()
  e315_set_checks(sb, e315_green())
  file.create(file.path(sb$gh, "kill-on-merge"))
  main_before <- e315_main_sha(sb)
  r <- e315_queue(sb)
  expect_identical(r$status, 143L, info = e315_info(r))
  expect_identical(e315_main_sha(sb), main_before)
  expect_false(e315_merged(sb))
  st <- e315_statuses(sb)
  expect_identical(st$state, c("success", "pending"))
  expect_true(grepl(substr(main_before, 1L, 7L), st$description[[2]], fixed = TRUE), info = st$description[[2]])
  expect_true(all(nchar(st$description) <= 140L))
  expect_false(file.exists(e315_record(sb)))
})

test_that("#315 extra, queue: a refused merge posts one pending, not two", {
  e315_skip()
  sb <- e315_sandbox()
  e315_set_checks(sb, e315_green())
  file.create(file.path(sb$gh, "refuse-merge"))
  r <- e315_queue(sb)
  expect_identical(r$status, 7L, info = e315_info(r))
  expect_identical(e315_statuses(sb)$state, c("success", "pending"))
})

test_that("#315 extra, queue: a signal while the merge goes through leaves the merged success alone", {
  e315_skip()
  sb <- e315_sandbox()
  e315_set_checks(sb, e315_green())
  file.create(file.path(sb$gh, "kill-after-merge"))
  main_before <- e315_main_sha(sb)
  r <- e315_queue(sb)
  expect_identical(r$status, 143L, info = e315_info(r))
  expect_true(e315_merged(sb))
  expect_false(identical(e315_main_sha(sb), main_before))
  # GitHub says MERGED: no pending over the merged pull request
  expect_identical(e315_statuses(sb)$state, "success")
  expect_true(any(grepl("is merged", r$output, fixed = TRUE)), info = e315_info(r))
  expect_true(any(grepl("nothing ratcheted", r$output, fixed = TRUE)), info = e315_info(r))
  # and nothing was ratcheted
  expect_false(file.exists(e315_record(sb)))
  expect_false(file.exists(file.path(sb$fix, "ratchet.log")))
})

# The queue's own copy against origin/main's (the main checkout stays behind
# after a merge that changed tools/).
e315_change_tools_on_main <- function(sb, file) {
  path <- file.path(sb$integ, "tools", file)
  cat("# a later version\n", file = path, append = TRUE)
  e315_git(sb$integ, "add", file.path("tools", file))
  e315_git(sb$integ, "commit", "-q", "-m", shQuote(paste("change", file)))
  e315_git(sb$integ, "push", "-q", "origin", "main")
}

test_that("#315 extra, queue: a queue script or lib.sh that isn't origin/main's refuses with exit 2 before posting", {
  e315_skip()
  # main moved on with a new queue script; the main checkout still has the old
  sb <- e315_sandbox()
  e315_set_checks(sb, e315_green())
  e315_change_tools_on_main(sb, "merge-queue")
  main_before <- e315_main_sha(sb)
  r <- e315_queue(sb)
  expect_identical(r$status, 2L, info = e315_info(r))
  expect_true(any(grepl("tools/merge-queue", r$output, fixed = TRUE)), info = e315_info(r))
  expect_true(any(grepl("checkout --detach origin/main", r$output, fixed = TRUE)), info = e315_info(r))
  expect_false(any(grepl("tools/lib.sh", r$output, fixed = TRUE)), info = e315_info(r))
  # before the gate and before anything reached the pull request
  expect_length(e315_calls(sb), 0L)
  expect_false(dir.exists(file.path(sb$parity, "gates")))
  expect_false(e315_merged(sb))
  expect_identical(e315_main_sha(sb), main_before)

  # a local edit of lib.sh in the main checkout is caught the same way
  sb2 <- e315_sandbox()
  e315_set_checks(sb2, e315_green())
  cat("# a local edit\n", file = file.path(sb2$main, "tools", "lib.sh"), append = TRUE)
  r2 <- e315_queue(sb2)
  expect_identical(r2$status, 2L, info = e315_info(r2))
  expect_true(any(grepl("tools/lib.sh", r2$output, fixed = TRUE)), info = e315_info(r2))
  expect_length(e315_calls(sb2), 0L)

  # main changing another tools/ file (the integration worktree runs main's) is fine
  sb3 <- e315_sandbox()
  e315_set_checks(sb3, e315_green())
  e315_change_tools_on_main(sb3, "ci-checks")
  r3 <- e315_queue(sb3)
  expect_identical(r3$status, 0L, info = e315_info(r3))
  expect_true(e315_merged(sb3))
})

test_that("#315 extra, queue: CUPLYR_QUEUE_ANY_VERSION=1 runs a copy that isn't origin/main's", {
  e315_skip()
  sb <- e315_sandbox()
  e315_set_checks(sb, e315_green())
  e315_change_tools_on_main(sb, "merge-queue")
  r <- e315_queue(sb, env = c(CUPLYR_QUEUE_ANY_VERSION = "1"))
  expect_identical(r$status, 0L, info = e315_info(r))
  expect_true(e315_merged(sb))
  expect_identical(e315_statuses(sb)$state, "success")
})

test_that("#315 extra, queue: a long wait puts a count in the comment, not every 'looking again' line", {
  e315_skip()
  sb <- e315_sandbox()
  e315_set_checks(sb, e315_check_runs(e315_run_obj("ubuntu-latest (release)", status = "in_progress",
                                                   conclusion = NULL)))
  r <- e315_queue(sb, env = c(CUPLYR_CI_WAIT_SECONDS = "300", CUPLYR_CI_POLL_SECONDS = "30"))
  expect_identical(r$status, 9L, info = e315_info(r))
  # the terminal has them all ...
  expect_gte(sum(grepl("looking again", r$output, fixed = TRUE)), 5L)
  # ... the comment a count
  comments <- list.files(sb$gh, pattern = "^comment-.*[.]md$", full.names = TRUE)
  expect_gte(length(comments), 1L)
  text <- paste(readLines(comments[[length(comments)]], warn = FALSE), collapse = "\n")
  expect_false(grepl("looking again", text, fixed = TRUE), info = text)
  expect_true(grepl("looked again", text, fixed = TRUE), info = text)
  expect_true(grepl("ubuntu-latest (release)", text, fixed = TRUE), info = text)
})

test_that("#315 extra, queue: the ids a gate retired reach the perf ratchet", {
  e315_skip()
  sb <- e315_sandbox()
  e315_set_checks(sb, e315_green())
  writeLines("bench_gone", file.path(sb$fix, "perf_retired.txt"))
  r <- e315_queue(sb)
  expect_identical(r$status, 0L, info = e315_info(r))
  log <- readLines(file.path(sb$fix, "ratchet.log"), warn = FALSE)
  expect_true(any(grepl("--retired .*perf_retired[.]txt", log)), info = paste(log, collapse = "\n"))

  # no retired ids: no option
  sb2 <- e315_sandbox()
  e315_set_checks(sb2, e315_green())
  r2 <- e315_queue(sb2)
  expect_identical(r2$status, 0L, info = e315_info(r2))
  log2 <- readLines(file.path(sb2$fix, "ratchet.log"), warn = FALSE)
  expect_false(any(grepl("--retired", log2, fixed = TRUE)))
})

# =============================================================================
# tools/suite-gate.R: the commit the record was taken at
# =============================================================================

e315_repo <- function(frame = parent.frame()) {
  dir <- normalizePath(withr::local_tempdir("cuplyr315r-", .local_envir = frame))
  e315_git(dir, "init", "-q", "-b", "main")
  e315_git(dir, "config", "user.name", "s315")
  e315_git(dir, "config", "user.email", "s315@example.invalid")
  e315_git(dir, "config", "commit.gpgsign", "false")
  dir.create(file.path(dir, "tests", "testthat"), recursive = TRUE)
  for (f in c("test-a.R", "test-b.R")) {
    writeLines(sprintf('test_that("%s", { expect_true(TRUE) })', f), file.path(dir, "tests", "testthat", f))
  }
  dir.create(file.path(dir, "tools"))
  writeLines("# none", file.path(dir, "tools", "test-sorted0-exclude.txt"))
  writeLines("# none", file.path(dir, "tools", "test-serial.txt"))
  writeLines("file\ttest\treason", file.path(dir, "tools", "suite-known-skips.tsv"))
  e315_git(dir, "add", "-A")
  e315_git(dir, "commit", "-q", "-m", "base")
  dir
}

e315_suite_gate <- function(repo, record_rows, new_rows, sidecar = NULL, args = character()) {
  files <- withr::local_tempdir("cuplyr315f-", .local_envir = parent.frame())
  out <- file.path(files, "out")
  dir.create(out)
  rec <- file.path(files, "suite_baseline.tsv")
  e315_write_tsv(record_rows, rec)
  if (!is.null(sidecar)) writeLines(sidecar, file.path(files, "suite_baseline.commit"))
  new <- file.path(files, "suite.tsv")
  nr <- new_rows
  nr$seconds <- "0.1"; nr$file_seconds <- "1"; nr$shard <- "1"
  e315_write_tsv(nr, new)
  res <- withr::with_dir(repo, withr::with_envvar(c(CUPLYR_SUITE_RECORD_INIT = NA), suppressWarnings(system2(
    file.path(R.home("bin"), "Rscript"),
    c(shQuote(file.path(e315_root(), "tools", "suite-gate.R")), "--record", shQuote(rec), "--new", shQuote(new),
      "--out", shQuote(out), "--base-ref", "main", "--known", shQuote(file.path(repo, "tools", "suite-known-skips.tsv")),
      args),
    stdout = TRUE, stderr = TRUE, timeout = 300))))
  rd <- function(n) {
    p <- file.path(out, n)
    if (file.exists(p)) { x <- readLines(p, warn = FALSE); x[nzchar(x)] } else NULL
  }
  list(status = as.integer(attr(res, "status") %||% 0L), output = as.character(res),
       regressions = rd("suite_regressions.txt"), reclassified = rd("suite_reclassified.txt"),
       accepted = rd("suite_known_skips_accepted.txt"))
}

e315_rows <- function(...) {
  x <- list(...)
  data.frame(file = vapply(x, `[[`, "", 1L), test = vapply(x, `[[`, "", 2L),
             status = vapply(x, `[[`, "", 3L), stringsAsFactors = FALSE)
}

test_that("#315 extra, suite-gate: changes are measured against the commit the record was taken at", {
  e315_skip()
  repo <- e315_repo()
  at_record <- e315_git(repo, "rev-parse", "HEAD")
  # a merge the record missed deletes test-b.R: main is now past the record
  e315_git(repo, "rm", "-q", "tests/testthat/test-b.R")
  e315_git(repo, "commit", "-q", "-m", shQuote("an unrecorded merge deletes test-b.R"))
  e315_git(repo, "checkout", "-q", "--detach")
  record <- e315_rows(c("test-a.R", "a1", "pass"), c("test-b.R", "b1", "pass"))
  new <- e315_rows(c("test-a.R", "a1", "pass"))

  # without the commit the candidate (== main) changes nothing: a regression
  r0 <- e315_suite_gate(repo, record, new)
  expect_identical(r0$status, 3L, info = paste(r0$output, collapse = "\n"))
  expect_identical(r0$regressions, "test-b.R :: b1")
  expect_true(any(grepl("main", r0$output[grepl("measured against", r0$output)], fixed = TRUE)),
              info = paste(r0$output, collapse = "\n"))

  # with the sidecar, the deletion is the unrecorded merge's: reclassified and listed
  r1 <- e315_suite_gate(repo, record, new, sidecar = at_record)
  expect_identical(r1$status, 0L, info = paste(r1$output, collapse = "\n"))
  expect_identical(r1$reclassified, "test-b.R :: b1")
  expect_true(any(grepl("suite record: reclassified: test-b.R :: b1", r1$output, fixed = TRUE)),
              info = paste(r1$output, collapse = "\n"))
  expect_true(any(grepl(substr(at_record, 1L, 7L), r1$output, fixed = TRUE)),
              info = paste(r1$output, collapse = "\n"))

  # --record-commit says the same without a sidecar
  r2 <- e315_suite_gate(repo, record, new, args = c("--record-commit", at_record))
  expect_identical(r2$status, 0L, info = paste(r2$output, collapse = "\n"))
  expect_identical(r2$reclassified, "test-b.R :: b1")

  # a commit that isn't in main's history falls back to main, and says so
  r3 <- e315_suite_gate(repo, record, new, sidecar = "0123456789abcdef0123456789abcdef01234567")
  expect_identical(r3$status, 3L, info = paste(r3$output, collapse = "\n"))
  expect_true(any(grepl("not a commit of main", r3$output, fixed = TRUE)), info = paste(r3$output, collapse = "\n"))
  r4 <- e315_suite_gate(repo, record, new, sidecar = "not a sha")
  expect_identical(r4$status, 3L, info = paste(r4$output, collapse = "\n"))
})

test_that("#315 extra, suite-gate: a test that was only skipped stays a regression whatever the record's commit", {
  e315_skip()
  repo <- e315_repo()
  at_record <- e315_git(repo, "rev-parse", "HEAD")
  e315_git(repo, "checkout", "-q", "--detach")
  record <- e315_rows(c("test-a.R", "a1", "pass"), c("test-b.R", "b1", "pass"))
  new <- e315_rows(c("test-a.R", "a1", "pass"), c("test-b.R", "b1", "skip"))
  r <- e315_suite_gate(repo, record, new, sidecar = at_record)
  expect_identical(r$status, 3L, info = paste(r$output, collapse = "\n"))
  expect_identical(r$regressions, "test-b.R :: b1")
})

test_that("#315 extra, suite-gate: the output lists the reclassified tests and the accepted known skips, capped", {
  e315_skip()
  repo <- e315_repo()
  e315_git(repo, "checkout", "-q", "--detach")
  writeLines('test_that("a1 renamed", { expect_true(TRUE) })', file.path(repo, "tests", "testthat", "test-a.R"))
  e315_git(repo, "add", "-A")
  e315_git(repo, "commit", "-q", "-m", shQuote("rename a1"))
  ids <- sprintf("a%02d", 1:25)
  record <- data.frame(file = c("test-a.R", "test-b.R"), test = c("a1", "b1"), status = "pass")
  record <- rbind(record, data.frame(file = "test-a.R", test = ids[-1], status = "pass"))
  new <- e315_rows(c("test-x.R", "x", "pass"))
  known <- data.frame(file = "test-b.R", test = "b1", reason = "b1 is skipped on purpose")
  e315_write_tsv(known, file.path(repo, "tools", "suite-known-skips.tsv"))
  r <- e315_suite_gate(repo, record, new)
  expect_identical(r$status, 0L, info = paste(r$output, collapse = "\n"))
  expect_length(r$reclassified, 25L)
  expect_identical(r$accepted, "test-b.R :: b1")
  expect_identical(sum(startsWith(r$output, "suite record: reclassified: ")), 20L)
  expect_true(any(grepl("and 5 more reclassified", r$output, fixed = TRUE)), info = paste(r$output, collapse = "\n"))
  expect_true(any(grepl("suite record: accepted known skip: test-b.R :: b1", r$output, fixed = TRUE)),
              info = paste(r$output, collapse = "\n"))
})

test_that("#315 extra, suite-gate: a known-skips row nobody needs is named, without failing the gate", {
  e315_skip()
  repo <- e315_repo()
  e315_git(repo, "checkout", "-q", "--detach")
  record <- e315_rows(c("test-a.R", "a1", "pass"), c("test-b.R", "b1", "pass"), c("test-a.R", "a9", "skip"))
  new <- e315_rows(c("test-a.R", "a1", "pass"), c("test-b.R", "b1", "skip"), c("test-a.R", "a9", "skip"))
  known <- data.frame(file = c("test-a.R", "test-b.R", "test-c.R", "test-a.R"),
                      test = c("a1", "b1", "c1", "a9"), reason = "a reason")
  e315_write_tsv(known, file.path(repo, "tools", "suite-known-skips.tsv"))
  r <- e315_suite_gate(repo, record, new)
  out <- paste(r$output, collapse = "\n")
  expect_identical(r$status, 0L, info = out)
  # b1 is what the row is for
  expect_identical(r$accepted, "test-b.R :: b1")
  # a1 passes again; c1 is not in this run
  expect_true("suite record: known skip passes again, remove the row: test-a.R :: a1" %in% r$output, info = out)
  expect_true("suite record: known skip is not in this run, remove the row: test-c.R :: c1" %in% r$output, info = out)
  # a9 still skips (as in the record): its row is left alone, and so is b1's
  expect_false(any(grepl("remove the row: test-a.R :: a9", r$output, fixed = TRUE)), info = out)
  expect_false(any(grepl("remove the row: test-b.R :: b1", r$output, fixed = TRUE)), info = out)

  # the same lines on a failing gate
  new2 <- e315_rows(c("test-a.R", "a1", "pass"), c("test-b.R", "b1", "pass"))
  record2 <- rbind(record, e315_rows(c("test-b.R", "b2", "pass")))
  r2 <- e315_suite_gate(repo, record2, new2)
  expect_identical(r2$status, 3L, info = paste(r2$output, collapse = "\n"))
  expect_true("suite record: known skip passes again, remove the row: test-b.R :: b1" %in% r2$output,
              info = paste(r2$output, collapse = "\n"))
})

test_that("#315 extra, suite-gate: the first-recording message doesn't claim the gate writes the record", {
  e315_skip()
  repo <- e315_repo()
  e315_git(repo, "checkout", "-q", "--detach")
  files <- withr::local_tempdir("cuplyr315f-")
  new <- file.path(files, "suite.tsv")
  nr <- e315_rows(c("test-a.R", "a1", "pass"))
  nr$seconds <- "0.1"; nr$file_seconds <- "1"; nr$shard <- "1"
  e315_write_tsv(nr, new)
  res <- withr::with_dir(repo, withr::with_envvar(c(CUPLYR_SUITE_RECORD_INIT = "1"), suppressWarnings(system2(
    file.path(R.home("bin"), "Rscript"),
    c(shQuote(file.path(e315_root(), "tools", "suite-gate.R")), "--record", shQuote(file.path(files, "none.tsv")),
      "--new", shQuote(new), "--out", shQuote(files), "--base-ref", "main"),
    stdout = TRUE, stderr = TRUE, timeout = 300))))
  expect_null(attr(res, "status"))
  line <- res[startsWith(res, "suite record: PASS")]
  expect_length(line, 1L)
  expect_match(line, "first recording", fixed = TRUE)
  expect_match(line, "queue script that has the ratchet", fixed = TRUE)
  expect_false(grepl("become it", line, fixed = TRUE))
  expect_false(file.exists(file.path(files, "none.tsv")))
})

# =============================================================================
# perf ids retired with a renamed or removed benchmark
# =============================================================================

e315_perf_gate <- function(repo, ids, rows, args = character()) {
  files <- withr::local_tempdir("cuplyr315p-", .local_envir = parent.frame())
  b <- file.path(files, "perf_baseline.json")
  e315_write_perf_baseline(b, ids)
  p <- file.path(files, "perf.tsv")
  e315_write_tsv(data.frame(file = "test-perf-regression.R", test = paste0("perf: ", rows$id),
                            status = rows$status, stringsAsFactors = FALSE), p)
  out <- file.path(files, "out")
  dir.create(out)
  res <- withr::with_dir(repo, suppressWarnings(system2(
    file.path(R.home("bin"), "Rscript"),
    c(shQuote(file.path(e315_root(), "tools", "perf-gate.R")), "--baseline", shQuote(b), "--perf", shQuote(p),
      "--out", shQuote(out), args),
    stdout = TRUE, stderr = TRUE, timeout = 300)))
  rp <- file.path(out, "perf_retired.txt")
  list(status = as.integer(attr(res, "status") %||% 0L), output = as.character(res),
       retired = if (file.exists(rp)) { x <- readLines(rp, warn = FALSE); x[nzchar(x)] } else NULL)
}

e315_perf_repo <- function(frame = parent.frame()) {
  dir <- normalizePath(withr::local_tempdir("cuplyr315q-", .local_envir = frame))
  e315_git(dir, "init", "-q", "-b", "main")
  e315_git(dir, "config", "user.name", "s315")
  e315_git(dir, "config", "user.email", "s315@example.invalid")
  e315_git(dir, "config", "commit.gpgsign", "false")
  dir.create(file.path(dir, "tests", "testthat"), recursive = TRUE)
  writeLines('test_that("perf: a", { })', file.path(dir, "tests", "testthat", "test-perf-regression.R"))
  e315_git(dir, "add", "-A")
  e315_git(dir, "commit", "-q", "-m", "base")
  dir
}

e315_perf_rows <- data.frame(id = c("a", "b"), status = c("pass", "pass"), stringsAsFactors = FALSE)

test_that("#315 extra, perf-gate: an id with no row is retired when the benchmarks file changes, else a failure", {
  e315_skip()
  repo <- e315_perf_repo()
  # the benchmarks file is as on main: a vanished id fails and is named
  r0 <- e315_perf_gate(repo, c("a", "b", "gone"), e315_perf_rows, c("--base-ref", "main"))
  expect_identical(r0$status, 3L, info = paste(r0$output, collapse = "\n"))
  expect_true(any(grepl("^perf: FAIL.*gone", r0$output)), info = paste(r0$output, collapse = "\n"))
  expect_identical(r0$retired, character())

  # the candidate changes it (a renamed or removed benchmark): retired, listed
  writeLines('test_that("perf: b", { })', file.path(repo, "tests", "testthat", "test-perf-regression.R"))
  r1 <- e315_perf_gate(repo, c("a", "b", "gone"), e315_perf_rows, c("--base-ref", "main"))
  expect_identical(r1$status, 0L, info = paste(r1$output, collapse = "\n"))
  expect_true(any(grepl("^perf: PASS.*retired: gone", r1$output)), info = paste(r1$output, collapse = "\n"))
  expect_identical(r1$retired, "gone")

  # no base ref, no retirement
  r2 <- e315_perf_gate(repo, c("a", "b", "gone"), e315_perf_rows)
  expect_identical(r2$status, 3L, info = paste(r2$output, collapse = "\n"))

  # a benchmark that is still there but skipped (or failed) is never retired
  skipped <- data.frame(id = c("a", "b", "gone"), status = c("pass", "pass", "skip"), stringsAsFactors = FALSE)
  r3 <- e315_perf_gate(repo, c("a", "b", "gone"), skipped, c("--base-ref", "main"))
  expect_identical(r3$status, 3L, info = paste(r3$output, collapse = "\n"))
  expect_true(any(grepl("^perf: FAIL.*gone", r3$output)), info = paste(r3$output, collapse = "\n"))

  # an unchanged baseline: no list
  r4 <- e315_perf_gate(repo, c("a", "b"), e315_perf_rows, c("--base-ref", "main"))
  expect_identical(r4$status, 0L, info = paste(r4$output, collapse = "\n"))
  expect_identical(r4$retired, character())
  expect_identical(r4$output, "perf: PASS")
})

test_that("#315 extra, perf ratchet: retired ids leave the baseline, observed ids and the calibration never do", {
  e315_skip()
  lib <- new.env()
  sys.source(file.path(e315_root(), "tools", "perf-ratchet-lib.R"), envir = lib)
  dir <- withr::local_tempdir("cuplyr315k-")
  b <- file.path(dir, "baseline.json")
  e315_write_perf_baseline(b, c("a", "gone", "kept"))
  obs <- file.path(dir, "obs.tsv")
  writeLines(c("id\tcalibration\tcurrent_s\traw_scale\tscale\tobserved_s\titerations\treps",
               "a\tkernel\t0.01\t1\t1\t0.01\t5\t1"), obs)
  summ <- file.path(dir, "summary.txt")
  writeLines(c("suite: PASS", "perf: PASS", "conformance: PASS"), summ)
  out <- file.path(dir, "out")
  dir.create(out)
  # `a` was observed this gate, so it can't be retired even if listed
  lib$perf_ratchet_run(b, obs, summ, out, commit = "abc", retired = c("gone", "a", "_calibration", "nope"))
  after <- jsonlite::fromJSON(paste(readLines(b), collapse = "\n"), simplifyVector = FALSE)
  expect_false("gone" %in% names(after))
  expect_true(all(c("a", "kept", "_calibration", "_calibration_transfer") %in% names(after)))
  expect_true("gone retired" %in% readLines(file.path(out, "perf_ratchet.txt")))
  expect_true("perf baseline: gone retired" %in% readLines(summ))

  # a gate that did not pass changes nothing
  e315_write_perf_baseline(b, c("a", "gone"))
  writeLines(c("suite: PASS", "perf: FAIL", "conformance: PASS"), summ)
  expect_null(lib$perf_ratchet_run(b, obs, summ, out, commit = "abc", retired = "gone"))
  expect_true("gone" %in% names(jsonlite::fromJSON(paste(readLines(b), collapse = "\n"), simplifyVector = FALSE)))
})

test_that("#315 extra, gate: a renamed benchmark passes the real gate script and its id is written for the ratchet", {
  e315_skip()
  sb <- e315_sandbox("real")
  e315_write_tsv(e315_suite_rows[, c("file", "test", "status")], e315_record(sb))
  e315_write_perf_baseline(file.path(sb$main, "scratchpad", "perf_baseline.json"),
                           c("bench_a", "bench_b", "bench_gone"))
  gate <- function() {
    out <- file.path(sb$parity, "gates", "demo-20990101T000000")
    r <- e315_run(sb, "tools/merge-gate", out)
    sp <- file.path(out, "summary.txt")
    r$summary <- if (file.exists(sp)) readLines(sp, warn = FALSE) else character()
    r$out <- out
    r
  }
  r <- gate()
  expect_false(r$status == 0L, info = paste(c(r$summary, r$output), collapse = "\n"))
  expect_true(any(grepl("^perf: FAIL.*bench_gone", r$summary)), info = paste(r$summary, collapse = "\n"))

  # the candidate edits the benchmarks file (here: the working tree against main)
  writeLines('test_that("perf: bench_b", { expect_true(TRUE) })',
             file.path(sb$main, "tests", "testthat", "test-perf-regression.R"))
  unlink(file.path(sb$parity, "gates"), recursive = TRUE)
  r2 <- gate()
  expect_identical(r2$status, 0L, info = paste(c(r2$summary, r2$output), collapse = "\n"))
  expect_true(any(grepl("^perf: PASS.*retired: bench_gone", r2$summary)), info = paste(r2$summary, collapse = "\n"))
  expect_identical(readLines(file.path(r2$out, "perf_retired.txt")), "bench_gone")
})

# #373: what the real gate script writes to the public summary for the 26.02
# build and the 26.10 deprecation check. `out` is what the stubbed
# `--compile-only` check prints, `rc` its exit; `dep_out` and `dep_rc` the same
# for the deprecation check.
e373_gate_with_build <- function(out, rc, dep_out = "deprecations: PASS (fixture)", dep_rc = 0L) {
  sb <- e315_sandbox("real", frame = parent.frame())
  e315_write_tsv(e315_suite_rows[, c("file", "test", "status")], e315_record(sb))
  stub <- file.path(sb$main, "tools", "check-deprecations")
  e315_exec(stub, c(
    "#!/usr/bin/env bash",
    'for a in "$@"; do if [[ "$a" == --compile-only ]]; then cat "$0.out"; exit "$(cat "$0.rc")"; fi; done',
    'cat "$0.dep-out"; exit "$(cat "$0.dep-rc")"'
  ))
  writeLines(out, paste0(stub, ".out"))
  writeLines(as.character(rc), paste0(stub, ".rc"))
  writeLines(dep_out, paste0(stub, ".dep-out"))
  writeLines(as.character(dep_rc), paste0(stub, ".dep-rc"))
  gate_out <- file.path(sb$parity, "gates", "demo-20990101T000000")
  r <- e315_run(sb, "tools/merge-gate", gate_out)
  sp <- file.path(gate_out, "summary.txt")
  r$summary <- if (file.exists(sp)) readLines(sp, warn = FALSE) else character()
  r$info <- paste(c(r$summary, "----", r$output), collapse = "\n")
  r
}

test_that("#373 extra, gate: a build line that says PASS with a non-zero exit is reported as that", {
  e315_skip()
  r <- e373_gate_with_build("build: PASS (compiled against libcudf 26.02.1)", 3L)
  expect_false(r$status == 0L, info = r$info)
  expect_true("build: FAIL (the check printed PASS but exited 3; see build-rapids2602.log)" %in% r$summary,
              info = r$info)
  expect_false(any(grepl("no verdict", r$summary, fixed = TRUE)), info = r$info)
  expect_false(any(startsWith(r$summary, "build: PASS")), info = r$info)
})

test_that("#373 extra, gate: the compiler errors in the summary carry no local path", {
  e315_skip()
  home <- Sys.getenv("HOME")
  skip_if(!nzchar(home) || identical(home, "/"), "no home directory to hide")
  r <- e373_gate_with_build(c(
    "/srv/ci/cuplr/.pixi/envs/rapids2602/include/cudf/strings/regex/regex_program.hpp:77:3: error: boom",
    paste0(home, "/scratch/inst/binding/src/ops_expr.cpp:146:34: error: no member named 'x'"),
    "ops_expr.cpp:9:1: error: already short",
    "build: FAIL (the build failed with 3 compiler errors; see the build log)"
  ), 2L)
  expect_false(r$status == 0L, info = r$info)
  expect_true(".../include/cudf/strings/regex/regex_program.hpp:77:3: error: boom" %in% r$summary, info = r$info)
  expect_true("src/ops_expr.cpp:146:34: error: no member named 'x'" %in% r$summary, info = r$info)
  expect_true("ops_expr.cpp:9:1: error: already short" %in% r$summary, info = r$info)
  expect_true("build: FAIL (the build failed with 3 compiler errors; see the build log)" %in% r$summary,
              info = r$info)
  expect_false(any(grepl(home, r$summary, fixed = TRUE)), info = r$info)
  expect_false(any(grepl("/srv/ci", r$summary, fixed = TRUE)), info = r$info)
})

test_that("#373 extra, gate: a fatal compiler error of the 26.02 build reaches the summary", {
  e315_skip()
  # a header only 26.10 has, and a compiler killed for lack of memory
  r <- e373_gate_with_build(c(
    "g++ -std=gnu++20 -c probe.cpp -o probe.o",
    "/tmp/tmp.Xy1/inst/binding/src/probe.cpp:1:10: fatal error: cudf/reduction/distinct_count.hpp: No such file or directory",
    "    1 | #include <cudf/reduction/distinct_count.hpp>",
    "compilation terminated.",
    "g++: fatal error: Killed signal terminated program cc1plus",
    "make: *** [Makefile:27: all] Error 1",
    "build: FAIL (the build failed with 2 compiler errors; see the build log)"
  ), 2L)
  expect_false(r$status == 0L, info = r$info)
  expect_true("build: FAIL (the build failed with 2 compiler errors; see the build log)" %in% r$summary,
              info = r$info)
  expect_true("src/probe.cpp:1:10: fatal error: cudf/reduction/distinct_count.hpp: No such file or directory" %in%
                r$summary, info = r$info)
  expect_true("g++: fatal error: Killed signal terminated program cc1plus" %in% r$summary, info = r$info)
  expect_false(any(grepl("-c probe.cpp|compilation terminated|Error 1|#include", r$summary)), info = r$info)
  expect_false(any(grepl("/tmp/tmp.Xy1", r$summary, fixed = TRUE)), info = r$info)
})

test_that("#373 extra, gate: a 26.10 check that fails without a deprecation call posts its compiler errors", {
  e315_skip()
  dep_line <- paste("deprecations: FAIL (the build failed with 1 compiler error and no call to a",
                    "deprecated declaration; see the build log)")
  r <- e373_gate_with_build("build: PASS (fixture)", 0L, dep_rc = 2L, dep_out = c(
    "/tmp/tmp.Xy2/inst/binding/src/ops_join.cpp:3:10: fatal error: cudf/join/mark_join.hpp: No such file or directory",
    "compilation terminated.",
    dep_line
  ))
  expect_false(r$status == 0L, info = r$info)
  expect_true(dep_line %in% r$summary, info = r$info)
  expect_true("src/ops_join.cpp:3:10: fatal error: cudf/join/mark_join.hpp: No such file or directory" %in%
                r$summary, info = r$info)
  expect_true("build: PASS (fixture)" %in% r$summary, info = r$info)
  expect_false(any(grepl("/tmp/tmp.Xy2", r$summary, fixed = TRUE)), info = r$info)
})

test_that("#373 extra, gate: a 26.10 check with deprecation calls posts only the call sites", {
  e315_skip()
  call <- "ops_a.cpp:5:3: error: 'f' is deprecated [-Werror=deprecated-declarations]"
  r <- e373_gate_with_build("build: PASS (fixture)", 0L, dep_rc = 2L, dep_out = c(
    call,
    "ops_b.cpp:9:1: error: 'g' was not declared in this scope",
    "deprecations: FAIL (1 calls to deprecated declarations, listed under 'deprecation diagnostics')"
  ))
  expect_false(r$status == 0L, info = r$info)
  expect_true(call %in% r$summary, info = r$info)
  expect_false(any(grepl("ops_b.cpp", r$summary, fixed = TRUE)), info = r$info)
})

test_that("#315 extra, tools/perf: runs the gate's perf check after the run, and retires an id with the same rule", {
  e315_skip()
  sb <- e315_sandbox()
  e315_write_perf_baseline(file.path(sb$main, "scratchpad", "perf_baseline.json"),
                           c("bench_a", "bench_b", "bench_gone"))
  r <- e315_run(sb, "tools/perf")
  expect_false(r$status == 0L, info = e315_info(r))
  expect_true(any(grepl("^perf: FAIL.*bench_gone", r$output)), info = e315_info(r))

  writeLines('test_that("perf: bench_b", { })', file.path(sb$main, "tests", "testthat", "test-perf-regression.R"))
  r2 <- e315_run(sb, "tools/perf")
  expect_identical(r2$status, 0L, info = e315_info(r2))
  expect_true(any(grepl("^perf: PASS.*retired: bench_gone", r2$output)), info = e315_info(r2))

  # a run that failed keeps its own status and is not looked at again
  writeLines("1", file.path(sb$fix, "perf.rc"))
  r3 <- e315_run(sb, "tools/perf")
  expect_identical(r3$status, 1L, info = e315_info(r3))
  expect_false(any(grepl("^perf: ", r3$output)))

  # the caller's --out is where the results go
  writeLines("0", file.path(sb$fix, "perf.rc"))
  res <- file.path(sb$t, "perf-results.tsv")
  r4 <- e315_run(sb, "tools/perf", c("--out", res))
  expect_identical(r4$status, 0L, info = e315_info(r4))
  expect_true(file.exists(res))
})

e315_perf_file <- function(dir, ids, wrap = character()) {
  lines <- vapply(ids, function(id) {
    t <- sprintf('test_that("perf: %s", { expect_no_perf_regression("%s", function() NULL) })', id, id)
    if (id %in% wrap) sprintf("if (FALSE) {\n%s\n}", t) else t
  }, "")
  writeLines(lines, file.path(dir, "tests", "testthat", "test-perf-regression.R"))
}

test_that("#315 extra, perf-gate: only an id the change removed from the benchmarks file is retired", {
  e315_skip()
  repo <- e315_perf_repo()
  e315_perf_file(repo, c("a", "b", "gone"))
  e315_git(repo, "add", "-A")
  e315_git(repo, "commit", "-q", "-m", shQuote("three benchmarks"))
  ids <- c("a", "b", "gone")

  # removed by the candidate: retired
  e315_perf_file(repo, c("a", "b"))
  r1 <- e315_perf_gate(repo, ids, e315_perf_rows, c("--base-ref", "main"))
  expect_identical(r1$status, 0L, info = paste(r1$output, collapse = "\n"))
  expect_identical(r1$retired, "gone")

  # still defined, but behind an `if` that is false: the file changed, the
  # benchmark did not run, and it is not retired
  e315_perf_file(repo, c("a", "b", "gone"), wrap = "gone")
  r2 <- e315_perf_gate(repo, ids, e315_perf_rows, c("--base-ref", "main"))
  expect_identical(r2$status, 3L, info = paste(r2$output, collapse = "\n"))
  expect_identical(r2$retired, character())
  expect_true(any(grepl("^perf: FAIL \\(1 baseline id\\(s\\) without a pass row: gone;.*still defined.*did not run.*: gone\\)",
                        r2$output)), info = paste(r2$output, collapse = "\n"))

  # the test renamed away but the call left behind: still defined
  writeLines(c('test_that("perf: a", { })', 'test_that("perf: b", { })',
               'test_that("perf: other", { expect_no_perf_regression("gone", function() NULL) })'),
             file.path(repo, "tests", "testthat", "test-perf-regression.R"))
  r3 <- e315_perf_gate(repo, ids, e315_perf_rows, c("--base-ref", "main"))
  expect_identical(r3$status, 3L, info = paste(r3$output, collapse = "\n"))
  expect_identical(r3$retired, character())

  # an id that is a prefix of a defined one is not "defined" by it
  e315_perf_file(repo, c("a", "b", "gone_too"))
  r4 <- e315_perf_gate(repo, ids, e315_perf_rows, c("--base-ref", "main"))
  expect_identical(r4$status, 0L, info = paste(r4$output, collapse = "\n"))
  expect_identical(r4$retired, "gone")
})

test_that("#315 extra, perf-gate: --main-ref lists a benchmark main added after the merge base, neither retired nor failed", {
  e315_skip()
  repo <- e315_perf_repo()
  e315_perf_file(repo, c("a", "b"))
  e315_git(repo, "add", "-A")
  e315_git(repo, "commit", "-q", "-m", shQuote("the branch point"))
  base <- e315_git(repo, "rev-parse", "HEAD")
  e315_perf_file(repo, c("a", "b", "on_main"))
  e315_git(repo, "add", "-A")
  e315_git(repo, "commit", "-q", "-m", shQuote("main adds a benchmark"))
  e315_git(repo, "checkout", "-q", "--detach", base)
  ids <- c("a", "b", "on_main")

  r <- e315_perf_gate(repo, ids, e315_perf_rows, c("--base-ref", base, "--main-ref", "main"))
  expect_identical(r$status, 0L, info = paste(r$output, collapse = "\n"))
  expect_identical(r$retired, character())
  expect_true(any(grepl("^perf: 1 baseline id\\(s\\) added on main after this branch.*merge origin/main.*: on_main$",
                        r$output)), info = paste(r$output, collapse = "\n"))
  expect_true("perf: PASS" %in% r$output, info = paste(r$output, collapse = "\n"))

  # the branch edits the file too: still not retired
  e315_perf_file(repo, c("a", "b", "c"))
  r2 <- e315_perf_gate(repo, ids, e315_perf_rows, c("--base-ref", base, "--main-ref", "main"))
  expect_identical(r2$status, 0L, info = paste(r2$output, collapse = "\n"))
  expect_identical(r2$retired, character())

  # without --main-ref (the gate's call) the same run retires it, as an id
  # defined nowhere in a changed file
  r3 <- e315_perf_gate(repo, ids, e315_perf_rows, c("--base-ref", base))
  expect_identical(r3$retired, "on_main")
})

test_that("#315 extra, tools/perf: a stale branch measures its own changes against the merge base", {
  e315_skip()
  sb <- e315_sandbox()
  main <- sb$main
  # the branch point defines bench_a and bench_x ...
  e315_perf_file(main, c("bench_a", "bench_x"))
  e315_git(main, "add", "-A")
  e315_git(main, "commit", "-q", "-m", shQuote("branch point"))
  at_branch <- e315_git(main, "rev-parse", "HEAD")
  # ... and main then added bench_c
  e315_perf_file(main, c("bench_a", "bench_x", "bench_c"))
  e315_git(main, "add", "-A")
  e315_git(main, "commit", "-q", "-m", shQuote("main adds bench_c"))
  e315_git(main, "push", "-q", "origin", "HEAD:main")
  e315_git(main, "checkout", "-q", "--detach", at_branch)
  e315_write_perf_baseline(file.path(main, "scratchpad", "perf_baseline.json"),
                           c("bench_a", "bench_b", "bench_x", "bench_c"))

  # the branch has not touched the file: bench_x is still defined and did not
  # run (a failure); bench_c is main's, listed, not a failure
  r <- e315_run(sb, "tools/perf")
  expect_identical(r$status, 3L, info = e315_info(r))
  expect_true(any(grepl("^perf: FAIL.*without a pass row: bench_x;", r$output)), info = e315_info(r))
  expect_true(any(grepl("added on main after this branch.*: bench_c$", r$output)), info = e315_info(r))

  # the branch removes bench_x: retired; bench_c still only listed
  e315_perf_file(main, "bench_a")
  r2 <- e315_run(sb, "tools/perf")
  expect_identical(r2$status, 0L, info = e315_info(r2))
  expect_true(any(grepl("^perf: PASS \\(1 baseline id\\(s\\) retired: bench_x;", r2$output)), info = e315_info(r2))
  expect_true(any(grepl("added on main after this branch.*: bench_c$", r2$output)), info = e315_info(r2))
  expect_false(any(grepl("retired: .*bench_c", r2$output)), info = e315_info(r2))
})

# =============================================================================
# tools/lib.sh and the hooks
# =============================================================================

test_that("#315 extra, lib.sh: CUPLYR_CHECK_NO_BINDING keeps the switch through a second sourcing", {
  e315_skip()
  lib <- file.path(e315_root(), "tools", "lib.sh")
  read <- function(env) {
    out <- withr::with_envvar(env, suppressWarnings(system2(
      "bash", c("-c", shQuote('source "$1"; source "$1"; printf "%s" "${CUPLYR_DISABLE_GPU-<unset>}"'),
                "s315", shQuote(lib)), stdout = TRUE, stderr = TRUE, timeout = 120)))
    list(status = as.integer(attr(out, "status") %||% 0L), out = as.character(out))
  }
  kept <- read(c(CUPLYR_DISABLE_GPU = "true", CUPLYR_CHECK_NO_BINDING = "1"))
  expect_identical(kept$out, "true", info = paste(kept$out, collapse = "\n"))
  cleared <- read(c(CUPLYR_DISABLE_GPU = "true", CUPLYR_CHECK_NO_BINDING = NA))
  expect_identical(cleared$out, "<unset>", info = paste(cleared$out, collapse = "\n"))
})

test_that("#315 extra, tools/check: --no-gpu exports the switch with CUPLYR_CHECK_NO_BINDING, the GPU run neither", {
  e315_skip()
  path <- file.path(e315_root(), "tools", "check")
  skip_if_not(file.exists(path), "tools/check not available")
  src <- readLines(path, warn = FALSE)
  # the first branch that `--no-gpu` takes (the settings), up to its `else`
  start <- grep("^if \\$no_gpu; then$", src)
  expect_gte(length(start), 1L)
  rest <- src[(start[[1]] + 1L):length(src)]
  stop_at <- grep("^(else|fi)$", rest)[[1]]
  no_gpu <- rest[seq_len(stop_at - 1L)]
  expect_true("  export CUPLYR_DISABLE_GPU=true" %in% no_gpu, info = paste(no_gpu, collapse = "\n"))
  expect_true("  export CUPLYR_CHECK_NO_BINDING=1" %in% no_gpu, info = paste(no_gpu, collapse = "\n"))
  # nowhere else does the script export them
  others <- src[-((start[[1]] + 1L):(start[[1]] + stop_at))]
  expect_false(any(grepl("^\\s*export (CUPLYR_CHECK_NO_BINDING|CUPLYR_DISABLE_GPU)\\b", others)))

  # and what the GPU-lock wrapper is handed, on a copy with stubs
  t <- normalizePath(withr::local_tempdir("cuplyr315c-"))
  e315_git(t, "init", "-q", "-b", "main")
  dir.create(file.path(t, "tools"))
  stopifnot(all(file.copy(file.path(e315_root(), "tools", c("check", "lib.sh")), file.path(t, "tools"),
                          copy.mode = TRUE)))
  e315_exec(file.path(t, "tools", "gpu-run"), c(
    "#!/usr/bin/env bash",
    'printf "DISABLE=%s NOBINDING=%s\\n" "${CUPLYR_DISABLE_GPU-<unset>}" "${CUPLYR_CHECK_NO_BINDING-<unset>}"'))
  e315_exec(file.path(t, "bin", "Rscript"), c("#!/usr/bin/env bash", "exit 0"))
  out <- withr::with_envvar(
    c(PATH = paste(file.path(t, "bin"), Sys.getenv("PATH"), sep = .Platform$path.sep),
      CUPLYR_ENV_ACTIVE = "1", CUPLYR_DISABLE_GPU = NA, CUPLYR_CHECK_NO_BINDING = NA),
    suppressWarnings(system2("bash", c(shQuote(file.path(t, "tools", "check")), "--out", shQuote(file.path(t, "out")),
                                       "--no-gpu"), stdout = TRUE, stderr = TRUE, timeout = 120)))
  expect_null(attr(out, "status"))
  expect_true("DISABLE=true NOBINDING=1" %in% out, info = paste(out, collapse = "\n"))
})

e315_hook <- function(hook, input) {
  path <- normalizePath(file.path(e315_root(), ".claude", "hooks", hook), mustWork = FALSE)
  if (!file.exists(path)) testthat::skip(paste(hook, "is not present (build-ignored)"))
  skip_if(!nzchar(Sys.which("jq")), "jq is not available")
  json <- as.character(jsonlite::toJSON(list(tool_input = input), auto_unbox = TRUE))
  out <- suppressWarnings(system2("bash", shQuote(path), input = json, stdout = TRUE, stderr = TRUE, timeout = 60))
  status <- attr(out, "status")
  if (is.null(status)) 0L else as.integer(status)
}

test_that("#315 extra, hooks: the suite record and its commit are guarded like the conformance baseline", {
  e315_skip()
  for (f in c("suite_baseline.tsv", "suite_baseline.commit", "conformance_baseline.tsv")) {
    expect_identical(e315_hook("guard-files.sh", list(file_path = file.path("/x/scratchpad/parity", f))), 2L, info = f)
  }
  expect_identical(e315_hook("guard-files.sh", list(file_path = "/x/scratchpad/parity/state.md")), 0L)
  expect_identical(e315_hook("guard-files.sh", list(file_path = "/x/tests/testthat/test-suite_baseline_x.R")), 0L)

  for (cmd in c("cp /tmp/x scratchpad/parity/suite_baseline.tsv",
                "echo abc > scratchpad/parity/suite_baseline.commit",
                "mv x /home/theo/cuplr/scratchpad/parity/suite_baseline.tsv",
                "sed -i s/a/b/ scratchpad/parity/suite_baseline.tsv")) {
    expect_identical(e315_hook("guard-bash.sh", list(command = cmd)), 2L, info = cmd)
  }
  for (cmd in c("cat scratchpad/parity/suite_baseline.tsv", "wc -l scratchpad/parity/suite_baseline.commit",
                "diff scratchpad/parity/suite_baseline.tsv /tmp/y")) {
    expect_identical(e315_hook("guard-bash.sh", list(command = cmd)), 0L, info = cmd)
  }
})
