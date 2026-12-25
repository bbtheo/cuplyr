# #315 items 2, 3, 4, 5 and 6, end to end in a sandbox: tools/ci-checks,
# tools/merge-queue and tools/merge-gate run on a throwaway copy of tools/ in
# temporary git repositories. Nothing reaches GitHub, the GPU or a real
# baseline:
#
#   <t>/origin.git            a bare repository standing in for GitHub's copy
#   <t>/cuplr                 the "main checkout" (detached), with tools/ copied
#                             from this worktree and scratchpad/parity/ of its own
#   <t>/cuplr-wt/_integration the integration worktree on main (queue tests)
#   <t>/bin                   first on PATH: a fake `gh` (answers from <t>/gh,
#                             logs every call; a status POST goes to
#                             <t>/gh/statuses.tsv), a `sleep` that only logs, and
#                             an `Rscript` that answers tools/run-tests.R,
#                             tools/run-dplyr-conformance.R and
#                             tools/conformance-gate.R from fixtures and runs
#                             the real Rscript for everything else
#
# Stubs committed in the sandbox: tools/gpu-run (runs the command, no lock, no
# pixi), tools/check-deprecations, tools/perf-ratchet, and for the queue tests
# tools/merge-gate (the fixture's verdict and artifacts). GH_TOKEN and
# GH_CONFIG_DIR point at nothing, so even a real gh could not post.
#
# The fake gh answers what the scripts ask through the REST API:
#   gh api repos/{owner}/{repo}/commits/<sha>/check-runs   (<t>/gh/check-runs[-n].json)
#   gh api repos/{owner}/{repo}/commits/<sha>/status       (<t>/gh/status[-n].json)
#   gh api repos/{owner}/{repo}/commits/<sha>/statuses     (the same, as a list)
#   gh api -X POST repos/{owner}/{repo}/statuses/<sha> -f state=.. -f context=.. -f description=..
#   gh pr list | view | comment | merge
# one page per call, applying --jq when given (and nothing else: no --slurp,
# no --template, no `gh pr checks`). check-runs-<n>.json answers the n-th
# query, the last one present repeating, so a check can go from pending to
# done. `gh pr merge` squash-merges feat/demo onto origin's main, unless
# <t>/gh/refuse-merge exists.
#
# tools/ci-checks [--known <tsv>] <sha>: exit 0 = every check on the commit is
# done and none failed (apart from the known list, `name<TAB>reason`), 1 = a
# check failed, 2 = a check is still pending after the wait, 3 = can't decide.
# The wait is CUPLYR_CI_WAIT_SECONDS (polled every CUPLYR_CI_POLL_SECONDS),
# counted in polls, not by the clock; our own gpu-gate status never counts.
#
# The new exit code of tools/merge-queue: 9 = the gate passed, but a check on
# the head failed or is still pending; nothing merged.

s315_root <- function() {
  normalizePath(testthat::test_path("..", ".."), mustWork = FALSE)
}

s315_skip <- function() {
  root <- s315_root()
  skip_if_not(file.exists(file.path(root, "DESCRIPTION")) &&
                file.exists(file.path(root, "tools", "lib.sh")),
              "source tree not available in this test context")
  for (b in c("bash", "git", "jq", "flock")) {
    skip_if(!nzchar(Sys.which(b)), paste(b, "not found"))
  }
}

s315_exec <- function(path, lines) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  writeLines(lines, path)
  Sys.chmod(path, "755")
}

s315_git <- function(dir, ...) {
  out <- suppressWarnings(system2("git", c("-C", shQuote(dir), ...), stdout = TRUE, stderr = TRUE))
  if (!is.null(attr(out, "status")) && attr(out, "status") != 0L) {
    stop("git ", paste(c(...), collapse = " "), " failed: ", paste(out, collapse = "\n"), call. = FALSE)
  }
  out
}

s315_fake_gh <- c(
  "#!/usr/bin/env bash",
  "# Fake gh for test-parity-315-gate-sandbox.R. Never reaches GitHub.",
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
  '# seq_json <base> <default>: <base>-<n>.json for the n-th call, the last present one repeating',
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
  '    head="$(git -C "$S315_MAIN" rev-parse feat/demo)"',
  '    answer "{\\"number\\": 42, \\"isDraft\\": false, \\"state\\": \\"OPEN\\", \\"headRefName\\": \\"feat/demo\\", \\"baseRefName\\": \\"main\\", \\"headRefOid\\": \\"$head\\", \\"mergeStateStatus\\": \\"CLEAN\\"}" ;;',
  '  "pr comment")',
  '    n=$(( $(ls "$d"/comment-*.md 2>/dev/null | wc -l) + 1 ))',
  '    if [[ "$body_file" == "-" ]]; then cat > "$d/comment-$n.md"',
  '    elif [[ -n "$body_file" ]]; then cat "$body_file" > "$d/comment-$n.md"',
  '    else printf "%s\\n" "$body" > "$d/comment-$n.md"; fi ;;',
  '  "pr merge")',
  '    if [[ -f "$d/refuse-merge" ]]; then echo "GraphQL: the merge was refused (fake)" >&2; exit 1; fi',
  '    c="$d/merge-clone"; rm -rf "$c"',
  '    git clone -q "$S315_ORIGIN" "$c" &&',
  '      git -C "$c" -c user.name=s315 -c user.email=s315@example.invalid merge -q --squash origin/feat/demo &&',
  '      git -C "$c" -c user.name=s315 -c user.email=s315@example.invalid commit -q -m "squash (#42)" &&',
  '      git -C "$c" push -q origin HEAD:main || exit 1',
  '    echo merged >> "$d/merges.log" ;;',
  '  api\\ *)',
  '    [[ -f "$d/api-fail" ]] && { echo "HTTP 502: Bad Gateway (fake)" >&2; exit 1; }',
  '    path=""',
  '    for a in "${args[@]:1}"; do case "$a" in repos/*|/repos/*) path="$a"; break ;; esac; done',
  '    case "$path" in',
  '      */commits/*/check-runs*) answer "$(seq_json check-runs \'{"total_count": 0, "check_runs": []}\')" ;;',
  '      */commits/*/statuses*) answer "$(seq_json status \'{"state": "success", "statuses": []}\' | jq \'.statuses\')" ;;',
  '      */commits/*/status*) answer "$(seq_json status \'{"state": "success", "statuses": []}\')" ;;',
  '      */statuses/*)',
  '        printf "%s\\t%s\\t%s\\t%s\\n" "${path##*/}" "$(field state)" "$(field context)" "$(field description)" >> "$d/statuses.tsv"',
  '        answer \'{"id": 1}\' ;;',
  '      *) echo "fake gh: unhandled api path: $path" >&2; exit 1 ;;',
  '    esac ;;',
  '  *) echo "fake gh: unhandled command: $*" >&2; exit 1 ;;',
  'esac'
)

s315_fake_sleep <- c(
  "#!/usr/bin/env bash",
  'echo "${1:-}" >> "$S315_GH/sleep.log"'
)

s315_fake_rscript <- c(
  "#!/usr/bin/env bash",
  "# Rscript for the sandbox: fixture answers for the GPU runs, the real Rscript otherwise.",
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

s315_gpu_run_stub <- c(
  "#!/usr/bin/env bash",
  "# sandbox stub: no lock, no pixi; run what follows --",
  'while [[ $# -gt 0 && "$1" != "--" ]]; do shift; done',
  "shift",
  'exec "$@"'
)

s315_gate_stub <- c(
  "#!/usr/bin/env bash",
  "# sandbox stub of the gate: the fixture's verdict and artifacts, no GPU",
  'out="$1"; mkdir -p "$out"',
  'fix="$S315_FIX"',
  'printf "%s %s\\n" "$(git rev-parse HEAD)" "$(git rev-parse main)" > "$fix/gate-ran-on"',
  'cp "$fix/gate-summary.txt" "$out/summary.txt"',
  'cp "$fix/suite.tsv" "$out/suite.tsv"',
  'cp "$fix/conformance.tsv" "$out/conformance.tsv"',
  'printf "id\\tcalibration\\tcurrent_s\\traw_scale\\tscale\\tobserved_s\\titerations\\treps\\n" > "$out/perf_observations.tsv"',
  'cat "$out/summary.txt"',
  'exit "$(cat "$fix/gate.rc" 2>/dev/null || echo 0)"'
)

# #373: tools/check-deprecations in the sandbox. Every call's arguments go to
# <fix>/checks.log. A call with --compile-only is the minimum-RAPIDS build
# (mode "build"), any other the deprecation check (mode "deprecations"); each
# prints <fix>/<mode>-check.out and exits with <fix>/<mode>-check.rc when
# present, a PASS line and 0 otherwise. With <fix>/overlap-check present, each
# mode marks its start and waits (up to 10 s, with the real sleep) for the
# other's, then writes "saw" or "alone" to <fix>/overlap-<mode>: run one after
# the other, the first one finds itself alone.
s315_check_stub <- c(
  "#!/usr/bin/env bash",
  "# sandbox stub of tools/check-deprecations: the fixture's verdict per mode",
  'fix="$S315_FIX"',
  'echo "$*" >> "$fix/checks.log"',
  'mode=deprecations',
  'for a in "$@"; do if [[ "$a" == --compile-only ]]; then mode=build; fi; done',
  'if [[ -f "$fix/overlap-check" ]]; then',
  '  other=build; if [[ $mode == build ]]; then other=deprecations; fi',
  '  touch "$fix/started-$mode"; seen=alone',
  '  for i in $(seq 1 100); do',
  '    if [[ -f "$fix/started-$other" ]]; then seen=saw; break; fi',
  '    command -p sleep 0.1',
  '  done',
  '  echo "$seen" > "$fix/overlap-$mode"',
  'fi',
  'if [[ -f "$fix/$mode-check.out" ]]; then cat "$fix/$mode-check.out"',
  'elif [[ $mode == build ]]; then echo "build: PASS (fixture)"',
  'else echo "deprecations: PASS (fixture)"; fi',
  'exit "$(cat "$fix/$mode-check.rc" 2>/dev/null || echo 0)"'
)

s315_suite_rows <- data.frame(
  file = c("test-a.R", "test-a.R", "test-b.R", "test-a.R@sorted0"),
  test = c("a1", "a2", "b1", "a1"),
  status = c("pass", "pass", "skip", "pass"),
  seconds = "0.1", file_seconds = "1", shard = c("1", "1", "2", "sorted0"),
  stringsAsFactors = FALSE
)

s315_write_tsv <- function(df, path) {
  utils::write.table(df, path, sep = "\t", quote = FALSE, row.names = FALSE)
}

s315_read_tsv <- function(path) {
  utils::read.delim(path, sep = "\t", quote = "", stringsAsFactors = FALSE,
                    colClasses = "character", na.strings = character(), comment.char = "")
}

s315_perf_entry <- function(s = 0.01) {
  list(median_s = s, recorded_at = "x", commit = "x", iterations = 5)
}

s315_write_perf_baseline <- function(path, ids) {
  b <- stats::setNames(lapply(ids, function(i) s315_perf_entry()), ids)
  b[["_calibration"]] <- s315_perf_entry()
  b[["_calibration_transfer"]] <- s315_perf_entry()
  writeLines(jsonlite::toJSON(b, auto_unbox = TRUE, pretty = TRUE, digits = NA), path)
}

# Build a sandbox. gate = "stub": tools/merge-gate is the stub (queue tests);
# "real": the worktree's own (gate tests). Returns paths and the env to run with.
s315_sandbox <- function(gate = c("stub", "real"), frame = parent.frame()) {
  gate <- match.arg(gate)
  skip_if_not_installed("jsonlite")
  t <- normalizePath(withr::local_tempdir("cuplyr315g-", .local_envir = frame))
  bin <- file.path(t, "bin")
  gh <- file.path(t, "gh")
  fix <- file.path(t, "fix")
  for (d in c(bin, gh, fix, file.path(t, "ghconfig"))) dir.create(d)
  s315_exec(file.path(bin, "gh"), s315_fake_gh)
  s315_exec(file.path(bin, "sleep"), s315_fake_sleep)
  s315_exec(file.path(bin, "Rscript"), s315_fake_rscript)

  origin <- file.path(t, "origin.git")
  main <- file.path(t, "cuplr")
  s315_git(t, "init", "-q", "--bare", "-b", "main", shQuote(origin))
  dir.create(main)
  s315_git(main, "init", "-q", "-b", "main")
  s315_git(main, "config", "user.name", "s315")
  s315_git(main, "config", "user.email", "s315@example.invalid")
  s315_git(main, "config", "commit.gpgsign", "false")

  tools_src <- list.files(file.path(s315_root(), "tools"), full.names = TRUE)
  tools_src <- tools_src[!dir.exists(tools_src)]
  dir.create(file.path(main, "tools"))
  ok <- file.copy(tools_src, file.path(main, "tools"), copy.mode = TRUE)
  stopifnot(all(ok))
  s315_exec(file.path(main, "tools", "gpu-run"), s315_gpu_run_stub)
  s315_exec(file.path(main, "tools", "check-deprecations"), s315_check_stub)
  s315_exec(file.path(main, "tools", "perf-ratchet"),
            c("#!/usr/bin/env bash", 'echo "perf-ratchet $*" >> "$S315_FIX/ratchet.log"'))
  if (gate == "stub") s315_exec(file.path(main, "tools", "merge-gate"), s315_gate_stub)
  dir.create(file.path(main, "tests", "testthat"), recursive = TRUE)
  writeLines('test_that("a1", { expect_true(TRUE) })', file.path(main, "tests", "testthat", "test-a.R"))
  writeLines('test_that("b1", { expect_true(TRUE) })', file.path(main, "tests", "testthat", "test-b.R"))
  writeLines("scratchpad/", file.path(main, ".gitignore"))
  s315_git(main, "add", "-A")
  s315_git(main, "commit", "-q", "-m", "base")
  s315_git(main, "remote", "add", "origin", shQuote(origin))
  s315_git(main, "push", "-q", "origin", "main")

  # the feature branch and its pull request's commit
  s315_git(main, "checkout", "-q", "-b", "feat/demo")
  writeLines("a feature", file.path(main, "feature.txt"))
  s315_git(main, "add", "feature.txt")
  s315_git(main, "commit", "-q", "-m", shQuote("feat: demo"))
  feat_sha <- s315_git(main, "rev-parse", "HEAD")
  s315_git(main, "push", "-q", "origin", "feat/demo")
  s315_git(main, "checkout", "-q", "--detach", "main")

  integ <- file.path(t, "cuplr-wt", "_integration")
  if (gate == "stub") {
    dir.create(dirname(integ))
    s315_git(main, "worktree", "add", "-q", shQuote(integ), "main")
  }

  parity <- file.path(main, "scratchpad", "parity")
  dir.create(file.path(parity, "features"), recursive = TRUE)
  writeLines(c("feat: demo", "", "A demo feature."), file.path(parity, "features", "demo.commit.txt"))
  writeLines(feat_sha, file.path(parity, "features", "demo.protected"))
  writeLines(c("file\ttest\tstatus", "test-x.R\tx\tpass"), file.path(parity, "conformance_baseline.tsv"))
  writeLines(c("file\ttest\tstatus", "test-x.R\tx\tpass"), file.path(fix, "conformance.tsv"))

  # the gate's fixtures
  s315_write_tsv(s315_suite_rows, file.path(fix, "suite.tsv"))
  writeLines(c("suite: 2 files in 2 parallel shard(s)",
               "sorted0 route hits: arrange=1 window=2 summarise=3 distinct=4 n_distinct=5",
               "", "RESULT: 3 pass, 0 fail, 0 error, 1 skip"),
             file.path(fix, "suite.log"))
  writeLines(c("deprecations: PASS (fixture)", "suite: PASS", "RESULT: 3 pass, 0 fail, 0 error, 1 skip",
               "perf: PASS", "conformance: PASS (fixture)"),
             file.path(fix, "gate-summary.txt"))
  s315_write_tsv(data.frame(
    file = "test-perf-regression.R",
    test = c("perf: bench_a", "perf: bench_b", "perf: brand_new"),
    status = c("pass", "pass", "skip"), seconds = "1", file_seconds = "3", shard = "1",
    stringsAsFactors = FALSE), file.path(fix, "perf.tsv"))
  writeLines("RESULT: 2 pass, 0 fail, 0 error, 1 skip", file.path(fix, "perf.log"))
  writeLines(c("id\tcalibration\tcurrent_s\traw_scale\tscale\tobserved_s\titerations\treps",
               "bench_a\tkernel\t0.01\t1\t1\t0.01\t5\t1",
               "bench_b\tkernel\t0.01\t1\t1\t0.01\t5\t1",
               "brand_new\tkernel\t0.01\t1\t1\t0.01\t5\t1"),
             file.path(fix, "perf_observations.tsv"))
  s315_write_perf_baseline(file.path(main, "scratchpad", "perf_baseline.json"), c("bench_a", "bench_b"))

  env <- c(
    PATH = paste(bin, R.home("bin"), Sys.getenv("PATH"), sep = .Platform$path.sep),
    S315_GH = gh, S315_FIX = fix, S315_MAIN = main, S315_ORIGIN = origin,
    S315_RSCRIPT = file.path(R.home("bin"), "Rscript"),
    GH_TOKEN = "s315-not-a-token", GITHUB_TOKEN = "s315-not-a-token",
    GH_ENTERPRISE_TOKEN = NA, GH_HOST = NA,
    GH_CONFIG_DIR = file.path(t, "ghconfig"), GH_PROMPT_DISABLED = "1",
    GIT_TERMINAL_PROMPT = "0",
    CUPLYR_CI_WAIT_SECONDS = "60", CUPLYR_CI_POLL_SECONDS = "30",
    CUPLYR_GPU_LOCK_HELD = NA, CUPLYR_SUITE_RECORD_INIT = NA,
    CUPLYR_PERF_BASELINE = NA, CUPLYR_PERF_OBSERVATIONS = NA, CUPLYR_PERF_RECORD = NA
  )
  list(t = t, main = main, integ = integ, origin = origin, gh = gh, fix = fix,
       parity = parity, feat_sha = feat_sha, env = env)
}

# Run a sandbox script (path relative to the sandbox main checkout) with args.
s315_run <- function(sb, script, args = character(), env = character(), wd = sb$main) {
  vars <- sb$env
  vars[names(env)] <- env
  out <- withr::with_dir(wd, withr::with_envvar(vars, suppressWarnings(system2(
    "bash", c(shQuote(file.path(sb$main, script)), vapply(args, shQuote, "")),
    stdout = TRUE, stderr = TRUE))))
  list(status = as.integer(attr(out, "status") %||% 0L), output = as.character(out))
}

s315_info <- function(r) paste(r$output, collapse = "\n")

# The fake gh's log of status posts: sha, state, context, description.
s315_statuses <- function(sb) {
  p <- file.path(sb$gh, "statuses.tsv")
  if (!file.exists(p)) {
    return(data.frame(sha = character(), state = character(), context = character(),
                      description = character(), stringsAsFactors = FALSE))
  }
  x <- utils::read.delim(p, sep = "\t", quote = "", header = FALSE, stringsAsFactors = FALSE,
                         colClasses = "character", na.strings = character(), comment.char = "")
  names(x) <- c("sha", "state", "context", "description")[seq_len(ncol(x))]
  x
}

s315_gate_statuses <- function(sb) {
  s <- s315_statuses(sb)
  s[s$context == "gpu-gate", , drop = FALSE]
}

s315_calls <- function(sb) {
  p <- file.path(sb$gh, "calls.log")
  if (file.exists(p)) readLines(p, warn = FALSE) else character()
}

s315_merged <- function(sb) any(grepl("^gh \\[pr\\] \\[merge\\]", s315_calls(sb)))

s315_check_runs <- function(...) {
  runs <- list(...)
  jsonlite::toJSON(list(total_count = length(runs), check_runs = runs), auto_unbox = TRUE,
                   null = "null")
}

s315_run_obj <- function(name, status = "completed", conclusion = "success") {
  list(name = name, status = status, conclusion = if (is.null(conclusion)) NULL else conclusion)
}

s315_set_checks <- function(sb, json, n = NULL) {
  f <- if (is.null(n)) "check-runs.json" else sprintf("check-runs-%d.json", n)
  writeLines(json, file.path(sb$gh, f))
}

s315_set_status <- function(sb, statuses) {
  writeLines(jsonlite::toJSON(list(state = "success", statuses = statuses), auto_unbox = TRUE),
             file.path(sb$gh, "status.json"))
}

s315_green <- function() {
  s315_check_runs(s315_run_obj("ubuntu-latest (release)"),
                  s315_run_obj("ubuntu-latest (devel)", conclusion = "neutral"),
                  s315_run_obj("macos-latest (release)", conclusion = "skipped"))
}

s315_main7 <- function(sb) substr(s315_git(sb$origin, "rev-parse", "main"), 1L, 7L)

# =============================================================================
# tools/ci-checks
# =============================================================================

s315_ci <- function(sb, args = character(), env = character()) {
  s315_run(sb, "tools/ci-checks", c(args, sb$feat_sha), env = env)
}

test_that("#315 ci-checks: done and green, neutral or skipped passes; gpu-gate is ignored", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_green())
  s315_set_status(sb, list(list(context = "gpu-gate", state = "failure"),
                           list(context = "ci/other", state = "success")))
  r <- s315_ci(sb)
  expect_identical(r$status, 0L, info = s315_info(r))
  expect_true(any(grepl("check-runs", s315_calls(sb), fixed = TRUE)))
  expect_true(any(grepl(sb$feat_sha, s315_calls(sb), fixed = TRUE)))
})

test_that("#315 ci-checks: a failed check run fails and is named", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_check_runs(s315_run_obj("ubuntu-latest (release)"),
                                      s315_run_obj("macos-latest (release)", conclusion = "failure")))
  r <- s315_ci(sb)
  expect_identical(r$status, 1L, info = s315_info(r))
  expect_true(any(grepl("macos-latest (release)", r$output, fixed = TRUE)), info = s315_info(r))
})

test_that("#315 ci-checks: cancelled, timed out, action required, startup failure and stale fail", {
  s315_skip()
  for (concl in c("cancelled", "timed_out", "action_required", "startup_failure", "stale")) {
    sb <- s315_sandbox()
    s315_set_checks(sb, s315_check_runs(s315_run_obj("ubuntu-latest (release)"),
                                        s315_run_obj("the job", conclusion = concl)))
    r <- s315_ci(sb)
    expect_identical(r$status, 1L, info = paste(concl, s315_info(r)))
  }
})

test_that("#315 ci-checks: a failing commit status other than gpu-gate fails", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_green())
  s315_set_status(sb, list(list(context = "ci/external", state = "failure")))
  r <- s315_ci(sb)
  expect_identical(r$status, 1L, info = s315_info(r))
  expect_true(any(grepl("ci/external", r$output, fixed = TRUE)), info = s315_info(r))
})

test_that("#315 ci-checks: a failure on the known list is accepted and said so", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_check_runs(s315_run_obj("ubuntu-latest (release)"),
                                      s315_run_obj("macos-latest (release)", conclusion = "failure")))
  known <- file.path(sb$t, "known.tsv")
  writeLines(c("name\treason", "macos-latest (release)\tissue 255: the macOS job fails on main"), known)
  r <- s315_ci(sb, c("--known", known))
  expect_identical(r$status, 0L, info = s315_info(r))
  expect_true(any(grepl("known", r$output, ignore.case = TRUE)), info = s315_info(r))
})

test_that("#315 ci-checks: a known-list row without a reason can't decide (exit 3)", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_green())
  known <- file.path(sb$t, "known.tsv")
  writeLines(c("name\treason", "macos-latest (release)\t"), known)
  r <- s315_ci(sb, c("--known", known))
  expect_identical(r$status, 3L, info = s315_info(r))
})

test_that("#315 ci-checks: a pending check is waited for and then counts", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_check_runs(s315_run_obj("ubuntu-latest (release)", status = "in_progress",
                                                   conclusion = NULL)), n = 1L)
  s315_set_checks(sb, s315_check_runs(s315_run_obj("ubuntu-latest (release)")), n = 2L)
  r <- s315_ci(sb)
  expect_identical(r$status, 0L, info = s315_info(r))
  expect_true(file.exists(file.path(sb$gh, "sleep.log")))

  sb2 <- s315_sandbox()
  s315_set_checks(sb2, s315_check_runs(s315_run_obj("ubuntu-latest (release)", status = "queued",
                                                    conclusion = NULL)), n = 1L)
  s315_set_checks(sb2, s315_check_runs(s315_run_obj("ubuntu-latest (release)", conclusion = "failure")),
                  n = 2L)
  r2 <- s315_ci(sb2)
  expect_identical(r2$status, 1L, info = s315_info(r2))
})

test_that("#315 ci-checks: a check still pending after the wait is exit 2, after a bounded number of polls", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_check_runs(s315_run_obj("ubuntu-latest (release)"),
                                      s315_run_obj("macos-latest (release)", status = "in_progress",
                                                   conclusion = NULL)))
  r <- s315_ci(sb, env = c(CUPLYR_CI_WAIT_SECONDS = "120", CUPLYR_CI_POLL_SECONDS = "60"))
  expect_identical(r$status, 2L, info = s315_info(r))
  expect_true(any(grepl("macos-latest (release)", r$output, fixed = TRUE)), info = s315_info(r))
  expect_true(any(grepl("pending", r$output, ignore.case = TRUE)), info = s315_info(r))
  queries <- sum(grepl("check-runs", s315_calls(sb), fixed = TRUE))
  expect_gte(queries, 2L)
  expect_lte(queries, 5L)
  slept <- as.numeric(readLines(file.path(sb$gh, "sleep.log"), warn = FALSE))
  expect_lte(sum(slept), 180)

  # no wait at all: one look, then exit 2
  sb2 <- s315_sandbox()
  s315_set_checks(sb2, s315_check_runs(s315_run_obj("macos-latest (release)", status = "queued",
                                                    conclusion = NULL)))
  r2 <- s315_ci(sb2, env = c(CUPLYR_CI_WAIT_SECONDS = "0"))
  expect_identical(r2$status, 2L, info = s315_info(r2))
})

test_that("#315 ci-checks: a failing GitHub query can't decide (exit 3)", {
  s315_skip()
  sb <- s315_sandbox()
  file.create(file.path(sb$gh, "api-fail"))
  r <- s315_ci(sb)
  expect_identical(r$status, 3L, info = s315_info(r))
})

test_that("#315 ci-checks: the repository's known list exists, with a reason on every row", {
  s315_skip()
  path <- file.path(s315_root(), "tools", "ci-known-failures.tsv")
  expect_true(file.exists(path))
  k <- s315_read_tsv(path)
  expect_identical(names(k)[1:2], c("name", "reason"))
  expect_true(all(nzchar(trimws(k$reason))))
})

# =============================================================================
# tools/merge-queue
# =============================================================================

s315_queue <- function(sb, args = "demo", env = character()) {
  s315_run(sb, "tools/merge-queue", args, env = env)
}

s315_record <- function(sb) file.path(sb$parity, "suite_baseline.tsv")

test_that("#315 queue: a passing gate with green checks merges, and the success names the gated main", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_green())
  main7 <- s315_main7(sb)
  # an older record, which the ratchet replaces
  writeLines(c("file\ttest\tstatus", "test-old.R\told\tpass"), s315_record(sb))
  r <- s315_queue(sb)
  expect_identical(r$status, 0L, info = s315_info(r))
  expect_true(s315_merged(sb))
  expect_true(any(grepl("check-runs", s315_calls(sb), fixed = TRUE)))
  st <- s315_gate_statuses(sb)
  expect_gte(nrow(st), 1L)
  expect_identical(st$state[[nrow(st)]], "success")
  expect_true(grepl(main7, st$description[[nrow(st)]], fixed = TRUE), info = st$description[[nrow(st)]])
  expect_true(all(nchar(st$description) <= 140L))
  expect_false(identical(s315_main7(sb), main7))

  # item 4: the record now holds this gate's results
  expect_true(file.exists(s315_record(sb)))
  rec <- s315_read_tsv(s315_record(sb))
  expect_identical(rec[, c("file", "test", "status")], s315_suite_rows[, c("file", "test", "status")])
})

test_that("#315 queue: a failed check on the head stops the merge with exit 9", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_check_runs(s315_run_obj("ubuntu-latest (release)"),
                                      s315_run_obj("macos-latest (release)", conclusion = "failure")))
  main7 <- s315_main7(sb)
  r <- s315_queue(sb)
  expect_identical(r$status, 9L, info = s315_info(r))
  expect_false(s315_merged(sb))
  expect_identical(s315_main7(sb), main7)
  expect_true(any(grepl("macos-latest (release)", r$output, fixed = TRUE)), info = s315_info(r))
  st <- s315_gate_statuses(sb)
  expect_gte(nrow(st), 1L)
  expect_false(identical(st$state[[nrow(st)]], "success"))
  expect_true(grepl(main7, st$description[[nrow(st)]], fixed = TRUE), info = st$description[[nrow(st)]])
  expect_true(all(nchar(st$description) <= 140L))
  expect_false(file.exists(s315_record(sb)))
})

test_that("#315 queue: a check still pending after the wait stops the merge with exit 9", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_check_runs(s315_run_obj("ubuntu-latest (release)", status = "in_progress",
                                                   conclusion = NULL)))
  main7 <- s315_main7(sb)
  r <- s315_queue(sb)
  expect_identical(r$status, 9L, info = s315_info(r))
  expect_false(s315_merged(sb))
  expect_identical(s315_main7(sb), main7)
  expect_true(any(grepl("pending", r$output, ignore.case = TRUE)), info = s315_info(r))
  st <- s315_gate_statuses(sb)
  expect_false(identical(st$state[[nrow(st)]], "success"))
  expect_false(file.exists(s315_record(sb)))
})

test_that("#315 queue: --no-merge never posts success; it posts pending naming the gated main", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_green())
  main7 <- s315_main7(sb)
  r <- s315_queue(sb, c("--no-merge", "demo"))
  expect_identical(r$status, 0L, info = s315_info(r))
  expect_false(s315_merged(sb))
  st <- s315_gate_statuses(sb)
  expect_gte(nrow(st), 1L)
  expect_false(any(st$state == "success"))
  expect_identical(st$state[[nrow(st)]], "pending")
  expect_true(grepl(main7, st$description[[nrow(st)]], fixed = TRUE), info = st$description[[nrow(st)]])
  expect_false(file.exists(s315_record(sb)))
})

test_that("#315 queue: a merge GitHub refuses (exit 7) leaves no success behind", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_green())
  file.create(file.path(sb$gh, "refuse-merge"))
  main7 <- s315_main7(sb)
  r <- s315_queue(sb)
  expect_identical(r$status, 7L, info = s315_info(r))
  expect_identical(s315_main7(sb), main7)
  st <- s315_gate_statuses(sb)
  expect_gte(nrow(st), 1L)
  expect_false(identical(st$state[[nrow(st)]], "success"))
  expect_true(grepl(main7, st$description[[nrow(st)]], fixed = TRUE), info = st$description[[nrow(st)]])
  expect_false(file.exists(s315_record(sb)))
})

test_that("#315 queue: a failed gate posts failure naming the gated main and keeps the record", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_green())
  writeLines("1", file.path(sb$fix, "gate.rc"))
  writeLines(c("deprecations: PASS (fixture)", "suite: FAIL", "perf: PASS", "conformance: PASS (fixture)"),
             file.path(sb$fix, "gate-summary.txt"))
  writeLines(c("file\ttest\tstatus", "test-old.R\told\tpass"), s315_record(sb))
  before <- readLines(s315_record(sb))
  main7 <- s315_main7(sb)
  r <- s315_queue(sb)
  expect_identical(r$status, 1L, info = s315_info(r))
  expect_false(s315_merged(sb))
  st <- s315_gate_statuses(sb)
  expect_identical(st$state[[nrow(st)]], "failure")
  expect_true(grepl(main7, st$description[[nrow(st)]], fixed = TRUE), info = st$description[[nrow(st)]])
  expect_identical(readLines(s315_record(sb)), before)
})

test_that("#315 queue: the exit codes are documented in the script and the orchestrator's table", {
  s315_skip()
  mq <- readLines(file.path(s315_root(), "tools", "merge-queue"), warn = FALSE)
  header <- mq[seq_len(min(length(mq), 60L))]
  expect_true(any(grepl("\\b9\\b", header)), label = "exit 9 in the header of tools/merge-queue")
  skill <- file.path(s315_root(), ".claude", "skills", "parity-orchestrator", "SKILL.md")
  skip_if_not(file.exists(skill), "SKILL.md not in this tree")
  sk <- readLines(skill, warn = FALSE)
  expect_true(any(grepl("^\\| *9 *\\|", sk)), label = "a row for exit 9 in SKILL.md's exit table")
  expect_true(any(grepl("CUPLYR_SUITE_RECORD_INIT", sk, fixed = TRUE)),
              label = "the first recording of the suite record in SKILL.md")
})

# =============================================================================
# tools/merge-gate
# =============================================================================

s315_gate <- function(sb, env = character()) {
  out <- file.path(sb$parity, "gates", "demo-20990101T000000")
  r <- s315_run(sb, "tools/merge-gate", out, env = env)
  sp <- file.path(out, "summary.txt")
  r$summary <- if (file.exists(sp)) readLines(sp, warn = FALSE) else character()
  r$out <- out
  r
}

s315_gate_sandbox <- function(frame = parent.frame()) {
  sb <- s315_sandbox("real", frame = frame)
  s315_write_tsv(s315_suite_rows[, c("file", "test", "status")], s315_record(sb))
  sb
}

s315_sinfo <- function(r) paste(c(r$summary, "----", r$output), collapse = "\n")

test_that("#315 gate: a sound run passes, with the suite record step and the sorted0 line in the summary", {
  s315_skip()
  sb <- s315_gate_sandbox()
  r <- s315_gate(sb)
  expect_identical(r$status, 0L, info = s315_sinfo(r))
  expect_true("suite: PASS" %in% r$summary, info = s315_sinfo(r))
  expect_true("perf: PASS" %in% r$summary, info = s315_sinfo(r))
  expect_true(any(startsWith(r$summary, "suite record: PASS")), info = s315_sinfo(r))
  expect_true("sorted0 route hits: arrange=1 window=2 summarise=3 distinct=4 n_distinct=5" %in% r$summary,
              info = s315_sinfo(r))
  runs <- readLines(file.path(sb$fix, "runs.log"))
  expect_true(all(c("suite", "perf") %in% runs))
})

test_that("#315 gate: perf fails without a baseline, or with one that doesn't parse or is empty", {
  s315_skip()
  for (state in c("missing", "garbage", "empty")) {
    sb <- s315_gate_sandbox()
    b <- file.path(sb$main, "scratchpad", "perf_baseline.json")
    if (state == "missing") unlink(b)
    if (state == "garbage") writeLines("not json {", b)
    if (state == "empty") writeLines("{}", b)
    r <- s315_gate(sb)
    expect_false(r$status == 0L, info = paste(state, s315_sinfo(r)))
    expect_true(any(startsWith(r$summary, "perf: FAIL")), info = paste(state, s315_sinfo(r)))
  }
})

test_that("#315 gate: perf fails when a baseline id has no pass row, and names it", {
  s315_skip()
  sb <- s315_gate_sandbox()
  s315_write_perf_baseline(file.path(sb$main, "scratchpad", "perf_baseline.json"),
                           c("bench_a", "bench_b", "bench_gone"))
  r <- s315_gate(sb)
  expect_false(r$status == 0L, info = s315_sinfo(r))
  expect_true(any(startsWith(r$summary, "perf: FAIL")), info = s315_sinfo(r))
  expect_true(any(grepl("bench_gone", r$summary, fixed = TRUE)), info = s315_sinfo(r))

  # a baseline id whose test skipped is no pass either
  sb2 <- s315_gate_sandbox()
  s315_write_perf_baseline(file.path(sb2$main, "scratchpad", "perf_baseline.json"),
                           c("bench_a", "bench_b", "brand_new"))
  r2 <- s315_gate(sb2)
  expect_false(r2$status == 0L, info = s315_sinfo(r2))
  expect_true(any(grepl("brand_new", r2$summary, fixed = TRUE)), info = s315_sinfo(r2))
})

test_that("#315 gate: a test that passed in the record and now skips fails the gate", {
  s315_skip()
  sb <- s315_gate_sandbox()
  rows <- s315_suite_rows
  rows$status[rows$file == "test-a.R" & rows$test == "a2"] <- "skip"
  s315_write_tsv(rows, file.path(sb$fix, "suite.tsv"))
  r <- s315_gate(sb)
  expect_false(r$status == 0L, info = s315_sinfo(r))
  expect_true("suite: PASS" %in% r$summary, info = s315_sinfo(r))
  expect_true(any(startsWith(r$summary, "suite record: FAIL")), info = s315_sinfo(r))
  expect_true(any(grepl("test-a.R :: a2", r$summary, fixed = TRUE)), info = s315_sinfo(r))
})

test_that("#315 gate: no suite record fails, unless this is the first recording", {
  s315_skip()
  sb <- s315_gate_sandbox()
  unlink(s315_record(sb))
  r <- s315_gate(sb)
  expect_false(r$status == 0L, info = s315_sinfo(r))
  expect_true(any(startsWith(r$summary, "suite record: FAIL")), info = s315_sinfo(r))

  sb2 <- s315_gate_sandbox()
  unlink(s315_record(sb2))
  r2 <- s315_gate(sb2, env = c(CUPLYR_SUITE_RECORD_INIT = "1"))
  expect_identical(r2$status, 0L, info = s315_sinfo(r2))
  expect_false(file.exists(s315_record(sb2)))
})

test_that("#315 gate: the gate never writes the suite record or the perf baseline", {
  s315_skip()
  sb <- s315_gate_sandbox()
  rec <- readLines(s315_record(sb))
  b <- file.path(sb$main, "scratchpad", "perf_baseline.json")
  perf <- readLines(b)
  rows <- s315_suite_rows
  rows <- rbind(rows, data.frame(file = "test-c.R", test = "c1", status = "pass", seconds = "0.1",
                                 file_seconds = "1", shard = "1"))
  s315_write_tsv(rows, file.path(sb$fix, "suite.tsv"))
  r <- s315_gate(sb)
  expect_identical(r$status, 0L, info = s315_sinfo(r))
  expect_identical(readLines(s315_record(sb)), rec)
  expect_identical(readLines(b), perf)
})

# =============================================================================
# tools/merge-gate: the minimum-RAPIDS build (#373)
# =============================================================================

test_that("#373 gate: the gate compiles against RAPIDS 26.02 beside the deprecation check, at the same time", {
  s315_skip()
  sb <- s315_gate_sandbox()
  file.create(file.path(sb$fix, "overlap-check"))
  r <- s315_gate(sb)
  expect_identical(r$status, 0L, info = s315_sinfo(r))
  expect_true("deprecations: PASS (fixture)" %in% r$summary, info = s315_sinfo(r))
  expect_true("build: PASS (fixture)" %in% r$summary, info = s315_sinfo(r))
  calls <- readLines(file.path(sb$fix, "checks.log"))
  expect_length(calls, 2L)
  min_call <- grep("--compile-only", calls, fixed = TRUE, value = TRUE)
  expect_length(min_call, 1L)
  expect_match(min_call, "--env rapids2602", fixed = TRUE)
  # the deprecation check itself is unchanged: no arguments, the active (26.10) environment
  expect_true("" %in% calls, info = paste(calls, collapse = "\n"))
  for (mode in c("deprecations", "build")) {
    f <- file.path(sb$fix, paste0("overlap-", mode))
    expect_true(file.exists(f), label = paste(mode, "check ran"))
    if (file.exists(f)) {
      expect_identical(readLines(f), "saw", label = paste("the", mode, "check overlapped the other"))
    }
  }
})

test_that("#373 gate: a failed 26.02 build fails the gate with its own line and its errors", {
  s315_skip()
  sb <- s315_gate_sandbox()
  err <- paste0("ops_expr.cpp:146:34: error: 'struct cudf::strings::regex_program' has no member ",
                "named 'get_literal_fast_path'")
  writeLines(c("g++ ... -c ops_expr.cpp -o ops_expr.o", err,
               "build: FAIL (the build failed; libcudf 26.02.1, pixi environment rapids2602)"),
             file.path(sb$fix, "build-check.out"))
  writeLines("2", file.path(sb$fix, "build-check.rc"))
  r <- s315_gate(sb)
  expect_false(r$status == 0L, info = s315_sinfo(r))
  expect_true("build: FAIL (the build failed; libcudf 26.02.1, pixi environment rapids2602)" %in% r$summary,
              info = s315_sinfo(r))
  expect_true(err %in% r$summary, info = s315_sinfo(r))
  expect_false(any(grepl("-c ops_expr.cpp", r$summary, fixed = TRUE)), info = s315_sinfo(r))
  # the rest of the gate still ran and reported
  expect_true("deprecations: PASS (fixture)" %in% r$summary, info = s315_sinfo(r))
  expect_true("suite: PASS" %in% r$summary, info = s315_sinfo(r))
})

test_that("#373 gate: a missing rapids2602 environment fails the gate and says so", {
  s315_skip()
  sb <- s315_gate_sandbox()
  line <- "build: FAIL (pixi environment rapids2602 is not installed at /nowhere/.pixi/envs/rapids2602)"
  writeLines(line, file.path(sb$fix, "build-check.out"))
  writeLines("1", file.path(sb$fix, "build-check.rc"))
  r <- s315_gate(sb)
  expect_false(r$status == 0L, info = s315_sinfo(r))
  expect_true(line %in% r$summary, info = s315_sinfo(r))
})

test_that("#373 gate: a 26.02 build without a verdict fails the gate, whatever its exit status", {
  s315_skip()
  for (rc in c("0", "1")) {
    sb <- s315_gate_sandbox()
    writeLines("make: something happened", file.path(sb$fix, "build-check.out"))
    writeLines(rc, file.path(sb$fix, "build-check.rc"))
    r <- s315_gate(sb)
    expect_false(r$status == 0L, info = paste("rc", rc, s315_sinfo(r)))
    expect_true(any(startsWith(r$summary, "build: FAIL")), info = paste("rc", rc, s315_sinfo(r)))
    expect_false(any(startsWith(r$summary, "build: PASS")), info = paste("rc", rc, s315_sinfo(r)))
  }
})
