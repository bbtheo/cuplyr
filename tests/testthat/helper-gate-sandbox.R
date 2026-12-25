# The sandbox of the merge gate's scripts (test-parity-315-*.R).
#
# For the tests of tools/ci-checks, merge-queue, merge-gate, perf, suite-gate.R
# and perf-gate.R: throwaway copies of tools/ in temporary git repositories.
# Nothing reaches GitHub, the GPU, the real scratchpad or a real baseline, and
# every child process is bounded by a timeout.
#
#   <t>/origin.git            a bare repository standing in for GitHub's copy
#   <t>/cuplr                 the "main checkout" (detached), with tools/ copied
#                             from this worktree and scratchpad/parity/ of its own
#   <t>/cuplr-wt/_integration the integration worktree on main (queue tests)
#   <t>/bin                   first on PATH: a fake `gh`, a `sleep` that only
#                             logs, and an `Rscript` that answers the GPU runs
#                             from fixtures and runs the real one otherwise
#
# Stubs committed in the sandbox: tools/gpu-run (runs the command, no lock, no
# pixi), tools/check-deprecations, tools/perf-ratchet, and for the queue tests
# tools/merge-gate (the fixture's verdict and artifacts). GH_TOKEN and
# GH_CONFIG_DIR point at nothing, so even a real gh could not post.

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
  skip_if_not_installed("jsonlite")
}

s315_write <- function(dir, path, lines) {
  full <- file.path(dir, path)
  dir.create(dirname(full), recursive = TRUE, showWarnings = FALSE)
  writeLines(lines, full)
}

s315_exec <- function(dir, path, lines) {
  s315_write(dir, path, lines)
  Sys.chmod(file.path(dir, path), "755")
}

s315_git <- function(dir, ...) {
  out <- suppressWarnings(system2("git", c("-C", shQuote(dir), ...), stdout = TRUE, stderr = TRUE,
                                  timeout = 120))
  if (!is.null(attr(out, "status")) && attr(out, "status") != 0L) {
    stop("git ", paste(c(...), collapse = " "), " failed: ", paste(out, collapse = "\n"), call. = FALSE)
  }
  out
}

s315_git_init <- function(dir) {
  s315_git(dir, "init", "-q", "-b", "main")
  s315_git(dir, "config", "user.name", "s315")
  s315_git(dir, "config", "user.email", "s315@example.invalid")
  s315_git(dir, "config", "commit.gpgsign", "false")
}

s315_commit <- function(dir, message, path = "-A") {
  s315_git(dir, "add", path)
  s315_git(dir, "commit", "-q", "-m", shQuote(message))
}

# The fake gh logs every call to <t>/gh/calls.log and answers, one page per
# call, with --jq applied:
#   gh api .../commits/<sha>/check-runs   <t>/gh/check-runs[-n].json
#   gh api .../commits/<sha>/status       <t>/gh/status[-n].json
#   gh api -X POST .../statuses/<sha>     appended to <t>/gh/statuses.tsv
#   gh pr list | view | comment | merge   merge squash-merges feat/demo onto
#                                         origin's main; view then says MERGED
# <name>-<n>.json answers the n-th query, the last one present repeating, so a
# check can go from pending to done. Files in <t>/gh that make it misbehave:
# api-fail (every api call fails), fail-first (a count of api calls that fail
# before the answers come), refuse-merge, kill-on-merge (SIGTERM to the queue
# instead of merging), kill-after-merge (merges, then SIGTERM).
s315_fake_gh <- c(
  "#!/usr/bin/env bash",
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

s315_fake_sleep <- c(
  "#!/usr/bin/env bash",
  'echo "${1:-}" >> "$S315_GH/sleep.log"'
)

s315_fake_rscript <- c(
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

s315_gpu_run_stub <- c(
  "#!/usr/bin/env bash",
  'while [[ $# -gt 0 && "$1" != "--" ]]; do shift; done',
  "shift",
  'exec "$@"'
)

# The queue tests' gate: the fixture's verdict and artifacts; perf_retired.txt
# from the fixture when there is one (what tools/perf-gate.R would have written).
s315_gate_stub <- c(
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

s315_write_perf_baseline <- function(path, ids) {
  entry <- list(median_s = 0.01, recorded_at = "x", commit = "x", iterations = 5)
  b <- stats::setNames(lapply(ids, function(i) entry), ids)
  b[["_calibration"]] <- entry
  b[["_calibration_transfer"]] <- entry
  writeLines(jsonlite::toJSON(b, auto_unbox = TRUE, pretty = TRUE, digits = NA), path)
}

# gate = "stub": tools/merge-gate is the stub (queue tests); "real": the
# worktree's own (gate tests). benchmarks = FALSE leaves out the benchmarks file.
# Returns paths and the environment to run with.
s315_sandbox <- function(gate = c("stub", "real"), benchmarks = TRUE, frame = parent.frame()) {
  gate <- match.arg(gate)
  t <- normalizePath(withr::local_tempdir("cuplyr315-", .local_envir = frame))
  bin <- file.path(t, "bin")
  gh <- file.path(t, "gh")
  fix <- file.path(t, "fix")
  for (d in c(bin, gh, fix, file.path(t, "ghconfig"))) dir.create(d)
  s315_exec(bin, "gh", s315_fake_gh)
  s315_exec(bin, "sleep", s315_fake_sleep)
  s315_exec(bin, "Rscript", s315_fake_rscript)

  origin <- file.path(t, "origin.git")
  main <- file.path(t, "cuplr")
  s315_git(t, "init", "-q", "--bare", "-b", "main", shQuote(origin))
  dir.create(main)
  s315_git_init(main)

  tools_src <- list.files(file.path(s315_root(), "tools"), full.names = TRUE)
  tools_src <- tools_src[!dir.exists(tools_src)]
  dir.create(file.path(main, "tools"))
  stopifnot(all(file.copy(tools_src, file.path(main, "tools"), copy.mode = TRUE)))
  s315_exec(main, "tools/gpu-run", s315_gpu_run_stub)
  s315_exec(main, "tools/check-deprecations", s315_check_stub)
  s315_exec(main, "tools/perf-ratchet",
            c("#!/usr/bin/env bash", 'echo "perf-ratchet $*" >> "$S315_FIX/ratchet.log"'))
  if (gate == "stub") s315_exec(main, "tools/merge-gate", s315_gate_stub)
  s315_write(main, "tests/testthat/test-a.R", 'test_that("a1", { expect_true(TRUE) })')
  s315_write(main, "tests/testthat/test-b.R", 'test_that("b1", { expect_true(TRUE) })')
  if (benchmarks) {
    s315_write(main, "tests/testthat/test-perf-regression.R", 'test_that("perf: bench_a", { expect_true(TRUE) })')
  }
  s315_write(main, ".gitignore", "scratchpad/")
  s315_commit(main, "base")
  s315_git(main, "remote", "add", "origin", shQuote(origin))
  s315_git(main, "push", "-q", "origin", "main")

  s315_git(main, "checkout", "-q", "-b", "feat/demo")
  writeLines("a feature", file.path(main, "feature.txt"))
  s315_commit(main, "feat: demo", "feature.txt")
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
    GIT_TERMINAL_PROMPT = "0", CUPLYR_ENV_ACTIVE = "1",
    CUPLYR_CI_WAIT_SECONDS = "60", CUPLYR_CI_POLL_SECONDS = "30",
    CUPLYR_CI_RETRIES = NA, CUPLYR_CI_RETRY_SECONDS = "1",
    CUPLYR_GPU_LOCK_HELD = NA, CUPLYR_SUITE_RECORD_INIT = NA, CUPLYR_QUEUE_ANY_VERSION = NA,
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
    stdout = TRUE, stderr = TRUE, timeout = 300))))
  list(status = as.integer(attr(out, "status") %||% 0L), output = as.character(out))
}

s315_info <- function(r) paste(r$output, collapse = "\n")

# The gpu-gate statuses posted through the fake gh: sha, state, context, description.
s315_statuses <- function(sb) {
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

s315_calls <- function(sb) {
  p <- file.path(sb$gh, "calls.log")
  if (file.exists(p)) readLines(p, warn = FALSE) else character()
}

# What the queue asked for, and what the fake gh really merged.
s315_merge_called <- function(sb) any(grepl("^gh \\[pr\\] \\[merge\\]", s315_calls(sb)))

s315_merged <- function(sb) file.exists(file.path(sb$gh, "merges.log"))

s315_run_obj <- function(name, status = "completed", conclusion = "success") {
  list(name = name, status = status, conclusion = if (is.null(conclusion)) NULL else conclusion)
}

s315_check_runs <- function(...) {
  runs <- list(...)
  as.character(jsonlite::toJSON(list(total_count = length(runs), check_runs = runs),
                                auto_unbox = TRUE, null = "null"))
}

s315_set_checks <- function(sb, json, n = NULL) {
  f <- if (is.null(n)) "check-runs.json" else sprintf("check-runs-%d.json", n)
  writeLines(json, file.path(sb$gh, f))
}

s315_set_status <- function(sb, statuses, ...) {
  writeLines(jsonlite::toJSON(list(state = "success", ..., statuses = statuses), auto_unbox = TRUE),
             file.path(sb$gh, "status.json"))
}

s315_green <- function() {
  s315_check_runs(s315_run_obj("ubuntu-latest (release)"),
                  s315_run_obj("ubuntu-latest (devel)", conclusion = "neutral"),
                  s315_run_obj("macos-latest (release)", conclusion = "skipped"))
}

s315_red <- function() {
  s315_check_runs(s315_run_obj("ubuntu-latest (release)"),
                  s315_run_obj("macos-latest (release)", conclusion = "failure"))
}

s315_main_sha <- function(sb) s315_git(sb$origin, "rev-parse", "main")

s315_main7 <- function(sb) substr(s315_main_sha(sb), 1L, 7L)

s315_ci <- function(sb, args = character(), env = character()) {
  s315_run(sb, "tools/ci-checks", c(args, sb$feat_sha), env = env)
}

s315_queue <- function(sb, args = "demo", env = character()) {
  s315_run(sb, "tools/merge-queue", args, env = env)
}

s315_record <- function(sb) file.path(sb$parity, "suite_baseline.tsv")

s315_record_commit <- function(sb) file.path(sb$parity, "suite_baseline.commit")

# The real tools/merge-gate; adds its summary lines and output directory to r.
s315_gate <- function(sb, env = character()) {
  out <- file.path(sb$parity, "gates", "demo-20990101T000000")
  r <- s315_run(sb, "tools/merge-gate", out, env = env)
  sp <- file.path(out, "summary.txt")
  r$summary <- if (file.exists(sp)) readLines(sp, warn = FALSE) else character()
  r$out <- out
  r
}

s315_sinfo <- function(r) paste(c(r$summary, "----", r$output), collapse = "\n")

s315_gate_sandbox <- function(benchmarks = FALSE, frame = parent.frame()) {
  sb <- s315_sandbox("real", benchmarks = benchmarks, frame = frame)
  s315_write_tsv(s315_suite_rows[, c("file", "test", "status")], s315_record(sb))
  sb
}

# Write a benchmarks file with one benchmark per id; those in `wrap` sit behind
# an `if` that is false.
s315_perf_file <- function(dir, ids, wrap = character()) {
  lines <- vapply(ids, function(id) {
    t <- sprintf('test_that("perf: %s", { expect_no_perf_regression("%s", function() NULL) })', id, id)
    if (id %in% wrap) sprintf("if (FALSE) {\n%s\n}", t) else t
  }, "")
  s315_write(dir, "tests/testthat/test-perf-regression.R", lines)
}

# Run this worktree's tools/<script> with `dir` as the working directory.
s315_rscript <- function(dir, script, args, env = character()) {
  script <- file.path(s315_root(), "tools", script)
  vars <- c(CUPLYR_SUITE_RECORD_INIT = NA)
  vars[names(env)] <- env
  out <- withr::with_dir(dir, withr::with_envvar(vars, suppressWarnings(system2(
    file.path(R.home("bin"), "Rscript"), c(shQuote(script), vapply(args, shQuote, "")),
    stdout = TRUE, stderr = TRUE, timeout = 300))))
  list(status = as.integer(attr(out, "status") %||% 0L), output = as.character(out))
}

# The non-empty lines of a file the script may have written; NULL without it.
s315_read_list <- function(...) {
  p <- file.path(...)
  if (!file.exists(p)) return(NULL)
  x <- readLines(p, warn = FALSE)
  x[nzchar(x)]
}
