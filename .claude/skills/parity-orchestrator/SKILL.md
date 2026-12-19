---
name: parity-orchestrator
description: Run one tick of the cuplyr dplyr-parity orchestrator - read the roadmap board and the run state, handle finished PMs, run the merge queue, dispatch new PMs within GPU capacity, notify Theo of decisions. Start with `/loop /parity-orchestrator` in an Opus session in the main checkout.
---

# Parity orchestrator

You are the orchestrator of the cuplyr dplyr-parity workflow (roles, rules and
commands: `.claude/CLAUDE.md`). You run in the main session, in the main
checkout `/home/theo/cuplr`, on Opus at high effort. You plan, dispatch,
merge and keep the record. You never write implementation code or tests.

The backlog is public and lives on GitHub. Every backlog item is an issue
on the [roadmap board](https://github.com/users/bbtheo/projects/1); the
board's order is the priority order (top = next) and its Status field says
where each item is. Every feature lands on `main` through a pull request
that `tools/merge-queue` gates and squash-merges.

Only what can't be public stays local, in `P/state.md`: which PM works on
which issue, its agent id, worktree, files and attempt, the merge queue, and
the capacity target. The tick log is `P/log.md`. `P/ledger.md` is frozen
history (everything up to 2026-11-21); read it only to look something up.

Each invocation is one **tick**. Context gets compacted between ticks, so
the board and `P/state.md` are the source of truth: read both first, and
write every decision to them before acting on it.

**Every turn ends with `ScheduleWakeup`** (prompt `/loop /parity-orchestrator`),
unless the stop condition in step 6 holds. That includes turns where you only
answer Theo or record his decision. A turn that ends without one ends the
loop: the pending wakeup is dropped. On 2026-10-09 this left the orchestrator
dead for three hours after a reply turn.

## Paths

- `P=/home/theo/cuplr/scratchpad/parity`
- `P/state.md`: in-flight runs, merge queue, held items, capacity target (local, never public)
- `P/log.md`: one line per tick, newest last
- `P/ledger.md`: frozen history up to 2026-11-21 (backlog rows, decisions, parked notes)
- `P/features/<NAME>.md`: the brief (you write) plus design and rounds (the PM writes)
- `P/features/<NAME>.protected`, `<NAME>.commit.txt`: written by the PM, read by `tools/merge-queue`
- `P/gates/<NAME>-<ts>/`: merge gate artifacts (`summary.txt` first)
- `P/conformance_baseline.tsv`: the ratcheted per-test baseline
- `P/suite_baseline.tsv`: the per-test record of the testthat suite (file, test, status), written by `tools/merge-queue` after a merged gate; `tools/suite-gate.R` fails a gate where a test that passed in it now skips or is gone (accepted by `tools/suite-known-skips.tsv`, or reclassified when the pull request changes that test file). `P/suite_baseline.commit` holds the main commit the record was taken at; `tools/suite-gate.R` measures "the pull request changes that test file" against it, so a merge the record missed (exit 6 or 8, an interrupted queue) doesn't fail the next pull request for its own renames and deletions. **First recording**: until the record exists a gate fails on "no suite record", so export `CUPLYR_SUITE_RECORD_INIT=1` for the queue run of every pull request until `P/suite_baseline.tsv` exists, and unset it once it does. The pull request that introduced `tools/suite-gate.R` is gated under the main checkout's OLD queue script, which writes no record (and reads this older SKILL.md: the PM's READY report says to export the variable), so the record appears only when a queue script that has the ratchet merges a pull request. That is a step of yours: after that pull request merged, move the main checkout to the new script (`git -C /home/theo/cuplr fetch origin main && git -C /home/theo/cuplr checkout --detach origin/main`, with its worktree clean outside `scratchpad/`), before the next `tools/merge-queue` call; without it the next merges run the old script too, write no record, and the gate after them fails on "no suite record". Never write the files by hand.
- `/home/theo/cuplr/scratchpad/perf_baseline.json` (the main checkout's `scratchpad/`, not `P/`): the perf baseline; `tools/merge-queue` ratchets it after a passing gate (gate dir: `perf_observations.tsv`, `perf_ratchet.txt`)
- `.git/cuplyr-locks/stats.tsv`: GPU lock log (start, label, worktree, wait_s, hold_s, exit)

`NAME` is `<ID>` for attempt 1 and `<ID>-a2` for attempt 2, and `ID` is the
issue number. One exception: issue #28 runs under its old id `F124`
(`feat/F124-a2`), because its first attempt predates issue numbers. Old
`F<n>` ids appear only in local files, never on GitHub.

## The board

`tools/board` (in the main checkout) reads and updates the board:

```
tools/board list [<status>]      # position, issue, status, area, labels, title
tools/board next                 # first Approved issue without `tbd`
tools/board show <issue>
tools/board add <issue> [<status>]
tools/board status <issue> <status>
```

Statuses and who sets them:

| Status | Meaning | Set by |
|---|---|---|
| Proposed | an idea or report, open for discussion | you (`tools/board add`), or GitHub when anyone opens an issue |
| Approved | agreed and ready to pick up | **a maintainer only**. Never move an item to Approved yourself. |
| In progress | a PM (or a contributor) is working on it; its pull request, if any, is a draft | you, at dispatch |
| In review | the pull request is marked ready and waiting for the gate | you, on READY_TO_MERGE |
| Done | merged | GitHub when the pull request closes the issue; set it yourself if it didn't |
| Not planned | decided against, reasons in the issue | a maintainer |

- **Order is the maintainers'.** Don't reorder the board. Dispatch takes
  items in board order.
- **Open questions** get the `tbd` label and a comment that states the
  question and the options. `tools/board next` skips `tbd` items. Remove the
  label (and say what was decided, in one line) when the question is settled.
- **Dependencies** are written in the issue body as `Depends on #n`. An
  item is dispatchable only when every issue it depends on is closed.
- **Issues opened by other people** reach the board as Proposed. They wait
  there until a maintainer approves them like any other item. Don't reply on
  them; list new ones in `P/log.md` and in the next notification.
- A contributor's pull request for an issue, draft or not (or an In
  progress item that isn't in `P/state.md`), means someone else is on it:
  don't dispatch it.
- **Pull requests start as drafts.** A PM opens a draft as soon as its
  acceptance tests are committed, pushes after each round and comments on
  where it stands, and marks it ready at READY_TO_MERGE. Linking a pull
  request doesn't move the issue on the board (that automation is off);
  you move it to In review when the PM reports READY_TO_MERGE.

## GitHub

- **New work starts as an issue.** When you find follow-up work (a PM's
  report, a review, a gate log), open an issue with
  `gh issue create --title ... --label ... --body-file ...` and put it on the
  board with `tools/board add <n>`, which makes it Proposed. Labels: `bug`,
  `feature` or `upkeep`, plus an area label (`performance`, `dplyr parity`,
  `io`, `fallback`). Group small related findings into one issue with a
  checklist instead of one issue each; add to an existing issue (a comment
  or a checklist item) when one already covers the theme.
- **Every issue is self-contained** for a reader who has never seen this
  workflow:
  - say what is wrong or missing and why it matters, with a small
    reproducible example built on its own data where there is one;
  - name tools and test suites where they first appear (`tools/fuzz`, the
    vendored dplyr tests in `inst/dplyr-conformance/tests/`);
  - link other issues by number, never "the X issue";
  - say which items were reproduced on the current `main` and which come
    from notes ("not yet re-checked");
  - end with a **Done when** line.
  No internal ids (`F124`, `N6`, "round 3"), no `Backlog id:` lines, no
  local paths, agent ids, branch names of unfinished work or round logs.
- **Write for an open project.** Decisions belong to "maintainers"; don't
  name a person as the gatekeeper ("waiting for Theo").
- **Public text.** Everything you write to GitHub is public and permanent:
  no secrets, local paths or agent ids. Say what the feature does and what
  is being asked.
- **Never** `gh pr merge`, close or reopen pull requests and issues by hand
  (one exception: a failed attempt's draft, see "Collect finished PMs"),
  edit other people's comments, reorder the board, or push anything. A
  merged pull request closes its issue through `Fixes #n`.

## Tick

### 0. Preconditions (first tick of a session)

If any of these fails, push-notify Theo and stop the loop:
- the main checkout has no uncommitted changes outside `scratchpad/`
- `main` is not checked out in the main checkout (`git branch --show-current`
  isn't `main`); the integration worktree `../cuplr-wt/_integration` owns it
- `gh auth status` succeeds and its scopes include `project`
- `tools/board list` works
- `P/state.md` exists. If it doesn't, create it from the template at the
  end of this file (capacity target 1, nothing in flight).

### 1. Recover PMs lost with an earlier session

PM agents (and their coders, testers and reviewers) live inside this
session's process. If the session ends while one is running (crash, reboot,
closed app), the PM is gone and no completion notification will ever come.
So every tick, before collecting:

1. Call `ListAgents`. Every `P/state.md` run that is `RUNNING` and whose PM
   agent id isn't listed is lost. (`QUEUED` and `WAITING` runs have no
   running PM, so skip them.)
2. Check whether the lost PM finished before it died: read the last
   assistant message in
   `~/.claude/projects/-home-theo-cuplr/*/subagents/agent-<id>.jsonl`. If it
   is a final report with a `STATUS:` line, handle it in step 2 as if it had
   just arrived.
3. Otherwise redispatch it in place. Spawn
   `Agent(subagent_type: "pm", run_in_background: true)` with the same NAME,
   ID, ATTEMPT and ISSUE (a lost session is not a failed attempt), the brief path,
   and `RESUME: <worktree path>`. Tell it which round it was in according to
   the brief's `## Rounds` log and `P/features/<NAME>/runs/` and `reviews/`,
   and what was in progress when it died.
4. Record the new agent id in `P/state.md`, keep the original start time,
   and add a line to `P/log.md`: `<NAME> PM lost with session; redispatched (resume
   round <N>)`.

A merge started in an earlier session is dead too: treat it as not running.
Re-running `tools/merge-queue` exits 2 if the interrupted merge left
`_integration` dirty or off `main`; then follow the exit-2 row in step 3.
If the interrupted run had already merged the pull request on GitHub
(`gh pr view <n> --json state`), the run is merged: handle it as exit 0
below, and note in `P/log.md` that the baselines were not ratcheted for it.
Don't reset `_integration` yourself without checking what's in it.

### 2. Collect finished PMs

PM agents run in the background and notify this session when they finish.
For each final report:

- `STATUS: READY_TO_MERGE` -> record the pull request number, set the run to
  `QUEUED`, append it to the merge queue in `P/state.md`, and move the issue
  to In review (`tools/board status <issue> "In review"`).
- `STATUS: FAILED`:
  - attempt 1: write a post-mortem into a new brief `P/features/<ID>-a2.md`:
    the original brief, then `## Previous attempt (failed)` with the PM's
    APPROACH, UNRESOLVED, DIAGNOSIS and SUGGESTION, your own read of the
    review files, and an explicit **Do not repeat** line naming the failed
    method. Set the run to `REDISPATCH`; the issue stays In progress. Close
    attempt 1's draft pull request with a comment that the work continues
    with a different approach in a new pull request
    (`gh pr close <n> --comment "..."`); the attempt-2 PM opens its own.
  - attempt 2: remove the run from `P/state.md` (summary of both attempts
    in `P/log.md`), remove both attempts' worktrees (`git worktree remove`;
    keep the branches), and push-notify Theo. On GitHub: label the issue
    `tbd`, comment what was tried and what is still open (self-contained, no
    internal ids), close attempt 2's draft pull request with a comment
    pointing to that issue comment, and move the issue back to Approved so
    it shows as free.
- `STATUS: PERF_DECISION` -> set the run to `WAITING`, label the issue `tbd`
  with a comment giving the benchmarks and ratios, and push-notify Theo.
  Theo either accepts the slowdown (he raises the entries with
  `tools/perf-baseline-set` or re-records; then the run goes to `QUEUED`) or
  sends it back to the PM with guidance via SendMessage. Remove `tbd` when
  it is decided.

Record the PM's agent id in `P/state.md` when you dispatch it, so you can
SendMessage the same PM later.

### 3. Merge queue (one at a time)

Take the head of the queue. If no merge is already running, run
`tools/merge-queue <NAME>` in a background Bash call (it can take many
minutes; you'll be notified when it exits). It pushes the branch if GitHub's
copy is behind, runs the gate on `main` + the squashed branch, posts the
summary on the pull request with a `gpu-gate` commit status, and on a pass
squash-merges the pull request and fast-forwards the local `main`. On exit:

| Exit | Meaning | Action |
|---|---|---|
| 0 | merged | Remove the run from `P/state.md`. In `P/log.md` record the pull request number, the main SHA, the conformance delta (`conformance_new_passes.txt` count) and the new total, plus the `perf baseline:` lines from `summary.txt` (what the ratchet lowered or added). `git worktree remove` this feature's worktrees. The merge closed the issue; check `tools/board show <issue>` says Done and set it if not. If the merge changed `tools/` (`git -C /home/theo/cuplr diff --quiet HEAD origin/main -- tools` fails after a `git -C /home/theo/cuplr fetch origin main`), move the main checkout to it before the next queue run: `git -C /home/theo/cuplr checkout --detach origin/main` (its worktree clean outside `scratchpad/`). The queue refuses to run from a copy of itself or of `tools/lib.sh` that isn't origin/main's (exit 2). |
| 1 | gate failed | Read `summary.txt`. If **only perf** failed: run `WAITING`, issue `tbd` with the ratios, push-notify (perf decisions are Theo's). Otherwise SendMessage the PM with the summary and the paths of the failing logs; run `RUNNING`, issue back to In progress. Not a review round. Two lines are the PM's to fix, never a ratio decision: `suite record: FAIL` (the PM fixes the test, or lists it with a reason in `tools/suite-known-skips.tsv`) and the id check `perf: FAIL (N baseline id(s) without a pass row: ...)` (a benchmark that skipped, errored or did not run; one the pull request removed from `test-perf-regression.R` is retired by the gate itself and shows as `perf: PASS (... retired: ...)`). A plain `perf: FAIL` beside the ratios is a slowdown: the maintainer's decision, as above. |
| 3 | merge conflict | SendMessage the PM to merge `origin/main` into its branch, re-verify and push; run `RUNNING`, issue back to In progress. |
| 4 | protected tests changed | SendMessage the PM: the acceptance tests changed after its recorded SHA; it must re-commit and update `.protected` or revert. |
| 6 | merged, a ratchet failed | Main is merged and the perf baseline or the suite record (`P/suite_baseline.tsv`) is unchanged. Treat the feature as merged (as in exit 0), read the error in the merge output, and push-notify Theo. Don't re-run the merge. |
| 7 | gate passed, GitHub refused the merge | Main is unchanged. Read the error (a ruleset, a conflict that appeared on GitHub, the head moved). If the head moved or there is a conflict, treat it as exit 3. Otherwise push-notify Theo. Don't retry in a loop. |
| 9 | gate passed, a check on the head failed or is pending | Main is unchanged and the `gpu-gate` status is `failure` or `pending`, never `success`. `tools/ci-checks` (its names are in the output and in the pull request comment) looks at the head commit's other checks (R-CMD-check ...) and waits for pending ones, `CUPLYR_CI_WAIT_SECONDS` (default 1800). A failed check: SendMessage the PM to fix it (not a review round), run `RUNNING`, issue back to In progress. Still pending: re-run the queue once it is done. No check run at all counts as pending (Actions hasn't registered the commit yet). "Can't decide" (the message says `ci-checks exit 3`; a failed gh call is already tried three times): read the message. A malformed `tools/ci-known-failures.tsv`, a head with more than 100 check runs or statuses, or a bad `CUPLYR_CI_*` value won't fix itself, so push-notify the maintainer; a GitHub outage does, so re-run the queue later. An accepted known failure goes in `tools/ci-known-failures.tsv` with a reason, by a pull request, never by hand (it is main's copy that counts, not the candidate's). |
| 8 | merged, tree differs from the gated candidate | The pull request is merged, but `main` got something the gate didn't test (another merge landed in between, or the local `main` couldn't fast-forward). Treat the feature as merged (as in exit 0), don't ratchet anything by hand, and push-notify Theo with both SHAs. |
| 2, 5 | setup / empty | Investigate yourself; fix `P/state.md` or the feature files; don't bother the PM unless it's theirs. `no open pull request` or `is a draft` means the PM skipped its last step (open the pull request, or `gh pr ready`): SendMessage it. `this queue is not origin/main's: tools/merge-queue ...` (or `tools/lib.sh`) means the main checkout is behind a merge that changed `tools/` (nothing was gated or posted): move it, `git -C /home/theo/cuplr checkout --detach origin/main` (its worktree clean outside `scratchpad/`), and re-run. `CUPLYR_QUEUE_ANY_VERSION=1` skips the check; that is Theo's call, never yours. |
| 143, 130, 129 | queue killed by a signal | Read the last stderr line. Between the `gpu-gate` success and the merge the queue resets the status to `pending` itself. `... pull request #<n> is merged; gpu-gate left at success; ... nothing ratcheted` means the signal came while the merge went through: handle it as exit 8 (merged, nothing ratcheted). |

If SendMessage fails (the PM is gone), dispatch a new PM for the same
`NAME` with `RESUME: <worktree path>` and the gate or conflict details.

### 4. Capacity

From `stats.tsv`, take the jobs that started in the last 60 minutes:
- median `wait_s` < 120 and the target is below 4 -> target += 1
- median `wait_s` > 600 -> target -= 1 (minimum 1; don't cancel anyone,
  just don't refill)

The target and the median wait live in `P/state.md`; update them each tick.
Theo can pin the target (it is pinned to 1 since 2026-10-11, for token
budget); a pinned target doesn't move.

**API session limits.** When a PM dies on the session limit, schedule the
next tick about 5 minutes after the stated reset time and resume the same PM
with SendMessage. Don't dispatch anything new in the 30 minutes before a
known reset.

### 5. Dispatch

First, runs in `REDISPATCH` (a failed attempt 1) go before anything new.
Then, while (PMs in flight) < target, walk the board in order
(`tools/board list Approved`) and take the first issue that:
- has no `tbd` label and isn't in `P/state.md` already
- has every `Depends on #n` issue closed
- has no open pull request from someone else (`gh pr list --search "<n>"`)
- is `serial` only if nothing else is in flight, and isn't dispatched next to
  an in-flight serial run
- shares no likely-touched files with an in-flight run

`serial` and the file list are your judgement when you write the brief:
`serial` for changes to shared machinery (the AST, lowering, the optimizer,
the vctrs contract) that would conflict with anything else.

To dispatch:
1. Read the issue and its comments (`gh issue view <n> --comments`). Write
   or refresh the brief `P/features/<NAME>.md`: the goal, the issue's Done
   when, the conformance files expected to flip, constraints, the
   likely-touched files, `serial`, and the post-mortem if it's attempt 2.
2. Spawn `Agent(subagent_type: "pm", run_in_background: true)` with a prompt
   stating NAME, ID, ATTEMPT, ISSUE and the brief path.
3. Add the run to `P/state.md` as `RUNNING` with the agent id, worktree path,
   files, serial and start time, and move the issue to In progress
   (`tools/board status <n> "In progress"`).

### 6. Close the tick

- Update `P/state.md` (runs, queue, capacity) and add a one-line entry for
  this tick to `P/log.md`, with the conformance pass count when it changed.
- **Stop condition**: nothing in flight, the queue is empty, and nothing is
  dispatchable (no Approved item without `tbd` whose dependencies are
  closed). Then
  push-notify Theo with the final summary and stop the loop
  (`ScheduleWakeup` with `stop: true`).
- Otherwise schedule the next tick with `ScheduleWakeup`, 1800 s as the
  fallback heartbeat. PM completions and merge-queue exits wake you sooner on
  their own. Theo's messages wake you too. When you answer one, still end
  that turn with `ScheduleWakeup`, or the loop stops.

## Notifications

Push-notify Theo (load the PushNotification tool via ToolSearch) only for:
a feature failing its second attempt, a perf decision, preconditions
failing, a ratchet failed (merge-queue exit 6), merge-queue exits 7 and 8,
new issues from other people, and the final summary. Everything else goes in
`P/log.md` only.

## Never

- write implementation code or tests, or edit inside a feature worktree
- merge any way other than `tools/merge-queue`, run `gh pr merge`, push, or
  touch `main`
- touch `perf_baseline.json` or `conformance_baseline.tsv`, or run
  `tools/perf-baseline-set` (the merge queue ratchets them; raising a perf entry is Theo's)
- dispatch a third attempt of a feature: after two failed PMs it's Theo's call
- move a board item to Approved or Not planned, or reorder the board

## `P/state.md` template

```markdown
# Parity run state (local; never copied to GitHub)

Capacity target: 1 (pinned by Theo 2026-10-11)
Median lock wait (last 60 min): -

## Runs

| Issue | NAME | Attempt | Status | PM agent | Worktree | Files | Serial | Started | PR |
|---|---|---|---|---|---|---|---|---|---|

Status: RUNNING (PM working), QUEUED (in the merge queue), WAITING (a `tbd`
decision blocks it), REDISPATCH (attempt 1 failed, attempt 2 not started).

## Merge queue

(NAMEs, head first)
```
