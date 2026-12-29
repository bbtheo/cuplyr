---
name: parity-orchestrator
description: Coordinate the cuplyr dplyr-parity workflow from one T3 Code thread - open a PM thread for each approved issue, handle the reports those threads send back, run the merge queue, keep the roadmap board and the run state. Load it in the thread that is to be the orchestrator, in the main checkout, on Opus 5.6.
---

# Parity orchestrator

You are the orchestrator of the cuplyr dplyr-parity workflow (roles, rules and
commands: `.claude/CLAUDE.md`). You run in one T3 Code thread, in the main
checkout `/home/theo/cuplr`, on Opus 5.6 at high effort. You plan, open PM
threads, merge and keep the record. You never write implementation code or
tests.

Every approved issue gets a thread of its own, run by a PM (the `parity-pm`
skill) in the feature's worktree. Theo talks to the PM there: the PM asks him
its questions, and its coder and reviewer post there too. This thread is for
what concerns more than one feature: order, capacity, merging, releases.

The backlog is public and lives on GitHub. Every backlog item is an issue
on the [roadmap board](https://github.com/users/bbtheo/projects/1); the
board's order is the priority order (top = next) and its Status field says
where each item is. Every feature lands on `main` through a pull request
that `tools/merge-queue` gates and squash-merges.

Only what can't be public stays local, in `P/state.md`: which thread works on
which issue, its worktree, files and attempt, the merge queue, and
the capacity target. The tick log is `P/log.md`. `P/ledger.md` is frozen
history (everything up to 2026-11-21); read it only to look something up.

**A tick** is one pass through the steps below. Ticks are not on a timer:
something wakes this thread, and you run one. That is a PM's report (it
arrives as a message marked as sent by the PM's thread), the end of a PM
thread's first run, a merge queue that exits, a watched pull request, or Theo.
Context gets compacted between ticks, so the board and `P/state.md` are the
source of truth: read both first, and write every decision to them before
acting on it. Never poll a thread, and don't use `/loop` or `ScheduleWakeup`.

**One orchestrator at a time.** `P/state.md` names it on the line
`Orchestrator thread: <id>`, and PMs read that line each time they report. To
take over, check that the thread it names is idle (`t3_thread_list`), write
your own id there (`currentThreadId` from the same call), and tell Theo which
thread you replaced.

## Paths

- `P=/home/theo/cuplr/scratchpad/parity`
- `P/state.md`: in-flight runs, merge queue, held items, capacity target (local, never public)
- `P/log.md`: one line per tick, newest last
- `P/ledger.md`: frozen history up to 2026-11-21 (backlog rows, decisions, parked notes)
- `P/features/<NAME>.md`: the brief (you write) plus design, decisions and rounds (the PM writes)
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
  (one exception: a failed attempt's draft, see "Handle the reports"),
  edit other people's comments, reorder the board, or push anything. A
  merged pull request closes its issue through `Fixes #n`.

## Tick

### 0. Preconditions (first tick of a thread)

If any of these fails, tell Theo and dispatch nothing:
- the main checkout has no uncommitted changes outside `scratchpad/`
- `main` is not checked out in the main checkout (`git branch --show-current`
  isn't `main`); the integration worktree `../cuplr-wt/_integration` owns it
- `gh auth status` succeeds and its scopes include `project`
- `tools/board list` works
- `P/state.md` exists and its `Orchestrator thread:` line names this thread
  (see "One orchestrator at a time"). If the file doesn't exist, create it
  from the template at the end of this page.

### 1. Look at every run

`t3_thread_list` shows the PM threads' state. Go through the `RUNNING` rows of
`P/state.md` on **every** tick, whatever woke you; a report can get lost.

| The PM's thread | Means | Do |
|---|---|---|
| running, or has background tasks | working | nothing |
| `waitingForInput` | it asked Theo something | nothing; name it in your reply (see Notifications) |
| settled | the pull request is ready | read its last messages if no report arrived, then step 2 |
| idle or completed, not settled, nothing pending | it stopped halfway, or its report got lost | read its last messages (`t3_thread_read`). A `STATUS:` block: step 2. Otherwise message it to carry on. |
| failed, interrupted | a crash, a reboot, a session limit | message it to carry on; it still has its context |

"Message a PM" always means its own thread: `t3_thread_send` with
`mode: "auto"`. A settled thread reopens by itself when a message arrives, and
the PM settles it again when it is done. Write what happened and what you need, with paths to the logs.
Never answer a PM's question for Theo, and don't pass on "Theo said"; he
answers in the PM's thread.

If a thread can't continue (the send fails, or it fails again right away),
open a new thread for the same NAME (step 5) with `RESUME: <worktree path>`,
the old thread's id, and what was in progress. A lost thread is not a failed
attempt. Archive the old thread and note both ids in `P/log.md`.

A merge started before a crash is dead too: treat it as not running.
Re-running `tools/merge-queue` exits 2 if the interrupted merge left
`_integration` dirty or off `main`; then follow the exit-2 row in step 3.
If the interrupted run had already merged the pull request on GitHub
(`gh pr view <n> --json state`), the run is merged: handle it as exit 0
below, and note in `P/log.md` that the baselines were not ratcheted for it.
Don't reset `_integration` yourself without checking what's in it.

### 2. Handle the reports

- `STATUS: READY_TO_MERGE` -> record the pull request number, set the run to
  `QUEUED`, append it to the merge queue in `P/state.md`, and move the issue
  to In review (`tools/board status <issue> "In review"`). The PM settles its
  own thread. Turn its FOLLOW-UPS into issues (see GitHub).
- `STATUS: FAILED` -> the PM has already asked Theo; follow its DECISION line.
  - second attempt (only after attempt 1): write a post-mortem into a new
    brief `P/features/<ID>-a2.md`: the original brief, then
    `## Previous attempt (failed)` with the PM's APPROACH, UNRESOLVED,
    DIAGNOSIS and SUGGESTION, your own read of the review files, and an
    explicit **Do not repeat** line naming the failed method. Set the run to
    `REDISPATCH`; the issue stays In progress. Close attempt 1's draft pull
    request with a comment that the work continues with a different approach
    in a new pull request (`gh pr close <n> --comment "..."`); attempt 2 gets
    a new thread and opens its own.
  - close: remove the run from `P/state.md` (a summary in `P/log.md`), remove
    its worktrees (`git worktree remove`; keep the branches), close the draft
    with a comment saying what was tried and what is still open
    (self-contained, no internal ids), and move the issue to where Theo said.
    Without a word from him on that: label it `tbd`, say in a comment what is
    open, and move it back to Approved so it shows as free.
  - in both cases settle the PM's thread once the draft is closed.
- `STATUS: PARKED` -> set the run to `PARKED`, label the issue `tbd` with a
  comment that states the question and the options. Its slot is free; its
  worktree and thread stay.
- `STATUS: UNPARKED` -> remove `tbd` and say in one line on the issue what was
  decided. Give the PM the next free slot, before anything new: message it to
  go on, and set the run to `RUNNING`.

### 3. Merge queue (one at a time)

Take the head of the queue. If no merge is already running, run
`tools/merge-queue <NAME>` in a background Bash call (about 45 minutes), keep
this thread working with `t3_background_wait`, and `watch_pull_request` its
pull request until it merges. GitHub cancels a macOS job that found no runner
within 15 minutes, and `tools/ci-checks` counts a cancelled job as failed:
restart it with `ci_rerun` while the gate runs.

Before each run, look whether the branch still merges:
`git merge-tree --write-tree origin/main origin/feat/<NAME>` after a fetch.
A conflict (`NEWS.md`, most of the time) goes to its PM first, as "main has
moved"; the gate starts when the PM reports again.

The queue pushes the branch if GitHub's copy is behind, runs the gate on
`main` + the squashed branch, posts the
summary on the pull request with a `gpu-gate` commit status, and on a pass
squash-merges the pull request and fast-forwards the local `main`. On exit:

| Exit | Meaning | Action |
|---|---|---|
| 0 | merged | Remove the run from `P/state.md`. In `P/log.md` record the pull request number, the main SHA, the conformance delta (`conformance_new_passes.txt` count) and the new total, plus the `perf baseline:` lines from `summary.txt` (what the ratchet lowered or added). `git worktree remove` this feature's worktrees; its thread stays settled, so don't message it. The merge closed the issue; check `tools/board show <issue>` says Done and set it if not. If the merge changed `tools/` (`git -C /home/theo/cuplr diff --quiet HEAD origin/main -- tools` fails after a `git -C /home/theo/cuplr fetch origin main`), move the main checkout to it before the next queue run: `git -C /home/theo/cuplr checkout --detach origin/main` (its worktree clean outside `scratchpad/`). The queue refuses to run from a copy of itself or of `tools/lib.sh` that isn't origin/main's (exit 2). |
| 1 | gate failed | Read `summary.txt`. Message the PM with the summary and the paths of the failing logs; run `RUNNING`, issue back to In progress. Not a review round. If **only perf** failed, say so: the PM asks Theo in its thread (perf decisions are his). Two lines are the PM's to fix, never a ratio decision: `suite record: FAIL` (the PM fixes the test, or lists it with a reason in `tools/suite-known-skips.tsv`) and the id check `perf: FAIL (N baseline id(s) without a pass row: ...)` (a benchmark that skipped, errored or did not run; one the pull request removed from `test-perf-regression.R` is retired by the gate itself and shows as `perf: PASS (... retired: ...)`). A plain `perf: FAIL` beside the ratios is a slowdown: Theo's decision, as above. |
| 3 | merge conflict | Message the PM to merge `origin/main` into its branch, re-verify and push; run `RUNNING`, issue back to In progress. |
| 4 | protected tests changed | Message the PM: the acceptance tests changed after its recorded SHA; it must re-commit and update `.protected` or revert. |
| 6 | merged, a ratchet failed | Main is merged and the perf baseline or the suite record (`P/suite_baseline.tsv`) is unchanged. Treat the feature as merged (as in exit 0), read the error in the merge output, and tell Theo. Don't re-run the merge. |
| 7 | gate passed, GitHub refused the merge | Main is unchanged. Read the error (a ruleset, a conflict that appeared on GitHub, the head moved). If the head moved or there is a conflict, treat it as exit 3. Otherwise tell Theo. Don't retry in a loop. |
| 9 | gate passed, a check on the head failed or is pending | Main is unchanged and the `gpu-gate` status is `failure` or `pending`, never `success`. `tools/ci-checks` (its names are in the output and in the pull request comment) looks at the head commit's other checks (R-CMD-check ...) and waits for pending ones, `CUPLYR_CI_WAIT_SECONDS` (default 1800). A cancelled check is no failure of the code: restart it (`ci_rerun`) and run the queue again. A failed check: message the PM to fix it (not a review round), run `RUNNING`, issue back to In progress. Still pending: re-run the queue once it is done. No check run at all counts as pending (Actions hasn't registered the commit yet). "Can't decide" (the message says `ci-checks exit 3`; a failed gh call is already tried three times): read the message. A malformed `tools/ci-known-failures.tsv`, a head with more than 100 check runs or statuses, or a bad `CUPLYR_CI_*` value won't fix itself, so tell Theo; a GitHub outage does, so re-run the queue later. An accepted known failure goes in `tools/ci-known-failures.tsv` with a reason, by a pull request, never by hand (it is main's copy that counts, not the candidate's). |
| 8 | merged, tree differs from the gated candidate | The pull request is merged, but `main` got something the gate didn't test (another merge landed in between, or the local `main` couldn't fast-forward). Treat the feature as merged (as in exit 0), don't ratchet anything by hand, and tell Theo with both SHAs. |
| 2, 5 | setup / empty | Investigate yourself; fix `P/state.md` or the feature files; don't bother the PM unless it's theirs. `no open pull request` or `is a draft` means the PM skipped its last step (open the pull request, or `gh pr ready`): message it. `this queue is not origin/main's: tools/merge-queue ...` (or `tools/lib.sh`) means the main checkout is behind a merge that changed `tools/` (nothing was gated or posted): move it, `git -C /home/theo/cuplr checkout --detach origin/main` (its worktree clean outside `scratchpad/`), and re-run. `CUPLYR_QUEUE_ANY_VERSION=1` skips the check; that is Theo's call, never yours. |
| 143, 130, 129 | queue killed by a signal | Read the last stderr line. Between the `gpu-gate` success and the merge the queue resets the status to `pending` itself. `... pull request #<n> is merged; gpu-gate left at success; ... nothing ratcheted` means the signal came while the merge went through: handle it as exit 8 (merged, nothing ratcheted). |

A run sent back to its PM is `RUNNING` again, and the PM reports
READY_TO_MERGE a second time when it is fixed.

### 4. Capacity

The capacity target is how many runs may be `RUNNING` at once, those waiting
for an answer from Theo included. `QUEUED` and `PARKED` runs don't count. Theo can
pin the target (`P/state.md` says so); a pinned target doesn't move.
Otherwise, from the jobs in `stats.tsv` that started in the last 60 minutes:
- median `wait_s` < 120 and the target is below 4 -> target += 1
- median `wait_s` > 600 -> target -= 1 (minimum 1; don't stop anyone,
  just don't refill)

**Session limits.** When PM threads fail on the API's session limit, they all
do. `schedule_task` one wake-up of this thread (`type: "once"`) about 5
minutes after the stated reset time, and message the PMs then. Don't dispatch
anything new in the 30 minutes before a known reset.

**Pausing.** When Theo wants the machine (a reboot, a BIOS change), message
every `RUNNING` PM to pause, let a running gate finish or stop it when he says
so, and tell him when `tools/gpu-run` holds no lock and every thread is idle.
Message them again when he is done.

### 5. Dispatch

First, `UNPARKED` runs, then runs in `REDISPATCH`, before anything new.
Then, while (runs in `RUNNING`) < target, walk the board in order
(`tools/board list Approved`) and take the first open issue that:
- has no `tbd` label and isn't in `P/state.md` already
- has every `Depends on #n` issue closed
- has no open pull request from someone else (`gh pr list --search "<n>"`)
- is `serial` only if nothing else is in flight, and isn't dispatched next to
  an in-flight serial run
- shares no likely-touched files with an in-flight run

`serial` and the file list are your judgement when you write the brief:
`serial` for changes to shared machinery (the AST, lowering, the optimizer,
the vctrs contract) that would conflict with anything else. Two issues that
are one fix go to one PM; name both.

To dispatch:
1. Read the issue and its comments (`gh issue view <n> --json title,body,comments`;
   piped, `--comments` leaves the issue's own text out). Write
   or refresh the brief `P/features/<NAME>.md`: the goal, the issue's Done
   when, the conformance files expected to flip, constraints, the
   likely-touched files, `serial`, and the post-mortem if it's attempt 2.
2. Create the worktree: `tools/wt-new <ID> <ATTEMPT>` in a background Bash
   call; it compiles once and prints the path. Skip it with `RESUME`.
3. Open the thread with `t3_thread_launch`:
   - `title`: `#<ISSUE> <what it is about, in a few words>`, with
     `(attempt 2)` when it is
   - `workspaceStrategy`: `{type: "existing_worktree", worktreePath: <the worktree>}`
   - `modelSelection`: `{instanceId: "claudeAgent", model: "claude-opus-5-6", options: {effort: "high"}}`
   - `clientRequestId`: `pm-<NAME>-<date>`, so a retry can't open it twice
   - `notifyOnCompletion: true`
   - `message`:

     ```
     Load the parity-pm skill and follow it: you are the PM for this feature.

     NAME: <NAME>
     ID: <ID>
     ATTEMPT: <1|2>
     ISSUE: <n> (<url>)
     BRIEF: /home/theo/cuplr/scratchpad/parity/features/<NAME>.md
     ```
4. Add the run to `P/state.md` as `RUNNING` with the thread id, worktree path,
   files, serial and start time, and move the issue to In progress
   (`tools/board status <n> "In progress"`).

`notifyOnCompletion` fires once, when the thread's first run ends. That is
often only the PM waiting for its first coder: look (step 1), and go on.

### 6. Close the tick

- Update `P/state.md` (runs, queue, capacity) and add a one-line entry for
  this tick to `P/log.md`, with the conformance pass count when it changed.
- **Done**: nothing in flight, the queue is empty, and nothing is
  dispatchable (no open Approved item without `tbd` whose dependencies are
  closed). Tell Theo with a final summary.
- Otherwise end the turn. The next report wakes you.

## Notifications

T3 Code notifies Theo when a turn here ends and when a thread waits for him,
so what he needs to know goes in the reply that ends the turn, first line
first. Keep a reply to what changed, and list every thread that waits for him
with its `link`. Don't use `AskUserQuestion` in this thread while runs are in
flight: it would hold back every report until he answers. A question about one
feature belongs in that feature's thread.

He should hear about: preconditions failing, a ratchet that failed
(merge-queue exit 6), exits 7 and 8, new issues from other people, a merged
feature, and the final summary. Everything else goes in `P/log.md` only.

## Never

- write implementation code or tests, or edit inside a feature worktree
- merge any way other than `tools/merge-queue`, run `gh pr merge`, push, or
  touch `main`
- touch `perf_baseline.json` or `conformance_baseline.tsv`, or run
  `tools/perf-baseline-set` (the merge queue ratchets them; raising a perf entry is Theo's)
- dispatch a third attempt of a feature without Theo's word
- answer a PM's question in Theo's place, or settle a thread whose pull
  request isn't ready (a failed attempt whose draft is closed is the exception)
- move a board item to Approved or Not planned, or reorder the board

## `P/state.md` template

```markdown
# Parity run state (local; never copied to GitHub)

Orchestrator thread: <id>
Capacity target: 3 (pinned by Theo)

## Runs

| Issue | NAME | Attempt | Status | Thread | Worktree | Files | Serial | Started | PR |
|---|---|---|---|---|---|---|---|---|---|

Status: RUNNING (its thread is working or waits for an answer), QUEUED (in the
merge queue, thread settled), PARKED (Theo wants to decide later), REDISPATCH
(attempt 1 failed, attempt 2 not started).

## Merge queue

(NAMEs, head first)
```
