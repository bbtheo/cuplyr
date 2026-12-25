# #315: tools/ci-checks, tools/merge-queue, tools/merge-gate and tools/perf, end
# to end in a sandbox (helper-gate-sandbox.R).
#
# tools/ci-checks [--known <tsv>] <sha>: exit 0 = every check on the commit is
# done and none failed (apart from the known list, `name<TAB>reason`), 1 = a
# check failed, 2 = a check is still pending after the wait, 3 = can't decide.
# The wait is CUPLYR_CI_WAIT_SECONDS (polled every CUPLYR_CI_POLL_SECONDS),
# counted in polls, not by the clock; our own gpu-gate status never counts.
#
# tools/merge-queue exits 9 when the gate passed but a check on the head failed
# or is still pending; nothing is merged.

# =============================================================================
# tools/ci-checks
# =============================================================================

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
  s315_set_checks(sb, s315_red())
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
  s315_set_checks(sb, s315_red())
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

test_that("#315 extra, ci-checks: no check run at all is pending, then counts once runs exist", {
  s315_skip()
  sb <- s315_sandbox()  # the fake answers an empty list until told otherwise
  r <- s315_ci(sb, env = c(CUPLYR_CI_WAIT_SECONDS = "0"))
  expect_identical(r$status, 2L, info = s315_info(r))
  expect_true(any(grepl("no check runs", r$output, fixed = TRUE)), info = s315_info(r))

  # a workflow that registers after the first look
  sb2 <- s315_sandbox()
  s315_set_checks(sb2, s315_check_runs(), n = 1L)
  s315_set_checks(sb2, s315_green(), n = 2L)
  r2 <- s315_ci(sb2)
  expect_identical(r2$status, 0L, info = s315_info(r2))
  expect_true(file.exists(file.path(sb2$gh, "sleep.log")))

  # and one that never does is not a pass after the wait
  sb3 <- s315_sandbox()
  r3 <- s315_ci(sb3)
  expect_identical(r3$status, 2L, info = s315_info(r3))
})

test_that("#315 extra, ci-checks: a failed gh call is tried again, a counted number of times", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_green())
  writeLines("2", file.path(sb$gh, "fail-first"))  # two failures, the third call answers
  r <- s315_ci(sb)
  expect_identical(r$status, 0L, info = s315_info(r))
  slept <- readLines(file.path(sb$gh, "sleep.log"), warn = FALSE)
  expect_length(slept, 2L)

  # more failures than retries: can't decide
  sb2 <- s315_sandbox()
  s315_set_checks(sb2, s315_green())
  writeLines("3", file.path(sb2$gh, "fail-first"))
  r2 <- s315_ci(sb2)
  expect_identical(r2$status, 3L, info = s315_info(r2))
  expect_length(readLines(file.path(sb2$gh, "sleep.log"), warn = FALSE), 2L)

  # no retries asked: the first failure decides
  sb3 <- s315_sandbox()
  s315_set_checks(sb3, s315_green())
  writeLines("1", file.path(sb3$gh, "fail-first"))
  r3 <- s315_ci(sb3, env = c(CUPLYR_CI_RETRIES = "0"))
  expect_identical(r3$status, 3L, info = s315_info(r3))
  expect_false(file.exists(file.path(sb3$gh, "sleep.log")))
})

test_that("#315 extra, ci-checks: a truncated list of commit statuses can't decide", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_green())
  s315_set_status(sb, list(list(context = "ci/a", state = "success")), total_count = 3L)
  r <- s315_ci(sb)
  expect_identical(r$status, 3L, info = s315_info(r))
})

# =============================================================================
# tools/merge-queue
# =============================================================================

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
  st <- s315_statuses(sb)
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
  s315_set_checks(sb, s315_red())
  main7 <- s315_main7(sb)
  r <- s315_queue(sb)
  expect_identical(r$status, 9L, info = s315_info(r))
  expect_false(s315_merge_called(sb))
  expect_identical(s315_main7(sb), main7)
  expect_true(any(grepl("macos-latest (release)", r$output, fixed = TRUE)), info = s315_info(r))
  st <- s315_statuses(sb)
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
  expect_false(s315_merge_called(sb))
  expect_identical(s315_main7(sb), main7)
  expect_true(any(grepl("pending", r$output, ignore.case = TRUE)), info = s315_info(r))
  st <- s315_statuses(sb)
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
  expect_false(s315_merge_called(sb))
  st <- s315_statuses(sb)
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
  st <- s315_statuses(sb)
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
  expect_false(s315_merge_called(sb))
  st <- s315_statuses(sb)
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

test_that("#315 extra, queue: the known-failure list that counts is main's, not the candidate's", {
  s315_skip()
  known <- c("name\treason", "macos-latest (release)\tthe macOS job fails on main")
  # the pull request lists its own failure: that must not vouch for itself
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_red())
  s315_git(sb$main, "checkout", "-q", "feat/demo")
  writeLines(known, file.path(sb$main, "tools", "ci-known-failures.tsv"))
  s315_commit(sb$main, "the feature lists its own failure", "tools/ci-known-failures.tsv")
  s315_git(sb$main, "push", "-q", "origin", "feat/demo")
  s315_git(sb$main, "checkout", "-q", "--detach", "main")
  main_before <- s315_main_sha(sb)
  r <- s315_queue(sb)
  expect_identical(r$status, 9L, info = s315_info(r))
  expect_identical(s315_main_sha(sb), main_before)
  expect_false(s315_merged(sb))
  expect_true(any(grepl("macos-latest (release)", r$output, fixed = TRUE)), info = s315_info(r))
  st <- s315_statuses(sb)
  expect_false(any(st$state == "success"))

  # main's own list does accept it; the acceptance reaches the comment
  sb2 <- s315_sandbox()
  s315_set_checks(sb2, s315_red())
  writeLines(known, file.path(sb2$integ, "tools", "ci-known-failures.tsv"))
  s315_commit(sb2$integ, "known failure", "tools/ci-known-failures.tsv")
  s315_git(sb2$integ, "push", "-q", "origin", "main")
  r2 <- s315_queue(sb2)
  expect_identical(r2$status, 0L, info = s315_info(r2))
  expect_true(s315_merged(sb2))
  comments <- list.files(sb2$gh, pattern = "^comment-.*[.]md$", full.names = TRUE)
  expect_gte(length(comments), 1L)
  text <- paste(unlist(lapply(comments, readLines, warn = FALSE)), collapse = "\n")
  expect_true(grepl("accepted macos-latest (release)", text, fixed = TRUE), info = text)
})

test_that("#315 extra, queue: a failed suite record write exits 6 and leaves the record, with the merge's success standing", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_green())
  # a suite.tsv without a status column can't become a record
  s315_write_tsv(s315_suite_rows[, c("file", "test")], file.path(sb$fix, "suite.tsv"))
  writeLines(c("file\ttest\tstatus", "test-old.R\told\tpass"), s315_record(sb))
  writeLines("0123456789abcdef0123456789abcdef01234567", s315_record_commit(sb))
  record_before <- readLines(s315_record(sb))
  commit_before <- readLines(s315_record_commit(sb))
  r <- s315_queue(sb)
  expect_identical(r$status, 6L, info = s315_info(r))
  expect_true(s315_merged(sb))
  expect_identical(readLines(s315_record(sb)), record_before)
  expect_identical(readLines(s315_record_commit(sb)), commit_before)
  expect_length(list.files(sb$parity, pattern = "[.]tmp[.]"), 0L)
  # the perf ratchet still ran, and the merge's success is the last word
  expect_true(file.exists(file.path(sb$fix, "ratchet.log")))
  st <- s315_statuses(sb)
  expect_identical(st$state, "success")
})

test_that("#315 extra, queue: the record's commit is stored beside it, and only a merged gate writes it", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_green())
  r <- s315_queue(sb)
  expect_identical(r$status, 0L, info = s315_info(r))
  expect_true(file.exists(s315_record_commit(sb)))
  expect_identical(trimws(readLines(s315_record_commit(sb))), s315_main_sha(sb))
  # a normal run posts exactly one status: the trap leaves a merged success alone
  expect_identical(s315_statuses(sb)$state, "success")

  # a gate that fails writes neither file
  sb2 <- s315_sandbox()
  s315_set_checks(sb2, s315_green())
  writeLines("1", file.path(sb2$fix, "gate.rc"))
  r2 <- s315_queue(sb2)
  expect_identical(r2$status, 1L, info = s315_info(r2))
  expect_false(file.exists(s315_record(sb2)))
  expect_false(file.exists(s315_record_commit(sb2)))
})

test_that("#315 extra, queue: a queue killed between the success and the merge resets gpu-gate to pending", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_green())
  file.create(file.path(sb$gh, "kill-on-merge"))
  main_before <- s315_main_sha(sb)
  r <- s315_queue(sb)
  expect_identical(r$status, 143L, info = s315_info(r))
  expect_identical(s315_main_sha(sb), main_before)
  expect_false(s315_merged(sb))
  st <- s315_statuses(sb)
  expect_identical(st$state, c("success", "pending"))
  expect_true(grepl(substr(main_before, 1L, 7L), st$description[[2]], fixed = TRUE), info = st$description[[2]])
  expect_true(all(nchar(st$description) <= 140L))
  expect_false(file.exists(s315_record(sb)))
})

test_that("#315 extra, queue: a refused merge posts one pending, not two", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_green())
  file.create(file.path(sb$gh, "refuse-merge"))
  r <- s315_queue(sb)
  expect_identical(r$status, 7L, info = s315_info(r))
  expect_identical(s315_statuses(sb)$state, c("success", "pending"))
})

test_that("#315 extra, queue: a signal while the merge goes through leaves the merged success alone", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_green())
  file.create(file.path(sb$gh, "kill-after-merge"))
  main_before <- s315_main_sha(sb)
  r <- s315_queue(sb)
  expect_identical(r$status, 143L, info = s315_info(r))
  expect_true(s315_merged(sb))
  expect_false(identical(s315_main_sha(sb), main_before))
  # GitHub says MERGED: no pending over the merged pull request
  expect_identical(s315_statuses(sb)$state, "success")
  expect_true(any(grepl("is merged", r$output, fixed = TRUE)), info = s315_info(r))
  expect_true(any(grepl("nothing ratcheted", r$output, fixed = TRUE)), info = s315_info(r))
  # and nothing was ratcheted
  expect_false(file.exists(s315_record(sb)))
  expect_false(file.exists(file.path(sb$fix, "ratchet.log")))
})

# The queue's own copy against origin/main's (the main checkout stays behind
# after a merge that changed tools/).
s315_change_tools_on_main <- function(sb, file) {
  path <- file.path(sb$integ, "tools", file)
  cat("# a later version\n", file = path, append = TRUE)
  s315_commit(sb$integ, paste("change", file), file.path("tools", file))
  s315_git(sb$integ, "push", "-q", "origin", "main")
}

test_that("#315 extra, queue: a queue script or lib.sh that isn't origin/main's refuses with exit 2 before posting", {
  s315_skip()
  # main moved on with a new queue script; the main checkout still has the old
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_green())
  s315_change_tools_on_main(sb, "merge-queue")
  main_before <- s315_main_sha(sb)
  r <- s315_queue(sb)
  expect_identical(r$status, 2L, info = s315_info(r))
  expect_true(any(grepl("tools/merge-queue", r$output, fixed = TRUE)), info = s315_info(r))
  expect_true(any(grepl("checkout --detach origin/main", r$output, fixed = TRUE)), info = s315_info(r))
  expect_false(any(grepl("tools/lib.sh", r$output, fixed = TRUE)), info = s315_info(r))
  # before the gate and before anything reached the pull request
  expect_length(s315_calls(sb), 0L)
  expect_false(dir.exists(file.path(sb$parity, "gates")))
  expect_false(s315_merged(sb))
  expect_identical(s315_main_sha(sb), main_before)

  # a local edit of lib.sh in the main checkout is caught the same way
  sb2 <- s315_sandbox()
  s315_set_checks(sb2, s315_green())
  cat("# a local edit\n", file = file.path(sb2$main, "tools", "lib.sh"), append = TRUE)
  r2 <- s315_queue(sb2)
  expect_identical(r2$status, 2L, info = s315_info(r2))
  expect_true(any(grepl("tools/lib.sh", r2$output, fixed = TRUE)), info = s315_info(r2))
  expect_length(s315_calls(sb2), 0L)

  # main changing another tools/ file (the integration worktree runs main's) is fine
  sb3 <- s315_sandbox()
  s315_set_checks(sb3, s315_green())
  s315_change_tools_on_main(sb3, "ci-checks")
  r3 <- s315_queue(sb3)
  expect_identical(r3$status, 0L, info = s315_info(r3))
  expect_true(s315_merged(sb3))
})

test_that("#315 extra, queue: CUPLYR_QUEUE_ANY_VERSION=1 runs a copy that isn't origin/main's", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_green())
  s315_change_tools_on_main(sb, "merge-queue")
  r <- s315_queue(sb, env = c(CUPLYR_QUEUE_ANY_VERSION = "1"))
  expect_identical(r$status, 0L, info = s315_info(r))
  expect_true(s315_merged(sb))
  expect_identical(s315_statuses(sb)$state, "success")
})

test_that("#315 extra, queue: a long wait puts a count in the comment, not every 'looking again' line", {
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_check_runs(s315_run_obj("ubuntu-latest (release)", status = "in_progress",
                                                   conclusion = NULL)))
  r <- s315_queue(sb, env = c(CUPLYR_CI_WAIT_SECONDS = "300", CUPLYR_CI_POLL_SECONDS = "30"))
  expect_identical(r$status, 9L, info = s315_info(r))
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
  s315_skip()
  sb <- s315_sandbox()
  s315_set_checks(sb, s315_green())
  writeLines("bench_gone", file.path(sb$fix, "perf_retired.txt"))
  r <- s315_queue(sb)
  expect_identical(r$status, 0L, info = s315_info(r))
  log <- readLines(file.path(sb$fix, "ratchet.log"), warn = FALSE)
  expect_true(any(grepl("--retired .*perf_retired[.]txt", log)), info = paste(log, collapse = "\n"))

  # no retired ids: no option
  sb2 <- s315_sandbox()
  s315_set_checks(sb2, s315_green())
  r2 <- s315_queue(sb2)
  expect_identical(r2$status, 0L, info = s315_info(r2))
  log2 <- readLines(file.path(sb2$fix, "ratchet.log"), warn = FALSE)
  expect_false(any(grepl("--retired", log2, fixed = TRUE)))
})

# =============================================================================
# tools/merge-gate
# =============================================================================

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

test_that("#315 extra, gate: a renamed benchmark passes the real gate script and its id is written for the ratchet", {
  s315_skip()
  sb <- s315_gate_sandbox(benchmarks = TRUE)
  s315_write_perf_baseline(file.path(sb$main, "scratchpad", "perf_baseline.json"),
                           c("bench_a", "bench_b", "bench_gone"))
  r <- s315_gate(sb)
  expect_false(r$status == 0L, info = s315_sinfo(r))
  expect_true(any(grepl("^perf: FAIL.*bench_gone", r$summary)), info = paste(r$summary, collapse = "\n"))

  # the candidate edits the benchmarks file (here: the working tree against main)
  writeLines('test_that("perf: bench_b", { expect_true(TRUE) })',
             file.path(sb$main, "tests", "testthat", "test-perf-regression.R"))
  unlink(file.path(sb$parity, "gates"), recursive = TRUE)
  r2 <- s315_gate(sb)
  expect_identical(r2$status, 0L, info = s315_sinfo(r2))
  expect_true(any(grepl("^perf: PASS.*retired: bench_gone", r2$summary)), info = paste(r2$summary, collapse = "\n"))
  expect_identical(readLines(file.path(r2$out, "perf_retired.txt")), "bench_gone")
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

# The real gate with these outputs and exit statuses of the 26.02 build (`out`,
# `rc`) and of the 26.10 deprecation check (`dep_out`, `dep_rc`).
s373_gate_with_build <- function(out, rc, dep_out = "deprecations: PASS (fixture)", dep_rc = 0L) {
  sb <- s315_gate_sandbox(benchmarks = TRUE, frame = parent.frame())
  writeLines(out, file.path(sb$fix, "build-check.out"))
  writeLines(as.character(rc), file.path(sb$fix, "build-check.rc"))
  writeLines(dep_out, file.path(sb$fix, "deprecations-check.out"))
  writeLines(as.character(dep_rc), file.path(sb$fix, "deprecations-check.rc"))
  r <- s315_gate(sb)
  r$info <- s315_sinfo(r)
  r
}

test_that("#373 extra, gate: a build line that says PASS with a non-zero exit is reported as that", {
  s315_skip()
  r <- s373_gate_with_build("build: PASS (compiled against libcudf 26.02.1)", 3L)
  expect_false(r$status == 0L, info = r$info)
  expect_true("build: FAIL (the check printed PASS but exited 3; see build-rapids2602.log)" %in% r$summary,
              info = r$info)
  expect_false(any(grepl("no verdict", r$summary, fixed = TRUE)), info = r$info)
  expect_false(any(startsWith(r$summary, "build: PASS")), info = r$info)
})

test_that("#373 extra, gate: the compiler errors in the summary carry no local path", {
  s315_skip()
  home <- Sys.getenv("HOME")
  skip_if(!nzchar(home) || identical(home, "/"), "no home directory to hide")
  r <- s373_gate_with_build(c(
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
  s315_skip()
  # a header only 26.10 has, and a compiler killed for lack of memory
  r <- s373_gate_with_build(c(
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
  s315_skip()
  dep_line <- paste("deprecations: FAIL (the build failed with 1 compiler error and no call to a",
                    "deprecated declaration; see the build log)")
  r <- s373_gate_with_build("build: PASS (fixture)", 0L, dep_rc = 2L, dep_out = c(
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
  s315_skip()
  call <- "ops_a.cpp:5:3: error: 'f' is deprecated [-Werror=deprecated-declarations]"
  r <- s373_gate_with_build("build: PASS (fixture)", 0L, dep_rc = 2L, dep_out = c(
    call,
    "ops_b.cpp:9:1: error: 'g' was not declared in this scope",
    "deprecations: FAIL (1 calls to deprecated declarations, listed under 'deprecation diagnostics')"
  ))
  expect_false(r$status == 0L, info = r$info)
  expect_true(call %in% r$summary, info = r$info)
  expect_false(any(grepl("ops_b.cpp", r$summary, fixed = TRUE)), info = r$info)
})

# =============================================================================
# tools/perf
# =============================================================================

test_that("#315 extra, tools/perf: runs the gate's perf check after the run, and retires an id with the same rule", {
  s315_skip()
  sb <- s315_sandbox()
  s315_write_perf_baseline(file.path(sb$main, "scratchpad", "perf_baseline.json"),
                           c("bench_a", "bench_b", "bench_gone"))
  r <- s315_run(sb, "tools/perf")
  expect_false(r$status == 0L, info = s315_info(r))
  expect_true(any(grepl("^perf: FAIL.*bench_gone", r$output)), info = s315_info(r))

  writeLines('test_that("perf: bench_b", { })', file.path(sb$main, "tests", "testthat", "test-perf-regression.R"))
  r2 <- s315_run(sb, "tools/perf")
  expect_identical(r2$status, 0L, info = s315_info(r2))
  expect_true(any(grepl("^perf: PASS.*retired: bench_gone", r2$output)), info = s315_info(r2))

  # a run that failed keeps its own status and is not looked at again
  writeLines("1", file.path(sb$fix, "perf.rc"))
  r3 <- s315_run(sb, "tools/perf")
  expect_identical(r3$status, 1L, info = s315_info(r3))
  expect_false(any(grepl("^perf: ", r3$output)))

  # the caller's --out is where the results go
  writeLines("0", file.path(sb$fix, "perf.rc"))
  res <- file.path(sb$t, "perf-results.tsv")
  r4 <- s315_run(sb, "tools/perf", c("--out", res))
  expect_identical(r4$status, 0L, info = s315_info(r4))
  expect_true(file.exists(res))
})

test_that("#315 extra, tools/perf: a stale branch measures its own changes against the merge base", {
  s315_skip()
  sb <- s315_sandbox()
  main <- sb$main
  # the branch point defines bench_a and bench_x ...
  s315_perf_file(main, c("bench_a", "bench_x"))
  s315_commit(main, "branch point")
  at_branch <- s315_git(main, "rev-parse", "HEAD")
  # ... and main then added bench_c
  s315_perf_file(main, c("bench_a", "bench_x", "bench_c"))
  s315_commit(main, "main adds bench_c")
  s315_git(main, "push", "-q", "origin", "HEAD:main")
  s315_git(main, "checkout", "-q", "--detach", at_branch)
  s315_write_perf_baseline(file.path(main, "scratchpad", "perf_baseline.json"),
                           c("bench_a", "bench_b", "bench_x", "bench_c"))

  # the branch has not touched the file: bench_x is still defined and did not
  # run (a failure); bench_c is main's, listed, not a failure
  r <- s315_run(sb, "tools/perf")
  expect_identical(r$status, 3L, info = s315_info(r))
  expect_true(any(grepl("^perf: FAIL.*without a pass row: bench_x;", r$output)), info = s315_info(r))
  expect_true(any(grepl("added on main after this branch.*: bench_c$", r$output)), info = s315_info(r))

  # the branch removes bench_x: retired; bench_c still only listed
  s315_perf_file(main, "bench_a")
  r2 <- s315_run(sb, "tools/perf")
  expect_identical(r2$status, 0L, info = s315_info(r2))
  expect_true(
    any(grepl("^perf: PASS \\(1 baseline id\\(s\\) retired: bench_x;", r2$output)), info = s315_info(r2)
  )
  expect_true(any(grepl("added on main after this branch.*: bench_c$", r2$output)), info = s315_info(r2))
  expect_false(any(grepl("retired: .*bench_c", r2$output)), info = s315_info(r2))
})
