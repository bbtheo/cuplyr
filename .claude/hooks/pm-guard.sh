#!/usr/bin/env bash
# PreToolUse(Bash) guard for PM threads (wired in .claude/settings.json).
# Merging, integration setup and the roadmap board belong to the orchestrator.
#
# A PM is a T3 Code thread that starts in its feature's worktree, so it has no
# agent file to carry this hook. The project directory tells it apart: a
# session that starts in a worktree on feat/<name> is a PM's (or one of its
# subagents); the orchestrator starts in the main checkout, which is detached.
branch="$(git -C "${CLAUDE_PROJECT_DIR:-.}" symbolic-ref --quiet --short HEAD 2>/dev/null)"
[[ "$branch" == feat/* ]] || exit 0
cmd="$(jq -r '.tool_input.command // ""')"
if grep -Eq 'tools/(merge-queue|merge-gate|parity-init)' <<<"$cmd"; then
  echo "BLOCKED by .claude/hooks/pm-guard.sh: merging is the orchestrator's job. Report READY_TO_MERGE instead." >&2
  exit 2
fi
if grep -Eq 'gh[[:space:]]+project[[:space:]]+(item-add|item-edit|item-delete|item-archive|edit|create|delete|copy|close|field-create|field-delete|link|unlink|mark-template)|tools/board[[:space:]]+(add|status)' <<<"$cmd"; then
  echo "BLOCKED by .claude/hooks/pm-guard.sh: the roadmap board is the orchestrator's. Report your status; the orchestrator moves the issue." >&2
  exit 2
fi
exit 0
