#!/usr/bin/env bash
# PreToolUse(Bash) guard for every Claude session in this repo.
# Exit 2 blocks the call and shows stderr to the agent.
cmd="$(jq -r '.tool_input.command // ""')"
deny() { echo "BLOCKED by .claude/hooks/guard-bash.sh: $1" >&2; exit 2; }

# A command word in shell-command position (start, or after ; & | ( $( ),
# optionally behind VAR=val assignments or `env`.
pos='(^|[;&|(]|\$\()[[:space:]]*(env[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*=[^[:space:]]*[[:space:]]+)*'

# R CMD INSTALL only as a command, so commit messages and PR bodies can quote it;
# the R-level installers anywhere, since they hide inside tools/r '<expr>'.
if grep -Eq "${pos}R[[:space:]]+CMD[[:space:]]+INSTALL" <<<"$cmd" ||
   grep -Eq 'devtools::install|remotes::install|pak::|install_cuplyr' <<<"$cmd"; then
  deny "cuplyr is never installed. Tests run via pkgload::load_all() through tools/test, tools/test-file, tools/r."
fi
if grep -Eq "${pos}pixi([[:space:]]|$)" <<<"$cmd"; then
  deny "don't call pixi from agents (it can re-install the shared env from a worktree). Use tools/test, tools/test-file, tools/perf, tools/conformance, tools/r, tools/document, tools/build."
fi
if grep -Eq "${pos}(Rscript|R)([[:space:]]|$)" <<<"$cmd"; then
  deny "raw R/Rscript bypasses the GPU lock. Use tools/r '<expr>' for ad-hoc R, or tools/test-file / tools/test / tools/document."
fi
if grep -q 'CUPLYR_PERF_RECORD' <<<"$cmd"; then
  deny "a full perf re-record is Theo's (after a hardware change). tools/merge-queue ratchets the baseline down after a passing gate. Report the perf result instead."
fi
if grep -Eq "${pos}(bash[[:space:]]+|sh[[:space:]]+)?[^[:space:]]*perf-baseline-set([[:space:]]|$)" <<<"$cmd"; then
  deny "tools/perf-baseline-set raises perf baseline entries and is Theo's. tools/merge-queue ratchets both baselines after a passing gate. Report the perf result instead."
fi
if grep -Eq "${pos}(bash[[:space:]]+|sh[[:space:]]+)?[^[:space:]]*site-publish([[:space:]]|$)" <<<"$cmd"; then
  deny "tools/site-publish pushes the website to gh-pages and is Theo's. Build the site with tools/site and look at docs/ instead."
fi
if grep -q 'perf-ratchet' <<<"$cmd" && grep -q 'perf_baseline\.json' <<<"$cmd"; then
  deny "tools/perf-ratchet on the real perf baseline is tools/merge-queue's job after a passing gate. Use a temp copy to test it."
fi
# Reading a baseline is fine (cat, awk 'NR>1', diff ...); writing it is not:
# a redirect into it, or a file-writing command on the same line.
bl='(perf_baseline\.json|conformance_baseline\.tsv|suite_baseline\.(tsv|commit))'
if grep -Eq "$bl" <<<"$cmd" &&
   { grep -Eq ">>?[[:space:]]*[^[:space:]&|;]*$bl" <<<"$cmd" ||
     grep -Eq 'sed[[:space:]]+-i|(^|[[:space:];&|(])(cp|mv|rm|tee|truncate|dd|ln)[[:space:]]' <<<"$cmd" ||
     grep -Eq "(write|saveRDS|writeLines|write_tsv|fwrite|open\([^)]*['\"][wa])" <<<"$cmd"; }; then
  deny "the perf and conformance baselines and the suite record are not writable by agents. tools/merge-queue ratchets them after a passing gate; raising a perf entry is Theo's (tools/perf-baseline-set)."
fi
# Pushing: only a feature branch, by name, to origin, and never forced:
#   git [-C <dir>] push [-u|--set-upstream|-q|--quiet] origin feat/<name>
# main moves on GitHub only when tools/merge-queue merges a pull request.
gitc='git[[:space:]]+(-C[[:space:]]+[^[:space:]]+[[:space:]]+)*'
if grep -Eq "${pos}${gitc}push([[:space:]]|$)" <<<"$cmd"; then
  ok="^${gitc}push([[:space:]]+(-u|--set-upstream|-q|--quiet))*[[:space:]]+origin[[:space:]]+feat/[A-Za-z0-9._-]+[[:space:]]*$"
  while IFS= read -r p; do
    p="$(sed -E 's/[[:space:]]+[0-9]*>.*$//' <<<"$p")"
    grep -Eq "$ok" <<<"$p" ||
      deny "agents push feature branches only: git push origin feat/<name> (no force, no other refs). main moves through tools/merge-queue; everything else is Theo's."
  done < <(grep -Eo "${gitc}push([[:space:]][^;&|]*)?" <<<"$cmd")
fi
if grep -Eq "${pos}gh[[:space:]]+pr[[:space:]]+merge([[:space:]]|$)" <<<"$cmd"; then
  deny "pull requests merge only through tools/merge-queue, after the gate passes."
fi
# Checking main out (outside the integration worktree) would let commits land
# on it; --detach only moves HEAD, so it's allowed.
if grep -Eq "${pos}${gitc}(checkout|switch)[[:space:]]+(-[^[:space:]]+[[:space:]]+)*main([[:space:]]|$)" <<<"$cmd" &&
   ! grep -q -- '--detach' <<<"$cmd"; then
  deny "main only moves via tools/merge-queue (git switch --detach main is fine)."
fi
if grep -Eq "git[[:space:]]+branch[[:space:]]+(-f|-D|-d|-M|-m)[[:space:]].*\bmain\b|update-ref[[:space:]]+refs/heads/main" <<<"$cmd"; then
  deny "main only moves via tools/merge-queue."
fi
exit 0
