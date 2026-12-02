#!/bin/bash
# Stage 2 agent runs: Claude Code, unmodified, in the stock Privileged task with only instance.json changed.
# Needs Harbor 0.23.0 and Docker (or rootless podman with cgroup cpu delegation, see 01_EFE_REFERENCE.md); it does
# NOT run under Apptainer. Each run costs Claude tokens: do the 3-run cost check first (02_PILOT_SPEC.md).
#
#   python -m wmx.collect agent-prepare --seeds explore@0:3      # writes data/agent_tasks/*/ and commands.txt
#   bash scripts/agent_runs.sh 3                                 # runs the first 3 commands, sequentially
#   python -m wmx.collect agent-ingest --jobs "$WMX_JOBS" && python -m wmx.collect cost-report
#
# Then review results/stage2_agent_cost.json before running the remaining 37.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
N="${1:?how many runs (from the top of commands.txt, skipping ones already done)}"
: "${CLAUDE_CODE_OAUTH_TOKEN:?put the token from 'claude setup-token' in the environment (or the EFE .env)}"
export CLAUDE_FORCE_OAUTH=1
mkdir -p "$WMX_JOBS"
done_n=0
while read -r cmd; do
  [ -z "$cmd" ] && continue
  out=$(echo "$cmd" | sed -E 's/.* -o ([^ ]+).*/\1/'); out=$(eval echo "$out")
  if [ -d "$out" ]; then echo "skip (exists): $out"; continue; fi
  echo "[$(date)] $cmd"
  eval "$cmd" 2>&1 | tee -a "$WMX_JOBS/agent_runs.log"
  done_n=$((done_n + 1)); [ "$done_n" -ge "$N" ] && break
done < "$WMX_DATA/agent_tasks/commands.txt"
