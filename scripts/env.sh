# Source this in every shell and job:  source scripts/env.sh
# Large artifacts live in the scratch workspace (see ~/.claude/CLAUDE.md / Unity docs), never in /work or $HOME.
WMX_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Unity places workspaces on several scratch filesystems (e.g. /scratch4/workspace/...): ask ws_find, don't guess.
if [ -z "${WMX_WS:-}" ] && command -v ws_find >/dev/null 2>&1; then
  WMX_WS="$(ws_find branchrank 2>/dev/null || true)"
fi
WMX_WS="${WMX_WS:-/scratch/workspace/$USER-branchrank}"
export WMX_REPO WMX_WS
export WMX_DATA="$WMX_WS/data"
export WMX_RUNS="$WMX_WS/runs"
export WMX_JOBS="$WMX_WS/jobs"
export WMX_EFE="$WMX_WS/embodied-first-exam"
export WMX_SIF="$WMX_WS/efe-robotwin-0.1.2.sif"
export TORCH_HOME="$WMX_WS/cache/torch"
if [ ! -d "$WMX_WS" ]; then
  echo "warning: $WMX_WS does not exist; run 'ws_allocate branchrank 30' (or set WMX_WS)" >&2
fi
