#!/bin/bash
# Stage 2 agent runs WITHOUT Harbor (Unity has no docker/podman, no subuid ranges, no cgroup delegation; see
# results/ probe). This is the spec's fallback: "start Claude Code in the base image with the same instruction and
# Session, and note the deviation in meta". One array task = one explore scene = one unmodified Claude Code run.
#
#   python -m wmx.collect agent-prepare --seeds explore           # variant task dirs (no solution/ copied)
#   sbatch --array=0-2 scripts/agent_apptainer.sbatch             # the 3-run cost check (explore scenes 0..2)
#   sbatch --array=3-39%8 scripts/agent_apptainer.sbatch          # the rest, after reviewing the cost
#
# Matches the EFE Privileged task: instruction.md as the prompt, /app/instance.json, /opt/tools/rcb_traj.py,
# PYTHONPATH=/opt/tools:/opt/RoboTwin, WORKDIR /app, 1800 s, 4 CPUs, 10 GiB, one GPU, /run/rcb-limits/usage.json.
# Isolation: --containall with a fresh HOME; only the run's own /app, the task's rcb_traj.py and the CLI are mounted.
# The agent never sees the EFE checkout (which holds the reference solution), this repo, or the user's ~/.claude.
# Deviations (recorded in result.json -> episode meta): no Harbor; egress is not allowlisted (web tools are disabled
# instead); limits are enforced by Slurm, not by the EFE monitor.
#
# Needs CLAUDE_CODE_OAUTH_TOKEN in the environment or in $WMX_WS/secrets/claude_oauth_token (chmod 600).
#SBATCH --job-name=wmx-agent
#SBATCH --partition=gpu-highvram,gpu-preempt-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100-80g
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
hostname; date; nvidia-smi --query-gpu=name --format=csv,noheader
source scripts/env.sh
AGENT_TIMEOUT_S=1800
MODEL=claude-opus-5-5
EFFORT=high

if [ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" ]; then
  f="$WMX_WS/secrets/claude_oauth_token"
  [ -r "$f" ] || { echo "no CLAUDE_CODE_OAUTH_TOKEN and no $f" >&2; exit 2; }
  CLAUDE_CODE_OAUTH_TOKEN="$(tr -d '[:space:]' < "$f")"
fi
export APPTAINERENV_CLAUDE_CODE_OAUTH_TOKEN="$CLAUDE_CODE_OAUTH_TOKEN"   # env, not argv: invisible to `ps`

IDX=${SLURM_ARRAY_TASK_ID:?run as an array job}
SEED=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['splits']['explore'][int(sys.argv[2])])" \
       "$WMX_DATA/scenes/split.json" "$IDX" 2>/dev/null || \
       apptainer exec --cleanenv "$WMX_SIF" python -c "import json,sys; print(json.load(open(sys.argv[1]))['splits']['explore'][int(sys.argv[2])])" "$WMX_DATA/scenes/split.json" "$IDX")
TASKDIR=$(ls -d "$WMX_DATA"/agent_tasks/*-seed"$SEED" | head -1)
RUN="$WMX_JOBS/seed$SEED"
echo "explore[$IDX] = seed $SEED -> $RUN"
if [ -f "$RUN/result.json" ]; then echo "done already"; exit 0; fi
rm -rf "$RUN"; mkdir -p "$RUN"/{app/output,tools,home,limits,log}
cp "$TASKDIR/environment/instance.json" "$RUN/app/instance.json"
cp "$TASKDIR/environment/rcb_traj.py" "$RUN/tools/rcb_traj.py"
PROMPT="$(cat "$TASKDIR/instruction.md")"
CLAUDE_BIN="$(readlink -f "$(command -v claude)")"
IMG_LD="/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu"   # see scripts/wmx_exec.sh

T0=$(date +%s)
set +e
apptainer exec --nv --containall --writable-tmpfs --cleanenv \
  --bind "$RUN/app:/app" --bind "$RUN/tools:/opt/tools" --bind "$RUN/home:/root" --bind "$RUN/limits:/run/rcb-limits" --bind "$RUN/log:/var/log/wmx" \
  --bind "$CLAUDE_BIN:/usr/local/bin/claude:ro" \
  --env "HOME=/root,PYTHONPATH=/opt/tools:/opt/RoboTwin,LD_LIBRARY_PATH=$IMG_LD,DISABLE_AUTOUPDATER=1,IS_SANDBOX=1" \
  --env "OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4},RCB_T0=$T0,RCB_LIMIT_S=$AGENT_TIMEOUT_S" \
  --pwd /app "$WMX_SIF" bash -c '
    ( while true; do now=$(date +%s); left=$(( RCB_T0 + RCB_LIMIT_S - now ));
        printf "{\"time_left_s\": %d, \"deadline_utc\": \"%s\"}\n" "$left" "$(date -u -d @$((RCB_T0 + RCB_LIMIT_S)) +%FT%TZ)" \
          > /run/rcb-limits/usage.json.tmp && mv /run/rcb-limits/usage.json.tmp /run/rcb-limits/usage.json; sleep 5; done ) &
    timeout --signal=TERM --kill-after=30 "$RCB_LIMIT_S" claude -p "$0" --model "$1" --effort "$2" \
      --dangerously-skip-permissions --disallowed-tools WebSearch WebFetch \
      --output-format stream-json --verbose > /var/log/wmx/transcript.jsonl 2> /var/log/wmx/claude.stderr' \
  "$PROMPT" "$MODEL" "$EFFORT"
RC=$?
set -e
T1=$(date +%s)

apptainer exec --cleanenv --bind "$RUN" "$WMX_SIF" python - "$RUN" "$RC" "$T0" "$T1" "$SEED" "$MODEL" "$EFFORT" <<'EOF'
import json, os, sys
run, rc, t0, t1, seed, model, effort = sys.argv[1:8]
res = {"seed": int(seed), "exit_code": int(rc), "timed_out": int(rc) == 124, "wall_s": int(t1) - int(t0),
       "model": model, "effort": effort,
       "harness": "claude-code via Apptainer fallback (no Harbor): instruction.md prompt, fresh HOME, web tools disabled, "
                  "Slurm limits (4 CPU, 10 GiB, 1 GPU, 1800 s); egress not allowlisted"}
tp = os.path.join(run, "log", "transcript.jsonl")
final = None
if os.path.exists(tp):
    for line in open(tp, errors="replace"):
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("type") == "result":
            final = ev
if final:
    res.update({"total_cost_usd": final.get("total_cost_usd"), "num_turns": final.get("num_turns"),
                "duration_ms": final.get("duration_ms"), "usage": final.get("usage"), "is_error": final.get("is_error")})
out = os.path.join(run, "app", "output")
res["handed_in_trajectory"] = os.path.exists(os.path.join(out, "trajectory.npz"))
res["n_trace_files"] = len([f for f in os.listdir(os.path.join(out, "rcb_trace"))]) if os.path.isdir(os.path.join(out, "rcb_trace")) else 0
json.dump(res, open(os.path.join(run, "result.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "usage"}))
EOF
date
