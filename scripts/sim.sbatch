#!/bin/bash
# Generic GPU job for every simulator / encoder / metrics step. Pass the module and its arguments:
#   sbatch -J wmx-stage0 scripts/sim.sbatch wmx.stage0 smoke --task put_bottles_dustbin
#   sbatch -J wmx-scenes --array=0-9%5 scripts/sim.sbatch wmx.scenes make --seeds 0:80 --shard %a --n-shards %n
#   sbatch -J wmx-convert --array=0-7%4 scripts/sim.sbatch wmx.convert --source random --shard %a --n-shards %n
# Pin ONE GPU type for the whole pilot (spec rule 5): set --constraint to the type recorded as gpu_type.
#SBATCH --job-name=wmx-sim
#SBATCH --partition=gpu-highvram,gpu-preempt-highvram
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100-80g   # one GPU model only (40g and 80g report different names); Unity A100s are in gpu-highvram + gpu-preempt-highvram; avoid L40S (EFE: 4 RoboTwin scenes fail to rebuild there)
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
hostname; date
module list 2>&1 || true
nvidia-smi --query-gpu=name,memory.total --format=csv
source scripts/env.sh
apptainer exec --cleanenv "$WMX_SIF" bash -c "which python && python --version"
scripts/wmx_exec.sh "$@"
date
