#!/bin/bash
# Stage 4: evaluate the 12 frozen models on the shared evaluation set (one array task per model).
#   sbatch scripts/metrics.sbatch       then, anywhere with numpy:  python -m wmx.report && python -m wmx.validate 4
#SBATCH --job-name=wmx-metrics
#SBATCH --partition=gpu-highvram,gpu-preempt-highvram
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100-80g   # one GPU model only (40g and 80g report different names); Unity A100s are in gpu-highvram + gpu-preempt-highvram; avoid L40S (EFE: 4 RoboTwin scenes fail to rebuild there)
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-11%4
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
hostname; date
module list 2>&1 || true
nvidia-smi --query-gpu=name,memory.total --format=csv
source scripts/env.sh
SOURCES=(agent agent_noise random oracle)
SEEDS=(0 1 2)
i=${SLURM_ARRAY_TASK_ID}
apptainer exec --cleanenv "$WMX_SIF" bash -c "which python && python --version"
scripts/wmx_exec.sh wmx.metrics --source "${SOURCES[$((i / 3))]}" --seed "${SEEDS[$((i % 3))]}"
date
