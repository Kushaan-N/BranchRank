#!/bin/bash
# Stage 3: 12 predictors (4 datasets x 3 seeds), one array task each, then the state decoder for that model.
#   sbatch scripts/train.sbatch            (after norm-stats; model.grad_steps must be set in configs/pilot.yaml)
# Array index i -> source = SOURCES[i / 3], seed = ensemble_seeds[i % 3]. Concurrency capped at 4.
#SBATCH --job-name=wmx-train
#SBATCH --partition=gpu-highvram
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100-80g   # one GPU model only (40g and 80g report different names); Unity A100s are in gpu-highvram + gpu-preempt-highvram; avoid L40S (EFE: 4 RoboTwin scenes fail to rebuild there)
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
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
src=${SOURCES[$((i / 3))]}; seed=${SEEDS[$((i % 3))]}
echo "source=$src seed=$seed"
apptainer exec --cleanenv "$WMX_SIF" bash -c "which python && python --version"
scripts/wmx_exec.sh wmx.model.train train --source "$src" --seed "$seed"
scripts/wmx_exec.sh wmx.model.decoder --source "$src" --seed "$seed"
date
