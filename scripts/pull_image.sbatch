#!/bin/bash
# Convert the EFE RoboTwin image to an Apptainer SIF in the scratch workspace. Building squashfs is not allowed on
# login nodes, so this runs as a small CPU job:  sbatch scripts/pull_image.sbatch
#SBATCH --job-name=wmx-pull-image
#SBATCH --partition=cpu,cpu-preempt
#SBATCH --requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
hostname; date
source scripts/env.sh
if [ -f "$WMX_SIF" ]; then echo "exists: $WMX_SIF"; exit 0; fi
export APPTAINER_CACHEDIR="$WMX_WS/apptainer_cache" APPTAINER_TMPDIR="$WMX_WS/apptainer_tmp"
mkdir -p "$APPTAINER_TMPDIR"
# mksquashfs sizes its buffers from the node's RAM, not the allocation, and was OOM-killed at 16G: cap it explicitly
apptainer build --force --mksquashfs-args "-mem 6G -processors ${SLURM_CPUS_PER_TASK:-4}" "$WMX_SIF.partial" docker://ghcr.io/mll-lab-nu/efe:robotwin-0.1.2
mv "$WMX_SIF.partial" "$WMX_SIF"
ls -la "$WMX_SIF"
apptainer exec --cleanenv "$WMX_SIF" bash -c "which python && python --version && ls /opt/RoboTwin | head"
date
