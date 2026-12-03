#!/bin/bash
# Run `python -m <module> [args]` inside the EFE RoboTwin image with this repo and the scratch workspace bound.
# Needs a GPU allocation (do not run on a login node):  scripts/wmx_exec.sh wmx.stage0 smoke --task put_bottles_dustbin
# Inside an array job, "%a" in the arguments becomes $SLURM_ARRAY_TASK_ID and "%n" becomes $SLURM_ARRAY_TASK_COUNT.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
args=()
for x in "$@"; do
  x="${x//%a/${SLURM_ARRAY_TASK_ID:-0}}"; x="${x//%n/${SLURM_ARRAY_TASK_COUNT:-1}}"; args+=("$x")
done
# --nv injects the host's glvnd loaders (libGLdispatch, libGLX, libEGL; built for the host's glibc 2.39) into
# /.singularity.d/libs, ahead of the image's (glibc 2.35), and open3d then fails to import. Put the image's own system
# libs first; the NVIDIA vendor libs exist only in /.singularity.d/libs (appended by Apptainer), so they still load.
IMG_LD="/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu"
exec apptainer exec --nv --writable-tmpfs --cleanenv \
  --env "LD_LIBRARY_PATH=$IMG_LD" \
  --bind "$WMX_REPO" --bind "$WMX_WS" \
  --env "PYTHONPATH=$WMX_REPO:/opt/RoboTwin:$WMX_WS/pylib,WMX_DATA=$WMX_DATA,WMX_RUNS=$WMX_RUNS,WMX_EFE=$WMX_EFE,TORCH_HOME=$TORCH_HOME" \
  --env "WMX_CONFIG=${WMX_CONFIG:-$WMX_REPO/configs/pilot.yaml},SLURM_JOB_ID=${SLURM_JOB_ID:-},OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1},MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}" \
  --pwd "$WMX_REPO" "$WMX_SIF" python -m "${args[@]}"
