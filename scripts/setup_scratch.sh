#!/bin/bash
# One-time setup of the scratch workspace that holds everything large: the container image, a sparse checkout of the
# EFE repo at the pinned commit, DINOv2 weights, data/ and runs/. Run on a LOGIN node (downloads only, no compute).
# Unity scratch is a managed workspace with no snapshots: copy results/ and final checkpoints back to /work.
#
#   ws_allocate branchrank 30            # once; then:  source scripts/env.sh && bash scripts/setup_scratch.sh
set -euo pipefail
: "${WMX_WS:?source scripts/env.sh first}"
EFE_COMMIT=3407d5f731a3a2ba8d5db337af41fb8456ae6dec

mkdir -p "$WMX_WS"/{data,runs,jobs,cache/torch,apptainer_cache}

# 1. EFE at the pinned commit; only the paths this project reads (the full checkout is >1 GB of other suites)
if [ ! -d "$WMX_EFE/.git" ]; then
  git clone --filter=blob:none --no-checkout https://github.com/mll-lab-nu/embodied-first-exam.git "$WMX_EFE"
  git -C "$WMX_EFE" sparse-checkout set --no-cone /tasks/robotwin-2/ /embodied_first_exam/benchmarks/robotwin-2/ \
      /embodied_first_exam/standard/ /docs/ /scripts/task_seed.py /pyproject.toml /README.md
  git -C "$WMX_EFE" checkout "$EFE_COMMIT"
fi
test "$(git -C "$WMX_EFE" rev-parse HEAD)" = "$EFE_COMMIT"

# 2. The RoboTwin image as an Apptainer SIF (several GB; pulled once)
if [ ! -f "$WMX_SIF" ]; then
  APPTAINER_CACHEDIR="$WMX_WS/apptainer_cache" apptainer pull "$WMX_SIF" docker://ghcr.io/mll-lab-nu/efe:robotwin-0.1.2
fi

# 3. DINOv2 code + weights (compute nodes may be offline)
bash "$(dirname "$0")/fetch_dinov2.sh"
echo "setup done: $WMX_WS"
