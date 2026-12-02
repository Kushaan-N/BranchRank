#!/bin/bash
# Download the DINOv2 hub code and ViT-S/14 weights into $TORCH_HOME (about 90 MB). Login node; no compute.
set -euo pipefail
: "${TORCH_HOME:?source scripts/env.sh first}"
mkdir -p "$TORCH_HOME/hub/checkpoints"
if [ ! -d "$TORCH_HOME/hub/facebookresearch_dinov2_main" ]; then
  git clone --depth 1 https://github.com/facebookresearch/dinov2.git "$TORCH_HOME/hub/facebookresearch_dinov2_main"
fi
W="$TORCH_HOME/hub/checkpoints/dinov2_vits14_pretrain.pth"
if [ ! -f "$W" ]; then
  curl -fL -o "$W" https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
fi
sha256sum "$W" | tee "$W.sha256"
