"""Frozen DINOv2 ViT-S/14 encoder: head-camera frame (240x320) -> resize 224x224 -> 256 patch features of 384 dims.

The spec asks to reuse the LatentShift encoder wrapper. That code was not available here, so this is a minimal
equivalent (torch.hub dinov2_vits14, ImageNet normalisation, x_norm_patchtokens). Before Stage 3, diff it against
LatentShift's wrapper (resize mode, normalisation, which token output) and align if they differ.

The encoder is frozen, so features are computed once per frame and cached:
    python -m wmx.model.encoder --source agent      # data/features/<source>/<episode id>.npy, (N+1, 256, 384) fp16
    python -m wmx.model.encoder --eval              # data/eval/features/<state>.npz
Weights must be in $TORCH_HOME before a compute-node job (scripts/fetch_dinov2.sh): compute nodes may be offline.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..config import Paths, load_config

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Encoder(torch.nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        m = cfg["model"]
        os.environ.setdefault("TORCH_HOME", str(Path(cfg["paths"]["torch_home"]).resolve()))
        self.net = torch.hub.load("facebookresearch/dinov2", m["encoder"], trust_repo=True, skip_validation=True)
        self.net.eval().requires_grad_(False)
        self.size = int(m["image_size"])
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        self.n_patches, self.dim = int(m["n_patches"]), int(m["feat_dim"])

    @torch.no_grad()
    def forward(self, frames_uint8: torch.Tensor) -> torch.Tensor:
        """(B, H, W, 3) uint8 -> (B, 256, 384) float32."""
        x = frames_uint8.permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False, antialias=True)
        x = (x - self.mean) / self.std
        z = self.net.forward_features(x)["x_norm_patchtokens"]
        assert z.shape[1:] == (self.n_patches, self.dim), z.shape
        return z


@torch.no_grad()
def encode_frames(enc: Encoder, frames: np.ndarray, batch: int = 64) -> np.ndarray:
    dev = next(enc.parameters()).device
    out = [enc(torch.from_numpy(np.ascontiguousarray(frames[i:i + batch])).to(dev)).cpu().numpy()
           for i in range(0, len(frames), batch)]
    return np.concatenate(out, 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--source", help="episode source (agent, agent_noise, random, oracle, val)")
    ap.add_argument("--eval", action="store_true", help="encode the Stage 4 evaluation branches")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    a = ap.parse_args()
    cfg = load_config(a.config); paths = Paths.from_cfg(cfg)
    dt = np.dtype(cfg["model"]["features_dtype"])
    enc = Encoder(cfg).cuda()
    if a.eval:
        files = sorted((paths.eval / "states").glob("*.npz"))
        out_dir = paths.eval / "features"
    else:
        files = sorted((paths.episodes / a.source).glob("*.npz"))
        out_dir = paths.features / a.source
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(files):
        if i % a.n_shards != a.shard:
            continue
        if a.eval:
            dst = out_dir / f.name
            if dst.exists():
                continue
            with np.load(f, allow_pickle=False) as z:
                hist = encode_frames(enc, z["hist_rgb"]).astype(dt)                     # (H, P, D)
                fut = z["rgb"]                                                         # (S, T+1, h, w, 3)
                futz = encode_frames(enc, fut.reshape(-1, *fut.shape[2:])).reshape(*fut.shape[:2], -1, enc.dim)
            tmp = dst.with_name(dst.stem + ".tmp.npz")
            np.savez(tmp, hist_z=hist, z=futz.astype(dt)); tmp.replace(dst)
        else:
            dst = out_dir / (f.stem + ".npy")
            if dst.exists():
                continue
            with np.load(f, allow_pickle=False) as z:
                feats = encode_frames(enc, z["rgb_head"]).astype(dt)
            tmp = dst.with_name(dst.stem + ".tmp.npy")
            np.save(tmp, feats); tmp.replace(dst)
        print(f"[encode] {f.name}", flush=True)


if __name__ == "__main__":
    main()
