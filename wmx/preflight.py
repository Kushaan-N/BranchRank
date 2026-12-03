"""Preflight for Stages 3-4 on a GPU node, before any real data exists:

    scripts/wmx_exec.sh wmx.preflight          (via scripts/sim.sbatch)

1. the unit tests (if pytest is installed in the image);
2. DINOv2 loads offline from $TORCH_HOME and maps a 240x320 frame to (256, 384) patch features;
3. the predictor's forward pass, backward pass and open-loop rollout run on dummy data with the pilot config;
4. the state decoder pools and decodes.
Writes results/preflight.json. Uses no training data and changes nothing.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

from .config import REPO, Paths, base_meta, load_config, write_json


def main() -> None:
    cfg = load_config(); paths = Paths.from_cfg(cfg)
    out = {**base_meta(cfg), "checks": {}}
    t0 = time.time()

    r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(REPO / "tests")], capture_output=True, text=True,
                       cwd=str(REPO))
    tail = (r.stdout + r.stderr).strip().splitlines()[-5:]
    out["checks"]["unit_tests"] = {"ok": r.returncode == 0, "skipped": "No module named pytest" in r.stderr,
                                   "tail": tail}

    import numpy as np
    import torch
    from .model.decoder import StateDecoder, pool
    from .model.encoder import Encoder, encode_frames
    from .model.predictor import Predictor

    m = cfg["model"]
    enc = Encoder(cfg).cuda()
    frames = np.random.default_rng(0).integers(0, 255, (3, *cfg["session"]["frame_hw"], 3), dtype=np.uint8)
    z = encode_frames(enc, frames)
    out["checks"]["encoder"] = {"ok": z.shape == (3, int(m["n_patches"]), int(m["feat_dim"])) and bool(np.isfinite(z).all()),
                                "shape": list(z.shape), "torch": torch.__version__}

    H, P, D = int(m["history"]), int(m["n_patches"]), int(m["feat_dim"])
    pred = Predictor(cfg).cuda()
    B = int(m["batch_size"])
    zt = torch.randn(B, H, P, D, device="cuda"); q = torch.randn(B, H, 14, device="cuda"); a = torch.randn(B, H, 14, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    pz, pq = pred(zt, q, a)
    loss = (pz ** 2).mean() + (pq ** 2).mean(); loss.backward()
    torch.cuda.synchronize()
    step_s = time.time() - t1
    pred.eval()
    T = int(cfg["eval"]["horizon_model_steps"])
    roll = pred.rollout(zt[:4], q[:4], a[:4, : H - 1], torch.randn(4, T, 14, device="cuda"))
    # frame-causal mask: changing the last frame's input must not change earlier frames' outputs
    with torch.no_grad():
        z2 = zt[:2].clone(); o1, _ = pred(z2, q[:2], a[:2]); z2[:, -1] += 1.0; o2, _ = pred(z2, q[:2], a[:2])
    causal = bool(torch.allclose(o1[:, :-1], o2[:, :-1], atol=1e-5))
    n_par = sum(p.numel() for p in pred.parameters())
    out["checks"]["predictor"] = {"ok": pz.shape == (B, H, P, D) and roll.shape == (4, T, P, D) and causal,
                                  "params_M": round(n_par / 1e6, 2), "frame_causal": causal,
                                  "fwd_bwd_s_per_batch": round(step_s, 3),
                                  "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2)}

    dc = m["decoder"]
    feat = pool(torch.from_numpy(z.astype(np.float32)).cuda(), dc["pooling"])
    dec = StateDecoder(feat.shape[-1], 9, int(dc["hidden"]), int(dc["layers"])).cuda()
    out["checks"]["decoder"] = {"ok": tuple(dec(feat).shape) == (3, 9)}

    out["ok"] = all(c["ok"] or c.get("skipped") for c in out["checks"].values())
    out["wall_s"] = round(time.time() - t0, 1)
    write_json(paths.results / "preflight.json", out)
    print(json.dumps(out, indent=1))
    raise SystemExit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()
