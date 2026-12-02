"""State decoder: pooled patch features -> task-object positions (metres). Fitted after the predictor is frozen, on
the true encoded frames of the same dataset; it never trains the predictor. Used in Stage 4 to report object
position error in centimetres for predicted features.

    python -m wmx.model.decoder --source agent --seed 0
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn

from ..config import Paths, base_meta, load_config, write_json


def pool(z: torch.Tensor, how: str) -> torch.Tensor:
    """(..., P, D) -> (..., D')."""
    if how == "mean":
        return z.mean(-2)
    if how.startswith("grid"):                       # gridK: average-pool the 16x16 patch grid to KxK, flatten
        k = int(how[4:]); side = int(round(z.shape[-2] ** 0.5))
        lead = z.shape[:-2]
        x = z.reshape(-1, side, side, z.shape[-1]).permute(0, 3, 1, 2)
        x = nn.functional.adaptive_avg_pool2d(x, k).permute(0, 2, 3, 1).reshape(*lead, -1)
        return x
    raise ValueError(how)


class StateDecoder(nn.Module):
    def __init__(self, d_in: int, d_out: int, hidden: int, layers: int):
        super().__init__()
        mods, d = [], d_in
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.GELU()]; d = hidden
        mods.append(nn.Linear(d, d_out))
        self.net = nn.Sequential(*mods)
        self.register_buffer("y_mean", torch.zeros(d_out)); self.register_buffer("y_std", torch.ones(d_out))

    def forward(self, x):
        return self.net(x) * self.y_std + self.y_mean


def _positions(obj_state: np.ndarray) -> np.ndarray:
    return obj_state.reshape(*obj_state.shape[:-1], -1, 7)[..., :3].reshape(*obj_state.shape[:-1], -1)


def _load(paths: Paths, source: str, how: str):
    X, Y = [], []
    for f in sorted((paths.episodes / source).glob("*.npz")):
        with np.load(f, allow_pickle=False) as z:
            Y.append(_positions(z["obj_state"]).astype(np.float32))
        X.append(pool(torch.from_numpy(np.load(paths.features / source / (f.stem + ".npy")).astype(np.float32)), how).numpy())
    return np.concatenate(X), np.concatenate(Y)


def fit(cfg: dict, paths: Paths, source: str, seed: int) -> dict:
    dc = cfg["model"]["decoder"]
    torch.manual_seed(seed)
    X, Y = _load(paths, source, dc["pooling"])
    Xv, Yv = _load(paths, "val", dc["pooling"])
    dev = torch.device("cuda")
    dec = StateDecoder(X.shape[1], Y.shape[1], int(dc["hidden"]), int(dc["layers"])).to(dev)
    dec.y_mean.copy_(torch.from_numpy(Y.mean(0))); dec.y_std.copy_(torch.from_numpy(Y.std(0) + 1e-4))
    opt = torch.optim.Adam(dec.parameters(), lr=float(dc["lr"]))
    Xt, Yt = torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev)
    g = torch.Generator(device="cpu"); g.manual_seed(seed)
    for _ in range(int(dc["steps"])):
        i = torch.randint(0, len(Xt), (int(dc["batch_size"]),), generator=g).to(dev)
        loss = torch.mean(((dec(Xt[i]) - Yt[i]) / dec.y_std) ** 2)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        err = (dec(torch.from_numpy(Xv).to(dev)) - torch.from_numpy(Yv).to(dev)).reshape(len(Yv), -1, 3)
        cm = (err.norm(dim=-1) * 100).mean(0).cpu().numpy()
    out = paths.runs / source / f"seed{seed}"
    torch.save({"state_dict": dec.state_dict(), "d_in": X.shape[1], "d_out": Y.shape[1], "pooling": dc["pooling"]},
               out / "decoder.pt")
    rep = {**base_meta(cfg, source=source, seed=seed), "val_obj_error_cm": cm.round(3).tolist(),
           "val_obj_error_cm_mean": float(cm.mean())}
    write_json(out / "decoder.json", rep)
    return rep


def load_decoder(cfg: dict, paths: Paths, source: str, seed: int, dev="cuda") -> StateDecoder:
    ck = torch.load(paths.runs / source / f"seed{seed}" / "decoder.pt", map_location=dev)
    dc = cfg["model"]["decoder"]
    dec = StateDecoder(ck["d_in"], ck["d_out"], int(dc["hidden"]), int(dc["layers"])).to(dev)
    dec.load_state_dict(ck["state_dict"]); dec.eval()
    return dec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config"); ap.add_argument("--source", required=True); ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    print(fit(cfg, Paths.from_cfg(cfg), a.source, a.seed))


if __name__ == "__main__":
    main()
