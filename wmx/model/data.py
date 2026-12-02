"""Training windows over cached features.

A sample is a window of H consecutive model steps ending at step t (0 <= t < N): inputs are frames t-H+1..t with their
qpos and actions, targets are frames t-H+2..t+1 and their qpos (teacher forcing on every frame of the window). Steps
before 0 are padded by repeating step 0 (the same padding the Stage 4 start states use). Every model step of every
episode is equally likely, so the four datasets of B model steps give the same number of distinct targets.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..config import Paths, read_json


class Norm:
    def __init__(self, d: dict):
        self.a_mean, self.a_std = np.asarray(d["action_mean"], np.float32), np.asarray(d["action_std"], np.float32)
        self.q_mean, self.q_std = np.asarray(d["qpos_mean"], np.float32), np.asarray(d["qpos_std"], np.float32)

    @classmethod
    def load(cls, paths: Paths) -> "Norm":
        return cls(read_json(paths.runs / "norm_stats.json"))

    def act(self, a):
        return (np.asarray(a, np.float32) - self.a_mean) / self.a_std

    def qpos(self, q):
        return (np.asarray(q, np.float32) - self.q_mean) / self.q_std


def compute_norm(paths: Paths, sources: tuple[str, ...]) -> dict:
    """Action and qpos statistics on the union of the four datasets (spec), shared by every model."""
    acts, qs = [], []
    for s in sources:
        for f in sorted((paths.episodes / s).glob("*.npz")):
            with np.load(f, allow_pickle=False) as z:
                acts.append(z["action"]); qs.append(z["qpos"])
    A, Q = np.concatenate(acts).astype(np.float64), np.concatenate(qs).astype(np.float64)
    floor = 1e-3
    return {"action_mean": A.mean(0), "action_std": np.maximum(A.std(0), floor),
            "qpos_mean": Q.mean(0), "qpos_std": np.maximum(Q.std(0), floor),
            "sources": list(sources), "n_actions": int(len(A)), "std_floor": floor}


class Windows(torch.utils.data.Dataset):
    def __init__(self, paths: Paths, source: str, H: int, norm: Norm):
        self.H, self.norm = H, norm
        self.feats, self.qpos, self.act, self.index = [], [], [], []
        for f in sorted((paths.episodes / source).glob("*.npz")):
            fz = paths.features / source / (f.stem + ".npy")
            if not fz.exists():
                raise FileNotFoundError(f"{fz}: run `python -m wmx.model.encoder --source {source}`")
            with np.load(f, allow_pickle=False) as z:
                q, a = norm.qpos(z["qpos"]), norm.act(z["action"])
            e = len(self.feats)
            self.feats.append(str(fz)); self.qpos.append(q); self.act.append(a)
            self.index += [(e, t) for t in range(len(a))]
        self._mm: dict[int, np.ndarray] = {}
        self.n_steps = len(self.index)

    def _f(self, e: int) -> np.ndarray:
        if e not in self._mm:
            self._mm[e] = np.load(self.feats[e], mmap_mode="r")
        return self._mm[e]

    def __len__(self) -> int:
        return self.n_steps

    def __getitem__(self, i: int):
        e, t = self.index[i]
        src = np.clip(np.arange(t - self.H + 1, t + 1), 0, None)
        F = self._f(e)
        return (torch.from_numpy(np.asarray(F[src], np.float32)), torch.from_numpy(self.qpos[e][src]),
                torch.from_numpy(self.act[e][src]),
                torch.from_numpy(np.asarray(F[src + 1], np.float32)), torch.from_numpy(self.qpos[e][src + 1]),
                torch.from_numpy(np.asarray(F[src], np.float32)))   # last item: the copy-last-frame baseline


def episode_counts(paths: Paths, source: str) -> dict:
    n = 0; eps = 0
    for f in sorted((paths.episodes / source).glob("*.npz")):
        with np.load(f, allow_pickle=False) as z:
            n += int(json.loads(str(z["meta"]))["n_model_steps"]); eps += 1
    return {"episodes": eps, "model_steps": n}
