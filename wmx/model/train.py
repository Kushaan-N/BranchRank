"""Stage 3 training: one predictor per (dataset, seed), identical except for the data.

    python -m wmx.model.train norm-stats                      # once, on the union of the four datasets
    python -m wmx.model.train train --source agent --seed 0   # one GPU job per model (12 in total)

Every run takes exactly model.grad_steps gradient steps (no early stopping: the validation curve is monitored, never
used to select). The validation set (source "val": val-scene oracles + random walks) and its batches are the same for
all 12 runs. Outputs in runs/<source>/seed<k>/: model.pt, log.jsonl, summary.json.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from ..config import SOURCES, Paths, base_meta, load_config, require, write_json
from .data import Norm, Windows, compute_norm
from .predictor import Predictor


def loss_fn(model, batch, qw: float, dev):
    z, q, a, zn, qn, _ = [x.to(dev, non_blocking=True) for x in batch]
    pz, pq = model(z, q, a)
    lz = torch.mean((pz - zn) ** 2)
    lq = torch.mean((pq - qn) ** 2)
    copy = torch.mean((z - zn) ** 2)
    return lz + qw * lq, lz, lq, copy


@torch.no_grad()
def evaluate(model, batches, qw, dev) -> dict:
    model.eval()
    tot = np.zeros(4)
    for b in batches:
        tot += np.array([x.item() for x in loss_fn(model, b, qw, dev)])
    model.train()
    tot /= max(1, len(batches))
    return {"loss": tot[0], "z_mse": tot[1], "q_mse": tot[2], "copy_last_z_mse": tot[3]}


def fixed_batches(ds: Windows, n: int, bs: int, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=min(len(ds), n * bs), replace=False)
    coll = torch.utils.data.default_collate
    return [coll([ds[int(i)] for i in idx[k:k + bs]]) for k in range(0, len(idx), bs)]


def train(cfg: dict, paths: Paths, source: str, seed: int) -> dict:
    require(cfg, "model.grad_steps")
    m = cfg["model"]
    out = paths.runs / source / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device("cuda")
    norm = Norm.load(paths)
    ds = Windows(paths, source, int(m["history"]), norm)
    val = fixed_batches(Windows(paths, "val", int(m["history"]), norm), int(m["val_batches"]), int(m["batch_size"]))
    g = torch.Generator(); g.manual_seed(seed)
    sampler = torch.utils.data.RandomSampler(ds, replacement=True, num_samples=int(m["grad_steps"]) * int(m["batch_size"]),
                                             generator=g)
    dl = torch.utils.data.DataLoader(ds, batch_size=int(m["batch_size"]), sampler=sampler, drop_last=True,
                                     num_workers=int(m["num_workers"]), pin_memory=True, persistent_workers=int(m["num_workers"]) > 0)
    model = Predictor(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(m["lr"]), weight_decay=float(m["weight_decay"]))
    qw = float(m["qpos_loss_weight"])
    log = open(out / "log.jsonl", "w")
    curve = [{"step": 0, **evaluate(model, val, qw, dev)}]
    log.write(json.dumps({"val": curve[-1]}) + "\n")
    t0, step = time.time(), 0
    for batch in dl:
        loss, lz, lq, _ = loss_fn(model, batch, qw, dev)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        step += 1
        if step % int(m["eval_every"]) == 0 or step == int(m["grad_steps"]):
            curve.append({"step": step, **evaluate(model, val, qw, dev)})
            log.write(json.dumps({"step": step, "train_loss": loss.item(), "train_z": lz.item(), "train_q": lq.item(),
                                  "val": curve[-1], "elapsed_s": time.time() - t0}) + "\n"); log.flush()
            print(f"[train] {source}/seed{seed} step {step}: train {loss.item():.4f} val z {curve[-1]['z_mse']:.4f} "
                  f"(copy-last {curve[-1]['copy_last_z_mse']:.4f})", flush=True)
    torch.save({"state_dict": model.state_dict(), "cfg_model": m, "source": source, "seed": seed}, out / "model.pt")
    summary = {**base_meta(cfg, source=source, seed=seed), "grad_steps": step, "n_train_steps_in_data": ds.n_steps,
               "val_curve": curve, "wall_s": time.time() - t0}
    write_json(out / "summary.json", summary)
    return summary


def load_model(cfg: dict, paths: Paths, source: str, seed: int, dev="cuda") -> Predictor:
    ck = torch.load(paths.runs / source / f"seed{seed}" / "model.pt", map_location=dev)
    model = Predictor(cfg).to(dev); model.load_state_dict(ck["state_dict"]); model.eval()
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("norm-stats")
    p = sub.add_parser("train"); p.add_argument("--source", required=True, choices=SOURCES); p.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    cfg = load_config(a.config); paths = Paths.from_cfg(cfg)
    if a.cmd == "norm-stats":
        d = compute_norm(paths, SOURCES)
        write_json(paths.runs / "norm_stats.json", {**d, **base_meta(cfg)})
        print(f"[norm] {d['n_actions']} actions from {d['sources']}")
    else:
        if a.seed not in cfg["model"]["ensemble_seeds"]:
            raise SystemExit(f"seed {a.seed} is not in model.ensemble_seeds")
        train(cfg, paths, a.source, a.seed)


if __name__ == "__main__":
    main()
