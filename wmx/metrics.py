"""Stage 4 metrics (02_PILOT_SPEC.md): action-following ratio, direction agreement, their object-grounded versions,
replay error, plus the shuffled-action control. Raw per-pair numbers are stored; thresholds and aggregation happen in
report.py, so the denominator floor is one fixed number shared by every model.

    python -m wmx.metrics --source agent --seed 0      # GPU; writes data/eval/metrics/agent_seed0.npz

For a start state and sequences a, a' (4 per state, 6 pairs), at step T = horizon:
    R   = || zhat_T(a) - zhat_T(a') || / || z_T(a) - z_T(a') ||       (L2 over all patch features)
    cos = cos( zhat_T(a) - zhat_T(a'), z_T(a) - z_T(a') )
Object-grounded: the same over patches that contain a task object in either true frame at step T. The mask projects
each object's position through the head camera calibration and marks every patch whose centre lies within the
object's projected radius (eval.obj_patch_radius_m), plus the patch containing the centre.
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np

from .config import Paths, base_meta, load_config, read_json

PAIRS = list(itertools.combinations(range(4), 2))


# ------------------------------------------------------------------------------------------------ pure numpy pieces


def pair_kind(kinds) -> list[str]:
    return ["continuation" if kinds[i] == kinds[j] == "continuation" else
            "random" if kinds[i] == kinds[j] == "random" else "mixed" for i, j in PAIRS]


def pair_stats(pred: np.ndarray, true: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float, float]:
    """pred, true: (2, P, D) at step T for sequences a, a'. mask: (P,) bool or None. Returns (num, den, cos)."""
    dp, dt = pred[0] - pred[1], true[0] - true[1]
    if mask is not None:
        if not mask.any():
            return np.nan, np.nan, np.nan
        dp, dt = dp[mask], dt[mask]
    num, den = float(np.linalg.norm(dp)), float(np.linalg.norm(dt))
    cos = float((dp * dt).sum() / (num * den)) if num > 0 and den > 0 else np.nan
    return num, den, cos


def object_patch_mask(obj_pos: np.ndarray, calib: dict, n_side: int, radius_m: float) -> np.ndarray:
    """obj_pos (n_obj, 3) world -> (n_side * n_side,) bool patch mask on the resized encoder grid."""
    K = np.asarray(calib["intrinsic_cv"], dtype=np.float64)
    E = np.asarray(calib["extrinsic_cv"], dtype=np.float64)[:3]
    h, w = calib["frame_hw"]
    nh, nw = calib.get("native_hw") or [0, 0]
    sx, sy = (w / nw, h / nh) if nh and nw else (1.0, 1.0)
    cam = (E[:, :3] @ obj_pos.T + E[:, 3:4]).T                # (n_obj, 3) camera frame, +z forward
    ys, xs = np.meshgrid((np.arange(n_side) + 0.5) * h / n_side, (np.arange(n_side) + 0.5) * w / n_side, indexing="ij")
    mask = np.zeros((n_side, n_side), dtype=bool)
    for X in cam:
        if X[2] <= 1e-6:
            continue
        u = (K[0, 0] * X[0] / X[2] + K[0, 2]) * sx
        v = (K[1, 1] * X[1] / X[2] + K[1, 2]) * sy
        r = max(K[0, 0] * sx, K[1, 1] * sy) * radius_m / X[2]
        mask |= (xs - u) ** 2 + (ys - v) ** 2 <= r ** 2
        ci, cj = int(np.floor(v / h * n_side)), int(np.floor(u / w * n_side))
        if 0 <= ci < n_side and 0 <= cj < n_side:
            mask[ci, cj] = True
    return mask.reshape(-1)


def positions(obj_state: np.ndarray) -> np.ndarray:
    return obj_state.reshape(*obj_state.shape[:-1], -1, 7)[..., :3]


def derangement(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if n < 2 or not np.any(p == np.arange(n)):
            return p


# ------------------------------------------------------------------------------------------------------- model part


def evaluate_model(cfg: dict, paths: Paths, source: str, seed: int) -> dict:
    import torch
    from .model.data import Norm
    from .model.decoder import load_decoder, pool
    from .model.train import load_model

    ev = cfg["eval"]; T = int(ev["horizon_model_steps"])
    plan = read_json(paths.eval / "plan.json")["states"]
    calib = read_json(paths.eval / "calib.json")
    n_side = int(round(int(cfg["model"]["n_patches"]) ** 0.5))
    norm = Norm.load(paths)
    model = load_model(cfg, paths, source, seed)
    dec = load_decoder(cfg, paths, source, seed)
    dev = next(model.parameters()).device
    S = len(plan)
    shp = (S, len(PAIRS))
    res = {k: np.full(shp, np.nan) for k in ("num_all", "den_all", "cos_all", "num_og", "den_og", "cos_og",
                                             "cos_all_shuf", "cos_og_shuf", "obj_moved")}
    res["branch_mse"] = np.full((S, 4), np.nan); res["obj_err_cm"] = np.full((S, 4), np.nan)
    res["mask_frac"] = np.full(shp, np.nan)
    kinds_all, data = [], []
    for st in plan:
        with np.load(paths.eval / "states" / f"{st['id']}.npz", allow_pickle=False) as z:
            d = {k: z[k] for k in ("hist_qpos", "hist_action", "action", "obj_state", "seq_kind")}
        with np.load(paths.eval / "features" / f"{st['id']}.npz", allow_pickle=False) as f:
            d["hist_z"], d["z"] = f["hist_z"].astype(np.float32), f["z"].astype(np.float32)
        data.append(d); kinds_all.append([str(k) for k in d["seq_kind"]])
    perm = derangement(S, int(ev["shuffle_seed"]))

    def imagine(d_hist, actions):
        hz = torch.from_numpy(d_hist["hist_z"]).to(dev)[None].expand(4, -1, -1, -1)
        hq = torch.from_numpy(norm.qpos(d_hist["hist_qpos"])).to(dev)[None].expand(4, -1, -1)
        ha = torch.from_numpy(norm.act(d_hist["hist_action"])).to(dev)[None].expand(4, -1, -1)
        acts = torch.from_numpy(norm.act(actions)).to(dev)
        return model.rollout(hz, hq, ha, acts)                      # (4, T, P, D)

    for i, d in enumerate(data):
        pred = imagine(d, d["action"])
        pred_T = pred[:, -1].float().cpu().numpy()
        shuf_T = imagine(d, data[perm[i]]["action"])[:, -1].float().cpu().numpy()
        true_T = d["z"][:, T]
        res["branch_mse"][i] = ((pred_T - true_T) ** 2).mean(axis=(1, 2))
        with torch.no_grad():
            p_obj = dec(pool(torch.from_numpy(pred_T).to(dev), cfg["model"]["decoder"]["pooling"])).cpu().numpy()
        t_obj = positions(d["obj_state"][:, T])                       # (4, n_obj, 3)
        res["obj_err_cm"][i] = np.linalg.norm(p_obj.reshape(4, -1, 3) - t_obj, axis=-1).mean(-1) * 100
        masks = [object_patch_mask(t_obj[s], calib, n_side, float(ev["obj_patch_radius_m"])) for s in range(4)]
        for k, (a, b) in enumerate(PAIRS):
            m = masks[a] | masks[b]
            res["num_all"][i, k], res["den_all"][i, k], res["cos_all"][i, k] = pair_stats(pred_T[[a, b]], true_T[[a, b]])
            res["num_og"][i, k], res["den_og"][i, k], res["cos_og"][i, k] = pair_stats(pred_T[[a, b]], true_T[[a, b]], m)
            res["cos_all_shuf"][i, k] = pair_stats(shuf_T[[a, b]], true_T[[a, b]])[2]
            res["cos_og_shuf"][i, k] = pair_stats(shuf_T[[a, b]], true_T[[a, b]], m)[2]
            res["mask_frac"][i, k] = m.mean()
            res["obj_moved"][i, k] = float(np.abs(t_obj[a] - t_obj[b]).max() > float(ev["obj_moved_tol_m"]))
    res["pair_kind"] = np.array([pair_kind(k) for k in kinds_all])
    res["start_kind"] = np.array([st["kind"] for st in plan])
    res["state_id"] = np.array([st["id"] for st in plan])
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config"); ap.add_argument("--source", required=True); ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    cfg = load_config(a.config); paths = Paths.from_cfg(cfg)
    res = evaluate_model(cfg, paths, a.source, a.seed)
    out = paths.eval / "metrics" / f"{a.source}_seed{a.seed}.npz"; out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, meta=json.dumps(base_meta(cfg, source=a.source, seed=a.seed)), **res)
    print(f"[metrics] {out}")


if __name__ == "__main__":
    main()
