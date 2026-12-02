"""Raw physics rows -> the shared episode format (02_PILOT_SPEC.md, "Episode format"). One code path for every source.

Raw input, data/raw/<source>/<id>.npz:
    rows         (T, 34) float64   rows to execute (T is trimmed down to a multiple of 25)
    prefix_rows  (P, 34) float64   optional: rows replayed first from reset to reach a branch's start state
    scene_seed   int
    meta         JSON string        source-specific fields (parent episode, branch step, trace file, ...)

Output, data/episodes/<source>/<id>.npz, indexed by model step (25 physics steps), N model steps:
    rgb_head (N+1, 240, 320, 3) uint8 | qpos (N+1, 14) | action (N, 14) | rows (25N, 34) | obj_state (N+1, 7*n_obj)
    success (N+1,) bool | meta JSON | prefix_rows (P, 34) when the episode is a branch (needed to replay it exactly)

Observations always come from re-executing the stored rows from the scene's reset (plus prefix), so an episode
is self-consistent even when its rows were logged at lower precision (rcb_trace stores float32).

Run inside the EFE image:  python -m wmx.convert --source agent [--shard 0 --n-shards 8]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import Paths, assert_gpu, base_meta, load_config, read_json, require


def save_raw(path: Path, rows: np.ndarray, scene_seed: int, meta: dict, prefix_rows: np.ndarray | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    kw = {"rows": np.asarray(rows, dtype=np.float64), "scene_seed": int(scene_seed), "meta": json.dumps(meta)}
    if prefix_rows is not None:
        kw["prefix_rows"] = np.asarray(prefix_rows, dtype=np.float64)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **kw)
    tmp.replace(path)


def load_raw(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    return {"rows": z["rows"], "prefix_rows": z["prefix_rows"] if "prefix_rows" in z.files else None,
            "scene_seed": int(z["scene_seed"]), "meta": json.loads(str(z["meta"]))}


def episode_meta(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return json.loads(str(z["meta"]))


def load_episode(path: Path, keys: tuple[str, ...] | None = None) -> dict:
    with np.load(path, allow_pickle=False) as z:
        ks = keys or tuple(z.files)
        out = {k: z[k] for k in ks if k in z.files}
    if "meta" in out:
        out["meta"] = json.loads(str(out["meta"]))
    return out


def scene_sha(paths: Paths, seed: int) -> str:
    return read_json(paths.scene_dir(seed) / "instance.json")["state_sha"]


def record(sim, rows: np.ndarray, prefix_rows: np.ndarray | None = None, render: bool = True) -> dict:
    """Reset, replay the prefix, then step `rows` capturing observations at every model-step boundary."""
    per = sim.per_model
    n = len(rows) // per
    rows = np.asarray(rows[: n * per], dtype=np.float64)
    sim.reset_and_prefix(prefix_rows)
    frames, qpos, objs, succ = [], [], [], []

    def grab(_k: int) -> None:
        if render:
            frames.append(sim.frame())
        qpos.append(sim.measured_qpos14()); objs.append(sim.obj_state()); succ.append(sim.check_success())

    grab(0)
    sim.replay_rows(rows, on_model_step=grab)
    out = {"qpos": np.asarray(qpos, dtype=np.float32), "obj_state": np.asarray(objs, dtype=np.float64),
           "success": np.asarray(succ, dtype=bool), "rows": rows,
           "action": sim.rows_to_cmd14(rows[per - 1::per]).astype(np.float32) if n else np.zeros((0, 14), np.float32)}
    if render:
        out["rgb_head"] = np.asarray(frames, dtype=np.uint8)
    return out


def save_episode(path: Path, ep: dict, meta: dict, prefix_rows: np.ndarray | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    kw = {k: ep[k] for k in ("rgb_head", "qpos", "action", "rows", "obj_state", "success")}
    kw["meta"] = json.dumps(meta)
    if prefix_rows is not None and len(prefix_rows):
        kw["prefix_rows"] = np.asarray(prefix_rows, dtype=np.float64)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **kw)
    tmp.replace(path)


def convert_one(sim, cfg: dict, paths: Paths, raw_path: Path, out_path: Path, source: str,
                n_keep: int | None = None) -> dict:
    raw = load_raw(raw_path)
    seed = raw["scene_seed"]
    sha = scene_sha(paths, seed) if paths.scene_dir(seed).exists() else \
        read_json(paths.data / "scenes_extra" / str(seed) / "instance.json")["state_sha"]
    if sim.s.seed != seed or sim.s.expected_sha != sha:
        sim.load(seed, sha)
    rows = raw["rows"] if n_keep is None else raw["rows"][: int(n_keep) * sim.per_model]
    ep = record(sim, rows, raw["prefix_rows"])
    n = len(ep["action"])
    meta = base_meta(cfg, source=source, scene_seed=seed, episode_id=raw_path.stem, n_model_steps=n,
                     objects=sim.object_names(), obj_state_layout="per object: x y z qw qx qy qz",
                     qpos_layout="standard joint_pos (cols 30-43)", action_layout="standard joint_position (14)",
                     **raw["meta"])
    meta.setdefault("parent_episode", None); meta.setdefault("branch_step", None)
    save_episode(out_path, ep, meta, raw["prefix_rows"])
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config); require(cfg, "task", "gpu_type"); assert_gpu(cfg)
    paths = Paths.from_cfg(cfg)
    raws = sorted((paths.raw / a.source).glob("*.npz"), key=lambda p: (load_raw_seed(p), p.name))
    sel_path = paths.raw / a.source / "selection.json"
    sel = read_json(sel_path)["episodes"] if sel_path.exists() else None   # written by `collect trim`
    if sel is None and a.source in ("agent", "agent_noise", "random", "oracle"):
        raise SystemExit(f"{sel_path} missing: run `python -m wmx.collect trim --source {a.source}` first")
    if sel is not None:
        raws = [p for p in raws if p.name in sel]
    todo = [p for i, p in enumerate(raws) if i % a.n_shards == a.shard]
    todo = [p for p in todo if not (paths.episodes / a.source / p.name).exists()]
    print(f"[convert] {a.source}: {len(todo)} raw episodes to convert in shard {a.shard}/{a.n_shards}", flush=True)
    if not todo:
        return
    from .sim import Sim
    sim = Sim(cfg, paths, cfg["task"], seed=load_raw_seed(todo[0]), render=True)
    for p in todo:
        m = convert_one(sim, cfg, paths, p, paths.episodes / a.source / p.name, a.source,
                        n_keep=None if sel is None else sel[p.name])
        print(f"[convert] {p.name}: seed {m['scene_seed']} N={m['n_model_steps']}", flush=True)


def load_raw_seed(p: Path) -> int:
    with np.load(p, allow_pickle=False) as z:
        return int(z["scene_seed"])


if __name__ == "__main__":
    main()
