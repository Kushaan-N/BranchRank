"""Stage 4 evaluation set: 200 start states on the 5 validation scenes, 4 ground-truth branches of 10 model steps each.

Inside the EFE image:
    python -m wmx.evalset plan                   # 100 contact-window + 100 uniform oracle start states (eval.sample_seed)
    python -m wmx.evalset branches --shard i --n-shards k

At each start state: 2 random-walk sequences and 2 noisy continuations of the episode's own next 10 actions. Each is
executed from the start state (reset, replay the prefix, run the 14-column chunk as the Standard service would).

data/eval/states/<id>.npz:
    hist_rgb (H, 240, 320, 3), hist_qpos (H, 14), hist_action (H-1, 14)   window ending at the start state
    rgb (4, T+1, 240, 320, 3), qpos (4, T+1, 14), obj_state (4, T+1, 7n), success (4, T+1)   step 0 = start state
    action (4, T, 14)  executed commands (end of each model step, like the episodes' `action`)
    rows (4, 25T, 34), prefix_rows (P, 34), seq_kind (4,) "random" | "continuation", meta JSON
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .collect import _rng, noisy_continuation, random_walk_chunk, joint_range
from .config import Paths, assert_gpu, base_meta, load_config, load_split, read_json, require, write_json
from .convert import record


def _sha(paths, s):
    return read_json(paths.scene_dir(s) / "instance.json")["state_sha"]


def contact_steps(obj_state: np.ndarray, T: int, tol: float) -> np.ndarray:
    """Model steps t (0 <= t <= N - T) at which some object moves more than `tol` within the next T steps."""
    pos = obj_state.reshape(len(obj_state), -1, 7)[..., :3]
    N = len(pos) - 1
    out = []
    for t in range(0, N - T + 1):
        disp = np.linalg.norm(pos[t + 1:t + T + 1] - pos[t], axis=-1).max()
        if disp > tol:
            out.append(t)
    return np.asarray(out, dtype=int)


def cmd_plan(a, cfg, paths):
    """Start states from the val scenes' oracle episodes only (prereg change 2026-12-02): n_states_oracle_contact inside
    contact windows, then n_states_oracle_uniform uniformly over the remaining steps. Needs the converted val oracle
    episodes (python -m wmx.convert --source val) for their obj_state."""
    ev = cfg["eval"]; T = int(ev["horizon_model_steps"]); tol = float(ev["obj_moved_tol_m"])
    split = load_split(paths)
    rng = np.random.default_rng(int(ev["sample_seed"]))
    contact, allsteps = [], []
    for s in split["val"]:
        ep = paths.episodes / "val" / f"{s}_oracle.npz"
        with np.load(ep, allow_pickle=False) as z:
            obj = z["obj_state"]
        base = {"scene_seed": s, "episode": f"scenes/{s}/oracle.npz"}
        contact += [{**base, "t": int(t)} for t in contact_steps(obj, T, tol)]
        allsteps += [{**base, "t": t} for t in range(0, len(obj) - 1 - T + 1)]
    n_c, n_u = int(ev["n_states_oracle_contact"]), int(ev["n_states_oracle_uniform"])
    if len(contact) < n_c:
        raise SystemExit(f"only {len(contact)} contact-window steps on the val scenes (< {n_c})")
    pick_c = [contact[i] for i in sorted(rng.choice(len(contact), n_c, replace=False))]
    taken = {(d["scene_seed"], d["t"]) for d in pick_c}
    rest = [d for d in allsteps if (d["scene_seed"], d["t"]) not in taken]
    pick_u = [rest[i] for i in sorted(rng.choice(len(rest), n_u, replace=False))]
    states = [{**d, "kind": "oracle_contact"} for d in pick_c] + [{**d, "kind": "oracle_uniform"} for d in pick_u]
    for i, st in enumerate(states):
        st["id"] = f"s{i:03d}"
    write_json(paths.eval / "plan.json", {"states": states, "n_contact_steps_available": len(contact),
                                         "n_steps_available": len(allsteps), **base_meta(cfg)})
    print(f"[evalset] planned {len(states)} start states ({len(contact)} contact-window steps available)")


def _episode_rows(paths, st) -> np.ndarray:
    return np.load(paths.data / st["episode"])["actions"]


def cmd_branches(a, cfg, paths):
    require(cfg, "task", "gpu_type"); assert_gpu(cfg)
    from .sim import Sim
    ev, cc = cfg["eval"], cfg["collect"]
    per, T, H = int(cfg["steps"]["physics_per_model_step"]), int(ev["horizon_model_steps"]), int(cfg["model"]["history"])
    plan = read_json(paths.eval / "plan.json")["states"]
    todo = [st for i, st in enumerate(plan) if i % a.n_shards == a.shard
            and not (paths.eval / "states" / f"{st['id']}.npz").exists()]
    if not todo:
        return
    sim = Sim(cfg, paths, cfg["task"], instance=paths.scene_dir(todo[0]["scene_seed"]) / "instance.json", render=True)
    if not (paths.eval / "calib.json").exists():
        write_json(paths.eval / "calib.json", {**sim.camera_calibration(), "frame_hw": cfg["session"]["frame_hw"],
                                               "camera": cfg["session"]["camera"], "objects": sim.object_names()})
    lo, hi = joint_range(paths)
    for st in todo:
        s, t = int(st["scene_seed"]), int(st["t"])
        if sim.s.seed != s:
            sim.load(s, _sha(paths, s))
        rows = _episode_rows(paths, st)
        rows = rows[: (len(rows) // per) * per]
        prefix = rows[: t * per]
        ep_act = sim.rows_to_cmd14(rows[per - 1::per])
        # history window ending at the start state (padding repeats step 0, as in training)
        hist_idx = np.clip(np.arange(t - H + 1, t + 1), 0, None)
        hist = record(sim, rows[: t * per], None, render=True)
        hist_rgb, hist_q = hist["rgb_head"][hist_idx], hist["qpos"][hist_idx]
        hist_a = ep_act[hist_idx[:-1]]
        seqs, kinds = [], []
        for j in range(int(ev["n_random_sequences"])):
            sim.reset_and_prefix(prefix)
            A = random_walk_chunk(_rng("eval_seq_random", st["id"], j), sim.current_cmd14(), lo, hi, cc,
                                  T * float(cc["chunk_dt"]))
            seqs.append(A); kinds.append("random")
        for j in range(int(ev["n_continuation_sequences"])):
            seqs.append(noisy_continuation(_rng("eval_seq_cont", st["id"], j), cfg, ep_act[t:t + T], T)); kinds.append("continuation")
        out = {k: [] for k in ("rgb_head", "qpos", "obj_state", "success", "action", "rows")}
        for A in seqs:
            sim.reset_and_prefix(prefix)
            br = sim.run_chunk(A, float(cc["chunk_dt"]), cc["interp"])
            ep = record(sim, br, prefix, render=True)
            if len(ep["action"]) != T:
                raise RuntimeError(f"{st['id']}: branch has {len(ep['action'])} steps, expected {T}")
            for k in out:
                out[k].append(ep[k])
        dst = paths.eval / "states" / f"{st['id']}.npz"; dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.stem + ".tmp.npz")
        np.savez_compressed(tmp, hist_rgb=hist_rgb, hist_qpos=hist_q, hist_action=hist_a,
                            rgb=np.stack(out["rgb_head"]), qpos=np.stack(out["qpos"]), obj_state=np.stack(out["obj_state"]),
                            success=np.stack(out["success"]), action=np.stack(out["action"]), rows=np.stack(out["rows"]),
                            prefix_rows=prefix, seq_kind=np.array(kinds),
                            meta=json.dumps({**base_meta(cfg), **st, "objects": sim.object_names()}))
        tmp.replace(dst)
        print(f"[evalset] {st['id']}: {st['kind']} seed {s} t={t}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan").set_defaults(fn=cmd_plan)
    p = sub.add_parser("branches"); p.add_argument("--shard", type=int, default=0); p.add_argument("--n-shards", type=int, default=1); p.set_defaults(fn=cmd_branches)
    a = ap.parse_args()
    cfg = load_config(a.config)
    a.fn(a, cfg, Paths.from_cfg(cfg))


if __name__ == "__main__":
    main()
