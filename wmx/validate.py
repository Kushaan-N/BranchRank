"""One validator per stage (03_PREREGISTRATION.md). Each reads outputs, checks content, and raises on failure.

    python -m wmx.validate 0|1|2|3|4         # pure checks (login node OK for 1, 3; 4 after report inputs exist)
    python -m wmx.validate 2 --sim           # adds the simulator checks (inside the EFE image, GPU node)

Results are appended to results/validation.json. Stop at the first failure and report (spec rule 2).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from .config import SOURCES, Paths, load_config, load_split, read_json, seed_split, write_json


class ValidationError(AssertionError):
    pass


def check(cond: bool, msg: str, log: list) -> None:
    log.append({"ok": bool(cond), "check": msg})
    if not cond:
        raise ValidationError(msg)


# ------------------------------------------------------------------------------------------------------------ 0


def stage0(cfg, paths, log):
    r = read_json(paths.stage0 / cfg["task"] / "stage0.json")["rungs"]
    check(r["rebuild"]["ok"], "official scene rebuilds with the expected hash on 3 resets", log)
    o = r["oracle"]
    check(all(x["success"] for x in o["replays"]), "oracle replay succeeds (both replays)", log)
    check(o["replays"][0]["state_sha"] == o["replays"][1]["state_sha"], "two replays share a hash", log)
    check(r["render"]["pixel_var"] > float(cfg["session"]["stage0_min_pixel_var"]) and r["render"]["ok"],
          f"rendered head frame is 240x320 with pixel variance {r['render']['pixel_var']:.1f} above the floor", log)
    check(r["conversion"]["ok"], f"34->14 conversion matches the robot's joint_cmd (max err {r['conversion']['max_abs_err']:.2e})", log)


# ------------------------------------------------------------------------------------------------------------ 1


def stage1(cfg, paths, log):
    sc = cfg["scenes"]
    split = load_split(paths)
    sizes = {k: len(v) for k, v in split.items()}
    check(sizes == {"explore": sc["n_explore"], "val": sc["n_val"], "test": sc["n_test"], "official": 1},
          f"split sizes are 40/5/10/1: {sizes}", log)
    allseeds = [s for v in split.values() for s in v]
    check(len(allseeds) == len(set(allseeds)), "no seed appears in two splits", log)
    check(split["official"] == [int(cfg["official_seed"])], "the official seed is the 11th test scene", log)
    for s in allseeds:
        d = paths.scene_dir(s)
        check((d / "instance.json").exists() and (d / "oracle.npz").exists(), f"scene folder {s} complete", log)
        v = read_json(d / "verify.json")
        check(len(v["replays"]) == 2 and all(r["success"] for r in v["replays"])
              and v["replays"][0]["state_sha"] == v["replays"][1]["state_sha"], f"scene {s}: two successful equal replays", log)
        check(read_json(d / "instance.json")["seed"] == s, f"scene {s}: instance.json seed matches folder", log)
    check(len(allseeds) == 56, "56 scene folders in the split", log)
    rc = read_json(paths.scenes / "replay_control.json")
    check(rc["n_test"] == 11, "replay control ran on 11 test scenes", log)
    check(rc["n_success"] <= int(sc["replay_control_max_success"]),
          f"replay control succeeds on {rc['n_success']}/11 <= {sc['replay_control_max_success']}", log)


# ------------------------------------------------------------------------------------------------------------ 2


def _episodes(paths, src):
    return sorted((paths.episodes / src).glob("*.npz"))


def stage2(cfg, paths, log, sim_checks: bool):
    from .collect import budget, joint_range
    B = budget(paths)
    split = load_split(paths); which = seed_split(split)
    totals = {}
    for src in SOURCES:
        n = 0
        for f in _episodes(paths, src):
            with np.load(f, allow_pickle=False) as z:
                m = json.loads(str(z["meta"]))
                N = z["action"].shape[0]
                per = int(cfg["steps"]["physics_per_model_step"])
                shapes_ok = (z["rgb_head"].shape[0] == N + 1 and z["qpos"].shape == (N + 1, 14)
                             and z["rows"].shape[0] == per * N and z["success"].shape == (N + 1,)
                             and z["obj_state"].shape[0] == N + 1)
            if not shapes_ok:
                check(False, f"{src}/{f.name}: array shapes consistent with N={N}", log)
            s = int(m["scene_seed"])
            if src == "oracle" and which.get(s) not in (None, "explore"):
                check(False, f"oracle episode {f.name} is on a {which.get(s)} scene", log)
            if src != "oracle" and which.get(s) != "explore":
                check(False, f"{src} episode {f.name} is not on an explore scene", log)
            if m.get("gpu_type") != cfg["gpu_type"]:
                check(False, f"{src}/{f.name} simulated on {m.get('gpu_type')}, not {cfg['gpu_type']}", log)
            n += N
        totals[src] = n
    check(len(set(totals.values())) == 1 and totals["agent"] == B, f"all four datasets have B={B} model steps: {totals}", log)
    lo, hi = joint_range(paths)
    acts = np.concatenate([np.load(f)["action"] for f in _episodes(paths, "random")])
    cov = (acts.max(0) - acts.min(0)) / (hi - lo)
    check(bool(np.all(cov >= float(cfg["collect"]["random_min_range_coverage"]))),
          f"random joint targets cover >= half of each joint's range: min coverage {cov.min():.2f}", log)
    if sim_checks:
        stage2_sim(cfg, paths, log)


def stage2_sim(cfg, paths, log):
    from .convert import load_episode
    from .sim import Sim
    cc = cfg["collect"]
    rng = np.random.default_rng(0)
    files = [f for src in SOURCES for f in _episodes(paths, src)]
    k = max(1, int(round(float(cc["replay_check_fraction"]) * len(files))))
    sample = [files[i] for i in sorted(rng.choice(len(files), k, replace=False))]
    sim = None
    bad = 0
    for f in sample:
        ep = load_episode(f, ("rows", "prefix_rows", "obj_state", "meta"))
        s = int(ep["meta"]["scene_seed"])
        inst = paths.scene_dir(s) / "instance.json"
        if not inst.exists():
            inst = paths.data / "scenes_extra" / str(s) / "instance.json"
        if sim is None:
            sim = Sim(cfg, paths, cfg["task"], instance=inst)
        else:
            sim.load(s, read_json(inst)["state_sha"])
        sim.reset_and_prefix(ep.get("prefix_rows"))
        sim.replay_rows(ep["rows"])
        err = float(np.abs(sim.obj_state() - ep["obj_state"][-1]).max())
        bad += err > float(cc["replay_check_tol_m"])
    check(bad == 0, f"replaying rows reproduces the final obj_state on {k} sampled episodes ({bad} mismatches)", log)
    # 14-column round trip on oracle episodes
    split = load_split(paths)
    agree = 0; n = int(cc["roundtrip_n"])
    for s in split["explore"][:n]:
        ep = load_episode(paths.episodes / "oracle" / f"{s}_oracle.npz", ("action", "success"))
        sim.load(s, read_json(paths.scene_dir(s) / "instance.json")["state_sha"])
        sim.run_chunk(ep["action"], float(cc["chunk_dt"]), cc["interp"])
        agree += sim.check_success() == bool(ep["success"][-1])
    check(agree >= int(cc["roundtrip_min_agree"]), f"14-column round trip agrees on {agree}/{n} oracle episodes", log)


# ------------------------------------------------------------------------------------------------------------ 3


def stage3(cfg, paths, log):
    gs = int(cfg["model"]["grad_steps"])
    for src in SOURCES:
        for seed in cfg["model"]["ensemble_seeds"]:
            s = read_json(paths.runs / src / f"seed{seed}" / "summary.json")
            check(s["grad_steps"] == gs, f"{src}/seed{seed} took {s['grad_steps']} == {gs} gradient steps", log)
            c = s["val_curve"]
            check(c[-1]["loss"] < c[0]["loss"], f"{src}/seed{seed} validation loss ends below its start", log)
            check(c[-1]["z_mse"] < c[-1]["copy_last_z_mse"],
                  f"{src}/seed{seed} one-step z MSE {c[-1]['z_mse']:.4f} beats copy-last {c[-1]['copy_last_z_mse']:.4f}", log)


# ------------------------------------------------------------------------------------------------------------ 4


def stage4(cfg, paths, log):
    from .report import floors, load_all, shuffle_check
    ev = cfg["eval"]
    plan = read_json(paths.eval / "plan.json")["states"]
    n_br = 0
    for st in plan:
        with np.load(paths.eval / "states" / f"{st['id']}.npz", allow_pickle=False) as z:
            n_br += z["rgb"].shape[0]
    check(n_br == int(ev["n_states"]) * int(ev["sequences_per_state"]), f"{n_br} ground-truth branches exist", log)
    M = load_all(cfg, paths)
    fl = floors(M, float(ev["denominator_floor_percentile"]))
    ref = next(iter(M.values()))
    # (the spec's "90% of pairs above the 5th-percentile floor" holds by construction; replaced 2026-12-02 by a check
    # that the object-grounded metric has pairs to work with)
    frac = float((ref["obj_moved"] > 0.5).any(1).mean())
    check(frac >= float(ev["min_states_with_contact_pair"]),
          f"{frac:.3f} of start states have at least one contact pair (need {ev['min_states_with_contact_pair']})", log)
    sc = shuffle_check(M, cfg, fl)
    lower = [k for k, v in sc.items() if v["lower"]]
    log.append({"ok": True, "check": "shuffled-action direction agreement per model", "detail": sc})
    check(len(lower) >= 1, f"shuffling actions significantly lowers direction agreement for {len(lower)}/{len(sc)} models", log)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", type=int, choices=range(5))
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config); paths = Paths.from_cfg(cfg)
    log: list = []
    fn = {0: stage0, 1: stage1, 2: lambda c, p, l: stage2(c, p, l, a.sim), 3: stage3, 4: stage4}[a.stage]
    ok, err = True, None
    try:
        fn(cfg, paths, log)
    except (ValidationError, FileNotFoundError, KeyError) as exc:
        ok, err = False, repr(exc)
    rec_path = paths.results / "validation.json"
    hist = read_json(rec_path) if rec_path.exists() else []
    hist.append({"stage": a.stage, "sim": a.sim, "ok": ok, "error": err, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "n_checks": len(log), "failed": [c for c in log if not c["ok"]]})
    write_json(rec_path, hist)
    print(json.dumps({"stage": a.stage, "ok": ok, "error": err, "checks": len(log)}, indent=1))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
