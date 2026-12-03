"""Stage 1: make, verify and split scene variants; measure placement spread; run the replay control.

Inside the EFE image on the pinned GPU type:
    python -m wmx.scenes make --seeds 0:20            # one Slurm array task per seed range; skips the official seed
    python -m wmx.scenes official                     # verify the official scene the same way (11th test scene)
    python -m wmx.scenes replay-control               # after `split`
Anywhere (pure Python):
    python -m wmx.scenes split                        # first 55 kept seeds in ascending order -> 40 / 5 / 10
    python -m wmx.scenes variation

Per scene folder data/scenes/<seed>/: instance.json, oracle.npz (actions (T, 34)), verify.json, init_objects.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import shutil

import numpy as np

from .config import (Paths, assert_gpu, base_meta, load_config, load_split, read_json, require, write_json)


def _verify_scene(sim, cfg: dict, paths: Paths, seed: int, code: str, instance_src=None) -> dict:
    d = paths.scene_dir(seed)
    d.mkdir(parents=True, exist_ok=True)
    rec = base_meta(cfg, seed=int(seed))
    if instance_src is not None:
        shutil.copyfile(instance_src, d / "instance.json")
        inst = read_json(d / "instance.json")
        try:
            sim.load(seed, inst["state_sha"]); sim.reset()
            rec["make_ok"] = True
        except RuntimeError as exc:
            rec.update(make_ok=False, error=repr(exc)); return rec
    else:
        # rcb_traj make-instance: build twice, the hashes must match, then save the instance
        try:
            sim.load(seed, None); sha0 = sim.state_sha(); sim.reset(); sha1 = sim.state_sha()
        except Exception as exc:  # noqa: BLE001 — a seed RoboTwin cannot build is simply not kept
            rec.update(make_ok=False, error=repr(exc)); return rec
        rec["make_ok"] = sha0 == sha1
        rec["make_shas"] = [sha0, sha1]
        if not rec["make_ok"]:
            return rec
        sim.s.expected_sha = sha0
        sim.s.save_instance(str(d / "instance.json"))
    write_json(d / "init_objects.json", {"objects": sim.object_names(), "obj_state": sim.obj_state()})

    rows, info = sim.run_oracle_code(code, int(cfg["session"]["oracle_retries"]))
    rec["oracle"] = info
    reps = [sim.replay_status(rows) for _ in range(2)]
    rec["replays"] = reps
    rec["n_rows"] = int(len(rows))
    rec["kept"] = bool(info["success"] and all(r["success"] for r in reps) and reps[0]["state_sha"] == reps[1]["state_sha"])
    np.savez(d / "oracle.npz", actions=rows, seed=int(seed), meta=json.dumps(info))
    return rec


def require_stage0(cfg, paths) -> None:
    """Stage 1 may start only after every Stage 0 rung passed for this task (spec rule 2)."""
    f = paths.results / f"stage0_{cfg['task']}.json"
    if not f.exists():
        raise SystemExit(f"{f} missing: run Stage 0 first")
    rungs = read_json(f)["rungs"]
    bad = [k for k in ("rebuild", "oracle", "render", "conversion") if not rungs.get(k, {}).get("ok")]
    if bad:
        raise SystemExit(f"Stage 0 failed for {cfg['task']}: {bad}; not starting Stage 1")


def cmd_make(a, cfg, paths):
    require(cfg, "task", "official_seed", "gpu_type"); assert_gpu(cfg); require_stage0(cfg, paths)
    lo, hi = [int(x) for x in a.seeds.split(":")]
    seeds = [s for s in range(lo, hi) if s != int(cfg["official_seed"])][a.shard::a.n_shards]
    seeds = [s for s in seeds if not (paths.scene_dir(s) / "verify.json").exists()]
    if not seeds:
        return
    from .sim import Sim
    sim = Sim(cfg, paths, cfg["task"], seed=seeds[0])
    code = paths.oracle_code(cfg["task"]).read_text()
    for s in seeds:
        rec = _verify_scene(sim, cfg, paths, s, code)
        write_json(paths.scene_dir(s) / "verify.json", rec)
        print(json.dumps({"seed": s, "make_ok": rec.get("make_ok"), "kept": rec.get("kept")}), flush=True)


def cmd_official(a, cfg, paths):
    require(cfg, "task", "official_seed", "gpu_type"); assert_gpu(cfg); require_stage0(cfg, paths)
    from .sim import Sim
    s = int(cfg["official_seed"])
    src = paths.task_dir(cfg["task"]) / "environment" / "instance.json"
    sim = Sim(cfg, paths, cfg["task"], instance=src)
    rec = _verify_scene(sim, cfg, paths, s, paths.oracle_code(cfg["task"]).read_text(), instance_src=src)
    rec["official"] = True
    write_json(paths.scene_dir(s) / "verify.json", rec)
    print(json.dumps({"seed": s, "kept": rec.get("kept")}))


def kept_seeds(paths: Paths, official: int) -> tuple[list[int], list[int]]:
    kept, tried = [], []
    for d in paths.scenes.iterdir() if paths.scenes.exists() else []:
        if not d.name.isdigit() or int(d.name) == official or not (d / "verify.json").exists():
            continue
        tried.append(int(d.name))
        if read_json(d / "verify.json").get("kept"):
            kept.append(int(d.name))
    return sorted(kept), sorted(tried)


def cmd_split(a, cfg, paths):
    require(cfg, "task", "official_seed")
    if paths.split.exists():
        raise SystemExit(f"{paths.split} exists; the split is written once and never edited")
    sc = cfg["scenes"]; off = int(cfg["official_seed"])
    n = sc["n_explore"] + sc["n_val"] + sc["n_test"]
    kept, tried = kept_seeds(paths, off)
    # ascending order only means something if every seed below the cut was tried
    if len(kept) < n:
        raise SystemExit(f"only {len(kept)} kept seeds (need {n}); run `make` on more seeds")
    cut = kept[n - 1]
    missing = [s for s in range(int(sc["first_seed"]), cut + 1) if s != off and s not in tried]
    if missing:
        raise SystemExit(f"seeds {missing[:10]}... below the 55th kept seed were never tried; ascending order would be wrong")
    ov = read_json(paths.scene_dir(off) / "verify.json") if (paths.scene_dir(off) / "verify.json").exists() else {}
    if not ov.get("kept"):
        raise SystemExit("the official scene is not verified (run `python -m wmx.scenes official`)")
    first = kept[:n]
    splits = {"explore": first[: sc["n_explore"]],
              "val": first[sc["n_explore"]: sc["n_explore"] + sc["n_val"]],
              "test": first[sc["n_explore"] + sc["n_val"]:],
              "official": [off]}
    write_json(paths.split, {"splits": splits, "unused_kept": kept[n:], "max_seed_tried": max(tried + [off]),
                             "rejected": sorted(set(tried) - set(kept)), **base_meta(cfg)})
    print(json.dumps(splits))


def init_positions(paths: Paths, seed: int) -> np.ndarray:
    st = np.asarray(read_json(paths.scene_dir(seed) / "init_objects.json")["obj_state"], dtype=np.float64)
    return st.reshape(-1, 7)[:, :3]


def cmd_variation(a, cfg, paths):
    split = load_split(paths)
    names = read_json(paths.scene_dir(split["explore"][0]) / "init_objects.json")["objects"]
    P = np.stack([init_positions(paths, s) for s in split["explore"]])          # (40, n_obj, 3)
    std_cm = P.std(axis=0) * 100.0
    rep = {"objects": names, "std_cm_xyz": std_cm.round(3).tolist(),
           "std_cm_planar": np.sqrt((std_cm[:, :2] ** 2).sum(-1)).round(3).tolist(), "n_scenes": len(P)}
    write_json(paths.results / "stage1_variation.json", rep)
    print(json.dumps(rep, indent=1))


def matched_distance(A: np.ndarray, B: np.ndarray, names: list[str], groups: list[list[str]]) -> float:
    """Summed object-position distance, minimised over permutations within each group of interchangeable objects
    (the oracle treats the three bottles alike, so bottle i in one scene need not play bottle i's role in another)."""
    idx = {n: i for i, n in enumerate(names)}
    grouped = [[idx[n] for n in g] for g in groups]
    rest = [i for i in range(len(names)) if not any(i in g for g in grouped)]
    total = float(np.linalg.norm(A[rest] - B[rest], axis=-1).sum())
    for g in grouped:
        total += min(float(np.linalg.norm(A[g] - B[list(p)], axis=-1).sum()) for p in itertools.permutations(g))
    return total


def nearest_explore(cfg: dict, paths: Paths, split: dict, seed: int) -> tuple[int, float]:
    names = read_json(paths.scene_dir(seed) / "init_objects.json")["objects"]
    groups = cfg["scenes"].get("interchangeable") or []
    tgt = init_positions(paths, seed)
    d = {s: matched_distance(init_positions(paths, s), tgt, names, groups) for s in split["explore"]}
    best = min(d, key=d.get)
    return best, d[best]


def cmd_replay_control(a, cfg, paths):
    require(cfg, "task", "gpu_type"); assert_gpu(cfg)
    from .sim import Sim
    split = load_split(paths)
    tests = split["test"] + split["official"]
    sim = Sim(cfg, paths, cfg["task"], instance=paths.scene_dir(tests[0]) / "instance.json")
    out = []
    for s in tests:
        src, dist = nearest_explore(cfg, paths, split, s)
        rows = np.load(paths.scene_dir(src) / "oracle.npz")["actions"]
        sim.load(s, read_json(paths.scene_dir(s) / "instance.json")["state_sha"])
        st = sim.replay_status(rows)
        out.append({"test_seed": s, "source_explore_seed": src, "summed_obj_dist_m": dist, "success": bool(st["success"])})
        print(json.dumps(out[-1]), flush=True)
    n_ok = sum(o["success"] for o in out)
    rep = {**base_meta(cfg), "results": out, "n_success": n_ok, "n_test": len(out),
           "max_allowed": int(cfg["scenes"]["replay_control_max_success"]),
           "gate_pass": n_ok <= int(cfg["scenes"]["replay_control_max_success"])}
    write_json(paths.scenes / "replay_control.json", rep)
    write_json(paths.results / "stage1_replay_control.json", rep)
    print(f"[stage1] replay control: {n_ok}/{len(out)} succeed; gate {'PASS' if rep['gate_pass'] else 'FAIL'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make"); p.add_argument("--seeds", required=True, help="lo:hi (hi exclusive)")
    p.add_argument("--shard", type=int, default=0); p.add_argument("--n-shards", type=int, default=1); p.set_defaults(fn=cmd_make)
    sub.add_parser("official").set_defaults(fn=cmd_official)
    sub.add_parser("split").set_defaults(fn=cmd_split)
    sub.add_parser("variation").set_defaults(fn=cmd_variation)
    sub.add_parser("replay-control").set_defaults(fn=cmd_replay_control)
    a = ap.parse_args()
    cfg = load_config(a.config)
    a.fn(a, cfg, Paths.from_cfg(cfg))


if __name__ == "__main__":
    main()
