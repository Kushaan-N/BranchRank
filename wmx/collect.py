"""Stage 2: the four collectors (agent, agent_noise, random, oracle) plus the Stage 3 validation set.

Order (B is set by the agent dataset, so it comes first):
    agent-prepare  -> run Claude Code with Harbor on each variant (scripts/agent_runs.sh) -> agent-ingest -> cost-report
    budget                      fix B = min(cap, total agent model steps)              [pure Python]
    joint-range                 practical joint range from the explore oracles          [image]
    random / noise / oracle     generate raw rows                                       [image, GPU]
    oracle-extra --seeds lo:hi  oracle runs on new seeds beyond every tried seed        [image, GPU]
    val                         oracle + random episodes on the val scenes (Stage 3 validation loss only)
    trim --source S             drop whole episodes at random (collect.trim_seed) to exactly B, truncating the last
then `python -m wmx.convert --source S` renders every selected raw episode with the one shared code path.

Fairness (02_PILOT_SPEC.md): agent and random use only the 40 explore scenes and exactly B steps; oracle may add seeds
beyond all 55 + official, never a val or test seed; nothing here ever reads a test scene.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np

from .config import (Paths, assert_gpu, base_meta, load_config, load_split, read_json, require, write_json)
from .convert import load_raw, save_raw

# ---------------------------------------------------------------------------------------------------------- helpers


def _rng(*key) -> np.random.Generator:
    """Deterministic generator per (purpose, scene, index): no global seeds, nothing depends on run order."""
    h = hashlib.sha256(json.dumps(key).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def model_steps(n_rows: int, per: int) -> int:
    return int(n_rows) // int(per)


def raw_steps(path: Path, per: int) -> int:
    with np.load(path, allow_pickle=False) as z:
        return model_steps(z["rows"].shape[0], per)


def _sim(cfg, paths, seed):
    from .sim import Sim
    return Sim(cfg, paths, cfg["task"], instance=paths.scene_dir(seed) / "instance.json")


def _sha(paths: Paths, seed: int) -> str:
    return read_json(paths.scene_dir(seed) / "instance.json")["state_sha"]


def _seed_list(spec: str, split: dict) -> list[int]:
    if spec in split:
        return list(split[spec])
    if ":" in spec:
        name, _, rng = spec.partition("@")
        lo, hi = [int(x) for x in (rng or name).split(":")]
        base = split[name] if rng else None
        return base[lo:hi] if base is not None else list(range(lo, hi))
    return [int(x) for x in spec.split(",")]


def smooth_noise(rng: np.random.Generator, n: int, dims: int, scale: float, smooth_steps: float) -> np.ndarray:
    """White noise low-passed by an exponential filter, rescaled to per-dimension std `scale`."""
    w = rng.standard_normal((n + int(5 * smooth_steps) + 1, dims))
    a = math.exp(-1.0 / max(smooth_steps, 1e-6))
    out = np.empty_like(w); acc = np.zeros(dims)
    for i in range(len(w)):
        acc = a * acc + (1 - a) * w[i]; out[i] = acc
    out = out[-n:]
    sd = out.std(axis=0, keepdims=True)
    return out / np.where(sd > 0, sd, 1.0) * scale


# ------------------------------------------------------------------------------------------------------------ agent


def cmd_agent_prepare(a, cfg, paths):
    """Copy the stock Privileged task once per explore scene, changing only the scene (instance.json). The reference
    solution is NOT copied (spec rule 6)."""
    require(cfg, "task")
    split = load_split(paths)
    seeds = _seed_list(a.seeds, split)
    if any(s not in split["explore"] for s in seeds):
        raise SystemExit("agent runs are on explore scenes only")
    src = paths.task_dir(cfg["task"])
    out_root = paths.data / "agent_tasks"
    cmds = []
    for s in seeds:
        dst = out_root / f"{src.name}-seed{s}"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("solution"))
        for rel in ("environment/instance.json", "tests/instance.json"):
            shutil.copyfile(paths.scene_dir(s) / "instance.json", dst / rel)
        toml = (dst / "task.toml").read_text()
        toml = re.sub(r"^instance_seed\s*=\s*\d+", f"instance_seed = {s}", toml, flags=re.M)
        toml = re.sub(r"\(RoboTwin seed \d+\)", f"(RoboTwin seed {s})", toml)
        toml = re.sub(r'^(name\s*=\s*")([^"]+)(")', rf"\g<1>\g<2>-seed{s}\g<3>", toml, count=1, flags=re.M)
        (dst / "task.toml").write_text(toml)
        (dst / "DIGEST").unlink(missing_ok=True)
        cmds.append(f"harbor run -p {dst} -a {cfg['collect']['agent_harness']} -m {cfg['collect']['agent_model']} "
                    f"-y -o $WMX_JOBS/seed{s}")
    (out_root / "commands.txt").write_text("\n".join(cmds) + "\n")
    print(f"[collect] {len(seeds)} variant tasks in {out_root}; Harbor commands in {out_root / 'commands.txt'}")


def _find_traces(jobs: Path) -> list[Path]:
    # bounded to the user-given jobs directory; Harbor keeps each trial's artifacts a few levels down
    return sorted(p for p in jobs.glob("**/rcb_trace") if p.is_dir())


def _numbers(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _numbers(v, f"{prefix}{k}.")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield prefix[:-1], obj


def cmd_agent_ingest(a, cfg, paths):
    require(cfg, "task")
    split = load_split(paths)
    per = int(cfg["steps"]["physics_per_model_step"])
    kinds = set(cfg["collect"]["agent_trace_kinds"])
    out_dir = paths.raw / "agent"
    jobs = Path(a.jobs).resolve()
    runs = []
    for tdir in _find_traces(jobs):
        out_root = tdir.parent                       # .../app/output
        run_id = hashlib.sha1(str(tdir.relative_to(jobs)).encode()).hexdigest()[:10]
        run = {"run_id": run_id, "trace_dir": str(tdir), "episodes": [], "skipped": []}
        # per-run result files (Harbor's, or scripts/agent_apptainer.sbatch's result.json): keep every token / cost /
        # time number found whatever the schema, and the harness description (a deviation note when not Harbor)
        harness = "harbor"
        trial = out_root
        for _ in range(4):
            trial = trial.parent
            res = sorted(trial.glob("result*.json"))
            if res:
                nums = {}
                for r in res:
                    try:
                        d = json.loads(r.read_text())
                    except (ValueError, OSError):
                        continue
                    nums.update({k: v for k, v in _numbers(d)
                                 if re.search(r"token|cost|usd|sec|time|duration|wall|turns", k, re.I)})
                    if isinstance(d, dict) and isinstance(d.get("harness"), str):
                        harness = d["harness"]
                run["harbor_numbers"] = nums; run["trial_dir"] = str(trial)
                break
        run["harness"] = harness
        for f in sorted(tdir.glob("*.npz")):
            z = np.load(f, allow_pickle=False)
            seed, kind, sha = int(z["seed"]), str(z["kind"]), str(z["instance_sha"])
            n = model_steps(z["actions"].shape[0], per)
            why = None
            if kind not in kinds:
                why = f"kind={kind}"
            elif seed not in split["explore"]:
                why = f"seed {seed} not an explore scene"
            elif sha != _sha(paths, seed):
                why = f"instance_sha {sha} != scene's"
            elif n < 1:
                why = "shorter than one model step"
            if why:
                run["skipped"].append({"file": f.name, "why": why}); continue
            eid = f"{seed}_{run_id}_{f.stem}"
            save_raw(out_dir / f"{eid}.npz", z["actions"].astype(np.float64), seed,
                     {"trace_file": str(f), "trace_kind": kind, "trace_success": bool(z["success"]),
                      "t_start": float(z["t_start"]), "t_end": float(z["t_end"]), "run_id": run_id,
                      "rows_precision": "float32 in rcb_trace; observations re-simulated from these rows",
                      "harness": harness})
            run["episodes"].append({"id": eid, "seed": seed, "model_steps": n})
        log = out_root / "rcb_session_log.jsonl"
        if log.exists():
            evs = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
            run["session_log"] = {"trace_dropped": sum(e.get("ev") == "trace_dropped" for e in evs),
                                  "resets": sum(e.get("ev") == "reset" for e in evs),
                                  "sessions": sum(e.get("ev") == "session_start" for e in evs)}
        runs.append(run)
        print(f"[ingest] {run_id}: {len(run['episodes'])} episodes, {len(run['skipped'])} skipped", flush=True)
    write_json(paths.data / "agent_ingest.json", {**base_meta(cfg), "jobs": str(jobs), "runs": runs})


def cmd_cost_report(a, cfg, paths):
    ing = read_json(paths.data / "agent_ingest.json")
    n_target = len(load_split(paths)["explore"])
    rows = []
    for r in ing["runs"]:
        rows.append({"run_id": r["run_id"], "model_steps": sum(e["model_steps"] for e in r["episodes"]),
                     "n_episodes": len(r["episodes"]), **{k: v for k, v in r.get("harbor_numbers", {}).items()},
                     "trace_dropped": r.get("session_log", {}).get("trace_dropped")})
    keys = sorted({k for r in rows for k, v in r.items() if isinstance(v, (int, float)) and k != "trace_dropped"})
    mean = {k: float(np.mean([r[k] for r in rows if isinstance(r.get(k), (int, float))])) for k in keys}
    rep = {"runs": rows, "mean_per_run": mean, "extrapolated_to": n_target,
           "extrapolated_total": {k: v * n_target for k, v in mean.items()},
           "note": "B is capped at collect.budget_cap_model_steps; review this before launching all runs"}
    write_json(paths.results / "stage2_agent_cost.json", rep)
    print(json.dumps(rep, indent=1))


def cmd_budget(a, cfg, paths):
    per = int(cfg["steps"]["physics_per_model_step"])
    total = sum(raw_steps(p, per) for p in sorted((paths.raw / "agent").glob("*.npz")))
    cap = int(cfg["collect"]["budget_cap_model_steps"])
    B = min(total, cap)
    if (paths.data / "budget.json").exists() and read_json(paths.data / "budget.json")["B"] != B:
        raise SystemExit("budget.json exists with a different B; B is fixed once")
    write_json(paths.data / "budget.json", {"B": B, "agent_total_model_steps": total, "cap": cap, **base_meta(cfg)})
    print(f"[budget] B = {B} model steps (agent total {total}, cap {cap})")


def budget(paths: Paths) -> int:
    return int(read_json(paths.data / "budget.json")["B"])


# ------------------------------------------------------------------------------------------------------- joint range


def cmd_joint_range(a, cfg, paths):
    """Practical range of each of the 14 command columns: robust percentiles of the explore oracles' commands, widened. The
    URDF limits (+-10 rad) are far outside anything reachable, so "half of each joint's range" needs this instead."""
    require(cfg, "task", "gpu_type"); assert_gpu(cfg)
    split = load_split(paths)
    sim = _sim(cfg, paths, split["explore"][0])
    cmds = np.concatenate([sim.rows_to_cmd14(np.load(paths.scene_dir(s) / "oracle.npz")["actions"])
                           for s in split["explore"]])
    arm = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    # The planner sometimes commands a revolute joint one full turn away (seed 5: 6.44 rad == 0.16 rad). Those are the
    # same pose, so wrap arm angles into (-pi, pi] before taking the range; the recorded rows are left untouched.
    cmds[:, arm] = (cmds[:, arm] + np.pi) % (2 * np.pi) - np.pi
    p_lo, p_hi = [float(x) for x in cfg["collect"]["joint_range_percentiles"]]
    lo, hi = np.percentile(cmds, p_lo, axis=0), np.percentile(cmds, p_hi, axis=0)   # robust to 2*pi wraps
    w = float(cfg["collect"]["joint_range_widen"]) * (hi - lo)
    lo, hi = lo - w, hi + w
    lim = sim.arm_limits()
    lo[arm] = np.maximum(lo[arm], lim[:, 0]); hi[arm] = np.minimum(hi[arm], lim[:, 1])
    lo[[6, 13]], hi[[6, 13]] = 0.0, 1.0
    write_json(paths.data / "joint_range.json", {"lo": lo, "hi": hi, "source": "explore oracles",
                                                 "percentiles": [p_lo, p_hi], "arm_angles_wrapped": True,
                                                 "widen": cfg["collect"]["joint_range_widen"], **base_meta(cfg)})
    print(json.dumps({"lo": lo.round(3).tolist(), "hi": hi.round(3).tolist()}))


def joint_range(paths: Paths) -> tuple[np.ndarray, np.ndarray]:
    d = read_json(paths.data / "joint_range.json")
    return np.asarray(d["lo"]), np.asarray(d["hi"])


# ----------------------------------------------------------------------------------------------------------- random


def random_walk_chunk(rng, start: np.ndarray, lo: np.ndarray, hi: np.ndarray, cc: dict, seconds: float) -> np.ndarray:
    """(n, 14) joint_position rows at chunk_dt: piecewise-linear walk between random waypoints, grippers toggling."""
    dt, wp = float(cc["chunk_dt"]), float(cc["random_waypoint_seconds"])
    n_rows, per_wp = int(round(seconds / dt)), max(1, int(round(wp / dt)))
    span = hi - lo
    # joint targets are absolute: if the start angle sits a full turn away from the (wrapped) range, move the range to
    # the start's branch instead of clipping, which would command a full-turn swing
    arm = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    lo, hi = lo.copy(), hi.copy()
    k = np.round((start[arm] - (lo[arm] + hi[arm]) / 2) / (2 * np.pi))
    lo[arm] += 2 * np.pi * k; hi[arm] += 2 * np.pi * k
    q, rows = start.copy(), []
    q[[6, 13]] = np.round(np.clip(q[[6, 13]], 0, 1))
    while len(rows) < n_rows:
        nxt = q + rng.standard_normal(14) * float(cc["random_step_scale"]) * span
        for g in (6, 13):
            nxt[g] = 1.0 - q[g] if rng.random() < float(cc["random_gripper_toggle_prob"]) else q[g]
        nxt = np.clip(nxt, lo, hi)
        for k in range(1, per_wp + 1):
            rows.append(q + (nxt - q) * k / per_wp)
        q = nxt
    return np.asarray(rows[:n_rows])


def gen_random(sim, cfg, paths, seed: int, idx: int, tag: str, prefix_rows=None, seconds=None) -> np.ndarray:
    lo, hi = joint_range(paths)
    cc = cfg["collect"]
    sim.reset_and_prefix(prefix_rows)
    A = random_walk_chunk(_rng(tag, seed, idx), sim.current_cmd14(), lo, hi, cc,
                          float(seconds if seconds is not None else cc["random_episode_seconds"]))
    return sim.run_chunk(A, float(cc["chunk_dt"]), cc["interp"])


def cmd_random(a, cfg, paths):
    require(cfg, "task", "gpu_type"); assert_gpu(cfg)
    split = load_split(paths)
    seeds = [s for s in _seed_list(a.seeds, split) if s in split["explore"]]
    per_ep = int(round(float(cfg["collect"]["random_episode_seconds"]) / float(cfg["collect"]["chunk_dt"])))
    n_ep = a.episodes_per_scene or math.ceil(budget(paths) / (per_ep * len(split["explore"]))) + 1
    sim = _sim(cfg, paths, seeds[0])
    for s in seeds:
        sim.load(s, _sha(paths, s))
        for i in range(n_ep):
            out = paths.raw / "random" / f"{s}_{i:03d}.npz"
            if out.exists():
                continue
            rows = gen_random(sim, cfg, paths, s, i, "random")
            save_raw(out, rows, s, {"generator": "smooth random walk", "index": i})
        print(f"[random] seed {s}: {n_ep} episodes", flush=True)


# ------------------------------------------------------------------------------------------------------ agent_noise


def noisy_continuation(rng, cfg, base14: np.ndarray, n: int) -> np.ndarray:
    """The original 14-column actions plus smooth joint-space noise on the 12 arm joints (grippers untouched)."""
    cc = cfg["collect"]
    base = base14[:n] if len(base14) >= n else np.concatenate([base14, np.repeat(base14[-1:], n - len(base14), 0)])
    noise = smooth_noise(rng, n, 12, float(cc["noise_scale_rad"]),
                         float(cc["noise_smooth_seconds"]) / float(cc["chunk_dt"]))
    out = base.copy()
    out[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]] += noise
    return out


def cmd_noise(a, cfg, paths):
    """Branches off agent episodes: pick an episode (probability proportional to length) and a uniform model step t,
    reset + replay the prefix, then run the next `noise_seconds` of the agent's own actions plus smooth noise."""
    require(cfg, "task", "gpu_type"); assert_gpu(cfg)
    cc = cfg["collect"]; per = int(cfg["steps"]["physics_per_model_step"])
    srcs = sorted((paths.raw / "agent").glob("*.npz"))
    lens = np.array([raw_steps(p, per) for p in srcs], dtype=np.float64)
    seg = int(round(float(cc["noise_seconds"]) / float(cc["chunk_dt"])))
    n_branch = math.ceil(budget(paths) / seg) + 2
    rng = _rng("agent_noise", "plan")
    picks = [(int(e), int(rng.integers(0, int(lens[e])))) for e in rng.choice(len(srcs), n_branch, p=lens / lens.sum())]
    picks = [(i, e, t) for i, (e, t) in enumerate(picks) if i % a.n_shards == a.shard]
    picks.sort(key=lambda x: (load_raw(srcs[x[1]])["scene_seed"], x[0]))
    sim = None
    for i, e, t in picks:
        out = paths.raw / "agent_noise" / f"b{i:05d}.npz"
        if out.exists():
            continue
        raw = load_raw(srcs[e]); seed = raw["scene_seed"]
        if sim is None:
            sim = _sim(cfg, paths, seed)
        if sim.s.seed != seed:
            sim.load(seed, _sha(paths, seed))
        rows = raw["rows"][: (raw["rows"].shape[0] // per) * per]
        prefix = rows[: t * per]
        base14 = sim.rows_to_cmd14(rows[per - 1::per])[t:]
        A = noisy_continuation(_rng("agent_noise", i), cfg, base14, seg)
        sim.reset_and_prefix(prefix)
        branch = sim.run_chunk(A, float(cc["chunk_dt"]), cc["interp"])
        save_raw(out, branch, seed, {"parent_episode": srcs[e].stem, "branch_step": t,
                                     "noise_scale_rad": cc["noise_scale_rad"]}, prefix_rows=prefix)
        print(f"[noise] b{i:05d}: parent {srcs[e].stem} t={t}", flush=True)


# ----------------------------------------------------------------------------------------------------------- oracle


def cmd_oracle(a, cfg, paths):
    split = load_split(paths)
    for s in split["explore"]:
        out = paths.raw / "oracle" / f"{s}_oracle.npz"
        if not out.exists():
            save_raw(out, np.load(paths.scene_dir(s) / "oracle.npz")["actions"], s, {"scene_kind": "explore"})
    print(f"[oracle] {len(split['explore'])} explore-scene oracle episodes")


def cmd_oracle_extra(a, cfg, paths):
    """Oracle runs on seeds strictly above every seed Stage 1 tried, so no val/test seed can appear. Scene records go
    to data/scenes_extra/<seed>/ so data/scenes keeps exactly the 56 pilot scenes."""
    require(cfg, "task", "gpu_type"); assert_gpu(cfg)
    floor = int(read_json(paths.split)["max_seed_tried"])
    lo, hi = [int(x) for x in a.seeds.split(":")]
    if lo <= floor:
        raise SystemExit(f"extra oracle seeds must be > {floor} (the largest seed Stage 1 tried)")
    from .sim import Sim
    code = paths.oracle_code(cfg["task"]).read_text()
    sim = Sim(cfg, paths, cfg["task"], seed=lo)
    for s in range(lo, hi):
        out = paths.raw / "oracle" / f"{s}_oracle.npz"
        if out.exists():
            continue
        d = paths.data / "scenes_extra" / str(s); d.mkdir(parents=True, exist_ok=True)
        try:
            sim.load(s, None); sha = sim.state_sha(); sim.reset()
            if sim.state_sha() != sha:
                continue
            sim.s.expected_sha = sha; sim.s.save_instance(str(d / "instance.json"))
            rows, info = sim.run_oracle_code(code, int(cfg["session"]["oracle_retries"]))
        except Exception as exc:  # noqa: BLE001
            write_json(d / "verify.json", {"kept": False, "error": repr(exc)}); continue
        rep = sim.replay_status(rows)
        kept = bool(info["success"] and rep["success"])
        write_json(d / "verify.json", {"kept": kept, "oracle": info, "replay": rep, **base_meta(cfg, seed=s)})
        if kept:
            save_raw(out, rows, s, {"scene_kind": "extra"})
        print(f"[oracle-extra] seed {s}: kept={kept}", flush=True)


# -------------------------------------------------------------------------------------------------------------- val


def cmd_val(a, cfg, paths):
    """Stage 3 validation episodes: the val scenes' oracle trajectories plus fresh random walks. Used only for the
    validation loss and the copy-last-frame check; never for training, early stopping or tuning."""
    require(cfg, "task", "gpu_type"); assert_gpu(cfg)
    split = load_split(paths)
    sim = _sim(cfg, paths, split["val"][0])
    for s in split["val"]:
        save_raw(paths.raw / "val" / f"{s}_oracle.npz", np.load(paths.scene_dir(s) / "oracle.npz")["actions"], s,
                 {"scene_kind": "val"})
        sim.load(s, _sha(paths, s))
        for i in range(int(cfg["collect"]["val_random_episodes_per_scene"])):
            out = paths.raw / "val" / f"{s}_random_{i:03d}.npz"
            if not out.exists():
                save_raw(out, gen_random(sim, cfg, paths, s, i, "val_random"), s, {"scene_kind": "val", "index": i})
    print(f"[val] done for {split['val']}")


# ------------------------------------------------------------------------------------------------------------- trim


def cmd_trim(a, cfg, paths):
    """Keep whole episodes in a fixed random order until B is reached; truncate the last one so the total is exactly
    B. Writes data/raw/<source>/selection.json, which convert.py honours."""
    per = int(cfg["steps"]["physics_per_model_step"]); B = budget(paths)
    split = load_split(paths)
    files = sorted((paths.raw / a.source).glob("*.npz"))
    allowed = set(split["explore"])
    if a.source != "oracle":
        bad = [f.name for f in files if load_raw(f)["scene_seed"] not in allowed]
        if bad:
            raise SystemExit(f"{a.source}: non-explore scenes in {bad[:5]}")
    lens = {f.name: raw_steps(f, per) for f in files}
    total = sum(lens.values())
    if total < B:
        raise SystemExit(f"{a.source}: only {total} model steps < B = {B}; generate more first")
    order = np.random.default_rng(int(cfg["collect"]["trim_seed"])).permutation(len(files))
    sel, acc = {}, 0
    for i in order:
        f = files[i].name
        if acc >= B:
            break
        take = min(lens[f], B - acc)
        sel[f] = int(take); acc += take
    write_json(paths.raw / a.source / "selection.json",
               {"B": B, "episodes": sel, "dropped": sorted(set(lens) - set(sel)), "trim_seed": cfg["collect"]["trim_seed"]})
    print(f"[trim] {a.source}: kept {len(sel)}/{len(files)} episodes, {acc} model steps")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("agent-prepare"); p.add_argument("--seeds", default="explore", help="explore | explore@0:3 | 3,5"); p.set_defaults(fn=cmd_agent_prepare)
    p = sub.add_parser("agent-ingest"); p.add_argument("--jobs", required=True); p.set_defaults(fn=cmd_agent_ingest)
    sub.add_parser("cost-report").set_defaults(fn=cmd_cost_report)
    sub.add_parser("budget").set_defaults(fn=cmd_budget)
    sub.add_parser("joint-range").set_defaults(fn=cmd_joint_range)
    p = sub.add_parser("random"); p.add_argument("--seeds", default="explore"); p.add_argument("--episodes-per-scene", type=int); p.set_defaults(fn=cmd_random)
    p = sub.add_parser("noise"); p.add_argument("--shard", type=int, default=0); p.add_argument("--n-shards", type=int, default=1); p.set_defaults(fn=cmd_noise)
    sub.add_parser("oracle").set_defaults(fn=cmd_oracle)
    p = sub.add_parser("oracle-extra"); p.add_argument("--seeds", required=True); p.set_defaults(fn=cmd_oracle_extra)
    sub.add_parser("val").set_defaults(fn=cmd_val)
    p = sub.add_parser("trim"); p.add_argument("--source", required=True); p.set_defaults(fn=cmd_trim)
    a = ap.parse_args()
    cfg = load_config(a.config)
    a.fn(a, cfg, Paths.from_cfg(cfg))


if __name__ == "__main__":
    main()
