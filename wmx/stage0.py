"""Stage 0: pick the pilot task, then smoke-test the image on the GPU that will run everything else.

    python -m wmx.stage0 pick-task --index robotwin-2.json      # login node OK (pure Python)
    python -m wmx.stage0 smoke --task put_bottles_dustbin        # inside the EFE image, on a GPU node
    python -m wmx.stage0 record-gpu                              # inside the job: pin gpu_type in pilot.yaml

pick-task rule (02_PILOT_SPEC.md): the core task where the configured agent setting succeeds in Privileged and fails
in Standard, preferring put_bottles_dustbin, place_bread_skillet, hanging_mug. If none qualifies, widen to all
RoboTwin tasks with the same rule. If still none, report and stop: the spec has no rule for that case.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .config import Paths, base_meta, gpu_name, load_config, read_json, set_config_value, write_json

PREFIX = "robotwin_2_0_"


def _outcomes(index: dict, setting: str) -> dict[str, dict[str, list[int]]]:
    out: dict[str, dict[str, list[int]]] = defaultdict(lambda: {"privileged": [], "standard": []})
    for r in index["runs"]:
        if r.get("run") != setting:
            continue
        name = r["task"]
        if not name.startswith(PREFIX):
            continue
        base, _, mode = name[len(PREFIX):].rpartition("-")
        if mode in ("privileged", "standard"):
            out[base][mode].append(int(r["success"]))
    return out


def pick_task(cfg: dict, index_path: Path) -> dict:
    index = json.loads(Path(index_path).read_text())
    setting = cfg["pick_task_agent_setting"]
    res = _outcomes(index, setting)
    qualifies = lambda t: res[t]["privileged"] and res[t]["standard"] and all(res[t]["privileged"]) \
        and not any(res[t]["standard"])
    table = {t: res[t] for t in sorted(res)}
    core = [t for t in cfg["task_preference"] if qualifies(t)]
    widened = sorted(t for t in res if qualifies(t) and t not in cfg["task_preference"])
    choice = core[0] if core else (widened[0] if widened else None)
    return {"setting": setting, "runs_per_task": table, "core_qualifying": core, "widened_qualifying": widened,
            "tasks_with_runs": len(res), "choice": choice}


def cmd_pick_task(a, cfg, paths):
    rep = pick_task(cfg, Path(a.index))
    write_json(paths.results / "stage0_pick_task.json", rep)
    print(json.dumps({k: v for k, v in rep.items() if k != "runs_per_task"}, indent=1))
    for t, r in rep["runs_per_task"].items():
        print(f"  {t:28s} privileged={r['privileged']} standard={r['standard']}")
    if rep["choice"] is None:
        print(f"[stage0] STOP: no task where {rep['setting']} passes Privileged and fails Standard "
              f"(it has runs on {rep['tasks_with_runs']} RoboTwin tasks). The spec has no rule for this; decide and "
              "set `task` in configs/pilot.yaml by hand, recording why.", file=sys.stderr)
        sys.exit(2)
    inst = paths.task_dir(rep["choice"]) / "environment" / "instance.json"
    set_config_value("task", rep["choice"])
    set_config_value("official_seed", int(read_json(inst)["seed"]))
    print(f"[stage0] task = {rep['choice']} (recorded in configs/pilot.yaml)")


def smoke(cfg: dict, paths: Paths, task: str) -> dict:
    """Rungs 2-4 of the Stage 0 ladder for one task. Stops at the first failing rung."""
    from .sim import Sim
    from PIL import Image
    out = base_meta(cfg, task=task, stage=0, rungs={})
    inst = paths.task_dir(task) / "environment" / "instance.json"
    out["instance"] = read_json(inst)
    try:
        sim = Sim(cfg, paths, task, instance=inst, render=True)
        shas = []
        for _ in range(int(cfg["session"]["stage0_resets"])):
            sim.reset(); shas.append(sim.state_sha())
        out["rungs"]["rebuild"] = {"ok": len(set(shas)) == 1 and shas[0] == out["instance"]["state_sha"], "shas": shas}
    except RuntimeError as exc:
        out["rungs"]["rebuild"] = {"ok": False, "error": repr(exc)}
        return out
    if not out["rungs"]["rebuild"]["ok"]:
        return out
    out["objects"] = sim.object_names()
    out["camera"] = sim.camera_calibration()

    code = paths.oracle_code(task).read_text()
    rows, info = sim.run_oracle_code(code, int(cfg["session"]["oracle_retries"]))
    reps = [sim.replay_status(rows) for _ in range(2)]
    out["rungs"]["oracle"] = {"ok": bool(info["success"] and all(r["success"] for r in reps)
                                         and reps[0]["state_sha"] == reps[1]["state_sha"]),
                              "live": info, "replays": reps, "n_rows": int(len(rows))}
    d = paths.stage0 / task
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "oracle.npz", actions=rows)
    if not out["rungs"]["oracle"]["ok"]:
        return out

    sim.reset()
    img = sim.frame()
    Image.fromarray(img).save(d / "head_camera.png")
    var = float(img.astype(np.float64).var())
    h, w = cfg["session"]["frame_hw"]
    out["rungs"]["render"] = {"ok": img.shape == (h, w, 3) and var > float(cfg["session"]["stage0_min_pixel_var"]),
                              "shape": list(img.shape), "pixel_var": var}
    out["rungs"]["conversion"] = conversion_check(sim, rows)
    return out


def conversion_check(sim, rows: np.ndarray) -> dict:
    """Sanity check of the 34 -> 14 mapping: after replaying the oracle, the commanded 14-vector read back from the
    robot (Robot.get_*_arm_jointState, which the Standard service reports as joint_cmd) must equal our conversion of
    the last row."""
    sim.reset(); sim.replay_rows(rows)
    ours = sim.rows_to_cmd14(rows[-1:])[0]
    theirs = sim.current_cmd14()
    err = np.abs(ours - theirs)
    return {"ok": bool(err.max() < 1e-4), "max_abs_err": float(err.max()), "per_column": err.round(6).tolist()}


def cmd_smoke(a, cfg, paths):
    tasks = [a.task] if a.task else list(cfg["task_preference"])
    for t in tasks:
        rep = smoke(cfg, paths, t)
        write_json(paths.stage0 / t / "stage0.json", rep)
        write_json(paths.results / f"stage0_{t}.json", rep)
        print(json.dumps({"task": t, **{k: v.get("ok") for k, v in rep["rungs"].items()}}), flush=True)


def cmd_record_gpu(a, cfg, paths):
    g = gpu_name()
    if g in ("none", "") or "|" in g:
        sys.exit(f"[stage0] refusing to pin gpu_type to {g!r}")
    if cfg.get("gpu_type") not in (None, g):
        sys.exit(f"[stage0] gpu_type already pinned to {cfg['gpu_type']!r}; this node has {g!r}")
    set_config_value("gpu_type", g)
    print(f"[stage0] gpu_type = {g}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick-task"); p.add_argument("--index", required=True); p.set_defaults(fn=cmd_pick_task)
    p = sub.add_parser("smoke"); p.add_argument("--task"); p.set_defaults(fn=cmd_smoke)
    p = sub.add_parser("record-gpu"); p.set_defaults(fn=cmd_record_gpu)
    a = ap.parse_args()
    cfg = load_config(a.config)
    a.fn(a, cfg, Paths.from_cfg(cfg))


if __name__ == "__main__":
    main()
