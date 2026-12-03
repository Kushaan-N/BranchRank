"""Unit tests for the pure-numpy pieces (no simulator, no GPU). Seconds to run:
    scripts/wmx_exec.sh pytest -q tests      (or any env with numpy, pyyaml, pytest)
"""
import json

import numpy as np
import pytest

from wmx import collect, metrics, report, stage0
from wmx.config import set_config_value

CC = {"chunk_dt": 0.1, "random_waypoint_seconds": 0.5, "random_step_scale": 0.15, "random_gripper_toggle_prob": 0.5,
      "noise_scale_rad": 0.05, "noise_smooth_seconds": 0.3}


def test_pair_stats_ratio_and_cosine():
    rng = np.random.default_rng(0)
    true = rng.standard_normal((2, 4, 3))
    num, den, cos = metrics.pair_stats(true * 1.0, true)
    assert num == pytest.approx(den) and cos == pytest.approx(1.0)
    num, den, cos = metrics.pair_stats(np.stack([true[0], true[0]]), true)      # model ignores the action
    assert num == 0 and np.isnan(cos)
    num, den, cos = metrics.pair_stats(true[::-1], true)                         # responds the wrong way
    assert cos == pytest.approx(-1.0)
    mask = np.array([True, False, False, False])
    n2, d2, _ = metrics.pair_stats(true, true, mask)
    assert d2 == pytest.approx(np.linalg.norm(true[0, 0] - true[1, 0]))
    assert np.isnan(metrics.pair_stats(true, true, np.zeros(4, bool))[0])


def test_object_patch_mask_projects_point_in_front():
    calib = {"intrinsic_cv": [[100, 0, 160], [0, 100, 120], [0, 0, 1]],
             "extrinsic_cv": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], "frame_hw": [240, 320]}
    m = metrics.object_patch_mask(np.array([[0.0, 0.0, 1.0]]), calib, 16, 0.01).reshape(16, 16)
    assert m[8, 8] and m.sum() <= 4                                              # image centre, small footprint
    assert not metrics.object_patch_mask(np.array([[0.0, 0.0, -1.0]]), calib, 16, 0.05).any()   # behind camera


def test_pairs_and_kinds():
    assert len(metrics.PAIRS) == 6
    k = metrics.pair_kind(["random", "random", "continuation", "continuation"])
    assert k.count("continuation") == 1 and k.count("random") == 1 and k.count("mixed") == 4
    p = metrics.derangement(50, 0)
    assert not np.any(p == np.arange(50)) and sorted(p) == list(range(50))


def test_bootstrap_and_verdicts():
    up = report.bootstrap(np.full(200, 0.3) + np.random.default_rng(0).normal(0, 0.01, 200), 2000, 0, 0.95)
    assert report.verdict(up) == "supported"
    dn = report.bootstrap(-np.ones(200), 2000, 0, 0.95)
    assert report.verdict(dn) == "refuted"
    mixed = report.bootstrap(np.random.default_rng(1).normal(0, 1, 200), 2000, 0, 0.95)
    assert report.verdict(mixed) == "inconclusive"
    assert report.bootstrap(np.full(5, np.nan), 10, 0, 0.95)["n_states"] == 0


def test_continuation_guard():
    S = 20
    base = {"pair_kind": np.array([["random", "mixed", "mixed", "mixed", "mixed", "continuation"]] * S),
            "start_kind": np.array(["oracle_contact"] * S), "obj_moved": np.ones((S, 6))}

    def fake(scale_all, scale_cont):
        m = dict(base)
        num = np.ones((S, 6)) * scale_all; num[:, 5] = scale_cont
        m.update(num_og=num, den_og=np.ones((S, 6)), num_all=num, den_all=np.ones((S, 6)))
        return m
    cfg = {"model": {"ensemble_seeds": [0]},
           "eval": {"bootstrap_resamples": 500, "bootstrap_seed": 0, "ci_level": 0.95}}
    rng = np.random.default_rng(0)
    M = {("random", 0): fake(1.0, 0.5), ("agent", 0): fake(0.5, 0.5)}
    for v in M.values():                                       # tiny per-state jitter so intervals are not degenerate
        v["num_og"] = v["num_og"] + rng.normal(0, 1e-3, v["num_og"].shape)
    d = report.decision(M, cfg, {"og": 0.0, "all": 0.0}, "random", "agent")
    assert d["all"]["verdict"] == "supported" and d["continuation"]["verdict"] != "supported"
    assert d["final"] == "inconclusive"


def test_smooth_noise_scale_and_random_walk_bounds():
    rng = np.random.default_rng(0)
    n = collect.smooth_noise(rng, 20, 12, 0.05, 3.0)
    assert n.shape == (20, 12) and np.allclose(n.std(0), 0.05, rtol=1e-6)
    lo, hi = -np.ones(14), np.ones(14); lo[[6, 13]], hi[[6, 13]] = 0, 1
    A = collect.random_walk_chunk(np.random.default_rng(1), np.zeros(14), lo, hi, CC, 20.0)
    assert A.shape == (200, 14) and np.all(A >= lo - 1e-12) and np.all(A <= hi + 1e-12)
    assert set(np.unique(np.round(A[4::5, [6, 13]], 6))) <= {0.0, 1.0}         # grippers at waypoints are 0 or 1
    cont = collect.noisy_continuation(np.random.default_rng(2), {"collect": CC}, np.zeros((5, 14)), 20)
    assert cont.shape == (20, 14) and np.all(cont[:, [6, 13]] == 0)            # grippers untouched, padded to 20


def test_pick_task_rule(tmp_path):
    runs = [{"task": f"robotwin_2_0_{t}-{m}", "run": "S", "success": s}
            for t, m, s in [("a", "privileged", 1), ("a", "standard", 1), ("b", "privileged", 1), ("b", "standard", 0),
                            ("c", "privileged", 1), ("c", "standard", 0)]]
    (tmp_path / "i.json").write_text(json.dumps({"runs": runs}))
    cfg = {"pick_task_agent_setting": "S", "task_preference": ["a", "c", "b"]}
    r = stage0.pick_task(cfg, tmp_path / "i.json")
    assert r["core_qualifying"] == ["c", "b"] and r["choice"] == "c"
    cfg["task_preference"] = ["a"]
    assert stage0.pick_task(cfg, tmp_path / "i.json")["choice"] == "b"           # widened, alphabetical


def test_set_config_value_keeps_comments(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("task: null    # set in Stage 0\nother: 1\n")
    set_config_value("task", "put_bottles_dustbin", p)
    assert p.read_text().splitlines()[0] == "task: put_bottles_dustbin    # set in Stage 0"


def test_og_uses_contact_pairs_only():
    S = 4
    m = {"pair_kind": np.array([["random", "mixed", "mixed", "mixed", "mixed", "continuation"]] * S),
         "start_kind": np.array(["oracle_uniform"] * S),
         "num_og": np.tile(np.array([1.0, 1, 1, 1, 1, 9.0]), (S, 1)), "den_og": np.ones((S, 6)),
         "obj_moved": np.tile(np.array([0, 0, 0, 0, 0, 1.0]), (S, 1))}
    assert np.allclose(report.per_state(m, "og", 0.0, "all"), 9.0)           # only the contact pair counts
    m["obj_moved"] = np.zeros((S, 6))
    assert np.all(np.isnan(report.per_state(m, "og", 0.0, "all")))


def test_contact_steps_and_matched_distance():
    from wmx.evalset import contact_steps
    from wmx.scenes import matched_distance
    obj = np.zeros((30, 7)); obj[15:, 0] = 0.1                                # the object jumps at step 15
    c = contact_steps(obj, 10, 0.002)
    assert c.min() == 5 and c.max() == 14
    A = np.array([[0, 0, 0], [1, 0, 0], [5, 5, 5]], float); B = A[[1, 0, 2]]
    names = ["b[0]", "b[1]", "bin"]
    assert matched_distance(A, B, names, [["b[0]", "b[1]"]]) == 0.0
    assert matched_distance(A, B, names, []) == 2.0


def test_random_walk_follows_wrapped_start():
    lo, hi = -np.ones(14), np.ones(14); lo[[6, 13]], hi[[6, 13]] = 0, 1
    start = np.zeros(14); start[0] = 2 * np.pi + 0.2                          # joint 0 commanded a full turn away
    A = collect.random_walk_chunk(np.random.default_rng(3), start, lo, hi, CC, 5.0)
    assert np.all(np.abs(A[:, 0] - 2 * np.pi) <= 1.0 + 1e-9)                  # stays on the start's branch, no swing
