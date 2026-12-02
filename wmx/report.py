"""Stage 4 aggregation and the pre-registered H0 decision rule (03_PREREGISTRATION.md).

    python -m wmx.report        # reads data/eval/metrics/*.npz, writes results/pilot.json and results/pilot.md

Decision rule: per start state, each model's object-grounded ratio (median over that state's contact pairs);
mean over the 3 seeds of a dataset; per-state difference random - agent; 10,000 bootstrap resamples of the states for
a 95% interval on the mean difference. Run on all pairs and on noisy-continuation pairs; if all-pairs says
"supported" but continuation pairs do not, the verdict is inconclusive. Secondary: agent_noise - agent.

Everything under "exploratory" is NOT pre-registered and must be labelled as such in any write-up.
"""
from __future__ import annotations

import json
import warnings

import numpy as np

from .config import SOURCES, Paths, base_meta, load_config, write_json

METRIC_KEYS = ("num_all", "den_all", "cos_all", "num_og", "den_og", "cos_og", "cos_all_shuf", "cos_og_shuf",
               "branch_mse", "obj_err_cm", "obj_moved", "mask_frac")


def load_all(cfg, paths) -> dict:
    out = {}
    for src in SOURCES:
        for seed in cfg["model"]["ensemble_seeds"]:
            f = paths.eval / "metrics" / f"{src}_seed{seed}.npz"
            with np.load(f, allow_pickle=False) as z:
                out[(src, seed)] = {k: z[k] for k in z.files if k != "meta"}
    return out


def floors(M: dict, pct: float) -> dict:
    """Retention thresholds, from the true outcomes only (identical in every model's file). All-patch pairs: the
    pct-th percentile of the true distances. Object-grounded pairs: no percentile floor; a pair is kept only if it is a
    contact pair (some object ends > eval.obj_moved_tol_m apart between the two branches, see per_state)."""
    ref = next(iter(M.values()))
    for v in M.values():
        assert np.allclose(v["den_all"], ref["den_all"], equal_nan=True), "true denominators differ between files"
        assert np.array_equal(v["obj_moved"], ref["obj_moved"]), "contact pairs differ between files"
    return {"all": float(np.percentile(ref["den_all"], pct)), "og": 0.0}


def per_state(m: dict, variant: str, floor: float, subset: str, stat: str = "ratio") -> np.ndarray:
    """(n_states,) median over retained pairs; NaN if a state keeps none."""
    num, den = m[f"num_{variant}"], m[f"den_{variant}"]
    keep = np.isfinite(den) & (den > floor)
    if variant == "og":
        keep &= m["obj_moved"] > 0.5                 # contact pairs only
    if subset == "continuation":
        keep &= m["pair_kind"] == "continuation"
    elif subset == "contact_start":
        keep &= (m["start_kind"] == "oracle_contact")[:, None]
    if stat == "ratio":
        val = num / np.where(keep, den, np.nan)
    elif stat == "abslog":
        val = np.abs(np.log(num / np.where(keep, den, np.nan)))
    elif stat == "cos":
        val = np.where(keep, m[f"cos_{variant}"], np.nan)
    elif stat == "cos_shuf":
        val = np.where(keep, m[f"cos_{variant}_shuf"], np.nan)
    else:
        raise ValueError(stat)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(val, axis=1)


def dataset_state_values(M, cfg, src, variant, floor, subset, stat="ratio") -> np.ndarray:
    vals = np.stack([per_state(M[(src, s)], variant, floor, subset, stat) for s in cfg["model"]["ensemble_seeds"]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(vals, axis=0)


def bootstrap(diff: np.ndarray, n: int, seed: int, level: float) -> dict:
    d = diff[np.isfinite(diff)]
    if d.size == 0:
        return {"n_states": 0, "mean": np.nan, "lo": np.nan, "hi": np.nan}
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, d.size, size=(n, d.size))].mean(1)
    a = (1 - level) / 2
    return {"n_states": int(d.size), "n_states_dropped": int(diff.size - d.size), "mean": float(d.mean()),
            "lo": float(np.quantile(bs, a)), "hi": float(np.quantile(bs, 1 - a))}


def verdict(ci: dict) -> str:
    if not np.isfinite(ci["lo"]):
        return "inconclusive"
    return "supported" if ci["lo"] > 0 else "refuted" if ci["hi"] < 0 else "inconclusive"


def decision(M, cfg, fl, a: str, b: str, variant="og", stat="ratio", subsets=("all", "continuation")) -> dict:
    ev = cfg["eval"]; out = {}
    for sub in subsets:
        diff = dataset_state_values(M, cfg, a, variant, fl[variant], sub, stat) - \
            dataset_state_values(M, cfg, b, variant, fl[variant], sub, stat)
        ci = bootstrap(diff, int(ev["bootstrap_resamples"]), int(ev["bootstrap_seed"]), float(ev["ci_level"]))
        out[sub] = {**ci, "verdict": verdict(ci)}
    if "continuation" in out:
        v_all, v_cont = out["all"]["verdict"], out["continuation"]["verdict"]
        out["final"] = "inconclusive" if (v_all == "supported" and v_cont != "supported") else v_all
    return out


def table(M, cfg, fl) -> dict:
    rows = {}
    for src in SOURCES:
        r = {}
        for sub in ("all", "continuation"):
            for v in ("all", "og"):
                r[f"R_{v}_{sub}"] = float(np.nanmean(dataset_state_values(M, cfg, src, v, fl[v], sub, "ratio")))
                r[f"cos_{v}_{sub}"] = float(np.nanmean(dataset_state_values(M, cfg, src, v, fl[v], sub, "cos")))
                r[f"cos_{v}_shuffled_{sub}"] = float(np.nanmean(dataset_state_values(M, cfg, src, v, fl[v], sub, "cos_shuf")))
        ms = [M[(src, s)] for s in cfg["model"]["ensemble_seeds"]]
        r["replay_feature_mse"] = float(np.mean([m["branch_mse"].mean() for m in ms]))
        r["replay_obj_err_cm"] = float(np.mean([m["obj_err_cm"].mean() for m in ms]))
        rows[src] = r
    return rows


def shuffle_check(M, cfg, fl) -> dict:
    """Validator 4: fed shuffled actions (another start state's sequences), a model's direction agreement drops.
    `lower` = the bootstrap interval of the per-state drop (true - shuffled, all-patch cosine) lies above 0.
    Required for at least one model: a model that ignores actions (a possible H0 outcome) shows no drop."""
    ev = cfg["eval"]; out = {}
    for (src, seed), m in M.items():
        t = per_state(m, "all", fl["all"], "all", "cos"); sh = per_state(m, "all", fl["all"], "all", "cos_shuf")
        ci = bootstrap(t - sh, int(ev["bootstrap_resamples"]), int(ev["bootstrap_seed"]), float(ev["ci_level"]))
        out[f"{src}_seed{seed}"] = {"cos_true": float(np.nanmean(t)), "cos_shuffled": float(np.nanmean(sh)),
                                    "drop_ci": [ci["lo"], ci["hi"]], "lower": bool(ci["lo"] > 0)}
    return out


def main() -> None:
    cfg = load_config(); paths = Paths.from_cfg(cfg)
    M = load_all(cfg, paths)
    fl = floors(M, float(cfg["eval"]["denominator_floor_percentile"]))
    ref = next(iter(M.values()))
    diag = {"floors": fl,
            "frac_pairs_above_floor_all": float((ref["den_all"] > fl["all"]).mean()),
            "frac_pairs_contact": float(ref["obj_moved"].mean()),
            "frac_states_with_contact_pair": float((ref["obj_moved"] > 0.5).any(1).mean()),
            "frac_states_with_contact_continuation_pair": float(((ref["obj_moved"] > 0.5) & (ref["pair_kind"] == "continuation")).any(1).mean()),
            "frac_contact_pairs_by_start_kind": {k: float(ref["obj_moved"][ref["start_kind"] == k].mean())
                                                 for k in np.unique(ref["start_kind"])},
            "frac_pairs_empty_object_mask": float(np.isnan(ref["den_og"]).mean()),
            "mean_object_mask_fraction": float(np.nanmean(ref["mask_frac"]))}
    h0 = decision(M, cfg, fl, "random", "agent")
    sec = decision(M, cfg, fl, "agent_noise", "agent")
    secondary = {"agent_noise_minus_agent": sec,
                 "abs_log_ratio_agent_minus_random": decision(M, cfg, fl, "agent", "random", stat="abslog"),
                 "direction_agreement_random_minus_agent": decision(M, cfg, fl, "random", "agent", stat="cos"),
                 "caveat": "agent_noise training noise has the same form as the evaluation continuations"}
    expl = {"note": "NOT pre-registered",
            "h0_contact_window_start_states_only": decision(M, cfg, fl, "random", "agent", subsets=("contact_start",)),
            "h0_all_patches": decision(M, cfg, fl, "random", "agent", variant="all")}
    rep = {**base_meta(cfg), "H0": h0, "secondary": secondary, "table": table(M, cfg, fl),
           "shuffle_check": shuffle_check(M, cfg, fl), "diagnostics": diag, "exploratory": expl}
    write_json(paths.results / "pilot.json", rep)
    v = h0["final"]
    line = {"supported": "H0 SUPPORTED: agent-data models follow actions less than random-data models (object-grounded).",
            "refuted": "H0 REFUTED: agent-data models follow actions at least as well as random-data models.",
            "inconclusive": "H0 INCONCLUSIVE: the 95% interval on random - agent contains 0 (or the continuation guard failed)."}[v]
    md = [f"# BranchRank pilot results ({cfg['task']})", "", f"**Verdict:** {line}", "",
          "## Decision rule (object-grounded ratio, random - agent)", "", "| pairs | n states | mean | 95% CI | verdict |",
          "|---|---|---|---|---|"]
    for sub in ("all", "continuation"):
        c = h0[sub]; md.append(f"| {sub} | {c['n_states']} | {c['mean']:.4f} | [{c['lo']:.4f}, {c['hi']:.4f}] | {c['verdict']} |")
    c = sec["all"]
    md += ["", f"Secondary (agent_noise - agent, all pairs): mean {c['mean']:.4f}, CI [{c['lo']:.4f}, {c['hi']:.4f}], "
           f"{c['verdict']}; continuation pairs: {sec['continuation']['verdict']}; final {sec['final']}.", "",
           "## Metrics table (mean over states of per-state medians, averaged over 3 seeds)", ""]
    keys = list(rep["table"]["agent"].keys())
    md.append("| metric | " + " | ".join(SOURCES) + " |"); md.append("|---" * (len(SOURCES) + 1) + "|")
    for k in keys:
        md.append(f"| {k} | " + " | ".join(f"{rep['table'][s][k]:.4f}" for s in SOURCES) + " |")
    md += ["", "## Diagnostics", "", "```", json.dumps(diag, indent=1), "```", "",
           "## Exploratory (not pre-registered)", "", "```", json.dumps(expl, indent=1, default=str), "```"]
    (paths.results / "pilot.md").write_text("\n".join(md) + "\n")
    print(line)


if __name__ == "__main__":
    main()
