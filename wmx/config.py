"""Config loading, paths, run metadata and small I/O helpers shared by every stage.

Nothing here imports the simulator or torch, so it works on a login node and inside the EFE image alike.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "configs" / "pilot.yaml"
SOURCES = ("agent", "agent_noise", "random", "oracle")
SPLITS = ("explore", "val", "test", "official")

_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand(v: Any) -> Any:
    if isinstance(v, str):
        return _ENV.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), v)
    if isinstance(v, dict):
        return {k: _expand(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_expand(x) for x in v]
    return v


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path or os.environ.get("WMX_CONFIG", DEFAULT_CONFIG))
    with open(path) as f:
        cfg = _expand(yaml.safe_load(f))
    cfg["_path"] = str(path)
    return cfg


def set_config_value(key: str, value: Any, path: str | Path | None = None) -> None:
    """Rewrite one top-level `key: value` line in place, keeping comments (used by Stage 0 to record the task)."""
    path = Path(path or os.environ.get("WMX_CONFIG", DEFAULT_CONFIG))
    text = path.read_text()
    pat = re.compile(rf"^({re.escape(key)}:\s*)([^#\n]*?)(\s*#.*)?$", re.M)
    if not pat.search(text):
        raise KeyError(f"top-level key {key!r} not found in {path}")
    rendered = yaml.safe_dump(value, default_flow_style=True).strip()
    if rendered.endswith("..."):
        rendered = rendered[:-3].strip()
    text = pat.sub(lambda m: f"{m.group(1)}{rendered}{m.group(3) or ''}", text, count=1)
    path.write_text(text)


def require(cfg: dict, *keys: str) -> None:
    """Refuse to run a stage while a value it depends on is still unset."""
    missing = [k for k in keys if _get(cfg, k) is None]
    if missing:
        raise RuntimeError(f"configs/pilot.yaml: {', '.join(missing)} not set yet (see 02_PILOT_SPEC.md)")


def _get(cfg: dict, dotted: str) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        cur = cur.get(part) if isinstance(cur, dict) else None
    return cur


@dataclass(frozen=True)
class Paths:
    data: Path
    runs: Path
    results: Path
    efe: Path

    @classmethod
    def from_cfg(cls, cfg: dict) -> "Paths":
        p = cfg["paths"]
        mk = lambda s: (Path(s) if Path(s).is_absolute() else REPO / s).resolve()
        return cls(mk(p["data_root"]), mk(p["runs_root"]), mk(p["results_root"]), mk(p["efe_root"]))

    @property
    def scenes(self) -> Path: return self.data / "scenes"
    @property
    def split(self) -> Path: return self.scenes / "split.json"
    @property
    def raw(self) -> Path: return self.data / "raw"
    @property
    def episodes(self) -> Path: return self.data / "episodes"
    @property
    def features(self) -> Path: return self.data / "features"
    @property
    def eval(self) -> Path: return self.data / "eval"
    @property
    def stage0(self) -> Path: return self.data / "stage0"

    def scene_dir(self, seed: int) -> Path:
        return self.scenes / str(int(seed))

    def task_dir(self, task: str, mode: str = "privileged") -> Path:
        return self.efe / "tasks" / "robotwin-2" / f"robotwin_2_0_{task}-{mode}"

    def oracle_code(self, task: str) -> Path:
        return self.task_dir(task) / "solution" / f"oracle_{task}.py"


def gpu_name() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        names = sorted({x.strip() for x in out if x.strip()})
        return names[0] if len(names) == 1 else ("|".join(names) or "none")
    except (OSError, subprocess.SubprocessError):
        return "none"


def assert_gpu(cfg: dict) -> str:
    """Every simulation job runs on the one GPU type recorded in Stage 0 (spec rule 5)."""
    g = gpu_name()
    want = cfg.get("gpu_type")
    if want is None:
        raise RuntimeError("gpu_type is not set in configs/pilot.yaml; run Stage 0 first")
    if g != want:
        raise RuntimeError(f"this node has GPU {g!r} but the pilot is pinned to {want!r}")
    return g


def base_meta(cfg: dict, **kw: Any) -> dict:
    return {"task": cfg.get("task"), "efe_commit": cfg["efe_commit"], "gpu_type": gpu_name(),
            "slurm_job": os.environ.get("SLURM_JOB_ID"), **kw}


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_json_default))
    tmp.replace(path)


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def _json_default(o: Any) -> Any:
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def load_split(paths: Paths) -> dict[str, list[int]]:
    return {k: [int(s) for s in v] for k, v in read_json(paths.split)["splits"].items()}


def seed_split(split: dict[str, list[int]]) -> dict[int, str]:
    return {s: k for k, v in split.items() for s in v}
