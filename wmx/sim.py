"""Simulator wrapper. Runs only inside the EFE RoboTwin image (SAPIEN, RoboTwin at /opt/RoboTwin).

Every conversion between the privileged 34-column row and the Standard 14-column command is copied from the EFE
sources at 3407d5f7, not guessed:

- 34-column row (rcb_traj.Session._current_row): drive position targets of the 16 driven joints
  [left arm 6, left fingers, right arm 6, right fingers], then their 16 velocity targets, then the stored
  left / right gripper commands. One row per physics step; row i is applied before physics step i.
- 14-column command (benchmarks/robotwin-2/sim/server.py): [left arm 6, left gripper, right arm 6, right gripper],
  gripper 0 = closed .. 1 = open. The service applies a command with Robot.set_arm_joints + Robot.set_gripper
  (apply_joint_target) and streams a chunk by linear interpolation to 250 Hz with central-difference velocity
  feed-forward (run_joint_position). `run_chunk` below reproduces that loop.
- 34 -> 14: arm columns are the arm drive targets; the gripper value inverts Robot.set_gripper on the first finger,
  target = (lo + g * (hi - lo)) * mult + bias  (rcb_traj.Session.gripper_opening).
- Measured qpos (Standard proprio `joint_pos`, columns 30-43): arm joint qpos plus the first finger's measured
  opening in command units, clipped to [-0.2, 1.2] (server._measured).

Branching from a mid-episode state = reset() + replaying the prefix rows (no save/restore exists; PhysX CPU is
deterministic on one build).
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Callable

import numpy as np

from .config import Paths

PHYS_HZ_DEFAULT = 250


def _import_session(paths: Paths, task: str):
    # Our pipeline must not write into the agent-facing logs, and must not dump traces of its own rollouts.
    os.environ.setdefault("RCB_SESSION_LOG", "")
    os.environ.setdefault("RCB_AGENT_TRACE_DIR", "")
    env_dir = paths.task_dir(task) / "environment"
    if not (env_dir / "rcb_traj.py").is_file():
        raise FileNotFoundError(f"{env_dir}/rcb_traj.py not found: check out the EFE submodule at the pinned commit")
    for p in (str(env_dir), os.environ.get("ROBOTWIN_ROOT", "/opt/RoboTwin")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import rcb_traj  # noqa: E402  (task-local copy; the copies differ between tasks)
    return rcb_traj


class Sim:
    """One Session reused across scenes (reloading CuRobo costs about a minute)."""

    def __init__(self, cfg: dict, paths: Paths, task: str, seed: int | None = None, instance: str | Path | None = None,
                 render: bool = False):
        self.cfg, self.paths, self.task = cfg, paths, task
        self.rcb = _import_session(paths, task)
        self.per_model = int(cfg["steps"]["physics_per_model_step"])
        self.hz = int(cfg["steps"]["physics_hz"])
        kw = dict(enable_render=render, render_shader=cfg["session"]["render_shader"])
        self.s = self.rcb.Session(task, instance=str(instance) if instance else None, seed=int(seed or 0), **kw)
        self.s.max_rows = None   # our episodes are not hand-ins; the 200k cap does not apply
        self.render = render
        self._after_reset()

    # ------------------------------------------------------------------ scene control
    @property
    def env(self):
        return self.s.env

    @property
    def robot(self):
        return self.s.env.robot

    def load(self, seed: int, expected_sha: str | None) -> None:
        """Rebuild scene `seed`; verifies the initial-state hash when one is given."""
        self.s.seed = int(seed)
        self.s.expected_sha = expected_sha
        self.s.reset()
        self._after_reset()

    def load_instance(self, path: str | Path) -> None:
        self.s.load_instance(str(path))
        self._after_reset()

    def reset(self) -> None:
        self.s.reset()
        self._after_reset()

    def _after_reset(self) -> None:
        r = self.robot
        self.n_left_f = len(r.left_gripper)
        self.n_right_f = len(r.right_gripper)
        self.n_joints = 12 + self.n_left_f + self.n_right_f
        self.row_dim = 2 * self.n_joints + 2
        nl = 6 + self.n_left_f
        self.col_left_arm = list(range(0, 6))
        self.col_left_finger = 6
        self.col_right_arm = list(range(nl, nl + 6))
        self.col_right_finger = nl + 6
        self._grip = {side: self._grip_params(side) for side in ("left", "right")}
        self._objects = None

    def _grip_params(self, side: str):
        r = self.robot
        joint, mult, bias = (r.left_gripper if side == "left" else r.right_gripper)[0]
        lo, hi = [float(x) for x in (r.left_gripper_scale if side == "left" else r.right_gripper_scale)[:2]]
        return float(mult), float(bias), lo, hi

    def state_sha(self) -> str:
        return self.s.state_sha()

    def check_success(self) -> bool:
        return bool(self.env.check_success())

    def status(self) -> dict:
        return self.s.status()

    # ------------------------------------------------------------------ conversions
    def rows_to_cmd14(self, rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.float64).reshape(-1, self.row_dim)
        out = np.empty((len(rows), 14), dtype=np.float64)
        out[:, 0:6] = rows[:, self.col_left_arm]
        out[:, 7:13] = rows[:, self.col_right_arm]
        for side, col, dst in (("left", self.col_left_finger, 6), ("right", self.col_right_finger, 13)):
            mult, bias, lo, hi = self._grip[side]
            out[:, dst] = ((rows[:, col] - bias) / mult - lo) / (hi - lo)
        return out

    def measured_qpos14(self) -> np.ndarray:
        out = []
        for side in ("left", "right"):
            r = self.robot
            ent = r.left_entity if side == "left" else r.right_entity
            act = ent.get_active_joints()
            joints = r.left_arm_joints if side == "left" else r.right_arm_joints
            finger = (r.left_gripper if side == "left" else r.right_gripper)[0]
            q = np.asarray(ent.get_qpos(), dtype=np.float64)
            mult, bias, lo, hi = self._grip[side]
            g = ((q[act.index(finger[0])] - bias) / mult - lo) / (hi - lo)
            out += [*q[[act.index(j) for j in joints]], float(np.clip(g, -0.2, 1.2))]
        return np.asarray(out, dtype=np.float64)

    def current_cmd14(self) -> np.ndarray:
        lj = self.robot.get_left_arm_jointState(); rj = self.robot.get_right_arm_jointState()
        return np.asarray(list(lj) + list(rj), dtype=np.float64)

    # ------------------------------------------------------------------ objects
    def object_names(self) -> list[str]:
        if self._objects is None:
            names = self.cfg["scenes"].get("objects") or discover_objects(self.env)
            self._objects = [(n, resolve_attr(self.env, n)) for n in names]
        return [n for n, _ in self._objects]

    def obj_state(self) -> np.ndarray:
        """(7 * n_objects,): xyz + wxyz per task object, in object_names() order."""
        self.object_names()
        out = []
        for _, a in self._objects:
            p = a.get_pose()
            out += list(np.asarray(p.p, dtype=np.float64)) + list(np.asarray(p.q, dtype=np.float64))
        return np.asarray(out, dtype=np.float64)

    # ------------------------------------------------------------------ cameras
    def frame(self) -> np.ndarray:
        h, w = self.cfg["session"]["frame_hw"]
        img = self.s.render_frame(self.cfg["session"]["camera"], size=(w, h))
        return np.ascontiguousarray(img[..., :3]).astype(np.uint8)

    def camera_calibration(self) -> dict:
        """intrinsic_cv (3x3) and extrinsic_cv (3x4, world -> camera, OpenCV) of the configured camera."""
        self.env._update_render(); self.env.cameras.update_picture()
        c = self.env.cameras.get_config()[self.cfg["session"]["camera"]]
        return {"intrinsic_cv": np.asarray(c["intrinsic_cv"], dtype=np.float64).tolist(),
                "extrinsic_cv": np.asarray(c["extrinsic_cv"], dtype=np.float64).tolist(),
                "native_hw": [int(self.env.cameras.get_config()[self.cfg["session"]["camera"]].get("h", 0) or 0),
                              int(self.env.cameras.get_config()[self.cfg["session"]["camera"]].get("w", 0) or 0)]}

    # ------------------------------------------------------------------ stepping
    def step_row(self, row: np.ndarray | None) -> None:
        self.s.step(row)

    def replay_rows(self, rows: np.ndarray, on_model_step: Callable[[int], None] | None = None,
                    start_index: int = 0) -> None:
        """Step `rows`; after every `per_model` physics steps call on_model_step(k) with k counted from start_index."""
        rows = np.asarray(rows, dtype=np.float64)
        for i, row in enumerate(rows):
            self.s.step(row)
            if on_model_step is not None and (i + 1) % self.per_model == 0:
                on_model_step(start_index + (i + 1) // self.per_model)

    def reset_and_prefix(self, prefix_rows: np.ndarray | None) -> None:
        self.reset()
        if prefix_rows is not None and len(prefix_rows):
            self.replay_rows(prefix_rows)

    def apply_cmd14(self, q: np.ndarray, vel: np.ndarray) -> None:
        r = self.robot
        r.set_arm_joints(q[0:6], vel[0:6], "left"); r.set_arm_joints(q[7:13], vel[7:13], "right")
        r.set_gripper(float(q[6]), "left"); r.set_gripper(float(q[13]), "right")

    def clip_cmd14(self, A: np.ndarray) -> np.ndarray:
        """server.clip_joint_row: arm joints to the simulator's limits, grippers to [0, 1]."""
        A = np.array(A, dtype=np.float64, copy=True)
        lim = self.arm_limits()
        idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
        A[:, idx] = np.clip(A[:, idx], lim[:, 0], lim[:, 1])
        A[:, [6, 13]] = np.clip(A[:, [6, 13]], 0.0, 1.0)
        return A

    def arm_limits(self) -> np.ndarray:
        out = []
        for j in list(self.robot.left_arm_joints) + list(self.robot.right_arm_joints):
            lo, hi = [float(x) for x in np.asarray(j.get_limits()).reshape(-1)[:2]]
            out.append([lo if np.isfinite(lo) else -np.inf, hi if np.isfinite(hi) else np.inf])
        return np.asarray(out, dtype=np.float64)

    def run_chunk(self, A: np.ndarray, dt: float, interp: str = "linear") -> np.ndarray:
        """Execute a 14-column joint_position chunk exactly as the Standard service does and return the (T, 34) rows
        the Session recorded while doing it. Rows are `dt` apart; dt must be a multiple of the physics step."""
        steps_per_row = max(1, int(round(dt * self.hz)))
        if abs(steps_per_row / self.hz - dt) > 1e-9:
            raise ValueError(f"dt={dt} is not a multiple of 1/{self.hz}")
        dt_step = 1.0 / self.hz
        rows14 = self.clip_cmd14(np.asarray(A, dtype=np.float64)[:, :14])
        q_prev = self.current_cmd14()
        dense = []
        for target in rows14:
            for k in range(1, steps_per_row + 1):
                dense.append(target if interp == "hold" else q_prev + (target - q_prev) * (k / steps_per_row))
            q_prev = target
        Q = np.stack([self.current_cmd14()] + dense)
        V = np.zeros_like(Q)
        if len(Q) > 2:
            V[1:-1] = (Q[2:] - Q[:-2]) / (2 * dt_step)
        V[-1] = (Q[-1] - Q[-2]) / dt_step
        self.s.record_start()
        for i in range(1, len(Q)):
            self.apply_cmd14(Q[i], V[i])
            self.s.step()
        return self.s.record_stop()

    def run_oracle_code(self, code: str, retries: int) -> tuple[np.ndarray, dict]:
        """rcb_traj cmd_run_oracle: exec the expert program, retrying after a reset until it succeeds."""
        attempts = []
        acts = np.zeros((0, self.row_dim))
        for i in range(max(1, retries)):
            if i:
                self.reset()
            self.s.record_start(); r = self.s.exec_code(code); acts = self.s.record_stop(); st = self.status()
            attempts.append({"exec": r, "success": st["success"], "n_rows": int(len(acts))})
            if st["success"]:
                break
        return acts, {"attempts": attempts, "success": attempts[-1]["success"]}

    def replay_status(self, rows: np.ndarray) -> dict:
        self.reset()
        self.replay_rows(rows)
        return self.status()

    def close(self) -> None:
        self.s.close()


# ---------------------------------------------------------------------- object discovery
_ATTR = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\[(\d+)\])?$")


def resolve_attr(env, path: str):
    m = _ATTR.match(path)
    if not m:
        raise ValueError(f"bad object path {path!r} (use name or name[i])")
    obj = getattr(env, m.group(1))
    return obj[int(m.group(2))] if m.group(2) is not None else obj


def discover_objects(env) -> list[str]:
    """Every RoboTwin Actor stored on the task env, directly or in a list, in attribute-name order."""
    from envs.utils import Actor  # noqa: E402  (RoboTwin)
    names = []
    for k in sorted(vars(env)):
        v = getattr(env, k, None)
        if isinstance(v, Actor):
            names.append(k)
        elif isinstance(v, (list, tuple)) and v and all(isinstance(x, Actor) for x in v):
            names += [f"{k}[{i}]" for i in range(len(v))]
    return names
