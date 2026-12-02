# EFE and RoboTwin reference

Everything here was read from the EFE repository at commit `3407d5f7` (2026-11-27) or from the EFE paper. Nothing has been run. Where a detail is not verified, it says so.

## Install and run

Requirements: git, uv, Docker with Compose. GPU tasks need an NVIDIA GPU and the NVIDIA Container Toolkit. Rootless podman can replace Docker on a Slurm cluster. Harbor 0.23.0 is required.

```bash
git clone --recurse-submodules https://github.com/mll-lab-nu/embodied-first-exam.git
cd embodied-first-exam
uv tool install --force -e . --with-executables-from harbor
cp .env.example .env   # API keys go here
```

Run commands:

```bash
# whole RoboTwin suite
harbor run -d embodied-first-exam@all -p tasks/robotwin-2 -a codex -m openai/gpt-6-astra

# one task with the reference solution
harbor run -p tasks/robotwin-2/robotwin_2_0_<task>-privileged -a oracle -y -o $PWD/jobs

# one task with Claude Code on a subscription token
claude setup-token          # put the token in .env as CLAUDE_CODE_OAUTH_TOKEN
CLAUDE_FORCE_OAUTH=1 harbor run -p tasks/robotwin-2/robotwin_2_0_<task>-privileged \
  -a claude-code -m anthropic/claude-opus-5-5 -y -o $PWD/jobs
```

On podman add `-e podman` and set `DOCKER_HOST=unix://$XDG_RUNTIME_DIR/podman/podman.sock`.

Podman on Slurm (from `docs/protocol/running.md`):

1. Install podman (or a static build) and the docker-compose v2 plugin.
2. Run inside a compute-node allocation with `HOME`, `XDG_RUNTIME_DIR`, `XDG_CONFIG_HOME` and `TMPDIR` on node-local scratch.
3. Start `podman system service --time=0 &`.
4. For GPU tasks generate a CDI spec with `nvidia-ctk`.
5. Without `cpu` delegated for cgroup v2, containers fail to start. Only an administrator can enable it.

## Task directory layout

```
tasks/robotwin-2/
  README.md
  robotwin_2_0_<task>-privileged/
    instruction.md            the prompt shown to the agent
    task.toml                 limits, verifier settings, metadata (instance_seed)
    environment/
      Dockerfile
      docker-compose.yaml
      instance.json           the frozen scene
      rcb_traj.py             privileged tooling (also at /opt/tools/rcb_traj.py in the image)
    tests/
      grade.py, test.sh
      instance.json           same scene, used by the verifier
    solution/
      oracle_<task>.py        RoboTwin's expert program
      solve.sh
  robotwin_2_0_<task>-standard/
    environment/sim/instance.json   same scene, inside the simulator sidecar
    environment/sim/rcb_traj.py
    solution/oracle_qpos.npy, oracle_replay.py
```

- 47 RoboTwin tasks, each in two modes, 94 task directories.
- Core tasks (`docs/core_set.toml`): `hanging_mug`, `place_bread_skillet`, `put_bottles_dustbin`.
- Base image, public: `ghcr.io/mll-lab-nu/efe:robotwin-0.1.2`. RoboTwin lives at `/opt/RoboTwin` inside it.
- Robot: ALOHA-AgileX, two arms. Simulator: SAPIEN 3 with PhysX, CuRobo motion planning.
- Limits per task: 4 CPUs, 10 GB memory, 1800 s for the agent. About 13 GB of GPU memory per simulator instance.

## Scenes

A scene is a RoboTwin seed plus a hash of the settled initial state.

```json
{
  "task": "beat_block_hammer",
  "seed": 28831,
  "embodiment": "aloha-agilex",
  "state_sha": "d70fa03c6265",
  "text": "There is a hammer and a block on the table, use the arm to grab the hammer and beat the block.",
  "n_active_joints": 16
}
```

- RoboTwin seeds numpy before placing objects, then settles the scene for 2500 physics steps.
- `state_sha` is the first 12 hex characters of SHA-1 over every actor pose and every articulation's joint positions and velocities.
- Every `reset()` rebuilds the scene and raises `RuntimeError` if the hash differs from `state_sha`.
- Scenes use RoboTwin's `demo_clean` config: no domain randomization. A seed changes object placement, and the object model in four tasks (`place_a2b_left`, `place_a2b_right`, `place_object_scale`, `place_object_stand`). It does not change mass, friction, lighting or clutter.
- Four RoboTwin tasks failed to rebuild their frozen scene on L40S cards. Pin all work to one GPU type.

## Command line tooling (`rcb_traj.py`)

```bash
# new scene from a seed; builds twice and asserts the hashes match
python /opt/tools/rcb_traj.py make-instance --task <task> --seed <N> --out inst.json

# run the expert program on a scene and record its trajectory
python /opt/tools/rcb_traj.py run-oracle --task <task> --instance inst.json \
  --code oracle_<task>.py --out traj.npz --retries 5

# replay a trajectory open-loop, as the grader does
python /opt/tools/rcb_traj.py replay --task <task> --instance inst.json --traj traj.npz --repeat 2

# render a video
python /opt/tools/rcb_traj.py render --task <task> --instance inst.json --traj traj.npz \
  --out replay.mp4 --cameras head_camera,front_camera
```

The expert program reads object poses from the simulator, so it runs on any seed. It is not in the agent's image. Using it in our own pipeline is fine. Never give it to the agent whose data we are collecting.

## Python API (Privileged)

```python
from rcb_traj import Session

s = Session("<task>", instance="/app/instance.json")   # or seed=N with no instance
# other arguments: embodiment=None, enable_render=False, render_shader="default", gripper_state="fingers"

s.reset()                       # back to the initial state; rebuilds the scene, a few seconds
env = s.env                     # RoboTwin task env: objects (env.block, env.hammer), env.robot, planning primitives
s.step(row)                     # one physics step; row is (34,)
s.record_start(); ...; actions = s.record_stop()        # actions: (T, 34)
s.status()                      # {'success', 'sim_steps', 'resets', 'state_sha'}
s.replay(actions)               # reset, replay open-loop, return status
s.save_trajectory(actions, "traj.npz")
s.state_sha()                   # hash of the current state
s.render_frame("head_camera")   # needs enable_render=True
s.exec_code(code)               # run code with env, s, np, ArmTag, Actor in scope
s.gripper_opening("left")
s.action_layout                 # text description of the 34 columns
```

Facts that matter for this project:

- **No mid-episode save or restore.** `reset()` only returns to the initial state. A branch from a mid-episode state is `reset()` plus stepping through the prefix rows. This is exact because PhysX on CPU is deterministic on one build.
- **Row layout, (34,):** 16 joint position targets, 16 joint velocity targets, 2 gripper commands. One row per physics step of 1/250 s. Each arm has eight driven joints: six arm joints, then two finger joints. The gripper is driven by the finger targets, not by the two command columns.
- **Maximum trajectory length:** 200,000 rows (800 s of physics).
- **World frame:** table center at the origin, +z up, robot at y = -0.65 facing +y, table top at z of about 0.74 m. Quaternions are wxyz.
- **Planning primitives on `env`:** `move`, `grasp_actor`, `place_actor`, `move_by_displacement`, `move_to_pose`, `open_gripper`, `close_gripper`, `back_to_origin`. When a plan fails, `env.plan_success` turns False and later moves are skipped.
- **Objects** are RoboTwin `Actor`s: `.get_pose()`, `.get_functional_point(i)`, `.get_contact_point(i)`.
- **Logs:** every Session appends to `/app/output/rcb_session_log.jsonl`, and every rollout's drive targets are dumped to `/app/output/rcb_trace/`, failed attempts included.
- **Cameras:** `head_camera`, `front_camera`, `left_camera`, `right_camera` (wrists), `observer_camera`, `world_camera1`.

## Standard service

The simulator runs in a sidecar the agent cannot open. The agent reaches it on `localhost:8000` through a client, or through MCP tools (`efe-robot`: `spec`, `observe`, `submit`, `finish`). Wire protocol `eai-standard/3.0`, documented in `docs/protocol/eai-standard.md` and `eai-standard.openapi.yaml`.

- **`joint_position` chunks:** 14 columns (6 joints plus gripper per arm; radians; gripper 0 closed to 1 open). Rows are `dt` seconds apart, with `1/250 <= dt <= 0.5` and `dt` a multiple of 1/250. The service interpolates linearly to 250 Hz. A chunk covers at most 10 s. 14 extra columns may carry joint velocity feed-forward.
- **`ee_pose` chunks:** 16 columns (xyz, wxyz, gripper per arm, world frame). Each row is planned by CuRobo. At most 50 rows per submit. The pose is 0.12 m behind the gripper center along the approach axis.
- **Observations:** 320 by 240 RGB from the six cameras; depth on request for head, front and wrist cameras; camera intrinsics and extrinsics.
- **Proprioception, 82 columns:** `joint_cmd` 0 to 13, `ee_pose` 14 to 27, `gripper_cmd` 28 to 29, `joint_pos` 30 to 43, `joint_vel` 44 to 55, `tcp_pose` 56 to 69, `joint_effort` 70 to 81.
- **Not given:** object poses, scene layout, success signal, resets.
- **Episode end:** the agent calls `finish`, or its time runs out. Success is RoboTwin's `check_success` on the final state.
- **Saved by the sidecar:** `trajectory.npz` (T, 34), `calls/NNNNNN/actions.npy` for each submit, `episode.jsonl`.

## Grading

- **Privileged:** one open-loop replay of `/app/output/trajectory.npz` from `tests/instance.json` in a fresh process. Pass if `check_success` holds after the replay.
- **Standard:** the live episode is graded. No replay.

## Seeds mechanism (`scripts/task_seed.py`)

- `list <task>` prints the task's `default`, `allowed` and `oracle` seeds from `task.toml`.
- `materialize <task> --seed S --out DIR` copies the task and swaps in the files under `tests/seeds/<S>/` (for example `instance.json`) at every instance location. It refuses seeds not in `allowed`.
- It does not generate scenes and does not recompute hashes.
- Not verified: whether adding `tests/seeds/<S>/instance.json` and listing S as allowed is enough to run a RoboTwin variant through Harbor. The fallback is to copy the task directory and replace `instance.json` in `environment/`, `tests/` and (Standard) `environment/sim/`.

## Public agent runs

`MLL-Lab/embodied-exam-runs` on Hugging Face holds 17,136 runs, 177 of them RoboTwin.

```
index.json                     runs per suite and per setting
index/robotwin-2.json          one row per run: slug, task, run (agent setting), success, wall_s, steps, usd
runs/<h2>/<slug>/run.json      every step and tool call
runs/<h2>/<slug>/trajectory.jsonl.gz
```

`h2` is the first two hex characters of sha1(slug). Agent settings include `claude_code-opus_5_5-high` and `claude_code-fable_5_2-high`.

## Benchmark rules that constrain us

- The agent's container reaches only its model API and package registries. Web search is off.
- The agent may read anything installed in its container. It may not search for or download an existing solution.
- Each task has one frozen scene. The official protocol has no held-out scenes, which is why this project generates its own and discloses that.
