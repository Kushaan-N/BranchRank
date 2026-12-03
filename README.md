# BranchRank

Ranking-targeted exploration for learned world models used by coding agents, on Embodied First Exam (EFE).
This repo currently implements the **pilot** (weeks 1 to 4): one RoboTwin task, a DINO-WM-style latent model, and H0.

Read in this order: [`docs/00_CONTEXT.md`](docs/00_CONTEXT.md), [`docs/01_EFE_REFERENCE.md`](docs/01_EFE_REFERENCE.md),
[`docs/02_PILOT_SPEC.md`](docs/02_PILOT_SPEC.md), [`docs/03_PREREGISTRATION.md`](docs/03_PREREGISTRATION.md).
The pre-registration freezes when Stage 2 starts. After that, record any change in its change log.

## Layout

```
configs/pilot.yaml        every number the pipeline uses
wmx/config.py             config, paths, metadata, I/O
wmx/sim.py                simulator wrapper (in the EFE image): 34<->14 conversions, Standard-style chunk execution
wmx/stage0.py             Stage 0: task pick rule, image smoke tests, GPU pinning
wmx/scenes.py             Stage 1: scene variants, split, placement spread, replay control
wmx/collect.py            Stage 2: agent / agent_noise / random / oracle collectors, budget B, trimming
wmx/convert.py            raw rows -> episode format (the one code path for every source)
wmx/model/                Stage 3: encoder (+feature cache), predictor, training windows, trainer, state decoder
wmx/evalset.py            Stage 4: 200 start states x 4 ground-truth branches on the val scenes
wmx/metrics.py            Stage 4: per-pair ratio / direction agreement / object-grounded / shuffled control
wmx/report.py             Stage 4: pre-registered decision rule -> results/pilot.json, results/pilot.md
wmx/validate.py           one validator per stage -> results/validation.json
scripts/                  scratch setup, container wrapper, Slurm jobs, Harbor driver
third_party/embodied-first-exam   gitlink pinned at 3407d5f7 (checked out sparsely on scratch, see below)
```

Large data never goes in this repo or on `/work`. `scripts/env.sh` points `WMX_DATA`, `WMX_RUNS`, the EFE checkout,
the SIF image and `TORCH_HOME` at a scratch workspace (`/scratch/workspace/$USER-branchrank`). Scratch has no
snapshots, so copy `results/` (tracked in git) and final checkpoints back to `/work` before the workspace expires.

## Setup (login node; downloads only)

```bash
ws_allocate branchrank 30
source scripts/env.sh
bash scripts/setup_scratch.sh        # sparse EFE checkout at 3407d5f7, apptainer pull of the image, DINOv2 weights
```

Everything simulation- or GPU-related runs inside the image through `scripts/wmx_exec.sh` on a GPU allocation, usually
through `scripts/sim.sbatch`. Pure-Python steps (`pick-task`, `split`, `variation`, `budget`, `trim`, `report`,
`validate 1|3|4`) only need numpy + pyyaml, and they also run inside the image.

## Run order

Each stage ends with its validator. Stop at the first failure (spec rule 2).

| Stage | Commands | Validator |
|---|---|---|
| 0 | task is fixed (`put_bottles_dustbin`); `sbatch scripts/sim.sbatch wmx.stage0 record-gpu`; `sbatch scripts/sim.sbatch wmx.stage0 smoke --task put_bottles_dustbin` | `validate 0` |
| 1 | `sbatch --array=0-7%4 scripts/sim.sbatch wmx.scenes make --seeds 0:80 --shard %a --n-shards %n`; `... wmx.scenes official`; `wmx.scenes split`; `wmx.scenes variation`; `... wmx.scenes replay-control` | `validate 1` (gate: replay control at most 2 of 11) |
| 2 | commit the pre-registration; `wmx.collect agent-prepare --seeds explore@0:3`; `bash scripts/agent_runs.sh 3`; `agent-ingest`; `cost-report` (**review the cost**); the remaining 37 runs; `budget`; `joint-range`; `random`; `noise`; `oracle`; `oracle-extra` as needed; `val`; `trim --source` x4; `wmx.convert --source` x5 (`val` too) | `validate 2 --sim` |
| 3 | encode features (`wmx.model.encoder --source` x5); set `model.grad_steps`; `wmx.model.train norm-stats`; `sbatch scripts/train.sbatch` | `validate 3` |
| 4 | `wmx.evalset plan` (needs the converted `val` episodes); `branches` (array); `wmx.model.encoder --eval`; `sbatch scripts/metrics.sbatch`; `wmx.report` | `validate 4` |

Unit tests for the pure math (the image has no pip/pytest; pytest lives in `$WMX_WS/pylib`, installed with
`uv pip install --target "$WMX_WS/pylib" --python-version 3.10 pytest`): `scripts/wmx_exec.sh pytest -q -p no:cacheprovider tests`.

## Implementation decisions the spec leaves open

These are fixed in `configs/pilot.yaml` before any data exists. List them as deviations in the write-up where they apply.

1. **34 to 14 mapping.** Taken from EFE's Standard service (`benchmarks/robotwin-2/sim/server.py`): arm columns are
   the arm drive targets. The gripper value inverts `Robot.set_gripper` on the first finger joint. Measured `qpos`
   copies `server._measured`. Chunks are executed with the service's own interpolation and velocity feed-forward
   (`Sim.run_chunk`). `stage0 smoke` checks the mapping against the robot's `joint_cmd`.
2. **Agent traces are float32.** `rcb_trace` stores rows as float32, so replaying them is not bit-identical to the live
   run. Every episode's observations are re-simulated from the stored rows, so each episode is self-consistent.
   Only `kind=rollout` traces are used. `kind=replay` traces re-execute rows the agent already produced.
3. **Practical joint range.** The URDF arm limits are plus or minus 10 rad, so "cover half of each joint's range" uses
   the min/max of the explore-scene oracle commands widened by 25%. The random walk is clipped to that range.
4. **agent_noise branches** are 2 s segments that start at the branch point (`prefix_rows` and `parent_episode` are
   stored). The prefix is not counted toward B. Noise is applied to the 12 arm joints only. The grippers are untouched.
5. **Episode starts** pad the 3-frame history by repeating step 0, in training and in Stage 4 alike.
6. **Predictor qpos head.** Open-loop 10-step rollouts need future qpos. Feeding the simulator's true qpos would leak
   each action's outcome, so the predictor also predicts the next qpos.
7. **Predictor and encoder settings** are DINO-WM defaults, because the LatentShift code was not available. Diff them
   against LatentShift before Stage 3.
8. **Stage 3 validation set** = the val scenes' oracle trajectories plus one random walk per val scene. It is used for
   monitoring only, with no early stopping.
9. **Object patch mask** = each bottle's centre projected through the head-camera calibration, with a 5 cm footprint
   radius, on contact pairs only. The intrinsics are scaled from the camera's native render size. Check the mask once by
   overlaying it on a few frames.
10. **Denominator floor.** One floor per variant (all patches and object-grounded), computed from the true outcomes, so
    it is identical for every model.

## Resolved spec issues (2026-12-02)

Recorded in the change log of `docs/03_PREREGISTRATION.md`:
- The pick rule selected no task, so the task is fixed to `put_bottles_dustbin`.
- Object-grounded metrics use contact pairs only, instead of a 5th-percentile floor.
- Evaluation start states come only from val-scene oracle trajectories (100 in contact windows, 100 uniform). None come
  from random walks, which favoured the `random` model.
- The Stage 4 coverage check is "at least 25% of states have a contact pair" (the 90% floor check held by
  construction). The shuffled-action check needs a significant drop for at least one model.
- Replay-control matching is invariant to bottle permutations.
- |log R| and contact-pair direction agreement are pre-registered secondaries, so an R above 1 cannot pass silently as
  better action-following.
