# BranchRank pilot: implementation spec

Covers weeks 1 to 4: one RoboTwin task, the latent world model, and hypothesis H0. Read `00_CONTEXT.md` and `01_EFE_REFERENCE.md` first. Branch-and-rank itself (weeks 5 to 6) is out of scope, but every data format here is the one it will reuse.

## Rules for the coding agent

1. Run stages in order. A stage is done only when its validator in `03_PREREGISTRATION.md` passes.
2. Stop at the first failed validator and report. Do not work around it.
3. Never tune anything on the test scenes. Never train on validation or test scenes.
4. Every number lives in `configs/pilot.yaml`. No constants in code.
5. Do all simulation on one GPU type. Record the GPU type in every output's metadata.
6. Never give the reference solution (`oracle_<task>.py`) to the agent whose data is being collected.
7. `03_PREREGISTRATION.md` is frozen once Stage 2 starts.

## What the pilot answers

- **Gate (week 1):** can scene variants be generated, verified solvable, and made hard enough that blind replay fails?
- **H0 (weeks 3 to 4):** do world models trained on unmodified coding-agent trajectories show lower action influence than models trained on random data at the same step count?

## Deliverables

1. 56 scene folders for one task (40 explore, 5 validation, 10 test, 1 official), each with a solvability record.
2. A replay-control result on the 11 test scenes.
3. Four datasets of equal step count in one shared format.
4. Twelve trained world models (4 datasets times 3 seeds).
5. `results/pilot.json` and `results/pilot.md` with the Stage 4 metrics and a one-line verdict on H0.

## Repo layout

```
wmx/
  third_party/embodied-first-exam/   submodule, pinned at 3407d5f7
  configs/pilot.yaml                 task, seeds, budgets, model sizes
  wmx/scenes.py                      Stage 1: make, verify and split scene variants
  wmx/collect.py                     Stage 2: the four collectors
  wmx/convert.py                     (T, 34) rows and renders to the episode format
  wmx/model/                         Stage 3: encoder wrapper, predictor, state decoder
  wmx/metrics.py                     Stage 4
  wmx/validate.py                    one validator per stage
  data/scenes/<seed>/instance.json   plus oracle.npz and verify.json
  data/scenes/split.json
  data/episodes/<source>/<id>.npz
  data/eval/                         Stage 4 evaluation branches
  runs/<source>/seed<k>/             checkpoints and logs
  results/pilot.json, results/pilot.md
```

## Episode format

A model step is 25 physics steps (0.1 s). Every array is indexed by model step. N is the number of model steps in the episode.

| Key in `<id>.npz` | Shape | Content |
| --- | --- | --- |
| `rgb_head` | (N+1, 240, 320, 3) uint8 | `head_camera` frame at each model step |
| `qpos` | (N+1, 14) | measured arm joints and gripper openings, in the Standard service's `joint_pos` layout |
| `action` | (N, 14) | joint position target at the end of each model step, in the Standard `joint_position` layout |
| `rows` | (25N, 34) | raw physics-step record, so the episode can be replayed exactly |
| `obj_state` | (N+1, D) | pose (xyz plus wxyz quaternion) of every task object. Privileged labels: metrics and decoder only, never model input |
| `success` | (N+1,) bool | RoboTwin's `check_success` at each model step |
| `meta` | JSON string | task, scene seed, source, episode id, parent episode and branch step if any, EFE commit, GPU type |

The 14-column action is derived from the 34-column row. Each arm has eight driven joints (six arm joints, then two finger joints), so 16 position targets map to 6 plus 1 gripper value per arm. Take the exact mapping from the Standard service's own conversion code, not from a guess. Test it by round trip: convert a recorded episode to 14-column chunks at 0.1 s spacing, replay it, and compare the success verdict with the raw rows. Interpolation makes this approximate, so the validator accepts 9 of 10.

## Stage 0: setup and smoke tests

Goal: one official task passes its own reference solution on the machine that will run everything else. Climb this ladder and stop at the first rung that fails.

1. **Container.** Pull `ghcr.io/mll-lab-nu/efe:robotwin-0.1.2` on an A100 or H100 node. Try Apptainer first (`apptainer pull docker://...`, run with `--nv`). The data stages need only the image and a GPU, not Harbor.
2. **Scene rebuild.** Inside the image, build the official instance of each core task with `Session(task, instance=...)`. Pass: no hash error on three consecutive `reset()` calls.
3. **Oracle.** Run `run-oracle` then `replay --repeat 2` on the official instance. Pass: success is true and both replays give the same `state_sha`.
4. **Render.** `Session(..., enable_render=True)`, save one `head_camera` frame. Pass: a non-blank 320 by 240 image.
5. **Harbor (needed only for Stage 2's agent runs).** Install and run `harbor run -p tasks/robotwin-2/<task>-privileged -a oracle -y -o $PWD/jobs`. On a Slurm cluster this needs the podman recipe. If cgroup delegation blocks it, run this rung on a machine with Docker.

**Pick the pilot task.** Download `index/robotwin-2.json` from the runs dataset. Choose the core task where `claude_code-opus_5_5-high` succeeds in Privileged and fails in Standard. If more than one qualifies, prefer `put_bottles_dustbin`, then `place_bread_skillet`, then `hanging_mug`. If none qualifies, widen to all 47 tasks with the same rule. Record the choice in `configs/pilot.yaml`.

**Decided 2026-12-02:** no task qualifies (Opus 5.5 passes all three core tasks in both settings, one run each, and has no runs on other RoboTwin tasks), so the task is fixed to `put_bottles_dustbin`. See the change log in `03_PREREGISTRATION.md`.

## Stage 1: scene variants and the replay control (week 1 gate)

Goal: 55 verified scenes plus the official one, and proof that an answer from one scene does not transfer blindly to another.

1. **Generate.** For seeds 0, 1, 2 and up, skipping the official seed, run `make-instance`. Keep a seed only if the command succeeds.
2. **Verify solvable.** Run `run-oracle` on the new instance, then `replay --repeat 2`. Keep the seed only if both replays succeed with equal `state_sha`. Write `verify.json` (success, steps, hashes) and keep `oracle.npz`.
3. **Stop at 55 kept seeds.** In ascending seed order: the first 40 are `explore`, the next 5 are `val`, the next 10 are `test`. The official seed is the 11th test scene. Write `data/scenes/split.json`. Never edit it by hand.
4. **Measure variation.** For each kept seed record every task object's initial position. Report the spread (standard deviation in cm per object) across the 40 explore scenes.
5. **Replay control.** For each of the 11 test scenes, replay the oracle trajectory of the nearest explore scene (smallest summed object-position distance, minimised over permutations of interchangeable objects such as the three bottles) open-loop. Report the success rate.

**Gate:** the replay control succeeds on at most 2 of 11 test scenes. If it succeeds on more, the task is too insensitive to object placement. Move to the next task in Stage 0's order and repeat. If all three core tasks fail the gate, stop and report.

The pilot varies object placement only. RoboTwin's clean scenes do not expose mass or friction per seed.

## Stage 2: four datasets at one step budget

Goal: four datasets on the explore scenes, each with exactly B model steps. B is set by the agent dataset, so collect that first.

| Source | How it is collected | Notes |
| --- | --- | --- |
| `agent` | Run Claude Code in the Privileged task once per explore scene, unmodified. Convert every rollout in `/app/output/rcb_trace/`, failed attempts included. | The data a coding agent produces by default. B is its total model steps, capped at 100,000. |
| `agent_noise` | Take `agent` episodes. At a uniformly sampled step, reset, replay the prefix, then continue with the original actions plus smooth joint-space noise for 2 s. | Same states, perturbed actions. Noise scale in `pilot.yaml`, start at 0.05 rad. |
| `random` | From each explore scene's initial state, run a smooth random walk in the 14 joint targets with random gripper toggles, 20 s per episode. | Clip to joint limits. Expect little object contact. |
| `oracle` | The verified oracle trajectory of each explore scene, plus oracle runs on extra seeds beyond the 55 until B is reached. | Near-expert reference. It sees more scenes than the others, so it is not a matched arm. |

Fairness rules:

- The H0 comparison is `agent` against `random`. Both use only the 40 explore scenes and exactly B steps. Trim the larger set by dropping whole episodes at random with a fixed seed.
- AIM is not in the pilot. Reproducing its learned exploration policy is a project of its own. Add it in weeks 7 to 10.
- Render and convert all four sources with one code path (`wmx/convert.py`).
- Agent runs use the stock Privileged instruction, changing only `instance.json`. If Harbor cannot run variants, start Claude Code in the base image with the same instruction and `Session`, and note the deviation in `meta`.

**Cost check:** do 3 agent runs first. Record tokens, wall time and trace steps per run, extrapolate to 40, and report before continuing.

## Stage 3: world models

Goal: one small latent world model per dataset and seed, identical except for the data. 4 datasets times 3 seeds, 12 models.

- **Encoder:** frozen DINOv2 ViT-S/14 on the head camera frame resized to 224 by 224: 256 patch features of 384 dimensions. Reuse the LatentShift encoder wrapper.
- **Predictor:** a transformer that takes the last 3 frames of patch features, the 14-column `qpos` and the 14-column action, and predicts the next frame's patch features. Start from the LatentShift DINO-WM settings and keep them fixed across all 12 runs.
- **Loss:** mean squared error between predicted and encoded next-frame features, one step ahead with teacher forcing.
- **Training budget:** a fixed number of gradient steps for every model, set in `pilot.yaml`.
- **State decoder:** after the predictor is trained and frozen, fit a small MLP from pooled patch features to `obj_state` positions on the same dataset. It reports errors in centimeters. It is never used to train the predictor.
- **Normalization:** compute action and `qpos` statistics once, on the union of the four datasets, and use them for every model.

The progress predictor that branch-and-rank needs is not built in the pilot. The `success` and `obj_state` arrays it will train on are already in every episode file.

## Stage 4: metrics

Every metric is computed on one shared evaluation set that no model trained on, with the simulator as ground truth.

**Evaluation set.** From the 5 validation scenes, take 200 start states, all from the oracle episodes: 100 from contact windows (some object moves more than 2 mm within the next 10 steps of the oracle trajectory) and 100 uniformly from the remaining steps. (Revised 2026-12-02: the draft took 100 from random-walk episodes, which put the `random` model in its own state distribution.) At each start state, generate 4 action sequences of 10 model steps (1 s): two random-walk sequences and two noisy continuations of the episode's own actions. Execute every sequence in the simulator from that state (reset, replay prefix, branch). Store true frames and `obj_state`. Result: 800 ground-truth branches, 4 per state, in `data/eval/`.

**Action-following ratio (primary).** For a start state and two action sequences $a$ and $a'$, compare how far apart the model's two predictions are with how far apart the simulator's two outcomes are, in encoder feature space at step 10.

$$
R = \frac{\lVert \hat{z}_{10}(a) - \hat{z}_{10}(a') \rVert_2}{\lVert z_{10}(a) - z_{10}(a') \rVert_2}
$$

- $\hat{z}_{10}(a)$: the model's predicted patch features after rolling out 10 steps on its own predictions under action sequence $a$.
- $z_{10}(a)$: the encoder's features of the true simulator frame after the same 10 steps.
- $R$ near 1: the model's predictions respond to actions as much as the world does. $R$ near 0: the model ignores the action.

Compute $R$ for all 6 pairs among the 4 sequences at each state. Drop pairs whose denominator is below the 5th percentile. Report the median over pairs.

**Direction agreement.** Cosine similarity between the predicted difference $\hat{z}_{10}(a) - \hat{z}_{10}(a')$ and the true difference $z_{10}(a) - z_{10}(a')$. A model can have $R$ near 1 while responding to actions in the wrong way. This catches it.

**Object-grounded versions.** Recompute both metrics using only the patches that contain a task object in the true frames. Get the patch mask by projecting `obj_state` positions through the head camera calibration. Robot-arm patches respond to actions trivially. Object patches respond only through contact. They are computed on **contact pairs** only: pairs where some object ends more than 2 mm apart between the two branches. Without contact, object patches change only through occlusion by the arm. The 5th-percentile denominator floor applies to the all-patch versions.

**Replay error.** Mean squared feature error at step 10 over the 800 branches, and object position error in centimeters through the state decoder.

**Reporting.** One row per dataset: each metric averaged over 3 seeds, on all pairs and on noisy-continuation pairs only.

This ratio is this project's own operational definition of action influence. Before describing results as AIM's metric, read AIM's definition and either match it or name the difference.

## `configs/pilot.yaml` starting values

```yaml
efe_commit: 3407d5f7
image: ghcr.io/mll-lab-nu/efe:robotwin-0.1.2
task: put_bottles_dustbin  # fixed 2026-12-02 (pick rule selected none)
official_seed: 28831
gpu_type: null             # set in Stage 0, never mixed

scenes:
  n_explore: 40
  n_val: 5
  n_test: 10
  replay_control_max_success: 2   # out of 11

steps:
  physics_hz: 250
  physics_per_model_step: 25

collect:
  budget_cap_model_steps: 100000
  agent_harness: claude-code
  agent_model: anthropic/claude-opus-5-5
  pilot_agent_runs: 3
  random_episode_seconds: 20
  noise_scale_rad: 0.05
  noise_seconds: 2
  trim_seed: 0

model:
  encoder: dinov2_vits14
  image_size: 224
  history: 3
  ensemble_seeds: [0, 1, 2]
  grad_steps: null         # set once from LatentShift settings, same for all 12 runs

eval:
  n_states: 200              # revised: 100 contact-window + 100 uniform oracle start states
  sequences_per_state: 4
  horizon_model_steps: 10
  denominator_floor_percentile: 5
  bootstrap_resamples: 10000
```

## Open questions

- Does the cluster allow rootless podman with cgroup `cpu` delegation, or is Apptainer the only container route?
- Which core task has room between Privileged and Standard for Claude Opus 5.5? Stage 0 answers this.
- How many model steps does one Claude Code Privileged run leave in `rcb_trace`? This sets B and the token bill.
