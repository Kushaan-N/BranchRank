# BranchRank pilot: pre-registration

Commit this file before Stage 2 produces any data. Do not change it afterwards. If a change is unavoidable, add a dated note at the bottom saying what changed and why, and keep the original text.

The body below is the protocol as revised on 2026-12-02, before any data existed. The change log at the bottom lists every difference from the first draft (commit `78ea9bf`, whose text is kept in git history). The file freezes when Stage 2 starts.

## Task

`put_bottles_dustbin` (RoboTwin 2.0, official seed 28831). The Stage 0 pick rule selected no task (change log, item 1).

## Hypothesis H0

World models trained on unmodified coding-agent trajectories show lower action influence than models trained on random data at the same step count.

## Primary metric

Object-grounded action-following ratio, defined in `02_PILOT_SPEC.md`, Stage 4, computed on **contact pairs** only. A contact pair is a pair of branches from one start state in which some task object (one of the three bottles) ends more than 2 mm apart at step 10 in the simulator. The object patch mask is the union, over both branches' true step-10 frames, of the head-camera patches within a 5 cm projected radius of each bottle's centre.

Action influence is read as the ratio R itself, so R above 1 counts as more influence. |log R| and direction agreement are reported next to it (secondary, below).

## Evaluation set

- 200 start states, all from the oracle trajectories of the 5 validation scenes. None come from random walks.
- 100 are drawn from **contact windows**: model steps t where some bottle moves more than 2 mm within the next 10 steps of the oracle trajectory. The other 100 are drawn uniformly from the remaining steps. Sampling uses `eval.sample_seed`.
- At each state there are 4 sequences of 10 model steps: 2 random walks, and 2 noisy continuations of the oracle's own next 10 actions (0.05 rad smooth noise on the 12 arm joints). That gives 6 pairs per state, of which 1 is a continuation pair.

## Decision rule

1. For each start state, compute each model's object-grounded ratio: the median over that state's contact pairs. A state with no contact pair gets no value and is dropped from the comparison. The number dropped is reported.
2. Average over the 3 seeds of each dataset. The contact pairs come from the simulator, so they are the same for every model.
3. Take the per-state difference, `random` minus `agent`.
4. Bootstrap the retained start states 10,000 times for a 95% interval on the mean difference.

| Outcome | Condition | What it means for the main experiment |
| --- | --- | --- |
| H0 supported | Interval entirely above 0 | Default agent data is a poor source. Branch sets or perturbation are needed. |
| H0 refuted | Interval entirely below 0 | Agent data is already fine. Drop the expert-data argument; keep the ranking claim. |
| Inconclusive | Interval contains 0 | Report it as such. Do not add seeds or states after seeing the result. |

## Secondary tests

- Same procedure on `agent_noise` minus `agent`. If its interval is above 0, perturbation helps and stays in the method. Caveat: the evaluation's continuation noise has the same form as the `agent_noise` training noise, so this test favours `agent_noise`. Report it with that caveat.
- Direction agreement (cosine) on the same contact pairs, for every dataset. A higher R is evidence of better action-following only if direction agreement is not lower.
- |log R| (`agent` minus `random`): action-following error, which penalises over-reaction as well.

## Known biases and their guards

1. **Sequences.** Two of the four sequences per state are random walks. The `random` model has seen that kind of action and the `agent` model has not. So the decision rule is also run on noisy-continuation contact pairs only. If H0 is supported on all pairs but not on continuation pairs, the verdict is inconclusive.
2. **Start states.** In the draft, half the start states came from random walks, which put the `random` model in its own state distribution. All start states now come from oracle trajectories (near-expert states, closer to the `agent` data). This guard works against H0, not for it.

## Fixed in advance

- Evaluation set as above: 200 states, 4 sequences each, horizon 10 model steps, seeds in `configs/pilot.yaml`.
- Seeds per dataset: 3.
- Budget B: total model steps of the `agent` dataset, capped at 100,000.
- Replay-control gate: at most 2 of 11 test scenes. Scenes are matched to their nearest explore scene by summed bottle-position distance, minimised over the 3! bottle permutations.
- Test scenes are not used anywhere in the pilot except the replay control.
- All values live in `configs/pilot.yaml` at the commit that freezes this file.

## Validators

Each is a function in `wmx/validate.py` that reads outputs and raises on failure. They check content, not just that files exist.

| Stage | Checks |
| --- | --- |
| 0 | Oracle replay succeeds. Two replays share a hash. The rendered frame has pixel variance above a floor. The 34-to-14 conversion matches the robot's own joint command. |
| 1 | 56 scene folders. Every `verify.json` shows two successful replays. Split sizes are 40, 5, 10, 1. No seed appears in two splits. Replay control succeeds on at most 2 of 11. |
| 2 | The four datasets have equal total model steps. Every episode's scene seed is in `explore` (extra seeds allowed for `oracle` only, never a `val` or `test` seed). Every episode was simulated on the pinned GPU type. Replaying `rows` from the scene reproduces the stored final `obj_state` on a 5% sample. In `random`, joint targets cover at least half of each joint's practical range (the explore-scene oracle range widened by 25% per side; the URDF limits are ±10 rad). The 14-column round trip reproduces the success verdict on at least 9 of 10 oracle episodes. |
| 3 | All 12 runs took the same number of gradient steps. Every validation loss curve ends below its starting value. One-step prediction beats a copy-last-frame baseline on validation data. |
| 4 | 800 branches exist. At least 25% of start states have a contact pair. For at least one model, the bootstrap interval on the per-state drop in direction agreement (true minus shuffled actions) lies above 0. |

The shuffled-action check in Stage 4 shows the metric measures what it claims. Shuffled actions are another start state's sequences. If no model shows a significant drop, the metric or the models are broken: stop before interpreting anything. The check is not required for every model, because a model that ignores actions is a possible H0 outcome, not a broken metric. Each model's result is reported.

## What will be reported regardless of outcome

- The full metrics table: every metric, every dataset, all pairs and continuation pairs.
- Contact diagnostics: the fraction of contact pairs (overall, by start-state kind, and for continuation pairs), the states dropped for having none, and the object-mask size.
- The replay-control result and the object-placement spread.
- Token cost and wall time of the agent runs.
- Every deviation from this file. Everything under "exploratory" in `results/pilot.json` is labelled not pre-registered.

## Change log

**2026-12-02 (before any data; revision of the first draft, commit `78ea9bf`).**

1. **Task fixed to `put_bottles_dustbin` by hand.** In the public runs index (`MLL-Lab/embodied-exam-runs`, `index/robotwin-2.json`), `claude_code-opus_5_5-high` succeeds in both Privileged and Standard on all three core tasks, with one run each. It has no runs on other RoboTwin tasks, so the "widen to 47 tasks" rule cannot apply. `put_bottles_dustbin` was first in the spec's preference order. Consequence: the official scene may not show a Privileged-to-Standard gap for this agent. H0 does not depend on that gap. H1 headroom will be measured on the 10 held-out scene variants.
2. **Object-grounded metrics use contact pairs, not a 5th-percentile floor.** Without contact, object patches change only when the arm occludes them, so their "ratio" measures arm appearance. The draft's floor did not remove those pairs.
3. **Start states come from oracle trajectories only, half in contact windows.** This replaces 100 oracle plus 100 random-walk start states. The random-walk start states favoured the `random` model, and the draft's guard covered only the sequences. Contact windows make contact pairs frequent enough for the primary metric.
4. **Stage 4 validator, pair coverage.** The draft's "90% of pairs above the 5th-percentile floor" holds by construction. It is replaced by "at least 25% of start states have a contact pair".
5. **Stage 4 validator, shuffled actions.** The draft required a lower score with shuffled actions, which was ambiguous between "every model" and "any model". It is now "at least one model, with a bootstrap interval above 0", reported for all models. The reason is given under Validators.
6. **Replay-control matching** minimises over bottle permutations, because the oracle treats the bottles interchangeably.
7. **Practical joint range** for the random-coverage check, because the URDF limits are ±10 rad.
8. **Secondary measures added:** direction agreement on contact pairs, |log R|, and the caveat on `agent_noise`.

**2026-12-03 (after Stage 1, before any Stage 2 training data).** The practical joint range used for the random walks and the Stage 2 coverage check is now computed after wrapping arm angles into (−π, π], as the 0.5th to 99.5th percentile of the explore-scene oracle commands, widened by 25% per side, instead of their raw min/max. Random walks shift each arm joint's range by whole turns to the branch of their starting angle. The motion planner wrapped two left-arm joints by 2π in one explore scene (seed 5: 6.44 and −6.27 rad, against at most ±2.8 rad in every other scene), so min/max gave spans of about 10 rad and a random walk sized to them would have flailed. No data had been generated from the old range.
