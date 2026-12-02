# BranchRank pilot: pre-registration

Commit this file before Stage 2 produces any data. Do not change it afterwards. If a change is unavoidable, add a dated note at the bottom saying what changed and why, and keep the original text.

## Hypothesis H0

World models trained on unmodified coding-agent trajectories show lower action influence than models trained on random data at the same step count.

## Primary metric

Object-grounded action-following ratio, defined in `02_PILOT_SPEC.md`, Stage 4.

## Decision rule

1. For each start state in the evaluation set, compute each model's object-grounded ratio (median over that state's pairs).
2. Average over the 3 seeds of each dataset.
3. Take the per-state difference, `random` minus `agent`.
4. Bootstrap the 200 start states 10,000 times for a 95% interval on the mean difference.

| Outcome | Condition | What it means for the main experiment |
| --- | --- | --- |
| H0 supported | Interval entirely above 0 | Default agent data is a poor source. Branch sets or perturbation are needed. |
| H0 refuted | Interval entirely below 0 | Agent data is already fine. Drop the expert-data argument; keep the ranking claim. |
| Inconclusive | Interval contains 0 | Report it as such. Do not add seeds or states after seeing the result. |

## Secondary test

Same procedure on `agent_noise` minus `agent`. If its interval is above 0, perturbation helps and stays in the method.

## Known bias and its guard

Two of the four evaluation sequences per state are random walks. The `random` model has seen that kind of action and the `agent` model has not. So also run the decision rule on noisy-continuation pairs only. If H0 is supported on all pairs but not on continuation pairs, the verdict is inconclusive.

## Fixed in advance

- Evaluation set: 200 start states from the 5 validation scenes, 4 sequences each, horizon 10 model steps.
- Seeds per dataset: 3.
- Budget B: total model steps of the `agent` dataset, capped at 100,000.
- Replay-control gate: at most 2 of 11 test scenes.
- Test scenes are not used anywhere in the pilot except the replay control.

## Validators

Each is a function in `wmx/validate.py` that reads outputs and raises on failure. They check content, not just that files exist.

| Stage | Checks |
| --- | --- |
| 0 | Oracle replay succeeds. Two replays share a hash. The rendered frame has pixel variance above a floor. |
| 1 | 56 scene folders. Every `verify.json` shows two successful replays. Split sizes are 40, 5, 10, 1. No seed appears in two splits. Replay control succeeds on at most 2 of 11. |
| 2 | The four datasets have equal total model steps. Every episode's scene seed is in `explore` (extra seeds allowed for `oracle` only, never a `val` or `test` seed). Replaying `rows` from the scene reproduces the stored final `obj_state` on a 5% sample. In `random`, joint targets cover at least half of each joint's range. The 14-column round trip reproduces the success verdict on at least 9 of 10 oracle episodes. |
| 3 | All 12 runs took the same number of gradient steps. Every validation loss curve ends below its starting value. One-step prediction beats a copy-last-frame baseline on validation data. |
| 4 | 800 branches exist. For at least 90% of pairs the true outcomes differ (denominator above the floor). A model fed shuffled actions scores lower on direction agreement than the same model fed true actions. |

The shuffled-action check in Stage 4 proves the metric measures what it claims. If shuffling actions does not lower the score for any model, the metric or the models are broken. Stop before interpreting anything.

## What will be reported regardless of outcome

- The full metrics table: every metric, every dataset, all pairs and continuation pairs.
- The replay-control result and the object-placement spread.
- Token cost and wall time of the agent runs.
- Every deviation from this file.

## Change log

(empty)
