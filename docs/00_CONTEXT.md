# BranchRank: project context

Working name: BranchRank. Last updated 2026-12-02.

Read this file first. It says what the project claims, why, and which decisions are already made. The other files:

- `01_EFE_REFERENCE.md`: verified facts, commands and interfaces for the benchmark.
- `02_PILOT_SPEC.md`: what to build now (weeks 1 to 4).
- `03_PREREGISTRATION.md`: decision rules and validators. Commit before collecting data.

## One-paragraph summary

A coding agent (Claude Code) needs a world model for one thing: to pick the best of its own candidate actions before it executes any of them. So exploration should collect the data that fixes the model's *ranking* of candidates, not the data that lowers its prediction error everywhere. BranchRank tests that claim on Embodied First Exam (EFE) tasks. The method, branch-and-rank exploration, runs several candidates from one identical simulator state and spends its simulator budget on the candidate sets whose ordering the world model is least sure of.

## Terms

- **World model:** a learned model that predicts the next observation from past observations and an action.
- **EFE (Embodied First Exam):** a benchmark of 1,156 robot tasks in 35 suites where a coding agent controls a simulated robot. arXiv 2611.12177.
- **Privileged setting:** the agent has the full simulator: object state, planning primitives, unlimited resets.
- **Standard setting:** the agent sees only cameras and joint readings, sends action chunks, and gets no resets.
- **Action chunk:** a short sequence of low-level robot commands sent in one call.
- **Candidate:** one action chunk Claude proposes as the next move.
- **Branch set:** K candidates (K around 8) all executed from the same restored simulator state.
- **Ensemble:** M copies of the world model (M of 3 to 5) trained from different random seeds. Where they disagree, the model is unsure.
- **Rank disagreement:** how often two ensemble members order a pair of candidates differently.
- **Action influence:** how much the model's prediction depends on the commanded action.
- **Model step:** 25 physics steps, 0.1 s.

## Why this target

On EFE, the best agent solves 77% of tasks in Privileged and 30% in Standard (on the 391 tasks that have both). A world model that ranks candidates correctly is a learned stand-in for the resets that Standard takes away.

## The gap in prior work

Every existing explorer optimizes a property of the world model, not the decision the model is used for.

| Work | What it does | What it does not do |
| --- | --- | --- |
| PROWL (arXiv 2605.18803) | RL adversary finds high-error trajectories of a diffusion world model and fine-tunes on them | RL policy, not a coding agent; targets prediction error |
| World Action Verifier | World model flags its own errors and explores toward them | No LLM explorer; no downstream agent |
| AIM (arXiv 2610.27387) | Shows near-expert data caps action influence; active collection fixes it | Collector is not a coding agent; no ranking target |
| PlayWorld (arXiv 2603.09030), IVE | VLM-guided play collects world-model training data | Play is not aimed at model errors or decisions |
| World Models Need Not Be Right to Rank Policies Right (arXiv 2611.01139) | Proves ranking error between two policies is a difference of model errors, so shared errors cancel | No exploration; state-based tasks; robots and latent models untested |
| Software World Models (arXiv 2610.04940) | "Decision-aware" acquisition: uncertainty times reachability disagreement times novelty; branch sets from one restored state | Software systems only; signal is not ranking flips; gain over random fades at larger budgets |
| EMPIRIC (arXiv 2609.35047), World Models as Unit Tests, SimEX (arXiv 2609.38982), ACE-CaP-0 (arXiv 2611.16872) | Coding agent writes or corrects a code simulator and screens candidates in it | Hand-built simulators, not learned models; no ranking-targeted exploration |
| MARGIN (arXiv 2611.32093) | Screens programs by running them in the real simulator | No learned model |
| Agentic World Action Models (arXiv 2610.30136) | Joint code, video and action policy | Ranks nothing |
| When the World Is the Test Suite (arXiv 2611.22291) | Survey of coding agents for robots | Not a method; no overlap |

Novelty check last run 2026-12-01. No paper found that explores to fix the ranking of a neural world model for a coding agent on physical tasks.

Two side benefits of the design:

- **It may fix the expert-data problem.** Coding-agent data is near-expert, which AIM says caps action influence. Running different candidates from one identical state gives data where only the actions differ. This is a hypothesis (H0 tests the premise), not a finding.
- **The audit comes free.** Each pair the model misorders is a concrete, replayable failure.

## Hypotheses

- **H0 (pilot):** world models trained on unmodified coding-agent trajectories show lower action influence than models trained on random data at the same step count.
- **H1 (main):** at a matched simulator-step budget, branch-and-rank gives higher top-1 selection accuracy and higher test success than error-, uncertainty- and influence-targeted baselines.
- **H2 (check):** test success tracks ranking accuracy more closely than it tracks prediction error.
- **H3 (check):** asked in advance which candidate pairs the model will misorder, Claude does better than chance but worse than ensemble disagreement.

## Method (full version, weeks 5 onward)

1. **Seed.** Train the ensemble on a small set of oracle trajectories plus random actions, from exploration scenes only.
2. **Propose.** At a state sampled along an exploration episode, Claude writes K candidate chunks that differ in strategy, not only in parameters.
3. **Imagine.** Each ensemble member rolls out every candidate and scores the outcome with a small progress predictor trained on the simulator's task-progress and pass or fail labels.
4. **Select.** Compute rank disagreement for each branch set, weighted toward pairs near the top. Execute the highest-scoring branch sets in the simulator.
5. **Retrain.** Add the executed branch sets with their true outcomes and retrain. Log every misordered pair as an audit entry.
6. **Test.** On test scenes, through the Standard interface, Claude proposes K chunks at each step, the frozen model ranks them, and only the top one is sent.

Additions: abstention (if the ensemble still disagrees on the top pick at test time, fall back to the agent's own first choice) and foresight (Claude predicts which pairs will be misordered, which tests H3).

## Design decisions already made (2026-12-01)

1. **Split by scene, not by task.** Every EFE task has one frozen initial scene shared by its Privileged and Standard tests, so exploring a task and testing the same scene would let the agent replay a known answer. For each task: 40 exploration scenes, 5 validation scenes, 10 test scenes, plus the official scene as an 11th test scene that is never explored.
2. **Why not split by task.** A model trained on four tasks would likely fail on a fifth for reasons unrelated to how its data was collected. Task-level transfer is a stretch test only.
3. **Three leak controls.** (a) Replay the best exploration trajectory open-loop on test scenes. (b) Agent with no model and no exploration. (c) Agent with its exploration programs and notes but no world model. The task must make (a) fail (at most 2 of 11 test scenes).
4. **Candidates are action chunks.** About 61% of sampled Standard attempts already send one chunk at a time.
5. **The latent model runs inside the test container, trained offline beforehand.** Attempts last 30 minutes to four hours with almost no network. The video model is offline analysis only.
6. **Agent-written simulator baseline** (SimEX style) is part of H1.
7. **Two disclosures in any write-up:** the scene variants leave the official EFE protocol, and the official-scene number comes from an agent that explored neighboring scenes with privileged access.

## Environments (full study)

One task per domain. Start with RoboTwin; add the others only after the week 6 go or no-go.

| # | Domain | EFE suite | Simulator |
| --- | --- | --- | --- |
| 1 | Rigid tabletop, two arms (anchor) | RoboTwin 2.0 | SAPIEN |
| 2 | Dexterous contact | DexHandExam | MuJoCo |
| 3 | Deformable | RoboARC | MuJoCo |
| 4 | Dynamic objects | RoboDynamicExam | ManiSkill |
| 5 | Whole-body humanoid | HumanoidBench | MuJoCo |
| 6 | Hidden dynamics | RoboEngineer | MuJoCo plus learned dynamics |

Only RoboTwin's scene-variant mechanism has been verified. The other suites still need checking.

## Timeline

1. Week 1 (gate): EFE running; scene variants generated and verified; replay control passes.
2. Week 2: datasets collected.
3. Weeks 3 to 4: pilot (H0) on RoboTwin.
4. Weeks 5 to 6: branch-and-rank on RoboTwin against random branch sets, highest error, and the leak controls. Go or no-go on H1.
5. Weeks 7 to 10: more domains, remaining baselines, H2 and H3.
6. Weeks 11 to 12: video model offline on two domains; write-up.

## Known risks

- **The scorer is the bottleneck.** Ranking needs a progress predictor on top of the world model. Test it alone on simulator rollouts before blaming the dynamics.
- **Structure does all the work.** Randomly chosen branch sets may match selected ones. Still a result, but a different paper.
- **Fading gains.** In the software precedent the edge over random shrank as budget grew. Report several budgets.
- **Novelty is one acquisition rule.** The paper needs H2 to hold to be more than that.
- **Cost.** Budget Claude tokens per domain before launching batches.

## Links

- Proposal doc: https://claude.ai/artifact/BCm44jpzLDhnU4jQ9Abqvi
- Pilot spec doc: https://claude.ai/artifact/VVxd9NG79rxExnAEkF4TyA
- EFE code: https://github.com/mll-lab-nu/embodied-first-exam
- EFE paper: https://arxiv.org/abs/2611.12177
- EFE agent runs: https://huggingface.co/datasets/MLL-Lab/embodied-exam-runs
