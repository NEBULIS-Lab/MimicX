# Numerical Evidence and Evaluation

This website's `assets/results/` stores the current numerical evidence snapshot. These are
previously completed research experiments, not new measurements from the
source-release CPU tests. Positive, neutral and negative rows are retained.

## Matched-Budget Motion Study

[The 12-motion study](motion-study/four_methods.md) holds the reference,
warmstart, 3,000 PPO continuation updates and six checkpoint-selection slots
fixed across BeyondMimic (MjLab), Static Search and MimicX. Two training seeds
and three held-out evaluations per seed and initialization condition give
144 evaluations per trained method. Released SONIC runs on the same motion
references, with three evaluations per initialization condition and no
task-specific training, for 72 evaluations. See the
[training and evaluation protocol](../../CONFIRMATION.md).

### Broad Jump Selection Trace

In the seed-101 selection trace, the parent executed 39--40 of 336 steps
across repeated trials. The first stage focused practice around the failure
and adjusted core-position and velocity tracking. The 500-update checkpoint
completed all 336 steps in each selection repeat and became the second-stage
parent. The retained checkpoint after 1,000 second-stage updates improved
tracking while preserving the full jump. This trace describes checkpoint
selection; the held-out Broad Jump results are in the
[task-level results](motion-study/all_tasks.csv).

## Four-Video Component Study

Four tasks (Tennis Swing, Football Juggling, Dance Sequence, Kung Fu Sequence),
four methods, three continuation seeds and three evaluation seeds give 48
task/method/continuation-seed trials and 144 final evaluation rollouts.
Continuation seeds share a task-specific warmstart. Protected policies in
Dance and Kung Fu retain that warmstart rather than representing three
independently trained final networks.

| Internal data ID | Public method name | Intervention |
|---|---|---|
| `m0_open_loop` | Fixed Reference | Fixed-reference continuation |
| `m1_policy_window` | Failure Curriculum | Failure-window sampling |
| `m2_task_hierarchy` | Task-Aware Refinement | Task-aware objective and curriculum |
| `m3_full_mimicx` | MimicX | Candidate search with repeated execution verification |

Do not use the internal IDs as paper or figure labels. The original IDs remain
in CSVs to preserve traceability to the experiment records.

| Task | Fixed Reference first-failure horizon | MimicX first-failure horizon |
|---|---:|---:|
| Tennis Swing | 322.0 | 801.0 (full budget completed) |
| Football Juggling | 53.7 | 427.3 |
| Dance Sequence | 193.3 | 341.3 |

Tennis strict success improves from 11.1% to 100%; aligned worst-body temporal
mean error decreases from approximately 0.241 m to 0.157 m. Football's horizon
improves substantially but its strict full-budget success remains 0% in this
cohort. Component methods can outperform the protected output on particular
tasks; all four method rows are published in the CSV, not only the selected
examples above.

Each control runs one 250-update continuation; MimicX evaluates three
250-update candidates from the same warmstart. All methods use the original
Tennis and Football references. MimicX uses repaired Dance and Kung Fu
references, including for incumbent evaluation; other methods use the
originals. The reported errors use the evaluation reference for each method.
The four-video results are separate from both the matched-budget motion
study and later selected rollout videos on the site.

## Metric Definitions

- Strict success: no strict termination throughout the fixed rollout budget.
- First-failure horizon: earliest failure across the repeated rollouts; no
  failure is encoded as `H + 1`, not an extra executed step.
- Body error: aligned positional maximum across tracked bodies at each step,
  then temporal/repeat aggregation. It is not mean per-joint position error.
- Anchor error: world-coordinate torso-anchor positional error.
- EE height: active termination-test end effectors, the two ankles for the
  main strict task. It is not a generic hand-accuracy metric.
- Reward: dimensionless; objective changes mean it is not the primary
  cross-method acceptance criterion.
- `reward_std` in the exported method summary is the original population SD;
  manuscript sample-SD tables must recompute `ddof=1` from the 48 trial rows.

## Verification and Broader Evidence

`accept_protect_decisions.csv` contains all twelve decisions: six accepted,
six protected. `reward_higher_regression_rejection.csv` preserves a separate
historical Kung Fu example of rejecting higher-reward execution regressions.
The four additional-video rows and fourteen motion-input rows extend task
coverage. Motion datasets test reference-to-policy behavior, not monocular
video reconstruction. See the cohort labels in the files.

## Direct Policy Comparison

`direct_policy_comparison.csv` reports an earlier same-reference comparison,
distinct from the displayed rollout videos and the 12-motion study.
42 eligible recordings use a common reference within each task. Six recordings
with a different reference are not pooled into these comparisons. The Tennis
panel uses the same 518-frame reference at 50 Hz for all four methods, without
resets. Trained trackers use three continuation seeds; released SONIC uses
three executions. BeyondMimic is evaluated through its MjLab implementation,
with 250 continuation iterations from the task warmstart; MimicX uses the
frozen verified output. The direct comparison measures execution quality,
with the shared reference and evaluation clock; it does not match training
budgets.

Body error here is mean root-local FK distance over 14 common tracked bodies.
It is distinct from the core worst-body tracking metric. Graphs show means
and sample standard deviations (ddof=1), plus the individual observations.
The older released-policy adapter aggregate remains in
`archive/sonic_comparison.csv` for historical traceability.

## Collision Scenes

`collision_scene_results.csv` contains all five paper tasks. Each uses a shared
3,000-iteration warmstart followed by matched 3,000-iteration fixed or refined
continuation, one training seed and three evaluation seeds. Completion is
9/15 for Fixed Reference and 12/15 for MimicX. Forest Traversal improves
from 0/3 to 3/3 complete 404-step runs. Body/root p95 reductions use the
common pre-failure prefix for each pair, then average over evaluation seeds.
The site's Parkour video is a separate MimicX + MPC demonstration, not a
completion in this cohort. Stair Descent is also a separate demonstration.

## Website Figures

The larger website plots have separate dark and light palettes, editable SVG
text and captions outside the image. Source CSVs, denominators and metric
definitions are unchanged. Learning curves include all 3,000 recorded values
without smoothing: four methods, three seeds and 250 continuation iterations.
Thin lines are seed traces; thick lines are means. A logarithmic error axis
keeps both initialization and later tracking behavior visible.

## HLoop

| Executor | Median seconds | Speed relative to sequential |
|---|---:|---:|
| Sequential | 241.221 | 1.000x |
| Bulk-synchronous | 122.258 | 1.973x |
| MimicX-HLoop | 124.017 | 1.945x |

Five repeats per executor used the same fixed-policy workload (eight rollouts,
eight diagnoses and one report selector), with zero PPO updates. Recorded
report selections agree. This timing evidence measures execution efficiency;
it does not imply improved policy quality or faster convergence per PPO step.
