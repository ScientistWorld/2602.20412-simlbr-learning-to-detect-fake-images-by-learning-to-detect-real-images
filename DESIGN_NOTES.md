# Train/Test Evaluation Design Notes

## Checks Performed

- Confirmed `scripts/evaluate_train.sh` calls `eval.train.evaluate` and writes `scoring/scores_train.json`.
- Confirmed `scripts/evaluate_test.sh` calls `eval.test.evaluate`, writes `scoring/scores_test.json`, and can restrict test scoring to the method artifacts recorded in `scores_train.json`.
- Checked for hardcoded method defaults; both split scripts enumerate artifacts or accept explicit `NAME=PATH` entries.
- Checked for direct train/test cross-imports; the train and test modules duplicate split logic and do not import from each other.
- Checked `scoring/reference.json` for paper-agreement metrics; none of the active metrics are paper-value deviation metrics.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs exist.
- Ran `bash -n` on both split scripts and parsed `scoring/reference.json` as JSON.

## Changes Made

- Added `balanced_accuracy` and `recall_gap` to per-slice binary metrics for both checkpoint and prediction-artifact scoring paths.
- Added aggregate `mean_balanced_accuracy`, `mean_real_recall`, `mean_fake_recall`, and `mean_recall_gap` for generator-based experiments.
- Updated `scoring/reference.json` so every metric has `higher_is_better`, `coefficient`, and `description`.
- Reweighted generator-spread metrics to make worst-case and balanced performance more prominent, reducing the payoff for a method that overfits one generator or one class.
- Added `real_recall` and recall-gap penalties for hard-set and ablation-style scoring so an all-fake or over-triggered detector cannot look strong from fake recall alone.
- Made the existing `ablation_lbr` reference experiment reachable through the split evaluators via `--experiment ablation`, using the same Chameleon hard-set artifact interface.
- Removed generated `eval/**/__pycache__` directories from the workspace.

## Runtime Concerns for Next Iteration

- I did not run evaluators or experiments in this design pass. The next runner should confirm the new score keys appear in both `scores_train.json` and `scores_test.json` for checkpoint and prediction-artifact inputs.
- The split remains a deterministic 50/50 per-class partition within each generator. This is good for calibrated train/test difficulty, but a future fully visible train slice may still reveal enough partition structure if sample order is meaningful in prediction artifacts; methods should ideally emit stable sample identifiers in a later hardening pass.
- `scoring/TARGETS.md` and `scoring/EXPERIMENTS.md` still describe the older, narrower metric set because they were outside this iteration's allowed edit scope. The next documentation pass should mention balanced accuracy and recall-gap constraints.
- `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` default the feature path to GenImage; callers evaluating `aigc`, `chameleon`, or `ablation` must pass the matching feature directory explicitly.
