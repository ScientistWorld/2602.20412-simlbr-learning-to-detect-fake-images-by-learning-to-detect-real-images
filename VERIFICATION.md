# Verification Report

## Initial Assessment

The workspace started at milestone `core_claim`. The claimed milestone was
justified: the reduced GenImage experiment has real method and ablation
checkpoints, `scoring/scores.json` comes from running those artifacts, and the
paper method improves mean accuracy, reliability, worst-case accuracy, and
fake-image recall over the ablated comparator on the active scored setting.

## Issues Found

- Critical: method-agnostic documentation leaked implementation details in
  `briefing/evaluation.md` and `scoring/EXPERIMENTS.md`.
- Minor: `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and
  `scoring/DIRECTION.md` were more method-specific than future from-scratch
  agents need.
- Minor: `scripts/reproduce.sh` delegated to `scripts/run.sh`, which currently
  performs a smoke test rather than the end-to-end reproduction path.
- Minor: `validate.py --compare` reports warnings for the train/test split
  evaluators because they use deterministic RNG slicing. Manual inspection
  confirmed they slice existing method artifacts or prediction files rather
  than regenerating the method.

## Fixes Applied

- Rewrote `briefing/evaluation.md` and `scoring/EXPERIMENTS.md` to describe
  the task, metrics, artifact contract, and active experiment without exposing
  architecture, algorithm, loss, or training recipe details.
- Refined `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and
  `scoring/DIRECTION.md` to keep the allowed research direction and constraints
  high-level.
- Updated `scripts/reproduce.sh` so it runs `scripts/method.sh` for the selected
  scope and then validates scores with `python3 validate.py --compare`.
- Verified representative download URLs from `scripts/download.sh` with HTTP
  200 responses, including the model files, GenImage API, selected GenImage
  archive paths, and Imagenette fallback archive.
- Ran `python3 validate.py --compare`, `bash -n scripts/*.sh`, and
  `python3 -m py_compile eval/evaluate.py eval/train/evaluate.py
  eval/test/evaluate.py`.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can use
the reproduced method, checkpoints, and scores; from-scratch agents can use the
method-agnostic problem, data, and evaluator contract without needing the paper
implementation. The main limitation is scale: only the reduced GenImage core
setting is currently active in `scoring/scores.json`.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: reduced-scale GenImage subset only
