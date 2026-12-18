# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-12-18] - core_claim (hardening, iteration 11)
- Rebuilt the gym so the hidden test is held out: GenImage val images only, 4 unseen generators + held-out SD v1.4, ImageNet-val photos, fakes over all 1000 classes; test data only in `eval/test/`
- TorchScript detector contract, evaluator-owned features/labels/decision rule (paper's probability 0.5), per-image check, failed runs get worst values
- Reference = paper recipe on a fixed 16k SD v1.4 training pool, full DINOv3 embedding. Hidden test, 5 seeds vs 3: std 11.66 vs 20.04, wce 62.33 vs 56.66, reliability 2.59 vs 1.47, mean 80.22 vs 79.42 against the no-LBR ablation (paper direction, beyond seed noise)
- See `HARDENING.md` for variants, shortcuts (before/after) and headroom

### [2026-05-22 02:19] - core_claim
- Completed final quality verification while preserving the existing `core_claim` milestone
- Verified method/problem separation, scoring semantics, train/test scorer wiring, and representative download URLs
- Cleaned tracked generated logs/caches and tightened the packaged baseline script to use the reusable evaluator

### [2026-05-22 02:14] - core_claim
- Preserved the existing reduced-scale `core_claim` result
- Fixed optional packaging issues found by subagent review: stale feature helper, baseline CLI dropout flag, and explicit download scopes for GenImage expansion modes
- Re-ran lightweight syntax checks and `python3 validate.py --compare`; scores are unchanged

### [2026-05-22 02:08] - core_claim
- Completed final verification while preserving the existing `core_claim` milestone
- Removed method-specific details from method-agnostic gym documentation
- Verified download URLs, reusable evaluation scripts, validation, and shell/Python syntax checks

### [2026-05-22 02:03] - core_claim
- Preserved the existing reduced-scale `core_claim` result
- Added evaluator output for all constraint metrics listed in `reference.json`
- Added `genimage_plus`/`genimage_full` script support for expanding along the paper's generator axis

### [2026-05-22 01:30] - core_claim
- Verified the corrected bounded GenImage reproduction with `python3 validate.py --compare`
- SimLBR runs the paper's DINOv3 latent blending objective end-to-end and beats the no-LBR ablation on mean accuracy, reliability, and worst-case estimate
- Reproduction is reduced scale: SD v1.4 training source with SD v1.4, Midjourney, and BigGAN evaluation at 512 real/fake samples per generator

### [2026-05-22 01:27] - method_runs
- Completed container validation/rescore after fixing ONNX preprocessing and evaluator schema issues
- Method artifacts and evaluation artifacts are present in `checkpoints/` and `scoring/scores.json`

## Stop Justification
- Completed at milestone `core_claim`.
