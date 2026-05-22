# Verification Report

## Initial Assessment

The workspace started at milestone `core_claim`. The claim remains justified:
the active GenImage score is produced from real method and ablation artifacts,
the evaluator reads those artifacts rather than paper values, and the reproduced
method improves the no-LBR ablation on the main benefit metric and most
constraint metrics in the reduced core setting.

## Issues Found

- Minor: `scripts/baseline.sh` contained an unused AIGC branch that referenced
  data not downloaded by this gym, and it called the evaluator module directly
  instead of the reusable `scripts/evaluate.sh` interface.
- Minor: generated job logs, trajectory logs, and CUDA cache files were tracked
  in git even though they are ignored generated artifacts.
- Minor: `validate.py --compare` warns about deterministic RNG slicing in
  `eval/train/` and `eval/test/`. Manual inspection confirms these evaluators
  slice existing features, prediction files, or checkpoints and do not import
  from `method/` or rerun the paper algorithm.

## Fixes Applied

- Simplified `scripts/baseline.sh` to cover the active GenImage target only and
  route scoring through `scripts/evaluate.sh`.
- Removed tracked generated `jobs/`, `trajectory/`, and `.nv/ComputeCache`
  artifacts from the repository.
- Verified representative URLs in `scripts/download.sh`: DINOv3 ONNX files,
  the GenImage Hugging Face API, SD v1.4/Midjourney/BigGAN GenImage archives,
  and the Imagenette fallback archive all resolve successfully.
- Re-ran lightweight checks: `python3 validate.py --compare`,
  `bash -n scripts/*.sh`, and Python bytecode compilation for tracked method,
  baseline, eval, and data Python files.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can use
the reproduced method, checkpoints, and scores; from-scratch agents can use the
method-agnostic problem statement, evaluator contract, and data download path
without relying on the paper implementation. The main limitation is scale:
`scoring/scores.json` currently covers only the reduced GenImage core setting.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: reduced-scale GenImage subset only
