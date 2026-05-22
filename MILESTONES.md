# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-22 01:00] - core_claim
- Implemented SimLBR's DINOv3 latent feature pipeline, sampled-label Latent Blending Regularization objective, and MLP detector.
- Ran the bounded GenImage core experiment using SD v1.4 training fakes and shifted Midjourney/BigGAN test fakes.
- Reproduced the paper's central effect at reduced scale: SimLBR beat the no-LBR ablation on mean accuracy, reliability, and worst-case estimate.

### [2026-05-22 01:04] - method_runs
- Continued audit reset the milestone to `method_runs`.
- Found that the previous `core_claim` scores used a feature preprocessing path that resized non-square images incorrectly.
- Fixed preprocessing, patch-token pooling, and generic prediction-artifact evaluation; submitting a corrected run to re-establish `core_claim`.

### [2026-05-22 01:28] - method_runs
- Corrected 512-sample GenImage run completed feature extraction, SimLBR training, no-LBR training, and evaluation.
- SimLBR improved mean accuracy (86.17 vs 83.79), worst-case estimate (65.43 vs 64.45), reliability (2.46 vs 2.32), and shifted BigGAN/Midjourney fake recall over no-LBR.
- Job failed only because `scores.json` included the diagnostic `n_generators` field not declared in `reference.json`; fixed evaluator and submitting a validation-only job before restoring `core_claim`.

### [2026-05-22 01:34] - core_claim
- Validation job `2533803b-441` re-scored the completed 512-sample checkpoints in the container and passed `python3 validate.py --compare`.
- Final corrected GenImage scores: SimLBR mean accuracy 86.17%, WCE 65.43%, reliability 2.46; no-LBR mean accuracy 83.79%, WCE 64.45%, reliability 2.32.
- Restored `core_claim`: the paper's sampled-label Latent Blending Regularization improves cross-generator robustness over the no-LBR ablation in the bounded GenImage reproduction.
