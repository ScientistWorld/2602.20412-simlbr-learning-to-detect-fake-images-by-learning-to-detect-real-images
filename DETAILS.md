> **Note (iteration 11):** this file is the historical log of earlier iterations. The pipeline it describes (prediction-file evaluator, 512-image pools, `method/train.py`) was replaced in the hardening pass; see `HARDENING.md` and `briefing/evaluation.md` for the current gym.

# Overview

- **Paper ID:** 2602.20412
- **Title:** SimLBR: Learning to Detect Fake Images by Learning to Detect Real Images
- **Domain:** Computer Vision / AI-Generated Image Detection
- **TL;DR:** SimLBR uses Latent Blending Regularization in the DINOv3 feature space to train a fake image detector that learns a tight boundary around real images, achieving superior cross-generator generalization compared to prior methods.

## Short Summary

This paper addresses the critical problem that fake image detectors overfit to training-generator artifacts and fail on unseen generative models. The key insight is to learn a tight decision boundary around the real image distribution (treating fake as a sink class) rather than around the training fakes. SimLBR achieves this by blending real and fake image features in DINOv3's latent space — real images assigned a fake label are mixed with fake image features using controlled interpolation (α ~ Uniform(0.5, 0.8)), and the model learns to classify any image outside the real distribution as fake. This approach is simple (2-layer MLP), efficient (3 minutes training), and significantly outperforms prior state-of-the-art methods on cross-generator generalization benchmarks.

## Key Results

- **Chameleon benchmark**: +24.85% accuracy and +69.62% fake recall vs prior SOTA (trained on ProGAN)
- **GenImage benchmark**: 94.54% mean accuracy (vs 86.88% AIDE), reliability score 11.91 (vs 2.99 AIDE)
- **AIGC benchmark**: 88.40% mean accuracy with lowest std (6.23) and highest reliability (6.16) among all methods
- **Ablation**: Without LBR, fake recall on Chameleon drops from 75.80% to 7.24%

## Implementation Status

- Pipeline built and ready for GPU job submission
- ONNX DINOv3-ViT-Base model downloaded (onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX)
- ImageNet val set (~50K images) available locally for real image features
- GenImage dataset accessible via jzousz/GenImage on HuggingFace
- All scripts updated for new pipeline (venv, ONNX model, selective GenImage download)
- Container definition configured for venv + onnxruntime-gpu

---

# Problem: Cross-Generator AI-Generated Image Detection

## Research Question

How can we build a fake image detector that generalizes across diverse generative models (GANs, diffusion models, autoregressive models) that were NOT seen during training?

## Why It Matters

Modern AI systems can generate photorealistic images indistinguishable from real photographs. This threatens information integrity, media authenticity, and public trust. While training a detector that works on one specific generator is easy, real-world deployment requires detectors that handle unknown future generators. Current state-of-the-art detectors overfit to training-generator artifacts and fail catastrophically on novel generators.

## Success Criteria

A successful solution must:
1. **Generalize**: Maintain high accuracy on unseen generative models (not just the training generator)
2. **Be consistent**: Perform stably across diverse generators, not just well on some and poorly on others
3. **Be robust**: Handle hard-to-detect AI-generated images that pass basic visual inspection
4. **Be efficient**: Train and inference should be computationally practical

## Evaluation Protocol

Detectors are evaluated on three benchmarks:
- **GenImage**: Train on Stable Diffusion v1.4, test on 7 unseen generators
- **AIGC**: Train on ProGAN, test on 15 unseen generators
- **Chameleon**: Curated hard samples that passed human Turing Tests

## Metrics

- **Mean Accuracy**: Average accuracy across all test generators
- **Standard Deviation**: Variance in accuracy across generators (lower = more consistent)
- **Reliability Score**: (mean_acc - 50) / std — balances accuracy with stability
- **Worst-Case Accuracy**: Minimum accuracy across all generators (robustness guarantee)
- **Fake Recall**: Ability to correctly identify fake images (critical for safety)

---

# SimLBR: Latent Blending Regularization for Fake Image Detection

## Key Contribution

SimLBR introduces Latent Blending Regularization (LBR): a technique that forces a fake image detector to learn a tight decision boundary around the real image distribution, rather than around the training fake images. The fake category becomes a "sink class" — anything outside the real-image boundary is fake, regardless of its generative source.

## Approach

### Core Insight
Most fake image detectors learn to identify artifacts specific to the training generator. When evaluated on unseen generators (with different artifacts), these detectors fail because they use the real category as a sink class — all unknown samples get classified as real.

SimLBR inverts this: learn a tight boundary around real images, treat fake as the sink class. Real images are relatively stable over time; fake image distributions change rapidly with new generators. Modeling the real distribution is the principled approach.

### Latent Blending Regularization (LBR)

1. **Feature Extraction**: Extract features using a pretrained DINOv3 model for all images
2. **Latent Blending**: When a real image is assigned a "fake" label during training, blend its features with a fake image's features in the latent space:
   ```
   L_blended = α * L_real + (1 - α) * L_fake
   ```
   where α ~ Uniform(0.5, 0.8)
3. **Training**: Train an MLP classifier on the (blended) features using BCE loss
4. **Inference**: Classify based on whether the image's features lie inside or outside the learned real-image boundary

### Why Latent Space?
Blending in DINOv3's latent space (rather than pixel space) ensures:
- Semantic blending: high-level features mix, not low-level artifacts
- Fine-grained control over the amount of fake information injected
- Virtually unlimited synthetic training samples
- The detector learns meaningful semantic distinctions, not artifact patterns

### Architecture
- **Feature Extractor**: DINOv3 (frozen pretrained weights)
- **Classifier**: 2-layer MLP with ReLU, trained from scratch
- **Training**: BCE loss, Adam optimizer (lr=1e-4, weight_decay=1e-2), batch_size=500, up to 10 epochs

## Main Claims

1. **Primary**: SimLBR achieves +24.85% accuracy and +69.62% recall on the Chameleon benchmark vs prior SOTA
2. **Primary**: SimLBR achieves 94.54% mean accuracy on GenImage (vs 86.88% AIDE) with highest reliability (11.91 vs 2.99)
3. **Secondary**: SimLBR achieves 88.40% mean accuracy on AIGC with lowest standard deviation and highest reliability
4. **Secondary**: SimLBR is orders of magnitude faster than prior SOTA (3 minutes vs 2 hours of GPU training)
5. **Ablation**: LBR significantly improves performance — without LBR, fake recall on Chameleon drops from 75.80% to 7.24%

---

# Evaluation Protocol

## Task

Classify each image as real or AI-generated. The key requirement is
cross-generator generalization: a detector trained with one fake-image source
should remain accurate on images from generator sources that were not used for
training.

## Data Protocol

- Training data contains real ImageNet-style photographs and fake images from a
  single source generator.
- The current scored reproduction evaluates the GenImage setting with SD v1.4
  as the training source and SD v1.4, Midjourney, and BigGAN as evaluation
  sources.
- The paper also reports broader GenImage, AIGC, and Chameleon evaluations.
  Those results remain in `scoring/reference.json` for context, but only
  experiments present in `scoring/scores.json` are active gym scores.

## Artifact Contract

Evaluation reads method outputs and never imports `method/`. A method can be
scored by providing either:

- a checkpoint supported by the reference evaluator, or
- prediction artifacts in NPZ, JSON, JSONL, or CSV format.

Prediction artifacts must provide labels and predicted labels or scores. Labels
use `0` for real images and `1` for fake images.

## Metrics

- `mean_accuracy`: average binary classification accuracy across evaluated
  generator sources. Higher is better.
- `std`: standard deviation of per-source accuracy. Lower is better because it
  indicates more stable behavior under generator shift.
- `reliability`: stability-adjusted accuracy, computed as
  `(mean_accuracy - 50) / std`. Higher is better.
- `wce`: worst-case per-source accuracy. Higher is better.
- `balanced_accuracy`: average of real-image recall and fake-image recall.
  Higher is better.
- `real_recall` and `fake_recall`: class-specific recalls. Higher is better.
- `recall_gap`: absolute difference between real and fake recall. Lower is
  better.

The reduced GenImage score file also records per-generator details so future
agents can see whether improvements come from broad gains or from a single
source.

## Running Evaluation

```bash
bash scripts/evaluate.sh genimage data/downloads/genimage/features \
  method_name=path/to/checkpoint_or_predictions
```

`scripts/evaluate.sh` writes `scoring/scores.json`. If no artifact is supplied,
it evaluates the reproduced reference checkpoint.

---

# Reproduction Log

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-07] - method_runs
- Improved run.sh: better HF cache configuration, more robust error handling, resumable feature caching
- Updated scoring/EXPERIMENTS.md with experiment descriptions
- Committed and pushed all changes
- Resubmitted GPU job for full pipeline execution

### [2026-04-04] - method_runs
- Read and analyzed the SimLBR paper thoroughly
- Implemented the full SimLBR method:
  - DINOv3 feature extraction (facebook/dinov3-base)
  - MLP classifier with Latent Blending Regularization
  - BCE training with α ~ Uniform(0.5, 0.8)
- Created evaluation pipeline computing accuracy, recall, reliability, WCE
- Filled in all briefing documents (problem.md, evaluation.md, method.md, overview.md)
- Set up scoring/reference.json with paper's reported numbers from all 3 tables
- Wrote all scripts: download.sh, evaluate.sh, method.sh, baseline.sh, reproduce.sh, run.sh
- Set up container.def and setup.sh for dependencies
- Submitted GPU job for data download and end-to-end training

### [2026-04-04] - none
- Initial workspace analysis
- Paper read: SimLBR, arXiv 2602.20412

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **GPU**: 0.0h

### Iteration 2: glm-5.1
- **Milestone**: `none` | **Status**: done
- **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 30m | **GPU**: 0.4h
- **Jobs**: 15 total (3 completed, 11 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-22 01:05] - core_claim
- Job `889a137e-5e4` completed the balanced confirmation run with 256 real and 256 fake features per generator after refreshing stale feature aliases.
- SimLBR outperformed the no-LBR ablation on mean accuracy (96.55% vs. 91.54%), reliability (29.14 vs. 4.80), and WCE (94.34% vs. 79.49%).
- The largest generator-shift effect was on Midjourney fake recall: SimLBR reached 92.58% vs. 60.16% for the no-LBR ablation.
- `python validate.py --compare` passes with the final `scoring/scores.json`.

### [2026-05-22 00:53] - core_claim
- Job `fd26958d-797` completed the corrected sampled-label SimLBR objective and overwrote `scoring/scores.json`.
- On the bounded GenImage reproduction, SimLBR improved over the no-LBR ablation on mean accuracy (97.92% vs. 97.74%), reliability (36.09 vs. 30.46), and WCE (96.09% vs. 95.57%).
- This supports the core claim at reduced scale: latent blending regularization improves cross-generator consistency without sacrificing real-image recall.
- Found that stale per-generator real feature aliases stayed at 128 samples after the shared real cache expanded to 256; fixed the cache refresh logic and resubmitting a cleaner confirmation run.

### [2026-05-22 00:41] - method_runs
- Job `58862413-00d` completed the full bounded pipeline: cached DINOv3 features, SimLBR training, no-LBR ablation training, evaluation, and `scoring/scores.json`.
- The completed run reached `method_runs`, but not `core_claim`: SimLBR collapsed toward fake predictions (54.69% mean accuracy, 9.38% real recall) while no-LBR reached 95.18% mean accuracy.
- Diagnosed a method mismatch: the implementation used clean real, clean fake, and blended fake samples as one imbalanced dataset, while the paper samples a binary label for each real image and uses either the clean real latent or a blended fake-labeled real latent.
- Repaired the SimLBR dataset construction and resubmitting with 256-feature bounded subsets plus more update steps.

### [2026-05-22 00:37] - none
- Reviewed failed job `88aff016-85a`; cached feature reuse worked and the run failed at the same optimizer-construction point.
- The previous shim covered `sys.get_int_max_str_digits`; PyTorch then required the paired `sys.set_int_max_str_digits`.
- Moved the compatibility shim before PyTorch import and added the missing setter.
- No milestone advance yet because training has still not completed.

### [2026-05-22 00:35] - none
- Reviewed failed job `717a0e37-e82`; CPU ONNX feature extraction completed successfully and wrote all bounded GenImage feature arrays.
- Training failed before the first optimizer step because the container's Python build lacks `sys.get_int_max_str_digits`, which recent PyTorch imports through `torch._dynamo`.
- Added a training-entrypoint compatibility shim and disabled TorchDynamo in the job environment.
- No milestone advance yet because training and evaluation did not complete, but the DINOv3 feature cache is now ready for reuse.

### [2026-05-22 00:24] - none
- Reviewed failed job `9ce7eb78-9a3`; split ZIP extraction succeeded for SD v1.4, BigGAN, and Midjourney, so the previous archive blocker is resolved.
- The job crashed during ONNX CUDA feature extraction with a cuDNN frontend/sub-library mismatch before any features or checkpoints were written.
- Reconfigured the bounded first run to use CPU ONNX feature extraction and CPU MLP training/evaluation at 128 real/fake samples per generator, preserving the SimLBR algorithm while avoiding the unstable CUDA provider.
- Added explicit ONNX Runtime thread limits to avoid affinity and resource issues on one-CPU scheduler allocations.

### [2026-05-21 23:56] - none
- Reviewed failed job `b1efb858-4e1`; it failed during GenImage split ZIP extraction before feature extraction or training.
- Replaced selected-member extraction with `7z` support for true split ZIP archives and added `p7zip-full` to the container.
- Switched the environment from CPU ONNX Runtime to GPU ONNX Runtime with cuDNN packaging and reduced the first bounded run to 500 real/fake samples per generator for the one-hour job window.
- No milestone advance yet because the paper method has not completed end-to-end after the fix.

### [2026-05-21 23:50] - none
- Repaired the SimLBR pipeline for a fresh compute submission.
- Fixed LBR training to include clean real, clean fake, and blended fake-labeled latent samples.
- Moved Python dependencies into `environment/setup.sh`, removed runtime pip installs from the job script, and fixed eval/method separation.
- Prepared a bounded GenImage core-claim run: train on SD v1.4, evaluate on SD v1.4, BigGAN, and Midjourney, with a no-LBR ablation.
- Lightweight validation passes; GPU job is needed before claiming `method_runs`.

### [2026-04-13 21:55] - method_runs
- Built complete pipeline using ONNX DINOv3-ViT-Base (onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX)
- ONNX DINOv3 model successfully downloaded to /home/user/shared/hf_cache (~500MB)
- Model loads and produces 768-dim features via mean pooling over patch tokens
- CUDA provider available but onnxruntime-gpu has cuDNN version mismatch (will use CPU at runtime)
- GenImage dataset found at jzousz/GenImage (HuggingFace, zip-split format, ~15GB total)
- ImageNet val set (~50K images) available locally as real images
- Full pipeline: download GenImage subset → extract ONNX DINOv3 features → train SimLBR with LBR → evaluate
- All scripts updated for new pipeline (venv, ONNX model, selective GenImage download)
- Container definition updated for venv creation + setup.sh configured
- Dataset reference fixed: original GenImage/GenImage unavailable, using jzousz/GenImage

### [2026-04-13 21:03] - none
- Initial read of SimLBR paper
- Existing partial implementation found from previous agent
- Paper: SimLBR uses Latent Blending Regularization (LBR) in DINOv3 latent space
- Core method: Blend real images with fake images using α ~ Uniform(0.5, 0.8), label as fake
- This forces model to learn tight boundary around real image distribution

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 17 total (4 completed, 12 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 17 total (4 completed, 12 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-22 01:30] - core_claim
- Verified the corrected bounded GenImage reproduction with `python3 validate.py --compare`
- SimLBR runs the paper's DINOv3 latent blending objective end-to-end and beats the no-LBR ablation on mean accuracy, reliability, and worst-case estimate
- Reproduction is reduced scale: SD v1.4 training source with SD v1.4, Midjourney, and BigGAN evaluation at 512 real/fake samples per generator

### [2026-05-22 01:27] - method_runs
- Completed container validation/rescore after fixing ONNX preprocessing and evaluator schema issues
- Method artifacts and evaluation artifacts are present in `checkpoints/` and `scoring/scores.json`

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 17 total (4 completed, 12 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-22 01:30] - core_claim
- Verified the corrected bounded GenImage reproduction with `python3 validate.py --compare`
- SimLBR runs the paper's DINOv3 latent blending objective end-to-end and beats the no-LBR ablation on mean accuracy, reliability, and worst-case estimate
- Reproduction is reduced scale: SD v1.4 training source with SD v1.4, Midjourney, and BigGAN evaluation at 512 real/fake samples per generator

### [2026-05-22 01:27] - method_runs
- Completed container validation/rescore after fixing ONNX preprocessing and evaluator schema issues
- Method artifacts and evaluation artifacts are present in `checkpoints/` and `scoring/scores.json`

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 17 total (4 completed, 12 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-22 01:30] - core_claim
- Verified the corrected bounded GenImage reproduction with `python3 validate.py --compare`
- SimLBR runs the paper's DINOv3 latent blending objective end-to-end and beats the no-LBR ablation on mean accuracy, reliability, and worst-case estimate
- Reproduction is reduced scale: SD v1.4 training source with SD v1.4, Midjourney, and BigGAN evaluation at 512 real/fake samples per generator

### [2026-05-22 01:27] - method_runs
- Completed container validation/rescore after fixing ONNX preprocessing and evaluator schema issues
- Method artifacts and evaluation artifacts are present in `checkpoints/` and `scoring/scores.json`

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 18 total (4 completed, 13 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-22 01:30] - core_claim
- Verified the corrected bounded GenImage reproduction with `python3 validate.py --compare`
- SimLBR runs the paper's DINOv3 latent blending objective end-to-end and beats the no-LBR ablation on mean accuracy, reliability, and worst-case estimate
- Reproduction is reduced scale: SD v1.4 training source with SD v1.4, Midjourney, and BigGAN evaluation at 512 real/fake samples per generator

### [2026-05-22 01:27] - method_runs
- Completed container validation/rescore after fixing ONNX preprocessing and evaluator schema issues
- Method artifacts and evaluation artifacts are present in `checkpoints/` and `scoring/scores.json`

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 18 total (4 completed, 13 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-22 01:30] - core_claim
- Verified the corrected bounded GenImage reproduction with `python3 validate.py --compare`
- SimLBR runs the paper's DINOv3 latent blending objective end-to-end and beats the no-LBR ablation on mean accuracy, reliability, and worst-case estimate
- Reproduction is reduced scale: SD v1.4 training source with SD v1.4, Midjourney, and BigGAN evaluation at 512 real/fake samples per generator

### [2026-05-22 01:27] - method_runs
- Completed container validation/rescore after fixing ONNX preprocessing and evaluator schema issues
- Method artifacts and evaluation artifacts are present in `checkpoints/` and `scoring/scores.json`

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 18 total (4 completed, 13 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 14m | **GPU**: 0.0h
- **Jobs**: 1 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
