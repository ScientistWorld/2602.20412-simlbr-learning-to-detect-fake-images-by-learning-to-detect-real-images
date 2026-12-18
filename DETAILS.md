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

## Gym Status

- The gym reproduces the GenImage setting (train on SD v1.4, test on held-out
  generators) at reduced scale: a fixed 16k-image training pool (about 5% of the
  paper's), DINOv3 ViT-B/16 embeddings computed on CPU, a visible dev split and
  a hidden test of GenImage validation images.
- Reproduced claim (hidden test, 5 seeds vs 3): LBR versus the same detector
  without LBR gives std 11.7 vs 20.0, worst case 62.3 vs 56.7, reliability 2.59 vs
  1.47 and mean accuracy 80.2 vs 79.4. Absolute accuracies are below the paper's
  (94.5) because of the reduced training scale and backbone.
- Under JPEG re-compression the method loses accuracy, as the paper's
  supplement reports, and falls below the no-LBR detector there.

---

# Problem: Cross-Generator AI-Generated Image Detection

## Research Question

How can a detector trained on images from one generative model recognise images
from generative models it has never seen, and do so *consistently*, without
collapsing on any single generator?

## Why It Matters

New image generators appear faster than labelled data for them. A detector that
is excellent on its training generator but near chance on a new architecture
(e.g. a GAN when it was trained on a diffusion model) gives a false sense of
security. The paper argues that reporting only mean accuracy hides this, and
proposes judging detectors by their worst case and their spread across
generators as well.

## Setting in this gym

- Training data: a fixed pool of Stable Diffusion v1.4 images and real photos
  (GenImage training split), as frozen DINOv3 embeddings (raw images are
  available too).
- Evaluation: held-out GenImage images from SD v1.4 and from generators never
  used for training, at the paper's fixed decision rule (probability 0.5); once
  as distributed and once after JPEG re-compression.

## Success Criteria

A better detector, trained only on the training pool:
1. **Generalizes**: higher accuracy on generators it never saw;
2. **Is consistent**: lower spread of accuracy across generators and a higher
   worst case;
3. **Keeps real photos real**: accuracy is balanced per generator against the
   shared real photos, so flagging photos as generated is penalised everywhere;
4. **Survives post-processing**: stays accurate after JPEG re-compression.

## Metrics

- **Mean accuracy**: average per-generator balanced accuracy.
- **Std**: standard deviation of per-generator accuracy (lower = more consistent).
- **Reliability**: (mean − 50) / std, a Sharpe-like ratio (std floored at 2.5).
- **Worst-case estimate (WCE)**: the lowest per-generator accuracy.

---

# SimLBR: Latent Blending Regularization for Fake Image Detection

## Key Contribution

SimLBR introduces Latent Blending Regularization (LBR): a technique that forces a fake image detector to learn a tight decision boundary around the real image distribution, rather than around the training fake images. The fake category becomes a "sink class" — anything outside the real-image boundary is fake, regardless of its generative source.

## Approach

### Core Insight
Most fake image detectors learn to identify artifacts specific to the training generator. When evaluated on unseen generators (with different artifacts), these detectors fail because they use the real category as a sink class — all unknown samples get classified as real.

SimLBR inverts this: learn a tight boundary around real images, treat fake as the sink class. Real images are relatively stable over time; fake image distributions change rapidly with new generators. Modeling the real distribution is the principled approach.

### Latent Blending Regularization (LBR)

1. **Feature Extraction**: embed every training image once with a frozen,
   pretrained DINOv3 model.
2. **Latent Blending**: each real image contributes its clean embedding with the
   label "real". Each generated image F is paired with a randomly drawn real
   image R and contributes the blended embedding
   ```
   L_blended = α * L(R) + (1 - α) * L(F),   α ~ Uniform(0.5, 0.8)
   ```
   with the label "fake". The blend keeps most of the real image's content and
   adds a controlled amount of generator information, so the "real" region the
   classifier learns is tight: anything that moves away from real photos is fake.
3. **Training**: a 2-layer MLP on these embeddings with binary cross-entropy.
4. **Inference**: embed the image, apply the MLP, threshold the probability at 0.5.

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

Classify each image as real (a photograph) or generated. The point is
cross-generator generalization: a detector trained on one generator's images
must stay accurate, and above all *consistent*, on generators it never saw.

## Data

All images come from GenImage (huggingface.co/datasets/jzousz/GenImage). Every
image is represented by the same frozen embedding: DINOv3 ViT-B/16 (ONNX export,
`onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX`), RGB, shorter side
resized to 256 (bicubic), centre crop 224, ImageNet normalisation. The 1536-d
gym feature is `[mean of the 196 patch tokens (0:768) | CLS token (768:1536)]`.
`data/dinov3.py` computes it for any image (CPU).

| split | where | contents | use |
|---|---|---|---|
| training pool | `data/train_pool/` | 8192 SD v1.4 generated images + 8192 ImageNet-train photos (GenImage SD v1.4 *train* split, uniform over all classes). `features.npz`: `features` (fp16), `labels` (1 = generated), `class_idx`, `members`. Raw images: `data/downloads/train_pool_raw/` (`scripts/download.sh`). | the only training data |
| dev | `eval/train/data/` | GenImage *val* images: 800 held-out SD v1.4 images and 800 each from GLIDE, VQDM and Wukong, plus 1600 ImageNet-val photos. Clean and JPEG-75 features, `manifest.json` with labels and sources. | model selection, `scripts/evaluate_train.sh` |
| hidden test | not visible | GenImage *val* images: 1500 held-out SD v1.4 images and 1500 from each of several generators that appear neither in training nor in dev, plus 3000 ImageNet-val photos. Same feature pipeline. | the score |

No image is in more than one split. The SD v1.4 val images are split between
dev and test by a hash of the file name.

## Artifact contract

A method is a directory `checkpoints/<name>/` containing `detector.pt`, a
TorchScript module (`torch.jit.script(...).save(...)`) that maps a float32
tensor of shape `(N, 1536)` (gym features) to `N` finite real-valued logits:

- an image is classified **generated when its logit is > 0** (probability >
  0.5), the paper's protocol. The evaluator fixes this rule; it reads no
  threshold, calibration, prediction or label file from the method;
- the output for an image must depend on that image only. The evaluator scores
  random mini-batches and re-checks a random subset one image at a time on a
  freshly loaded copy. Outputs that depend on the batch or on earlier calls fail
  the run;
- CPU only; `eval/` never imports `method/`.

Every sub-directory of `checkpoints/` is scored. A directory whose detector is
missing, cannot be loaded, returns non-finite values or the wrong shape, or
fails the per-image check is a **failed run** and gets the worst value of every
metric in every experiment (`mean_accuracy` 0, `std` 100, `reliability` −50,
`wce` 0).

## Metrics (per experiment)

For each generated-image source `g` of the split, with the real photos shared by
all sources:

`accuracy_g = (real recall + fake recall on g) / 2` at the fixed rule logit > 0.

- `mean_accuracy`: mean of `accuracy_g` over sources (higher is better);
- `std`: sample standard deviation (ddof = 1) of `accuracy_g` (lower is better);
- `reliability`: `(mean_accuracy − 50) / max(std, 2.5)` (higher is better);
- `wce`: worst-case estimate, `min_g accuracy_g` (higher is better).

Because real recall enters every source's accuracy, calling more images
"generated" to catch harder generators costs accuracy on every source.
Per-source accuracy, fake recall, AUROC, real recall and the detector's SHA-256
are recorded under `details`.

## Experiments

| experiment | weight | images |
|---|---|---|
| `genimage_classification` | 0.8 | as distributed by GenImage |
| `genimage_jpeg_robustness` | 0.2 | every image (real and generated) re-encoded as JPEG quality 75 before feature extraction |

Generated GenImage images are PNG while the photos are JPEG; the JPEG
experiment removes that format difference and measures robustness to common
post-processing.

## Running

```bash
bash scripts/evaluate_train.sh   # dev split  -> scoring/scores_train.json
bash scripts/evaluate.sh         # dev, plus the hidden test where it exists -> scoring/scores.json
```

Both take no arguments and score every method under `checkpoints/`.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 53m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
