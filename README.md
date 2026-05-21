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

## Task: Cross-Generator AI-Generated Image Detection

Given an image, classify it as **real** or **AI-generated (fake)**.

The core challenge is **generalization**: a detector trained on one generative model (e.g., Stable Diffusion) must maintain accuracy when evaluated on images from completely different generators (e.g., BigGAN, Midjourney) that were never seen during training.

## Evaluation Protocol

### Training
- **Real images**: ImageNet val set (~50K images from local storage)
- **Fake images**: AI-generated images from a single source generator
  - GenImage SD v1.4: stable diffusion v1.4 generated images

### Testing
- Evaluate on multiple unseen generators
- Per-generator metrics computed, then aggregated

### Metrics

**Primary**:
1. **Mean Accuracy**: Average accuracy across all test generators. Higher is better.

**Reliability Metrics**:
2. **Standard Deviation**: Std of accuracy across generators. Lower is better (more consistent).
3. **Reliability Score**: (mean_accuracy - 50) / std. Balances accuracy with stability. Higher is better.
4. **Worst-Case Estimate (WCE)**: Minimum accuracy across all generators. Higher is better (robustness guarantee).
5. **Fake Recall**: Percentage of fake images correctly classified as fake. Critical for safety — detectors that classify fakes as real are dangerous. Higher is better.

### Target Performance (from paper, GenImage benchmark, train on SD v1.4)

| Method | Mean Accuracy | Std | Reliability | WCE |
|--------|-------------|-----|-------------|-----|
| AIDE (prior SOTA) | 86.88% | 12.33 | 2.99 | 66.89% |
| SimLBR | 94.54% | 3.74 | 11.91 | 88.00% |

### Evaluation Details

- Precomputed features (DINOv3 ONNX, 768-dim) for all images
- MLP classifier (2-layer, hidden_dim=1024) trained with BCE loss
- Latent Blending Regularization: α ~ Uniform(0.5, 0.8) for fake-labeled real images
- Fixed random seed (42) for reproducibility
- At least 5000 real and 5000 fake images per generator for evaluation

## Implementation Notes

- **Feature Extractor**: ONNX DINOv3-ViT-Base (onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX)
  - Publicly accessible (no auth required)
  - 768-dimensional features (mean-pooled patch tokens)
  - GPU-accelerated via ONNX Runtime CUDA
- **Real Images**: ImageNet val set from local storage (~50K images)
- **Fake Images**: GenImage dataset (jzousz/GenImage on HuggingFace, zip format)
  - Download selectively: training generator + test generators
  - Extract to local storage before feature extraction
- **Training**: Batch size 500, Adam optimizer (lr=1e-4, weight_decay=1e-2), max 10 epochs with early stopping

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


---

# Reproduction Milestones

**Current: method_runs**

## Stop Justification
- Completed at milestone `none`.
