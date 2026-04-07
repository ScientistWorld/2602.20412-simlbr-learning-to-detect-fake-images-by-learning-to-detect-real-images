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

## Metrics

### Primary Metrics

1. **Accuracy**: Percentage of correct classifications (real vs. fake) on a per-generator test set.
   - Computed per generator, then averaged across all generators
   - Higher is better

2. **Fake Recall**: Percentage of fake images correctly identified as fake.
   - Reported as: `fake_recall / real_recall` per generator
   - Critical for safety — detectors that classify fakes as real are dangerous
   - Higher is better

### Secondary Metrics

3. **Standard Deviation (Std)**: Standard deviation of accuracy across generators.
   - Lower is better — indicates consistent performance across diverse generators
   - High variance means the detector works well on some generators but fails on others

4. **Reliability Score**: (mean_accuracy - 50) / std
   - Adapted from the Sharpe ratio (finance)
   - Balances accuracy gain over random (50%) against instability
   - Higher is better

5. **Worst-Case Estimate (WCE)**: Minimum accuracy across all test generators.
   - Upper bound on expected worst-case performance
   - Higher is better — indicates robustness under distribution shift

## Evaluation Protocol

### GenImage Benchmark
- **Training**: Real images + fake images from Stable Diffusion v1.4
- **Test generators**: Midjourney, SD v1.5, ADM, GLIDE, Wukong, VQDM, BigGAN
- **Note**: SD v1.4 training generator is included in evaluation for reference

### AIGC Benchmark
- **Training**: Real images + fake images from ProGAN
- **Test generators**: StyleGAN, BigGAN, CycleGAN, StarGAN, GauGAN, StyleGAN2, WFIR, ADM, Glide, Midjourney, SD v1.4, SD v1.5, VQDM, Wukong, DALLE2
- **Note**: ProGAN training generator is included for reference

### Chameleon Benchmark
- **Training**: Either ProGAN or SD v1.4 (two settings)
- **Test**: Curated hard samples from the Chameleon dataset
- **Note**: Chameleon contains perceptually deceptive images that passed human Turing Tests

### Evaluation Details
- Each generator test set has equal numbers of real and fake images
- Metrics are computed per-generator, then aggregated
- Evaluation uses pre-trained model checkpoints (no fine-tuning at test time)
- At least one run with fixed seed for reproducibility

## Target Performance Levels

From the paper, key reference points on the GenImage benchmark (train on SD v1.4):
- Prior SOTA (AIDE): 86.88% mean accuracy, 2.99 reliability
- Baseline MLP without LBR: 92.19% mean accuracy
- Target (SimLBR): 94.54% mean accuracy, 11.91 reliability

On Chameleon (train on ProGAN):
- Prior SOTA: ~58% accuracy
- Target (SimLBR): ~84% accuracy, ~76% fake recall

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


---

# Reproduction Milestones

**Current: method_runs**

## Progress Log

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
