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
