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