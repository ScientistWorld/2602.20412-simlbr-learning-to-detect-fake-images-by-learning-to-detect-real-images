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
- Full-scale target: thousands of real and fake images per generator, matching the paper's benchmark protocol when resources allow
- Current bounded reproduction: 256 real and 256 fake images per generator in `scoring/scores.json`; the next submitted job raises this to 512 per class/generator

## Implementation Notes

- **Feature Extractor**: ONNX DINOv3-ViT-Base (onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX)
  - Publicly accessible (no auth required)
  - 768-dimensional features (mean-pooled patch tokens)
  - Current jobs use CPU ONNX Runtime because the available CUDA ONNX stack failed with a cuDNN frontend mismatch
- **Real Images**: ImageNet val set from local storage (~50K images)
- **Fake Images**: GenImage dataset (jzousz/GenImage on HuggingFace, zip format)
  - Download selectively: training generator + test generators
  - Extract to local storage before feature extraction
- **Paper Training**: Batch size 500, Adam optimizer (lr=1e-4, weight_decay=1e-2), max 10 epochs
- **Current Bounded Training**: Batch size 128, max 50 epochs, patience-based checkpoint selection; this gives the smaller subset enough stochastic LBR updates while preserving the paper's objective and optimizer
