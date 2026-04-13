# Progress

## What Works

- Full SimLBR method implementation with Latent Blending Regularization
- ONNX DINOv3-ViT-Base feature extraction (onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX)
- MLP classifier (2-layer, hidden_dim=1024, dropout=0.3)
- LBR with α ~ Uniform(0.5, 0.8) exactly as described in the paper
- BCEWithLogitsLoss training with Adam (lr=1e-4, weight_decay=1e-2)
- Evaluation pipeline computing: accuracy, fake recall, real recall, std, reliability, WCE
- Per-generator and aggregate metrics
- GenImage dataset identified at jzousz/GenImage (HuggingFace, zip-split format)
- ImageNet val set (~50K images) available locally as real images
- ONNX DINOv3 model downloaded and verified working (~500MB)
- Full scoring infrastructure (reference.json, scores.json)
- All briefing documentation updated

## Results

Pending GPU job execution. The pipeline will:
1. Download GenImage fake images subset (SD v1.4 + test generators)
2. Extract ONNX DINOv3 features for real and fake images
3. Train SimLBR with LBR on SD v1.4 fake images
4. Evaluate on all test generators
5. Write scores.json

Target metrics from paper (GenImage, SD v1.4 training):
- Mean accuracy: 94.54% (vs AIDE 86.88%)
- Reliability: 11.91 (vs AIDE 2.99)
- WCE: 88.00% (vs AIDE 66.89%)

## Remaining

- Awaiting GPU job results
- AIGC experiment (train on ProGAN) not yet run
- Chameleon evaluation not yet implemented
- Baseline (no LBR) ablation not yet run

## Issues Encountered

- Original GenImage/GenImage HuggingFace dataset unavailable (401 Unauthorized)
- DINOv3 gated models (facebook/dinov3-base, facebook/dinov3-vitb16-pretrain-lvd1689m) also require authentication
- Used ONNX community version of DINOv3-ViT-Base (publicly accessible, 768-dim features)
- /usr/lib FUSE mount at 100% capacity prevented writing to system Python site-packages
- Created Python venv at /home/user/.venv to isolate packages
- onnxruntime-gpu has cuDNN version mismatch (CUDA 12.5 needed vs 12.1 provided) - will use CPU fallback

## Deviations from Paper

### Algorithm
- Using ONNX DINOv3-ViT-Base instead of the (unavailable) gated DINOv3 models
- Same MLP architecture (2-layer, hidden_dim=1024)
- Same LBR formulation (α ~ Uniform(0.5, 0.8))
- Same training hyperparameters (lr=1e-4, weight_decay=1e-2, batch_size=500)

### Data
- Real images: ImageNet val set (~50K images, local storage) instead of GenImage real set
- GenImage fake images: jzousz/GenImage instead of original GenImage/GenImage (unavailable)
- Selective download of generators (subset) due to storage and time constraints

### Scale
- Using subset of generators (SD v1.4 for training, BigGAN + Midjourney for testing)
- 768-dim features (ViT-Base vs paper's exact model)