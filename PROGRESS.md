# Progress

## What Works

- SimLBR method implementation with Latent Blending Regularization
- ONNX DINOv3-ViT-Base feature extraction (onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX)
- MLP classifier (2-layer, hidden_dim=1024, dropout=0.3)
- LBR with α ~ Uniform(0.5, 0.8), with clean real, clean fake, and blended fake-labeled latent samples in each epoch
- BCEWithLogitsLoss training with Adam (lr=1e-4, weight_decay=1e-2)
- Evaluation pipeline computing: accuracy, fake recall, real recall, std, reliability, WCE
- Per-generator and aggregate metrics
- GenImage dataset identified at jzousz/GenImage (HuggingFace, zip-split format)
- ImageNet val set (~50K images) available locally as real images
- ONNX DINOv3 model downloaded and verified working (~500MB)
- Full scoring infrastructure (`reference.json`; `scores.json` will be written by the submitted job)
- `scoring/scores.json` is now produced by the compute job
- All briefing documentation updated
- `python validate.py --compare` passes before submission

## Results

Job `58862413-00d` completed the bounded GenImage pipeline on 128 real and 128 fake images per generator.

Current reproduced scores:
- `simlbr`: mean accuracy 54.69%, WCE 54.69%, reliability 0.00
- `simlbr_no_lbr`: mean accuracy 95.18%, WCE 89.06%, reliability 10.11

This run proves the method code executes end-to-end (`method_runs`) but does **not** support the core claim. The SimLBR model predicted nearly all samples as fake, giving 100.00% fake recall but only 9.38% real recall. The no-LBR ablation remained strong, so the issue is specific to the LBR training construction rather than the evaluator or feature cache.

Target metrics from paper (GenImage, SD v1.4 training):
- Mean accuracy: 94.54% (vs AIDE 86.88%)
- Reliability: 11.91 (vs AIDE 2.99)
- WCE: 88.00% (vs AIDE 66.89%)

## Remaining

- Resubmit training/evaluation with the corrected paper-form LBR dataset: sample a binary label per real latent, use the clean real latent for label 0, or blend that real latent with a randomly sampled fake latent for label 1
- Next retry increases the bounded feature cache from 128 to 256 real/fake features per generator, which remains within the CPU job window based on observed extraction speed
- AIGC experiment (train on ProGAN) not yet run
- Chameleon evaluation not yet implemented
- Full 7-generator GenImage matrix not yet run

## Issues Encountered

- Original GenImage/GenImage HuggingFace dataset unavailable (401 Unauthorized)
- DINOv3 gated models (facebook/dinov3-base, facebook/dinov3-vitb16-pretrain-lvd1689m) also require authentication
- Used ONNX community version of DINOv3-ViT-Base (publicly accessible, 768-dim features)
- First compute job (`b1efb858-4e1`) failed before training because Info-ZIP cannot extract selected files from GenImage true split ZIP volumes
- Fixed split archive extraction by adding `p7zip-full` to the container and using `7z` for selected image members
- Package installation is isolated in the scheduler-managed overlay through `environment/setup.sh`; no runtime pip installs are used in job scripts
- Second compute job (`9ce7eb78-9a3`) confirmed split extraction works but crashed in ONNX CUDA with a cuDNN frontend/sub-library mismatch before writing feature arrays
- Current job configuration avoids the unstable ONNX CUDA provider by using CPU `onnxruntime` feature extraction with explicit one-thread session options
- Third compute job (`717a0e37-e82`) successfully wrote all 128-sample feature arrays, then failed when PyTorch optimizer initialization imported `torch._dynamo` and hit a missing `sys.get_int_max_str_digits` helper
- Fourth compute job (`88aff016-85a`) reused cached features successfully, then PyTorch required the paired `sys.set_int_max_str_digits` helper
- Added both CPython int-digit helper shims before PyTorch import in both training scripts and disabled TorchDynamo in `scripts/run.sh`
- Fifth compute job (`58862413-00d`) completed end-to-end and wrote scores, but the initial LBR dataset formulation was too fake-heavy and diverged from the paper's sampled-label objective
- Fixed SimLBR training to use the paper's per-real binary label sampling procedure; for the bounded subset, increased the default feature count to 256 and training epochs to 50 so stochastic LBR sees enough data and updates
- Previous pipeline installed packages inside `scripts/run.sh`; fixed by moving installs to `environment/setup.sh`
- Previous evaluator imported `method/`; fixed by making evaluation load checkpoint artifacts independently

## Deviations from Paper

### Algorithm
- Using ONNX DINOv3-ViT-Base instead of the (unavailable) gated DINOv3 models
- Same MLP architecture (2-layer, hidden_dim=1024)
- Same LBR formulation (α ~ Uniform(0.5, 0.8))
- Same training hyperparameters (lr=1e-4, weight_decay=1e-2, batch_size=500)

### Data
- Real images: ImageNet val set (~50K images, local storage) instead of GenImage real set
- Fresh-clone fallback real images come from Imagenette if ImageNet is unavailable
- GenImage fake images: jzousz/GenImage instead of original GenImage/GenImage (unavailable)
- Selective download of generators (subset) due to storage and time constraints

### Scale
- Using subset of generators (SD v1.4 for training, BigGAN + Midjourney for testing)
- Current completed run used 128 real and 128 fake images per generator to fit the one-hour CPU job window while exercising the same SimLBR algorithm and ablation
- The bounded-subset retry uses 256 real/fake features per generator and 50 epochs rather than the paper's 10 epochs because small stochastic-label subsets otherwise give too few optimizer updates; the objective, optimizer, alpha range, and model architecture remain unchanged
- 768-dim features (ViT-Base vs paper's exact model)
