# Progress

## Iteration 11 (hardening) — current state

Everything below this section describes the pre-hardening pipeline, which has
been removed (old `method/train.py`, `prepare_genimage_core.py`, prediction-file
evaluator, 512-image pools). Current pipeline:

1. `scripts/download.sh`: DINOv3 ViT-B/16 ONNX + 16,384 training-pool images
   (HTTP range reads of the public GenImage SD v1.4 archive).
2. `data/build_train_pool.py extract` → `data/train_pool/features.npz`;
   `eval/{train,test}/build_*_set.py extract` → dev / hidden-test features
   (clean + JPEG-75). All committed.
3. `scripts/method.sh`: `method/simlbr.py` (reference) and
   `baseline/train_no_lbr.py` → `checkpoints/*/detector.pt`, then
   `scripts/evaluate.sh`.
4. `redteam/hardening/run_suite.sh`: variants, shortcuts and structural attacks
   through the unmodified hidden test; `diagnose.py` grid.

Results and design decisions: `HARDENING.md`.


## What Works

- SimLBR method implementation with Latent Blending Regularization
- ONNX DINOv3-ViT-Base feature extraction (onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX)
- MLP classifier (2-layer, hidden_dim=1024, dropout=0.3)
- LBR with alpha ~ Uniform(0.5, 0.8), using the paper's sampled-label objective: clean real latents for real labels and blended real/fake latents for fake labels
- BCEWithLogitsLoss training with Adam (lr=1e-4, weight_decay=1e-2)
- Evaluation pipeline computing: accuracy, fake recall, real recall, std, reliability, WCE
- Per-generator and aggregate metrics
- GenImage dataset identified at jzousz/GenImage (HuggingFace, zip-split format)
- ImageNet val set (~50K images) available locally as real images
- ONNX DINOv3 model downloaded and verified working (~500MB)
- Scoring infrastructure for the bounded GenImage core experiment (`reference.json` plus current `scores.json`)
- `scoring/scores.json` is now produced by the compute job
- All briefing documentation updated
- `python validate.py --compare` passes on the final scores
- Evaluator now writes all GenImage constraint metrics listed in `reference.json`: balanced accuracy, real/fake recall means, and recall-gap penalty
- `scripts/method.sh` supports `genimage_plus` and `genimage_full` modes; `genimage_full` defaults to the paper's batch size 500 and 10-epoch schedule
- `scripts/download.sh` now has explicit `SIMLBR_DOWNLOAD_SCOPE=core|plus|full` archive sets so the optional full GenImage mode has a documented download path
- `scripts/baseline.sh` is compatible with the no-LBR trainer's CLI, including the dropout flag
- The obsolete `method.extract_all` entrypoint now delegates to the maintained GenImage feature-preparation path instead of importing removed dataset helpers

## Results

Packaging audit on 2026-05-22 02:14 UTC: subagent review confirmed that the
implemented computation is recognizable SimLBR/LBR. Follow-up fixes repaired a
broken optional baseline CLI flag, replaced a stale helper entrypoint, and made
the GenImage download scope explicit. No reproduced scores changed.

Push-forward audit on 2026-05-22: the repository evidence already satisfies
`core_claim`, but the last `action.yaml` omitted a `milestone` field and was
therefore interpreted as `none`. The corrected milestone metadata now points to
the existing reduced-scale GenImage result: SimLBR beats the no-LBR ablation on
mean accuracy (86.17% vs 83.79%), reliability (2.46 vs 2.32), and worst-case
estimate (65.43% vs 64.45%), with the same paper-specific LBR objective and
checkpoint artifacts. The train/test split audit also passed after schema
repair, with SimLBR mean accuracy 85.74/86.59 on train/test versus
83.98/83.59 for no-LBR.

Job `889a137e-5e4` completed the corrected bounded GenImage pipeline with the paper's sampled-label LBR objective and balanced 256 real/fake feature caches per generator. This establishes `core_claim`.

Continuation audit note: the previous result used the older ONNX preprocessing implementation. Since that preprocessing was fixed after the run, the milestone was reset to `method_runs`.

Corrected 512-sample job `58c2d826-802` completed feature extraction, SimLBR training, no-LBR ablation training, and evaluation with fixed resize/crop preprocessing and patch-token pooling. It failed only at strict schema validation because the evaluator wrote a diagnostic `n_generators` field into `scores.json`; that evaluator bug was fixed.

Validation job `2533803b-441` re-scored the completed checkpoints in the container and passed `python3 validate.py --compare`, restoring `core_claim`.

Current reproduced scores:
- `simlbr`: mean accuracy 86.17%, std 14.68, WCE 65.43%, reliability 2.46
- `simlbr_no_lbr`: mean accuracy 83.79%, std 14.54, WCE 64.45%, reliability 2.32

This corrected run supports the core claim at reduced scale. SimLBR improves mean accuracy, worst-case estimate, and reliability over the no-LBR ablation. It also improves shifted fake recall on Midjourney (36.13% vs 29.88%) and BigGAN (96.68% vs 75.78%), while no-LBR has slightly higher real recall.

Target metrics from paper (GenImage, SD v1.4 training):
- Mean accuracy: 94.54% (vs AIDE 86.88%)
- Reliability: 11.91 (vs AIDE 2.99)
- WCE: 88.00% (vs AIDE 66.89%)

## Remaining

- AIGC experiment (train on ProGAN) not yet run
- Chameleon evaluation not yet implemented
- Full 7-generator GenImage matrix not yet run
- Optional ADM expansion was prepared in code, but the 36 GB ADM archive download was stopped because transfer speed made same-turn completion impractical
- Final verification passed with the method-agnostic documentation repaired and
  `scripts/reproduce.sh` corrected to call the actual reproduction pipeline.
- Subagent audit found optional packaging issues after final verification: a
  stale `method.extract_all` helper, a no-LBR CLI mismatch in `scripts/baseline.sh`,
  and unclear download coverage for optional GenImage expansion modes. These
  have been fixed; the active scored core path is unchanged.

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
- Sixth compute job (`fd26958d-797`) reached `core_claim`: corrected SimLBR beat no-LBR on mean accuracy, WCE, and reliability in the bounded GenImage setting
- The sixth job exposed a stale cache issue where generator-specific real feature files stayed at 128 rows after `_shared_real_features.npy` was recomputed to 256; fixed `prepare_genimage_core.py` to refresh those aliases when their row count is stale
- Seventh compute job (`889a137e-5e4`) confirmed the clean balanced result after the stale-cache fix and wrote the final `scoring/scores.json`
- Previous pipeline installed packages inside `scripts/run.sh`; fixed by moving installs to `environment/setup.sh`
- Previous evaluator imported `method/`; fixed by making evaluation load checkpoint artifacts independently
- Fixed ONNX preprocessing before the next run: resize now uses short-edge 256 plus center crop 224, and DINOv3 pooling excludes special/register tokens when present
- Added a generic prediction-artifact path to `eval/evaluate.py` so future methods can be scored without using the SimLBR checkpoint architecture
- Corrected 512-sample job (`58c2d826-802`) completed the method and ablation runs, but strict validation rejected a diagnostic `n_generators` metric in `scores.json`; fixed `eval/evaluate.py` so official score metrics match `reference.json`
- Validation job (`2533803b-441`) passed container scoring and structural validation with the corrected `scores.json`
- Continuation audit fixed the portable download path layout: fetched GenImage archives, extracted images, and generated feature caches now default under `data/downloads/genimage/`; legacy local paths remain only as ignored cache artifacts on this machine
- Continuation update: added full GenImage generator mappings and a `genimage_plus` script mode, backfilled `scores.json` with the constraint metrics already derivable from prior per-generator details, and verified `python3 validate.py --compare` locally

## Deviations from Paper

### Algorithm
- Using ONNX DINOv3-ViT-Base instead of the (unavailable) gated DINOv3 models
- Same MLP family (2-layer, hidden_dim=1024); reproduction uses dropout=0.3, which the paper does not specify
- Same LBR formulation (alpha ~ Uniform(0.5, 0.8)) and sampled-label training objective
- Same optimizer hyperparameters (lr=1e-4, weight_decay=1e-2); the bounded run uses batch size 128 and 50 epochs instead of the paper's batch size 500 and 10 epochs because the small subset needs more optimizer updates

### Data
- Real images: ImageNet val set (~50K images, local storage) instead of GenImage real set
- Fresh-clone fallback real images come from Imagenette if ImageNet is unavailable
- GenImage fake images: jzousz/GenImage instead of original GenImage/GenImage (unavailable)
- Selective download of generators (subset) due to storage and time constraints

### Scale
- Using subset of generators (SD v1.4 for training, BigGAN + Midjourney for testing)
- Current completed run used 512 real and 512 fake features per generator while exercising the same SimLBR algorithm and no-LBR ablation
- The bounded-subset run uses 50 epochs rather than the paper's 10 epochs because small stochastic-label subsets otherwise give too few optimizer updates; the objective, optimizer, alpha range, and model architecture remain unchanged
- 768-dim features (ViT-Base vs paper's exact model)
- The default download/reproduction scope remains the bounded GenImage core
  setting; optional larger GenImage scopes require setting
  `SIMLBR_DOWNLOAD_SCOPE=plus` or `SIMLBR_DOWNLOAD_SCOPE=full` before running
  `scripts/download.sh`.
