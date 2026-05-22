# Reproduction Milestones

**Current: core_claim**

## Progress Log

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

## Stop Justification
- Stopping at `core_claim`: the reusable bounded GenImage environment is packaged, scored, and validated. Higher milestones would require extending the same pipeline to additional paper datasets or the full GenImage generator matrix.
