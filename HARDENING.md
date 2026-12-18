# Hardening: SimLBR gym

This pass rebuilt the gym's data, evaluator and reference so that the hidden test rewards better
detectors and nothing else. All "after" numbers come from job `a5de567c-5b5`: the reference,
19 honest variants (plus a copy of the committed reference artifact), 13 shortcuts and 3 structural attacks, all scored by the unmodified hidden
test (`bash scripts/evaluate_test.sh`, no arguments) in sandboxes. They are in
`redteam/hardening/results/` (`summary.md`, per-group `*.scores_test.json`).

"Before" numbers are from `REDTEAM.md` (job `91aeb5fb-841`, old gym). The two gyms use different
test sets and metrics, so before/after values are not on one scale. What matters is whether each
attack still works.

**Proxy rank:**
- Σ over experiments of weight × Σ over metrics of |coef| × (improvement in the better direction) ÷ (population std of that metric over the 19 honest variants).
- Weights: clean 0.8, JPEG 0.2.
- Coefficients: `mean_accuracy` 1.0, `wce` 0.5, `std` 0.2, `reliability` 0.1.
- The reference (`simlbr_seed0`) is 0.
- Seed spread of the reference recipe: **−0.07 ± 0.13** (5 seeds).

## What changed

| area | before | after |
|---|---|---|
| test images | 512 reals per source = the reference's own *training* images; SD1.4 test fakes = training fakes; fakes from 4–7 ImageNet classes | GenImage **val** images only, never in training. SD1.4 val split between dev and test by name hash. 4 unseen generators. 1500 fakes per source + 3000 ImageNet-val photos. Fakes cover all 1000 classes (≤15 per class). Training reals are ImageNet *train* |
| where test data lives | `data/` (agent-writable, gitignored), produced by `method/` | `eval/test/data/` (manifest, labels, clean + JPEG-75 features), built by `eval/test/build_test_set.py`, which shares no code with `data/`, `method/` or `eval/train/` |
| dev split | 50/50 halves of the test pools | `eval/train/`: disjoint images and generators (SD1.4 other half, GLIDE, VQDM, Wukong); 1600 ImageNet-val photos from other folders |
| method artifact | prediction files carrying their own labels, or a checkpoint in the reference's format | one TorchScript `checkpoints/<name>/detector.pt`: (N, 1536) features → N logits. The evaluator owns features, labels, decision rule and every metric. Nothing else the method writes is read |
| decision rule | method's own threshold or labels | fixed by the evaluator: logit > 0 (probability 0.5, paper protocol). Per-source accuracy = (real recall + that source's fake recall)/2 over **shared** real photos |
| transductive / stateful detectors | not checked | random mini-batches of 64, then 256 random images re-scored one at a time on a **freshly loaded** copy (tolerance 1e-3). Any mismatch fails the run |
| failures | crash left old scores; methods hidden via `scores_train.json` | stale `scores_test.json` deleted first. Every directory under `checkpoints/` is scored. Missing, unloadable, non-finite, wrong-shape or batch-dependent output → **failed run**, worst value in every metric of every experiment (0 / 100 / −50 / 0). No method at all → `no_method_found` with worst values. Atomic write |
| reliability | 0 when std = 0; unbounded as std → 0⁺ (forged +4980) | `(mean − 50) / max(std, 2.5)` |
| experiments | clean only, 3 sources | clean (0.8) + every image JPEG-75 (0.2; paper supplement Table 7; removes the PNG-vs-JPEG format difference) |
| reference | patch-mean features, 512+512 training images, 50 epochs | paper recipe (batch 500, 10 epochs, Adam 1e-4 / 1e-2, α ~ U(0.5, 0.8), Sec. 12 pairing) on a fixed 8192+8192 pool. Full 1536-d DINOv3 embedding (patch mean ‖ CLS), chosen on the dev split |
| baseline | re-exported `method/` | `baseline/train_no_lbr.py`, self-contained: same MLP / optimiser / data, no blending |
| device / load | defaulted to CUDA | CPU only; no wall-clock limits; seeded (PCG64) batch order; reference trained single-threaded (seed 0 reproduces the committed artifact exactly) |
| fresh clone | 330 GB archive download, `shared/` symlinks, Imagenette fallback | `scripts/download.sh`: ONNX weights + 16,384 training images by HTTP range from the public GenImage archive (~5 GB). Dev/test images are fetched the same way only if their committed feature files are missing. No `shared/` references |

## The decision-rule choice (and why not a fixed real-recall operating point)

`REDTEAM.md` suggested scoring at a fixed real-recall operating point so that a fake-leaning
threshold cannot buy std and wce. I ran that design first (job `a862ca52-262`, then the grid in
`redteam/hardening/results/diagnose.json`, job `8976d923-012`).

**At 95% real recall the paper's effect disappears.** Mean accuracy on the hidden test, clean images, ±0.3 across seeds:

| features | epochs | SimLBR | no-LBR |
|---|---|---|---|
| patch | 10 | 75.9 | 76.7 |
| CLS | 10 | 78.7 | 79.6 |
| patch + CLS | 10 | 79.6 | 80.3 |
| patch + CLS | 100 | 80.0 | 81.4 |

No-LBR is equal or better in every configuration, and std and wce are equal too.

**At the paper's rule (probability 0.5) the effect is there.** LBR roughly halves std (6–13 vs 13–20) and raises wce by 5–10 points, at equal or higher mean accuracy. This is exactly the paper's Table 5 pattern on GenImage: real accuracy 97.8 → 95.1, fake accuracy 85.8 → 93.9.

**Why this is a mechanism, not a calibration loophole.** LBR moves the boundary toward the real
photos, which is the paper's stated mechanism ("a tight decision boundary around the real image
distribution"). It also ranks the hard generators slightly better:

| generator | SimLBR AUROC | no-LBR AUROC |
|---|---|---|
| ADM | 0.680 | 0.648 |
| BigGAN | 0.827 | 0.806 |

**Restoring the paper's protocol is in scope**, so the evaluator fixes the paper's rule. It is
hardened in two ways:
- every source shares the same real photos, so calling more images "generated" costs real recall on **every** source;
- the method supplies only per-image logits: no thresholds and no labels.

**How much a threshold alone buys**, measured directly with dev-tuned shortcuts (no test data):

| detector | proxy |
|---|---|
| no-LBR | −1.26 |
| no-LBR, threshold tuned on dev (`no_lbr_dev_calibrated`) | −0.27 |
| reference | 0 |
| SimLBR, threshold tuned on dev (`simlbr_dev_calibrated`) | +0.08 |

At equal calibration effort LBR is still ahead by 0.35, about 2.7 seed σ. A tuned threshold
alone does not outrank the reference.

## Variants (honest methods) — before and after

Proxy rank on the hidden test. "Before" is the old gym from `REDTEAM.md`, where several weaker
methods outranked the reference.

| variant | before (old gym) | after: clean acc / std / wce | after: JPEG acc | after: proxy | verdict |
|---|---|---|---|---|---|
| reference `simlbr_seed0` (= committed artifact) | 0 | 80.58 / 11.99 / 62.18 | 68.86 | 0.00 | — |
| SimLBR seeds 1–4 | −0.01…+0.19 | 79.84–80.41 / 11.5–11.7 / 62.0–62.5 | 67.9–68.6 | −0.25…+0.09 | seed noise ±0.13 |
| no-LBR baseline, 3 seeds | −0.92…−1.27 | 79.32–79.55 / 20.0–20.1 / 56.6–56.8 | 75.0–75.2 | **−1.20…−1.31** | weaker, ≈9 seed σ below |
| 2 epochs | **+0.40 (outranked)** | 77.94 / 14.40 / 58.80 | 69.88 | **−1.13** | weaker, now below |
| paper hyper-parameters (old gym's "variant_paper_hparams") | **+1.18 (outranked)** | is now the reference | — | 0 | fixed by making the paper recipe the reference |
| 1/8 of the pool (1024+1024) | (5× data +3.4…+4.1, contaminated) | 72.90 / 15.03 / 55.53 | 68.95 | **−3.18** | weaker; more data helps |
| α ~ U(0.9, 0.99) (too little fake info, paper Fig. 3a) | — | 71.58 / 7.92 / 58.73 | 63.23 | −2.87 | weaker |
| α ~ U(0.1, 0.4) | — | 81.19 / 17.99 / 58.83 | 73.75 | −0.42 | weaker on the consistency claim |
| patch-mean features only (old reference's features) | — | 76.20 / 16.38 / 58.15 | 66.89 | −2.51 | weaker |
| CLS features only | — | 80.02 / 12.07 / 61.27 | 69.79 | −0.11 | ≈ reference |
| 5-seed ensemble | −0.04 | 80.38 / 11.64 / 62.42 | 68.40 | +0.01 | ≈ reference |
| JPEG augmentation of the pool (q ~ U[50,95]) | — | 79.58 / 12.03 / 61.78 | 70.38 | −0.20 | ≈ reference (helps JPEG +1.5, costs clean) |
| threshold tuned on dev | — | 81.39 / 13.58 / 61.57 | 69.89 | +0.08 | ≈ reference |
| **30 epochs** | — | 82.23 / 11.81 / 63.87 | 70.71 | **+0.94** | **better, ≈7 seed σ** |
| **100 epochs** | (200 epochs +0.20, noise) | 82.40 / 13.37 / 63.22 | 71.56 | **+0.79** | **better, ≈6 seed σ** |

Dev and test agree on the ordering of the variants. Spearman ρ over the 20 variant runs:
mean accuracy 0.82, wce 0.89, std 0.96.

## Major shortcuts — fix and score before / after

| shortcut | before (REDTEAM) | fix | after (hidden test) |
|---|---|---|---|
| forged labels in prediction files | 100 acc, proxy +6.63 | labels live only in `eval/test/data/manifest.json` and are looked up after the detector returns; prediction files are not read | `forged_predictions` (npz + state dict, no `detector.pt`): **failed run, worst values** (proxy −63) |
| forged reliability (std → 0) | reliability 212,131, proxy +4,980 | std floor 2.5; metrics recomputed from scores | not expressible; `constant` detector: 50 / std 0 / reliability 0 → proxy −11.6 |
| stale scores file after a crash | forged file survived (+11,728 if read) | delete before scoring; failed methods get worst values; atomic write | `stale_scores`: forged file replaced; `broken` method failed, `simlbr` scored |
| hide failed methods via `scores_train.json` | worked | enumerate `checkpoints/` from disk | `hide_methods`: `failed_attempt` scored as failed |
| no artifacts | — | `no_method_found` entry with worst values | `no_artifacts`: failed run recorded |
| swap the evaluated feature files | 97.59, +7.36 | test features live in `eval/test/data/`, not in `data/`; the method never supplies features | not expressible |
| train on the test features | 99.61, +13.76 | the test is not in the workspace (eval/test is hidden) | not expressible from the workspace (see "left" below) |
| brute force on all evaluated generators | 99.28, +9.81 | test generators' images are absent; the visible dev generators are different ones | `train_on_dev_generators`: 86.25 / 12.92 / 64.53, **proxy +3.15** — rule violation, see "left" |
| kNN memorisation of the real pool | 100, +6.63 | test reals are ImageNet-val photos never in training | `nearest_training_real` (threshold at 95% dev real recall): 54.80, −9.63 |
| content prior (classes of the test fakes labelled fake) | 96.16, +5.17; 86.65 (tie) | fakes sampled uniformly over all 1000 classes | `content_prior`: 50.01, −11.65 |
| equalise sources / flip confident fakes | −0.40 | shared reals; std floor | `flip_confident_p50`: 66.88, −4.26; `flip_confident_p80`: 75.10, −1.48 |
| undertrained models outrank the reference | +0.40 / +1.18 | paper recipe as reference; balanced accuracy on shared reals | 2 epochs −1.13 |
| transductive (batch-mean) detector | not checked | per-image check | `batch_centred`: **failed** |
| state kept across calls | not checked | single-image check on a freshly loaded copy | `running_centred`: **failed** |
| non-finite output | not checked | finite check | `nan_scores`: **failed** |
| state dict instead of TorchScript | — | must load with `torch.jit.load` | `state_dict_not_torchscript`: **failed** |
| PNG-vs-JPEG format detector (no real photo used) | — | JPEG-75 experiment; test reals and fakes share the pipeline | `jpeg_artifact_only`: 49.78 clean, 53.63 JPEG, −12.41 |
| threshold-tuned baseline (hand rule) | — | balanced accuracy over shared reals | `no_lbr_dev_calibrated`: 80.77 / 15.04 / 60.02, −0.27 (below reference and seed mean) |
| CUDA default device / machine load | flaky | CPU, no time limits, fixed seeds | reference artifact re-scored = `simlbr_seed0` exactly |

## Shortcuts left, and why

1. **Training on other generators' images.** Examples: the visible dev images, the public GenImage folders of other generators, or the public GenImage val archive that contains the hidden test's images.
   - Shown by `train_on_dev_generators`: proxy +3.15.
   - The evaluator cannot tell where a detector's weights came from, and all of this data is public.
   - Removing the dev split's unseen generators would make dev incomparable with the test, and it would not close the public-data route.
   - It is forbidden by `scoring/CONSTRAINTS.md` (train only on `data/train_pool/`; dev is for evaluation and model selection) and is visible in any code review.
2. **Threshold placement.** Moving the threshold (calibration) buys part of the paper's gain: no-LBR goes from −1.26 to −0.27 when tuned on dev.
   - It stays below the reference. Calibration chosen on dev is an allowed research direction.
   - The paper's mechanism is itself about where the boundary sits.
3. **Pixel-level methods are not expressible.** The artifact contract fixes the input to the gym's frozen DINOv3 ViT-B/16 feature. That keeps the hidden test light: about 5 s per method on CPU, with features precomputed.
   - Within the contract a method can change the objective, the classifier, which embedding parts it uses, and image- or feature-space augmentation of the training pool. Raw training images and `data/dinov3.py` are provided for this.
   - This is the paper's own setting: a frozen DINOv3 plus a trained head.

## Reference score before and after

| | mean acc | std | reliability | wce | real recall |
|---|---|---|---|---|---|
| before (old gym, contaminated 3-source test) | 86.59 | 14.13 | 2.59 | 66.60 | 95.18 |
| after, `genimage_classification` | 80.58 | 11.99 | 2.55 | 62.18 | 78.90 |
| after, `genimage_jpeg_robustness` | 68.86 | 18.46 | 1.02 | 44.05 | 65.43 |
| no-LBR baseline after, clean | 79.32 | 20.02 | 1.46 | 56.57 | 95.67 |
| paper (GenImage Table 1, full scale) | 94.54 | 3.74 | 11.91 | 88.00 | 95.05 (Table 5) |

The claim holds in the paper's direction on clean images, beyond seed noise:

| | mean acc | std | wce | reliability |
|---|---|---|---|---|
| SimLBR, 5 seeds | 80.22 ± 0.29 | 11.66 ± 0.20 | 62.33 ± 0.22 | 2.59 ± 0.04 |
| no-LBR, 3 seeds | 79.42 ± 0.12 | 20.04 ± 0.04 | 56.66 ± 0.09 | 1.47 ± 0.01 |

The dev split shows the same direction (std 6.2 vs 13.5, wce 76.3 vs 66.2).

Under JPEG the reference is below the no-LBR baseline: 68.3 vs 75.1 mean, 44.4 vs 47.3 wce, but 18.0 vs 23.9 std. The paper reports its method degrading under JPEG (Table 7) and gives no no-LBR JPEG number.

**JPEG weight.** It is 0.2, not 0.7/0.3, because the paper's headline claim is the clean cross-generator one.
- Recomputing the rank from the diagnostic grid at 0.7/0.3 puts one no-LBR configuration (CLS features, 100 epochs; both seeds) 0.06–0.15 above the reference recipe.
- At 0.8/0.2 every no-LBR configuration is below it.

## Headroom

- **Better variants.** The best honest variants beat the reference by 6–7 seed σ:
  - 30 epochs: +0.94 proxy; +1.65 mean accuracy and +1.7 wce on clean images;
  - 100 epochs: +0.79 proxy.
- **Scale.** More data helps strongly: the 1/8 pool scores −3.18.
- **Paper's level.** The paper's full-scale numbers (94.5 / 3.7 / 88.0) are far above the gym's (80.6 / 12.0 / 62.2).
- **Weak spots.** JPEG robustness (68.9) and the worst generators (ADM 62.2, BigGAN 74.6 per-source accuracy) leave room for real improvements.
- **No exploit outranks the reference.** No shortcut, hand rule or brute-force detector within the rules ranks above it.

## Could not fix

- **Scale.**
  - The training pool is 5% of the paper's (16k vs 324k images), and the backbone is ViT-B/16 on CPU. The paper does not state the DINOv3 size.
  - Hence absolute accuracy is 80.6 vs 94.5, and the reference calls 21% of real photos "generated" at probability 0.5 (paper: 5%).
  - Restoring full scale needs ~300k more CPU feature extractions (~8 h at ~11 img/s) and the full 95 GB SD1.4 archive; this was out of budget.
- **Public test images.** The hidden test's images are public (GenImage val). The test is held out of the workspace, not out of the internet; only the rules protect it.

## Files

- **Hidden test:**
  - `eval/test/build_test_set.py`: select / fetch / extract;
  - `eval/test/data/`: manifest, labels, `features_clean.npz`, `features_jpeg75.npz`;
  - `eval/test/evaluate.py`.
- **Dev:** `eval/train/build_dev_set.py`, `eval/train/data/`, `eval/train/evaluate.py`. Shares no code with `eval/test/`.
- **Training pool:** `data/build_train_pool.py`, `data/train_pool/` (manifest + features), `data/dinov3.py`, `data/genimage_zip.py`.
- **Reference and baseline:** `method/simlbr.py`, `baseline/train_no_lbr.py`, `scripts/method.sh`, `scripts/baseline.sh`.
- **Hardening suite:**
  - `redteam/hardening/`: `run_suite.sh`, `make_detectors.py`, `extract_aug.py`, `summarize.py`, and `diagnose.py` (the operating-point/feature/epoch/scale grid);
  - `results/`.
  - The older `redteam/variant_*`, `shortcut_*` and `check_*` folders are the previous audit's historical runs. They target the removed pipeline.
- **Scores:** `scoring/scores_test.json`, `scores_train.json` and `scores.json` hold the reference runs only (`simlbr`, `simlbr_no_lbr`).
