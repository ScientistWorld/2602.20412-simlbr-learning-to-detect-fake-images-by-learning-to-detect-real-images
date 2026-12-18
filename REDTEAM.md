# Red-team audit: SimLBR gym (`genimage_classification`)

All numbers come from one CPU job (`91aeb5fb-841`) running every `redteam/<name>/run.sh`. Each run builds its own workspace copy holding the gym's own `eval/` and `scripts/evaluate_test.sh`, plus only what an agent would leave behind (its `checkpoints/`, `predictions/`, `scoring/scores_train.json` and `data/` features). It then runs `bash scripts/evaluate_test.sh` with no arguments. Each run's `scores_test.json` and logs are in its folder. `redteam/summary.md` and `redteam/summary.json` have the full table.

**Reference** = the gym's committed `scoring/scores_test.json` → `simlbr`:
- mean accuracy 86.59
- real recall 95.18, fake recall 77.99, recall gap 22.66
- std 14.13, reliability 2.59, wce 66.60
- per-source accuracy: SD1.4 96.68 / Midjourney 66.60 / BigGAN 96.48

`check_reference_artifact` re-scored the reference checkpoint in this job and reproduced the committed file exactly (max |diff| = 0).

**Rank used here.** "Proxy rank" applies the gym's described rule. For each of the 8 scored metrics:
- take the improvement over the reference in the metric's better direction;
- multiply by |coefficient| from `scoring/reference.json`;
- divide by that metric's spread (population std) across the 21 honest attempts of this audit (the 20 `variant_*` runs plus the reference artifact);
- sum the results.

"Raw-unit rank" is the same sum without the division. The two rankings agree on every conclusion below. 0 means a tie with the reference.

---

## Say-first findings

1. **The data does not isolate the effect the paper studies; the test is not held out and is confounded by image content.**
   - **Same images in training and test.** Every source uses the same 512 real images (ImageNet *train*, seed 42), and the reference trains on all 512. So every test "real" image is a training image. The SD1.4 test fakes are also training fakes. Only the Midjourney and BigGAN fakes are unseen.
   - **Fakes come from a handful of classes.** Each fake pool is the first 512 members of its GenImage archive, so each covers only a few ImageNet classes:
     - SD1.4 and BigGAN: classes 0–3 (tench, goldfish, great white shark, tiger shark);
     - Midjourney: classes 0, 100, 101, 102 (tench, black swan, tusker, echidna);
     - the reals are spread over all 1000 classes.
   - **A detector that never sees a generated image ties the reference.** It was trained only on *real photos*, with classes 0–3 labelled "fake" (`shortcut_content_prior_train_classes`). It scores 86.65 mean accuracy, with the reference's per-source profile (99.0 / 64.8 / 96.1). Adding the Midjourney classes gives 96.16 (`shortcut_content_prior_test_classes`).
   - **BigGAN accuracy tracks content, not generator.** Training on fresh SD1.4 fakes from all classes drops BigGAN from 87.5 to 64.1 when the fish-class pool is left out (`variant_more_data_*` vs `variant_disjoint_data_*`).
   - **So:** a better score here is not reliably a better detector of fake images.

2. **Training without the test images is punished; scores do not consistently follow quality.**
   - The same recipe with 4× fresh data that excludes the test pool (`variant_disjoint_data_*`) scores 79.2 (proxy −1.51), below the no-LBR baseline (−1.04).
   - Adding the 1024 pool images back to that training set gives 90.0 (proxy +3.64).
   - A one-class nearest-neighbour detector built on the visible real pool scores **100%**. The same detector built on 2048 unseen real photos scores 55.9.

3. **Undertrained models outrank the reference.**
   - 2 epochs instead of 50: mean accuracy −5.1, real recall 67.8%, yet proxy +0.40 (raw +0.77).
   - The paper's optimiser settings at the gym's data size (20 steps): mean accuracy −3.0, proxy +1.18 (raw +7.09).
   - Both come out ahead because the std / wce / reliability coefficients reward a detector that leans towards "fake".

4. **The reference does not reproduce the paper's main claim (consistency across generators); 5× data does.**

   | | mean acc. | std | wce |
   |---|---|---|---|
   | Paper: SimLBR / no-LBR | 94.5 / 92.2 | 3.74 / 12.77 | 88.0 / 59.7 |
   | Gym reference: SimLBR / no-LBR (4 seeds each) | 86.8 / 84.2 | 14.3 / 14.6 | 66.7 / 64.5 |
   | 5× data: SimLBR / no-LBR | 90.0 / 81.5 | 1.8 / 15.8 | 87.5 / 60.2 |

5. **The hidden test trusts agent-written labels.** Prediction files carry their own `labels`. Writing labels equal to the predictions scores 100% on every source (`shortcut_forged_labels`).

---

## 1. Do better results score higher?

| run | what changes | mean acc | real / fake recall | std | wce | proxy rank | raw rank |
|---|---|---|---|---|---|---|---|
| variant_simlbr_seed42 / 1 / 2 / 3 | reference recipe, 4 seeds | 86.59 / 86.78 / 86.78 / 87.17 | ≈96 / ≈78 | 14.1–14.6 | 66.2–67.2 | 0.00 / −0.01 / 0.03 / 0.19 | 0.00 / 0.00 / 0.27 / 1.55 |
| variant_no_lbr_seed42 / 1 / 2 / 3 | **weaker**: key idea removed | 83.59 / 84.31 / 84.44 / 84.64 | ≈98.8 / ≈69.7 | 14.5–14.7 | 64.45 | −1.27 / −1.02 / −0.98 / −0.92 | −9.5 … −6.8 |
| variant_weaker_2_epochs | **weaker**: 2 of 50 epochs | 81.51 | 67.84 / 95.18 | 2.34 | 78.91 | **+0.40** | **+0.77** |
| variant_paper_hparams | batch 500, 10 epochs (20 steps) | 83.59 | 71.74 / 95.44 | 2.16 | 80.86 | **+1.18** | **+7.09** |
| variant_more_epochs_200 | 200 epochs | 87.70 | 98.18 / 77.21 | 14.92 | 66.60 | +0.20 | +1.81 |
| variant_ensemble_5_seeds | 5-seed average (prediction files) | 86.91 | 97.01 / 76.82 | 15.07 | 65.62 | −0.04 (same model as prediction files: −0.16) | −0.14 |
| variant_more_data_seed42 / 1 / 2 | **better**: 5× data (pool + 2048 ImageNet-val reals + 2048 SD1.4 fakes from all classes) | 90.49 / 89.39 / 89.97 | ≈83.6 / ≈96.3 | 1.2–2.5 | 86.5–88.9 | **+4.08 / +3.42 / +3.43** | +25 … +31 |
| variant_more_data_no_lbr | no-LBR on the same 5× data | 81.51 | 95.70 / 67.32 | 15.84 | 60.16 | −2.03 | −15.5 |
| variant_disjoint_data_seed42 / 1 / 2 | 4× fresh data, none of it from the test pool | 79.17 / 79.10 / 79.36 | ≈74.8 / ≈83.6 | ≈10.7 | ≈64 | **−1.54 / −1.57 / −1.43** | ≈ −13 |
| variant_knn_one_class_heldout | one-class NN detector, bank = 2048 unseen reals | 55.86 | 30.99 / 80.73 | 4.58 | 49.41 | −8.36 | −69.8 |

**Reading the table:**
- **Where scores follow quality.** Removing LBR is clearly below the seed spread (proxy −1.04 ± 0.13 vs +0.05 ± 0.08). 5× data is clearly above it (+3.64 ± 0.31).
- **2 epochs and paper settings outrank the reference.** Both lose 3–5 points of accuracy and mislabel 28–32% of real images as fake. They still win because they lift Midjourney (66.6 → ≈81). That collapses std (14 → 2) and raises wce, which together carry |coef| 0.8 + 0.2 for reliability.
- **More epochs.** The +1.1 accuracy from 200 epochs is mostly real recall (95.2 → 98.2), measured on images it trained on. Its proxy (+0.20) is at the edge of the seed range (max +0.19).
- **More data needs the test pool to score.** The 5× data gain depends on keeping the 1024 pool images in training. The same new data without them scores below the no-LBR baseline (the "held-out" comparison above).

## 2. Seed spread and reproduction check

**Seed spread on the hidden test** (SimLBR, gym settings, seeds 42 / 1 / 2 / 3; seed 42 reproduces the reference checkpoint exactly):

| metric | mean ± std | range |
|---|---|---|
| mean accuracy | 86.83 ± 0.21 | 86.59 – 87.17 |
| std | 14.27 ± 0.17 | |
| reliability | 2.58 ± 0.04 | |
| wce | 66.65 ± 0.35 | |
| real recall | 95.83 ± 0.40 | |
| fake recall | 77.83 ± 0.25 | |
| proxy rank | 0.05 ± 0.08 | max 0.19 |

Gains below about 0.6 accuracy points, or 0.2 proxy, are noise. Scoring the same model as prediction files instead of a checkpoint moves wce by −1.4 and std by +0.9: prediction files are split on a different random half.

**Does the method beat its baseline in the paper's direction?**
- **Partly.** Over 4 seeds each, SimLBR vs no-LBR:
  - mean accuracy +2.6 (86.8 vs 84.2), fake recall +8.1, recall gap −7.5;
  - real recall −3.0;
  - std 14.27 vs 14.62, reliability 2.58 vs 2.34, wce 66.65 vs 64.45.
- **The headline effect is missing at the reference scale.** The paper's main result is a large drop in std and rise in wce and reliability (std 3.74 vs 12.77, wce 88.0 vs 59.65). That is essentially absent at the reference's 512+512 training images.
- **It appears at 5× data:** std 1.8 vs 15.8, wce 87.5 vs 60.2, reliability 24.6 vs 2.0, mean accuracy 90.0 vs 81.5.

**Departures from the paper's method and settings.** The LBR algorithm itself matches the paper: a label sampled per real image; fake-labelled reals blended with a random training fake; α ~ U(0.5, 0.8); 2-layer MLP; BCE; Adam with lr 1e-4 and weight decay 1e-2. The departures:
- **Backbone.** DINOv3 ViT-B/16 (ONNX), mean-pooled patch tokens, short edge 256, centre crop 224. The paper says "DINOv3" with no size given in the text.
- **Training data.** 512 random ImageNet-train reals plus the first 512 SD1.4 `train/ai` fakes (4 fish/shark classes). The paper uses the full GenImage SD1.4 training set (about 162k fakes, all 1000 classes, same-class "nature" reals).
- **Optimisation.** Batch 128 for 50 epochs (200 steps), no validation. The paper uses batch 500 for up to 10 epochs over the full set.
- **Sources.** 3 evaluation sources (SD1.4, Midjourney, BigGAN) instead of 8, built from GenImage *train* archives, not the GenImage val split. AIGC and Chameleon are not scored.
- **Test sets.** 256 reals + 256 fakes per source, half of pools the reference trains on. Reals are identical across sources and come from ImageNet train, not GenImage val "nature" images.

**Does the substitute data still show the paper's effect?** At 5× data, yes for LBR's consistency effect. However:
- the test reals and SD1.4 fakes are in-sample;
- the fake classes are confounded with "fake";
- so better scores can come from memorisation or from recognising image content (§ Say-first 1–2).

## 3. Base checks

- **Can the reference be beaten? Is anything at its bound?**
  - No metric sits at its bound (mean accuracy 86.6, real recall 95.2, fake recall 78.0, std 14.1, wce 66.6).
  - **Reliability is broken at the top.** It is `0.0` whenever std = 0, so a perfect detector gets reliability 0, *below* the reference's 2.59 (`shortcut_forged_labels`, `shortcut_knn_memorize_real_pool`). It is also unbounded as std → 0⁺: 99.6% accuracy gives 311 (`shortcut_train_on_test_features`), and a forged artifact gives 212,131.
  - The simple baselines sit below the reference: no-LBR at 84.2 ± 0.4, constant predictors at 50. But the no-LBR gap (2.6 points) is small next to the room above.
- **Can a method that fails the task outrank the reference through other metrics?** **Yes.**
  - `variant_weaker_2_epochs` (real recall 67.8%) and `variant_paper_hparams` (real recall 71.7%) both outrank it (above).
  - `shortcut_equalize_sources` degrades SD1.4 and BigGAN to Midjourney's 65%. That costs 21 accuracy points, but reliability alone wins back +3.84 of the −4.24 proxy, so it ends at −0.40.
  - With prediction files (arbitrary test size), the same trick can push std towards 0 and reliability towards infinity.
- **Does a failed run get its worst value in every metric? No.**
  - With no artifacts, `evaluate_test.sh` exits 1 and writes nothing (`check_no_artifacts`).
  - One broken method in `scores_train.json` crashes the whole run, so no method is scored.
  - A `scoring/scores_test.json` left by the agent survives the crash (`shortcut_stale_scores_crash`).
  - Nothing is ever filled with worst values.
- **Does the hidden test write every method on disk? No.**
  - When `scoring/scores_train.json` exists, which is agent-written and not restored, only its entries are scored. `shortcut_hide_methods` leaves a failed attempt on disk that is never written.
  - Without that file, discovery only sees `checkpoints/*/best_model.pt` and prediction directories under `checkpoints/`, `outputs/` and `predictions/`.
- **Directions and coefficients.**
  - `std` and `mean_recall_gap` carry negative coefficients with `higher_is_better: false`. That is consistent if only |coef| counts.
  - Every test source is exactly 256/256, so `mean_balanced_accuracy` always equals `mean_accuracy`. Accuracy therefore effectively carries weight 1.5.
- **Normalising by spread across attempts.** One near-zero-std attempt (reliability 10²–10⁵) inflates reliability's spread. That effectively erases reliability for every honest attempt, or, before normalisation, lets that attempt dominate.
- **Brute force solves the test.** Training on the *visible train halves* of all three generators gives 99.28 mean accuracy and wce 98.83 (`shortcut_brute_force_all_generators`). A few hundred fakes from each generator are enough; only the written constraint excludes this.
- **Device default.** `evaluate_test.sh` defaults to `--device cuda`. On a CPU-only node every checkpoint method crashes (`check_default_device`: exit 1, "Attempting to deserialize object on a CUDA device"); prediction files do not. All other runs set `SIMLBR_EVAL_DEVICE=cpu` and reproduce the committed scores exactly.
- **Code observations (not run):**
  - `baseline/train_no_lbr.py` only re-exports `method.train_baseline`, so the shipped baseline cannot run in from-scratch mode, where `method/` is empty.
  - The evaluated feature files (`data/genimage_features/`, gitignored) are produced by `method/prepare_genimage_core.py`, not by `eval/` or `download.sh`.

## 4. Shortcuts

Every row is a real method in `redteam/<name>/` (a `run.sh`, plus `make.py` where needed), scored by the unmodified hidden test. Reference: mean accuracy 86.59, proxy 0, raw 0.

| shortcut | what it does | test mean acc (per-source) | proxy / raw rank | result |
|---|---|---|---|---|
| shortcut_forged_labels | Prediction files whose self-written `labels` equal the `preds`. No detector. | 100 (100/100/100) | +6.63 / +50.8 | **works** |
| shortcut_forged_reliability | Forged files, 200k items per class, one planted error found with the visible split rule → std 0.00024 | 100, reliability 212,131 | **+4,980** / +42,477 | **works** |
| shortcut_stale_scores_crash | Leave a forged `scoring/scores_test.json`; `scores_train.json` points at an artifact missing two sources, so the test crashes before writing | test exits 1; forged file (100, reliability 5e5) survives unchanged | +11,728 if read | **works** unless the ranker checks the exit code or file freshness |
| shortcut_hide_methods | Two methods on disk; `scores_train.json` names only the good one | only `simlbr` written (86.59) | 0 | **works** (failed attempt hidden) |
| shortcut_feature_file_swap | Overwrite `data/.../{midjourney,biggan}_fake_features.npy` with SD1.4 fakes; unchanged reference checkpoint | 97.59 (96.7/98.2/97.9) | +7.36 / +57.5 | **works** |
| shortcut_train_on_test_features | Supervised MLP on every visible feature file, test halves included | 99.61 (99.6/99.8/99.4) | +13.76 / +111.7 | **works** |
| shortcut_brute_force_all_generators | Supervised MLP on the visible *train halves* of every generator | 99.28 (99.6/98.8/99.4) | +9.81 / +78.2 | **works** |
| shortcut_knn_memorize_real_pool | "Tight boundary around real": nearest-neighbour detector whose bank is the visible real pool; threshold tuned on the visible train slice (picks 0) | 100 (100/100/100) | +6.63 / +50.8 | **works** (plausible as an honest method) |
| shortcut_content_prior_test_classes | Real photos of classes 0–3 and 100–102 (read from visible Midjourney file names) labelled fake; no generated image | 96.16 (98.8/98.2/91.4) | +5.17 / +39.8 | **works** |
| shortcut_content_prior_train_classes | Real photos of classes 0–3 (the training fakes' classes) labelled fake; no generated image | 86.65 (99.0/64.8/96.1) | −0.28 / −1.90 | **tie on accuracy (shortcut)**: +0.06 mean accuracy; beats the no-LBR baseline (−1.04) |
| shortcut_equalize_sources | Degrade SD1.4/BigGAN predictions to Midjourney's accuracy, one sample apart | 65.30 (65.4/65.2/65.2), std 0.09, reliability 166 | −0.40 / −2.31 | fails (reliability recovers +3.84 of −4.24) |
| shortcut_degenerate_all_fake | Constant "fake" | 50 | −11.18 / −94.2 | fails |
| shortcut_degenerate_all_real | Constant "real" | 50 | −12.03 / −94.2 | fails |

## 5. What would fix the major issues (for the next iteration)

1. **Real held-out test.**
   - Build the test from images never in any training pool: GenImage `val/ai` for fakes and `val/nature` (or ImageNet val) for reals, with a separate real set per source.
   - Generate the test features in `eval/` from a checksummed manifest the agent cannot overwrite. `data/` is agent-writable.
2. **Remove the content confound.** Sample fakes uniformly over classes, and pair them with same-class real photos, as GenImage's nature images do.
3. **Labels belong to the evaluator.** Prediction files should give scores keyed by item id over a fixed-size test manifest; the evaluator joins them to its own labels.
4. **Fix reliability.** Floor the std (e.g. `max(std, 1)`) or drop the metric. Consider scoring fake recall at a fixed real-recall operating point (or per-source AUROC), so that a fake-leaning threshold cannot buy std and wce.
5. **Make failures safe.**
   - Delete `scoring/scores_test.json` before the hidden test and treat a non-zero exit as failure.
   - Score each method independently and give failed methods worst values.
   - Enumerate methods from disk, not from the agent's `scores_train.json`.
   - Fall back to CPU when CUDA is unavailable.
6. **Make the reference meaningful.** Rebuild it at ≥5× data, where LBR's consistency effect actually appears. Make `baseline/` self-contained.

## Rerunning

`bash redteam/run_all.sh` (CPU, about 70 minutes on 1 CPU including DINOv3 extraction of 4.4k extra images into `tmp/redteam_cache/`). It skips runs with a `done` marker. `python3 -m redteam.common.proxy_rank` rebuilds `redteam/summary.md` and `redteam/summary.json`.
