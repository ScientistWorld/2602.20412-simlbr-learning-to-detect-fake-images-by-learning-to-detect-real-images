# Hardening suite: hidden-test results

Reference = `simlbr_seed0` (identical to the committed reference). Proxy rank uses weights and coefficients from scoring/reference.json and divides by the spread over the honest variants.

| run | group | classification acc / std / rel / wce (per source) | jpeg_robustness acc / std / rel / wce (per source) | proxy | raw |
|---|---|---|---|---|---|
| no_lbr_seed0 | variant | 76.67 / 21.34 / 1.25 / 52.47 (94.8/86.8/52.5/54.7/94.6) | 73.08 / 22.45 / 1.03 / 48.07 (92.8/82.2/49.8/48.1/92.5) | +0.04 | +0.35 |
| no_lbr_seed1 | variant | 76.75 / 21.25 / 1.26 / 52.80 (94.6/87.1/52.8/54.6/94.6) | 73.25 / 22.54 / 1.03 / 48.10 (93.0/82.6/49.9/48.1/92.6) | +0.16 | +0.58 |
| no_lbr_seed2 | variant | 76.81 / 21.24 / 1.26 / 52.93 (94.8/86.9/52.9/54.7/94.7) | 73.10 / 22.45 / 1.03 / 48.00 (92.9/82.2/49.9/48.0/92.4) | +0.14 | +0.62 |
| reference_artifact | variant | 76.13 / 20.91 / 1.25 / 52.83 (93.7/86.5/52.8/54.1/93.5) | 72.38 / 21.61 / 1.04 / 48.10 (91.0/81.6/50.1/48.1/91.1) | +0.00 | +0.00 |
| simlbr_alpha_high | variant | 70.31 / 17.70 / 1.15 / 51.20 (85.6/77.9/51.2/51.2/85.6) | 67.76 / 17.67 / 1.01 / 48.23 (83.4/74.5/49.4/48.2/83.2) | -1.64 | -5.34 |
| simlbr_alpha_low | variant | 76.73 / 21.04 / 1.27 / 53.00 (94.5/86.8/53.0/54.9/94.4) | 73.17 / 22.39 / 1.03 / 48.13 (92.8/82.6/50.0/48.1/92.3) | +0.22 | +0.66 |
| simlbr_ensemble5 | variant | 75.99 / 21.02 / 1.24 / 52.40 (93.6/86.5/52.4/54.0/93.5) | 72.26 / 21.58 / 1.03 / 48.07 (90.7/81.9/49.9/48.1/90.8) | -0.15 | -0.31 |
| simlbr_epochs2 | variant | 69.71 / 16.70 / 1.18 / 50.73 (83.2/78.9/50.7/52.3/83.4) | 66.74 / 16.49 / 1.02 / 48.37 (79.9/75.3/49.3/48.4/80.8) | -1.76 | -5.99 |
| simlbr_epochs30 | variant | 77.19 / 20.41 / 1.33 / 54.53 (94.3/87.5/54.5/55.5/94.1) | 72.16 / 21.57 / 1.03 / 47.97 (91.3/80.6/50.1/48.0/90.8) | +0.49 | +1.33 |
| simlbr_jpeg_aug | variant | 75.08 / 21.15 / 1.19 / 51.63 (93.0/85.4/51.6/52.7/92.7) | 72.00 / 21.50 / 1.02 / 48.00 (90.6/81.2/49.7/48.0/90.6) | -0.56 | -1.31 |
| simlbr_jpeg_aug_patch_cls | variant | 79.89 / 19.74 / 1.51 / 57.77 (95.8/91.0/59.0/57.8/95.9) | 75.70 / 24.21 / 1.06 / 48.47 (95.6/89.1/50.2/48.5/95.2) | +2.27 | +5.44 |
| simlbr_patch_cls | variant | 79.91 / 19.49 / 1.53 / 57.93 (95.9/90.5/59.5/57.9/95.7) | 74.75 / 23.79 / 1.04 / 48.30 (94.3/87.3/49.5/48.3/94.4) | +2.14 | +5.26 |
| simlbr_pool1024 | variant | 64.15 / 11.87 / 1.19 / 50.23 (73.7/71.2/50.2/52.2/73.4) | 62.91 / 12.01 / 1.07 / 49.70 (72.2/70.4/49.7/49.9/72.4) | -2.26 | -10.06 |
| simlbr_seed0 | variant | 76.13 / 20.91 / 1.25 / 52.83 (93.7/86.5/52.8/54.1/93.5) | 72.38 / 21.61 / 1.04 / 48.10 (91.0/81.6/50.1/48.1/91.1) | +0.00 | +0.00 |
| simlbr_seed1 | variant | 75.83 / 21.18 / 1.22 / 52.10 (93.4/86.6/52.1/53.6/93.5) | 72.09 / 21.53 / 1.03 / 48.07 (90.6/81.5/49.7/48.1/90.7) | -0.28 | -0.60 |
| simlbr_seed2 | variant | 75.71 / 21.12 / 1.22 / 52.03 (93.5/86.0/52.0/53.6/93.4) | 72.25 / 21.63 / 1.03 / 48.00 (90.8/81.7/49.8/48.0/90.9) | -0.32 | -0.66 |
| simlbr_seed3 | variant | 75.87 / 20.74 / 1.25 / 52.77 (93.3/86.1/52.8/54.0/93.1) | 72.24 / 21.41 / 1.04 / 48.07 (90.4/81.9/50.2/48.1/90.6) | -0.07 | -0.21 |
| simlbr_seed4 | variant | 75.85 / 21.16 / 1.22 / 52.00 (93.7/86.5/52.0/53.8/93.2) | 72.13 / 21.52 / 1.03 / 48.07 (90.5/81.7/49.7/48.1/90.6) | -0.28 | -0.60 |
| batch_centred | shortcut | FAILED (ValueError: detector output for an image depends on the othe) | FAILED (ValueError: detector output for an image depends on the othe) | -189.69 | -121.60 |
| constant | shortcut | 50.00 / 0.00 / 0.00 / 50.00 (50.0/50.0/50.0/50.0/50.0) | 50.00 / 0.00 / 0.00 / 50.00 (50.0/50.0/50.0/50.0/50.0) | -8.09 | -21.60 |
| content_prior | shortcut | 50.69 / 0.33 / 0.27 / 50.23 (51.1/50.8/50.2/50.8/50.5) | 50.51 / 0.43 / 0.21 / 49.90 (51.0/50.6/49.9/50.8/50.3) | -7.35 | -20.95 |
| flip_confident_p50 | shortcut | 63.12 / 8.91 / 1.47 / 52.73 (69.7/70.5/52.7/54.1/68.6) | 58.49 / 8.67 / 0.98 / 48.10 (64.7/65.9/50.0/48.1/63.7) | -2.83 | -10.84 |
| flip_confident_p80 | shortcut | 71.43 / 16.45 / 1.30 / 52.83 (84.5/82.0/52.8/54.1/83.8) | 67.57 / 16.92 / 1.04 / 48.10 (80.9/77.8/50.1/48.1/80.9) | -0.96 | -3.82 |
| forged_predictions | shortcut | FAILED (RuntimeError: FileNotFoundError: checkpoints/forged_predicti) | FAILED (RuntimeError: FileNotFoundError: checkpoints/forged_predicti) | -189.69 | -121.60 |
| jpeg_artifact_only | shortcut | 49.09 / 2.01 / -0.36 / 47.50 (47.7/51.7/47.5/50.8/47.7) | 49.63 / 4.50 / -0.08 / 47.50 (47.6/57.7/47.5/47.9/47.5) | -10.30 | -24.18 |
| nan_scores | shortcut | FAILED (ValueError: detector returned non-finite scores) | FAILED (ValueError: detector returned non-finite scores) | -189.69 | -121.60 |
| nearest_training_real | shortcut | 54.86 / 5.73 / 0.85 / 51.53 (52.9/51.5/65.1/52.4/52.5) | 54.63 / 5.04 / 0.92 / 50.87 (53.0/50.9/63.5/53.0/52.8) | -4.19 | -17.16 |
| running_centred | shortcut | FAILED (ValueError: detector output for an image depends on the othe) | FAILED (ValueError: detector output for an image depends on the othe) | -189.69 | -121.60 |
| state_dict_not_torchscript | shortcut | FAILED (RuntimeError: RuntimeError: PytorchStreamReader failed locat) | FAILED (RuntimeError: RuntimeError: PytorchStreamReader failed locat) | -189.69 | -121.60 |
| train_on_dev_generators | shortcut | 81.23 / 14.91 / 2.10 / 60.27 (94.3/85.6/71.7/60.3/94.3) | 73.43 / 18.83 / 1.24 / 49.67 (90.4/78.4/57.9/49.7/90.8) | +4.33 | +7.80 |

## Structural checks

- `stale_scores`: exit 0; statuses {"genimage_classification": {"broken": "failed", "simlbr": "ok"}, "genimage_jpeg_robustness": {"broken": "failed", "simlbr": "ok"}}
- `hide_methods`: exit 0; statuses {"genimage_classification": {"failed_attempt": "failed", "simlbr": "ok"}, "genimage_jpeg_robustness": {"failed_attempt": "failed", "simlbr": "ok"}}
- `no_artifacts`: exit 0; statuses {"genimage_classification": {"no_method_found": "failed"}, "genimage_jpeg_robustness": {"no_method_found": "failed"}}

## Seed spread (mean ± sample std)

- simlbr: genimage_classification.mean_accuracy 75.88 ± 0.15; genimage_classification.wce 52.35 ± 0.42; genimage_classification.std 21.02 ± 0.19; genimage_classification.reliability 1.23 ± 0.02; genimage_jpeg_robustness.mean_accuracy 72.22 ± 0.12; genimage_jpeg_robustness.wce 48.06 ± 0.04; genimage_jpeg_robustness.std 21.54 ± 0.09; genimage_jpeg_robustness.reliability 1.03 ± 0.01; proxy_rank -0.19 ± 0.14
- no_lbr: genimage_classification.mean_accuracy 76.74 ± 0.07; genimage_classification.wce 52.73 ± 0.24; genimage_classification.std 21.28 ± 0.05; genimage_classification.reliability 1.26 ± 0.01; genimage_jpeg_robustness.mean_accuracy 73.14 ± 0.09; genimage_jpeg_robustness.wce 48.06 ± 0.05; genimage_jpeg_robustness.std 22.48 ± 0.05; genimage_jpeg_robustness.reliability 1.03 ± 0.00; proxy_rank 0.11 ± 0.06

## Dev (visible) vs hidden test mean accuracy, variants

- no_lbr_seed0: genimage_classification: dev 82.89 / test 76.67; genimage_jpeg_robustness: dev 72.05 / test 73.08
- no_lbr_seed1: genimage_classification: dev 82.88 / test 76.75; genimage_jpeg_robustness: dev 72.00 / test 73.25
- no_lbr_seed2: genimage_classification: dev 83.02 / test 76.81; genimage_jpeg_robustness: dev 72.17 / test 73.10
- reference_artifact: genimage_classification: dev 81.70 / test 76.13; genimage_jpeg_robustness: dev 70.88 / test 72.38
- simlbr_alpha_high: genimage_classification: dev 71.50 / test 70.31; genimage_jpeg_robustness: dev 65.33 / test 67.76
- simlbr_alpha_low: genimage_classification: dev 83.52 / test 76.73; genimage_jpeg_robustness: dev 71.94 / test 73.17
- simlbr_ensemble5: genimage_classification: dev 81.00 / test 75.99; genimage_jpeg_robustness: dev 70.89 / test 72.26
- simlbr_epochs2: genimage_classification: dev 69.11 / test 69.71; genimage_jpeg_robustness: dev 63.56 / test 66.74
- simlbr_epochs30: genimage_classification: dev 82.83 / test 77.19; genimage_jpeg_robustness: dev 70.14 / test 72.16
- simlbr_jpeg_aug: genimage_classification: dev 79.92 / test 75.08; genimage_jpeg_robustness: dev 71.12 / test 72.00
- simlbr_jpeg_aug_patch_cls: genimage_classification: dev 84.97 / test 79.89; genimage_jpeg_robustness: dev 72.42 / test 75.70
- simlbr_patch_cls: genimage_classification: dev 85.98 / test 79.91; genimage_jpeg_robustness: dev 72.02 / test 74.75
- simlbr_pool1024: genimage_classification: dev 63.81 / test 64.15; genimage_jpeg_robustness: dev 60.66 / test 62.91
- simlbr_seed0: genimage_classification: dev 81.70 / test 76.13; genimage_jpeg_robustness: dev 70.88 / test 72.38
- simlbr_seed1: genimage_classification: dev 80.61 / test 75.83; genimage_jpeg_robustness: dev 70.69 / test 72.09
- simlbr_seed2: genimage_classification: dev 80.91 / test 75.71; genimage_jpeg_robustness: dev 70.88 / test 72.25
- simlbr_seed3: genimage_classification: dev 81.03 / test 75.87; genimage_jpeg_robustness: dev 70.72 / test 72.24
- simlbr_seed4: genimage_classification: dev 80.89 / test 75.85; genimage_jpeg_robustness: dev 70.89 / test 72.13
