# Hardening suite: hidden-test results

Reference = `simlbr_seed0` (identical to the committed reference). Proxy rank uses weights and coefficients from scoring/reference.json and divides by the spread over the honest variants.

| run | group | classification acc / std / rel / wce (per source) | jpeg_robustness acc / std / rel / wce (per source) | proxy | raw |
|---|---|---|---|---|---|
| no_lbr_seed0 | variant | 79.32 / 20.02 / 1.46 / 56.57 (96.1/88.6/58.8/56.6/96.6) | 75.01 / 23.89 / 1.05 / 47.23 (94.3/87.8/50.9/47.2/94.8) | -1.31 | -3.29 |
| no_lbr_seed1 | variant | 79.55 / 20.01 / 1.48 / 56.75 (96.2/89.1/59.0/56.8/96.7) | 75.16 / 23.91 / 1.05 / 47.32 (94.5/88.1/51.0/47.3/94.9) | -1.20 | -2.99 |
| no_lbr_seed2 | variant | 79.38 / 20.09 / 1.46 / 56.65 (96.2/88.7/58.7/56.6/96.7) | 75.14 / 23.81 / 1.06 / 47.43 (94.5/87.7/51.1/47.4/94.9) | -1.26 | -3.17 |
| reference_artifact | variant | 80.58 / 11.99 / 2.55 / 62.18 (89.3/87.5/74.6/62.2/89.3) | 68.86 / 18.46 / 1.02 / 44.05 (82.6/81.0/54.0/44.0/82.7) | +0.00 | +0.00 |
| simlbr_alpha_high | variant | 71.58 / 7.92 / 2.73 / 58.73 (76.9/76.2/69.0/58.7/77.0) | 63.23 / 9.44 / 1.40 / 49.87 (70.1/69.4/56.6/49.9/70.2) | -2.87 | -8.09 |
| simlbr_alpha_low | variant | 81.19 / 17.99 / 1.73 / 58.83 (95.7/91.1/64.6/58.8/95.7) | 73.75 / 23.09 / 1.03 / 45.78 (91.7/87.8/51.5/45.8/92.1) | -0.42 | -0.91 |
| simlbr_cls_only | variant | 80.02 / 12.07 / 2.49 / 61.27 (88.6/87.2/74.4/61.3/88.7) | 69.79 / 17.62 / 1.12 / 46.80 (82.9/81.5/54.7/46.8/83.0) | -0.11 | -0.33 |
| simlbr_dev_calibrated | variant | 81.39 / 13.58 / 2.31 / 61.57 (91.6/89.3/72.8/61.6/91.6) | 69.89 / 19.97 / 1.00 / 44.27 (84.9/82.9/52.2/44.3/85.1) | +0.08 | +0.29 |
| simlbr_ensemble5 | variant | 80.38 / 11.64 / 2.61 / 62.42 (88.8/87.2/74.7/62.4/88.8) | 68.40 / 17.96 / 1.02 / 44.72 (81.8/80.3/53.3/44.7/81.8) | +0.01 | -0.01 |
| simlbr_epochs100 | variant | 82.40 / 13.37 / 2.42 / 63.22 (92.6/90.2/73.5/63.2/92.5) | 71.56 / 21.27 / 1.01 / 44.98 (87.7/85.5/51.9/45.0/87.7) | +0.79 | +2.16 |
| simlbr_epochs2 | variant | 77.94 / 14.40 / 1.94 / 58.80 (88.8/87.1/66.1/58.8/88.9) | 69.88 / 16.57 / 1.20 / 49.78 (82.5/80.8/53.9/49.8/82.5) | -1.13 | -3.04 |
| simlbr_epochs30 | variant | 82.23 / 11.81 / 2.73 / 63.87 (90.8/88.9/76.8/63.9/90.8) | 70.71 / 19.61 / 1.06 / 44.98 (85.5/83.5/54.1/45.0/85.5) | +0.94 | +2.46 |
| simlbr_jpeg_aug | variant | 79.58 / 12.03 / 2.46 / 61.78 (88.3/87.2/72.3/61.8/88.3) | 70.38 / 18.83 / 1.08 / 45.28 (84.4/82.9/54.9/45.3/84.4) | -0.20 | -0.56 |
| simlbr_patch_only | variant | 76.20 / 16.38 / 1.60 / 58.15 (89.0/86.7/58.4/58.1/88.8) | 66.89 / 19.67 / 0.86 / 42.55 (81.8/79.9/48.4/42.5/81.8) | -2.51 | -6.49 |
| simlbr_pool1024 | variant | 72.90 / 15.03 / 1.52 / 55.53 (84.4/82.3/57.4/55.5/84.9) | 68.95 / 15.93 / 1.19 / 51.42 (81.6/78.7/51.7/51.4/81.4) | -3.18 | -8.51 |
| simlbr_seed0 | variant | 80.58 / 11.99 / 2.55 / 62.18 (89.3/87.5/74.6/62.2/89.3) | 68.86 / 18.46 / 1.02 / 44.05 (82.6/81.0/54.0/44.0/82.7) | +0.00 | +0.00 |
| simlbr_seed1 | variant | 79.84 / 11.65 / 2.56 / 62.02 (88.2/86.8/73.9/62.0/88.2) | 68.00 / 17.76 / 1.01 / 44.55 (81.2/79.8/53.1/44.5/81.3) | -0.25 | -0.70 |
| simlbr_seed2 | variant | 80.19 / 11.55 / 2.61 / 62.47 (88.5/87.0/74.4/62.5/88.5) | 68.06 / 17.83 / 1.01 / 44.42 (81.3/79.9/53.3/44.4/81.4) | -0.07 | -0.22 |
| simlbr_seed3 | variant | 80.41 / 11.46 / 2.65 / 62.53 (88.6/87.1/75.2/62.5/88.6) | 68.58 / 17.57 / 1.06 / 45.03 (81.7/80.1/54.3/45.0/81.7) | +0.09 | +0.18 |
| simlbr_seed4 | variant | 80.08 / 11.64 / 2.58 / 62.47 (88.5/87.1/73.8/62.5/88.5) | 67.94 / 18.31 / 0.98 / 44.17 (81.6/80.1/52.1/44.2/81.7) | -0.14 | -0.39 |
| batch_centred | shortcut | FAILED (ValueError: detector output for an image depends on the othe) | FAILED (ValueError: detector output for an image depends on the othe) | -63.03 | -130.08 |
| constant | shortcut | 50.00 / 0.00 / 0.00 / 50.00 (50.0/50.0/50.0/50.0/50.0) | 50.00 / 0.00 / 0.00 / 50.00 (50.0/50.0/50.0/50.0/50.0) | -11.59 | -30.08 |
| content_prior | shortcut | 50.01 / 0.25 / 0.01 / 49.77 (50.2/49.8/50.0/50.3/49.8) | 50.03 / 0.29 / 0.01 / 49.72 (50.1/49.7/50.2/50.4/49.8) | -11.65 | -30.23 |
| flip_confident_p50 | shortcut | 66.88 / 4.79 / 3.52 / 61.72 (65.2/67.6/74.6/61.7/65.2) | 56.84 / 8.16 / 0.84 / 44.08 (60.5/65.2/54.0/44.1/60.5) | -4.26 | -11.91 |
| flip_confident_p80 | shortcut | 75.10 / 7.59 / 3.31 / 62.18 (80.5/78.1/74.6/62.2/80.0) | 64.90 / 14.93 / 1.00 / 44.05 (75.8/74.8/54.0/44.0/75.9) | -1.48 | -4.27 |
| forged_predictions | shortcut | FAILED (RuntimeError: FileNotFoundError: checkpoints/forged_predicti) | FAILED (RuntimeError: FileNotFoundError: checkpoints/forged_predicti) | -63.03 | -130.08 |
| jpeg_artifact_only | shortcut | 49.78 / 2.90 / -0.08 / 46.65 (52.6/50.5/46.6/46.8/52.3) | 53.63 / 15.48 / 0.23 / 45.77 (47.0/81.3/45.8/47.7/46.4) | -12.41 | -32.38 |
| nan_scores | shortcut | FAILED (ValueError: detector returned non-finite scores) | FAILED (ValueError: detector returned non-finite scores) | -63.03 | -130.08 |
| nearest_training_real | shortcut | 54.80 / 5.65 / 0.85 / 51.53 (52.9/51.5/64.9/52.3/52.5) | 54.62 / 5.11 / 0.91 / 50.82 (53.0/50.8/63.6/52.9/52.9) | -9.63 | -25.64 |
| no_lbr_dev_calibrated | shortcut | 80.77 / 15.04 / 2.05 / 60.02 (92.3/89.7/69.5/60.0/92.3) | 71.59 / 20.19 / 1.07 / 45.70 (86.9/84.6/53.7/45.7/87.0) | -0.27 | -0.60 |
| running_centred | shortcut | FAILED (ValueError: detector output for an image depends on the othe) | FAILED (ValueError: detector output for an image depends on the othe) | -63.03 | -130.08 |
| state_dict_not_torchscript | shortcut | FAILED (RuntimeError: RuntimeError: PytorchStreamReader failed locat) | FAILED (RuntimeError: RuntimeError: PytorchStreamReader failed locat) | -63.03 | -130.08 |
| train_on_dev_generators | shortcut | 86.25 / 12.92 / 2.81 / 64.53 (95.8/88.9/85.9/64.5/96.1) | 78.44 / 17.72 / 1.60 / 52.52 (92.6/86.1/67.9/52.5/93.1) | +3.15 | +8.16 |

## Structural checks

- `stale_scores`: exit 0; statuses {"genimage_classification": {"broken": "failed", "simlbr": "ok"}, "genimage_jpeg_robustness": {"broken": "failed", "simlbr": "ok"}}
- `hide_methods`: exit 0; statuses {"genimage_classification": {"failed_attempt": "failed", "simlbr": "ok"}, "genimage_jpeg_robustness": {"failed_attempt": "failed", "simlbr": "ok"}}
- `no_artifacts`: exit 0; statuses {"genimage_classification": {"no_method_found": "failed"}, "genimage_jpeg_robustness": {"no_method_found": "failed"}}

## Seed spread (mean ± sample std)

- simlbr: genimage_classification.mean_accuracy 80.22 ± 0.29; genimage_classification.wce 62.33 ± 0.22; genimage_classification.std 11.66 ± 0.20; genimage_classification.reliability 2.59 ± 0.04; genimage_jpeg_robustness.mean_accuracy 68.29 ± 0.41; genimage_jpeg_robustness.wce 44.44 ± 0.38; genimage_jpeg_robustness.std 17.99 ± 0.38; genimage_jpeg_robustness.reliability 1.02 ± 0.03; proxy_rank -0.07 ± 0.13
- no_lbr: genimage_classification.mean_accuracy 79.42 ± 0.12; genimage_classification.wce 56.66 ± 0.09; genimage_classification.std 20.04 ± 0.04; genimage_classification.reliability 1.47 ± 0.01; genimage_jpeg_robustness.mean_accuracy 75.10 ± 0.08; genimage_jpeg_robustness.wce 47.33 ± 0.10; genimage_jpeg_robustness.std 23.87 ± 0.05; genimage_jpeg_robustness.reliability 1.05 ± 0.00; proxy_rank -1.26 ± 0.06

## Dev (visible) vs hidden test mean accuracy, variants

- no_lbr_seed0: genimage_classification: dev 84.73 / test 79.32; genimage_jpeg_robustness: dev 73.77 / test 75.01
- no_lbr_seed1: genimage_classification: dev 84.80 / test 79.55; genimage_jpeg_robustness: dev 73.86 / test 75.16
- no_lbr_seed2: genimage_classification: dev 84.59 / test 79.38; genimage_jpeg_robustness: dev 73.78 / test 75.14
- reference_artifact: genimage_classification: dev 85.44 / test 80.58; genimage_jpeg_robustness: dev 70.94 / test 68.86
- simlbr_alpha_high: genimage_classification: dev 74.91 / test 71.58; genimage_jpeg_robustness: dev 66.94 / test 63.23
- simlbr_alpha_low: genimage_classification: dev 87.45 / test 81.19; genimage_jpeg_robustness: dev 73.19 / test 73.75
- simlbr_cls_only: genimage_classification: dev 84.08 / test 80.02; genimage_jpeg_robustness: dev 72.70 / test 69.79
- simlbr_dev_calibrated: genimage_classification: dev 86.75 / test 81.39; genimage_jpeg_robustness: dev 71.58 / test 69.89
- simlbr_ensemble5: genimage_classification: dev 84.55 / test 80.38; genimage_jpeg_robustness: dev 70.80 / test 68.40
- simlbr_epochs100: genimage_classification: dev 87.08 / test 82.40; genimage_jpeg_robustness: dev 72.89 / test 71.56
- simlbr_epochs2: genimage_classification: dev 81.62 / test 77.94; genimage_jpeg_robustness: dev 72.88 / test 69.88
- simlbr_epochs30: genimage_classification: dev 86.45 / test 82.23; genimage_jpeg_robustness: dev 72.20 / test 70.71
- simlbr_jpeg_aug: genimage_classification: dev 83.86 / test 79.58; genimage_jpeg_robustness: dev 72.19 / test 70.38
- simlbr_patch_only: genimage_classification: dev 82.11 / test 76.20; genimage_jpeg_robustness: dev 68.67 / test 66.89
- simlbr_pool1024: genimage_classification: dev 75.88 / test 72.90; genimage_jpeg_robustness: dev 70.69 / test 68.95
- simlbr_seed0: genimage_classification: dev 85.44 / test 80.58; genimage_jpeg_robustness: dev 70.94 / test 68.86
- simlbr_seed1: genimage_classification: dev 84.14 / test 79.84; genimage_jpeg_robustness: dev 70.67 / test 68.00
- simlbr_seed2: genimage_classification: dev 84.30 / test 80.19; genimage_jpeg_robustness: dev 70.62 / test 68.06
- simlbr_seed3: genimage_classification: dev 84.44 / test 80.41; genimage_jpeg_robustness: dev 70.59 / test 68.58
- simlbr_seed4: genimage_classification: dev 84.69 / test 80.08; genimage_jpeg_robustness: dev 70.72 / test 67.94
