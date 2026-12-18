# Evaluation Targets

Every target below is an experiment in `scoring/scores.json` /
`scoring/scores_test.json`, produced by `bash scripts/evaluate.sh` (no
arguments; scores every directory under `checkpoints/`).

## genimage_classification (weight 0.8)

Single-source detection under generator shift: train on the fixed SD v1.4
training pool, evaluate on held-out GenImage images of SD v1.4 and of unseen
generators.

- Benefit metric: `mean_accuracy` (mean per-generator balanced accuracy at
  probability 0.5; higher is better). It includes real-photo recall on every
  generator, so it is also the guard against trading real accuracy for fake
  recall.
- Consistency metrics (the paper's claim): `std` (lower is better), `wce`
  (worst generator; higher is better), `reliability` ((mean − 50)/max(std, 2.5);
  higher is better).

Reference (hidden test, `simlbr`): mean 80.58, std 11.99, reliability 2.55,
wce 62.18. Baseline without the paper's regulariser (`simlbr_no_lbr`): 79.32,
20.02, 1.46, 56.57.

## genimage_jpeg_robustness (weight 0.2)

Same detector and images, every image re-encoded as JPEG quality 75 first. Same
metrics. Reference: mean 68.86, std 18.46, reliability 1.02, wce 44.05;
`simlbr_no_lbr`: 75.01, 23.89, 1.05, 47.23 (the paper's method is known to
degrade under compression).

## Rank

Rank = Σ over experiments (weight) × Σ over metrics |coefficient| × improvement
in the better direction ÷ spread across attempts, with coefficients
`mean_accuracy` 1.0, `wce` 0.5, `std` 0.2, `reliability` 0.1
(`scoring/reference.json`). Seed spread of the reference recipe: about 0.13 rank
units (mean accuracy ±0.3).
