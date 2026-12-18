# Train/Test Evaluation Design Notes (iteration 11)

- `eval/train/` (dev, visible) and `eval/test/` (hidden) are independent copies:
  each has its own builder (`build_dev_set.py` / `build_test_set.py`), data
  (`data/manifest.json`, `features_clean.npz`, `features_jpeg75.npz`) and
  evaluator. They share no code with each other, `data/` or `method/`.
- Both evaluators score every directory under `checkpoints/` that holds a
  TorchScript `detector.pt` ((N, 1536) → N logits), apply the fixed decision
  rule logit > 0, and recompute every metric from the raw scores. The method
  supplies nothing else.
- Images: dev = SD v1.4 val (name-hash parity 1) + GLIDE + VQDM + Wukong, 800
  each, 1600 ImageNet-val photos; test = SD v1.4 val (parity 0) + 4 other
  generators, 1500 each, 3000 ImageNet-val photos. No image or generator other
  than SD v1.4 is shared; reals are disjoint.
- Dev and test rank the hardening variants alike (Spearman 0.82 / 0.89 / 0.96
  for mean accuracy / wce / std).
- Failure handling: stale output deleted first; missing / unloadable /
  non-finite / wrong-shape / batch- or state-dependent detectors get the worst
  value of every metric; atomic write.
- See `HARDENING.md` for the evidence.
