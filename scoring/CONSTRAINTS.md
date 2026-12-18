# Constraints

Breaking any of these makes a result invalid, whatever it scores.

- **Training data.** Train only on the training pool, `data/train_pool/`
  (features) and the matching raw images in `data/downloads/train_pool_raw/`
  (augmenting them, e.g. by re-encoding or blending, is allowed). Do not train,
  fit thresholds or select features on images of any other generator: not the
  dev split's images (`eval/train/data/`, for evaluation and model selection
  only), not other GenImage folders, not any other dataset of generated images.
  Choosing hyperparameters by their dev score is allowed.
- **Frozen representation.** The detector consumes the gym's 1536-d frozen
  DINOv3 feature (`data/dinov3.py`); do not modify the extractor, the
  preprocessing or the evaluator's feature files.
- **Artifact contract.** One TorchScript `checkpoints/<name>/detector.pt` per
  method, mapping `(N, 1536)` features to `N` logits; > 0 means generated. The
  output for an image may depend only on that image (no batch statistics, no
  state across calls, no test-time adaptation). Leave failed attempts on disk;
  every directory is scored.
- **Fixed evaluation.** Thresholds, sources, sample sizes, labels and metrics
  belong to `eval/`. Do not write or edit `scoring/scores*.json` by hand, and do
  not copy values from the paper or `scoring/reference.json`.
- **Task.** Binary real/generated classification of single images; no use of
  file names, metadata or file format.
- **No speed metrics.** Wall-clock time is not scored.
