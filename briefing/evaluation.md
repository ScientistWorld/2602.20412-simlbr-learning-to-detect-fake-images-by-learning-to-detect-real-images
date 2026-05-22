# Evaluation Protocol

## Task

Classify each image as real or AI-generated. The key requirement is
cross-generator generalization: a detector trained with one fake-image source
should remain accurate on images from generator sources that were not used for
training.

## Data Protocol

- Training data contains real ImageNet-style photographs and fake images from a
  single source generator.
- The current scored reproduction evaluates the GenImage setting with SD v1.4
  as the training source and SD v1.4, Midjourney, and BigGAN as evaluation
  sources.
- The paper also reports broader GenImage, AIGC, and Chameleon evaluations.
  Those results remain in `scoring/reference.json` for context, but only
  experiments present in `scoring/scores.json` are active gym scores.

## Artifact Contract

Evaluation reads method outputs and never imports `method/`. A method can be
scored by providing either:

- a checkpoint supported by the reference evaluator, or
- prediction artifacts in NPZ, JSON, JSONL, or CSV format.

Prediction artifacts must provide labels and predicted labels or scores. Labels
use `0` for real images and `1` for fake images.

## Metrics

- `mean_accuracy`: average binary classification accuracy across evaluated
  generator sources. Higher is better.
- `std`: standard deviation of per-source accuracy. Lower is better because it
  indicates more stable behavior under generator shift.
- `reliability`: stability-adjusted accuracy, computed as
  `(mean_accuracy - 50) / std`. Higher is better.
- `wce`: worst-case per-source accuracy. Higher is better.
- `balanced_accuracy`: average of real-image recall and fake-image recall.
  Higher is better.
- `real_recall` and `fake_recall`: class-specific recalls. Higher is better.
- `recall_gap`: absolute difference between real and fake recall. Lower is
  better.

The reduced GenImage score file also records per-generator details so future
agents can see whether improvements come from broad gains or from a single
source.

## Running Evaluation

```bash
bash scripts/evaluate.sh genimage data/downloads/genimage/features \
  method_name=path/to/checkpoint_or_predictions
```

`scripts/evaluate.sh` writes `scoring/scores.json`. If no artifact is supplied,
it evaluates the reproduced reference checkpoint.
