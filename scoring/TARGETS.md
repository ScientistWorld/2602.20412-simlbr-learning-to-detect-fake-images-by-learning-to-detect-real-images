# Evaluation Targets

## Primary: genimage_classification

This is the active scored gym target for the current reproduction. It evaluates
binary fake-image detection under generator shift.

- Training source: SD v1.4 fake images paired with real ImageNet-style images.
- Evaluation sources: SD v1.4, Midjourney, and BigGAN artifacts.
- Benefit metric: `mean_accuracy` (higher is better).
- Constraint metrics: `std` (lower is better), `reliability` (higher is
  better), `wce` (higher is better), and class-recall balance.

Run the current scored comparison with:

```bash
bash scripts/evaluate.sh genimage data/downloads/genimage/features \
  simlbr=checkpoints/simlbr_genimage/best_model.pt \
  simlbr_no_lbr=checkpoints/baseline_genimage/best_model.pt
```

Future improvements should raise average and worst-case accuracy without
increasing cross-source variance or sacrificing either real-image or fake-image
recall. `scripts/evaluate.sh` accepts the reproduced checkpoint format or
method-independent prediction artifacts. For a different model family, provide
one prediction file per evaluated source in NPZ, JSON, JSONL, or CSV format with
labels and predictions.
