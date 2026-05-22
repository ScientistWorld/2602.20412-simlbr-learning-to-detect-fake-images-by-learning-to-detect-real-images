# Evaluation Targets

## Primary: genimage_classification

This is the scored gym target for the current reproduction. It tests whether a binary fake-image detector trained on one fake-image source remains accurate and stable on both the training source and unseen generators.

- Training source: Stable Diffusion v1.4 fake images with real ImageNet-style images.
- Evaluation sources: Stable Diffusion v1.4, Midjourney, and BigGAN feature caches.
- Benefit metric: `mean_accuracy` (higher is better).
- Constraint metrics: `std` (lower is better), `reliability` (higher is better), and `wce` (higher is better).
- Required ablation comparison: include the no-LBR detector when testing whether the regularizer is responsible for robustness gains.

Run the current scored comparison with:

```bash
bash scripts/evaluate.sh genimage data/downloads/genimage/features \
  simlbr=checkpoints/simlbr_genimage/best_model.pt \
  simlbr_no_lbr=checkpoints/baseline_genimage/best_model.pt
```

Future improvements should raise mean accuracy and especially worst-case/generator-shift performance without increasing cross-generator variance or sacrificing real/fake recall.

`scripts/evaluate.sh` accepts either SimLBR-compatible checkpoints or generic prediction artifacts. For a method with a different architecture, write a prediction directory containing `sd14`, `midjourney`, and `biggan` files in NPZ, JSON/JSONL, or CSV format with labels and predicted labels; the evaluator will score those artifacts without importing `method/`.
