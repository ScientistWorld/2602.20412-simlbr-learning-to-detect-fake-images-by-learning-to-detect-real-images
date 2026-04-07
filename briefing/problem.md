# Problem: Cross-Generator AI-Generated Image Detection

## Research Question

How can we build a fake image detector that generalizes across diverse generative models (GANs, diffusion models, autoregressive models) that were NOT seen during training?

## Why It Matters

Modern AI systems can generate photorealistic images indistinguishable from real photographs. This threatens information integrity, media authenticity, and public trust. While training a detector that works on one specific generator is easy, real-world deployment requires detectors that handle unknown future generators. Current state-of-the-art detectors overfit to training-generator artifacts and fail catastrophically on novel generators.

## Success Criteria

A successful solution must:
1. **Generalize**: Maintain high accuracy on unseen generative models (not just the training generator)
2. **Be consistent**: Perform stably across diverse generators, not just well on some and poorly on others
3. **Be robust**: Handle hard-to-detect AI-generated images that pass basic visual inspection
4. **Be efficient**: Train and inference should be computationally practical

## Evaluation Protocol

Detectors are evaluated on three benchmarks:
- **GenImage**: Train on Stable Diffusion v1.4, test on 7 unseen generators
- **AIGC**: Train on ProGAN, test on 15 unseen generators
- **Chameleon**: Curated hard samples that passed human Turing Tests

## Metrics

- **Mean Accuracy**: Average accuracy across all test generators
- **Standard Deviation**: Variance in accuracy across generators (lower = more consistent)
- **Reliability Score**: (mean_acc - 50) / std — balances accuracy with stability
- **Worst-Case Accuracy**: Minimum accuracy across all generators (robustness guarantee)
- **Fake Recall**: Ability to correctly identify fake images (critical for safety)
