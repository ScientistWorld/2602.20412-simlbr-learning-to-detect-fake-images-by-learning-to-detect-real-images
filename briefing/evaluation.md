# Evaluation Protocol

## Metrics

### Primary Metrics

1. **Accuracy**: Percentage of correct classifications (real vs. fake) on a per-generator test set.
   - Computed per generator, then averaged across all generators
   - Higher is better

2. **Fake Recall**: Percentage of fake images correctly identified as fake.
   - Reported as: `fake_recall / real_recall` per generator
   - Critical for safety — detectors that classify fakes as real are dangerous
   - Higher is better

### Secondary Metrics

3. **Standard Deviation (Std)**: Standard deviation of accuracy across generators.
   - Lower is better — indicates consistent performance across diverse generators
   - High variance means the detector works well on some generators but fails on others

4. **Reliability Score**: (mean_accuracy - 50) / std
   - Adapted from the Sharpe ratio (finance)
   - Balances accuracy gain over random (50%) against instability
   - Higher is better

5. **Worst-Case Estimate (WCE)**: Minimum accuracy across all test generators.
   - Upper bound on expected worst-case performance
   - Higher is better — indicates robustness under distribution shift

## Evaluation Protocol

### GenImage Benchmark
- **Training**: Real images + fake images from Stable Diffusion v1.4
- **Test generators**: Midjourney, SD v1.5, ADM, GLIDE, Wukong, VQDM, BigGAN
- **Note**: SD v1.4 training generator is included in evaluation for reference

### AIGC Benchmark
- **Training**: Real images + fake images from ProGAN
- **Test generators**: StyleGAN, BigGAN, CycleGAN, StarGAN, GauGAN, StyleGAN2, WFIR, ADM, Glide, Midjourney, SD v1.4, SD v1.5, VQDM, Wukong, DALLE2
- **Note**: ProGAN training generator is included for reference

### Chameleon Benchmark
- **Training**: Either ProGAN or SD v1.4 (two settings)
- **Test**: Curated hard samples from the Chameleon dataset
- **Note**: Chameleon contains perceptually deceptive images that passed human Turing Tests

### Evaluation Details
- Each generator test set has equal numbers of real and fake images
- Metrics are computed per-generator, then aggregated
- Evaluation uses pre-trained model checkpoints (no fine-tuning at test time)
- At least one run with fixed seed for reproducibility

## Target Performance Levels

From the paper, key reference points on the GenImage benchmark (train on SD v1.4):
- Prior SOTA (AIDE): 86.88% mean accuracy, 2.99 reliability
- Baseline MLP without LBR: 92.19% mean accuracy
- Target (SimLBR): 94.54% mean accuracy, 11.91 reliability

On Chameleon (train on ProGAN):
- Prior SOTA: ~58% accuracy
- Target (SimLBR): ~84% accuracy, ~76% fake recall
