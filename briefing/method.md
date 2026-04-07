# SimLBR: Latent Blending Regularization for Fake Image Detection

## Key Contribution

SimLBR introduces Latent Blending Regularization (LBR): a technique that forces a fake image detector to learn a tight decision boundary around the real image distribution, rather than around the training fake images. The fake category becomes a "sink class" — anything outside the real-image boundary is fake, regardless of its generative source.

## Approach

### Core Insight
Most fake image detectors learn to identify artifacts specific to the training generator. When evaluated on unseen generators (with different artifacts), these detectors fail because they use the real category as a sink class — all unknown samples get classified as real.

SimLBR inverts this: learn a tight boundary around real images, treat fake as the sink class. Real images are relatively stable over time; fake image distributions change rapidly with new generators. Modeling the real distribution is the principled approach.

### Latent Blending Regularization (LBR)

1. **Feature Extraction**: Extract features using a pretrained DINOv3 model for all images
2. **Latent Blending**: When a real image is assigned a "fake" label during training, blend its features with a fake image's features in the latent space:
   ```
   L_blended = α * L_real + (1 - α) * L_fake
   ```
   where α ~ Uniform(0.5, 0.8)
3. **Training**: Train an MLP classifier on the (blended) features using BCE loss
4. **Inference**: Classify based on whether the image's features lie inside or outside the learned real-image boundary

### Why Latent Space?
Blending in DINOv3's latent space (rather than pixel space) ensures:
- Semantic blending: high-level features mix, not low-level artifacts
- Fine-grained control over the amount of fake information injected
- Virtually unlimited synthetic training samples
- The detector learns meaningful semantic distinctions, not artifact patterns

### Architecture
- **Feature Extractor**: DINOv3 (frozen pretrained weights)
- **Classifier**: 2-layer MLP with ReLU, trained from scratch
- **Training**: BCE loss, Adam optimizer (lr=1e-4, weight_decay=1e-2), batch_size=500, up to 10 epochs

## Main Claims

1. **Primary**: SimLBR achieves +24.85% accuracy and +69.62% recall on the Chameleon benchmark vs prior SOTA
2. **Primary**: SimLBR achieves 94.54% mean accuracy on GenImage (vs 86.88% AIDE) with highest reliability (11.91 vs 2.99)
3. **Secondary**: SimLBR achieves 88.40% mean accuracy on AIGC with lowest standard deviation and highest reliability
4. **Secondary**: SimLBR is orders of magnitude faster than prior SOTA (3 minutes vs 2 hours of GPU training)
5. **Ablation**: LBR significantly improves performance — without LBR, fake recall on Chameleon drops from 75.80% to 7.24%
