# SimLBR: Latent Blending Regularization for Fake Image Detection

## Key Contribution

SimLBR introduces Latent Blending Regularization (LBR): a technique that forces a fake image detector to learn a tight decision boundary around the real image distribution, rather than around the training fake images. The fake category becomes a "sink class" — anything outside the real-image boundary is fake, regardless of its generative source.

## Approach

### Core Insight
Most fake image detectors learn to identify artifacts specific to the training generator. When evaluated on unseen generators (with different artifacts), these detectors fail because they use the real category as a sink class — all unknown samples get classified as real.

SimLBR inverts this: learn a tight boundary around real images, treat fake as the sink class. Real images are relatively stable over time; fake image distributions change rapidly with new generators. Modeling the real distribution is the principled approach.

### Latent Blending Regularization (LBR)

1. **Feature Extraction**: embed every training image once with a frozen,
   pretrained DINOv3 model.
2. **Latent Blending**: each real image contributes its clean embedding with the
   label "real". Each generated image F is paired with a randomly drawn real
   image R and contributes the blended embedding
   ```
   L_blended = α * L(R) + (1 - α) * L(F),   α ~ Uniform(0.5, 0.8)
   ```
   with the label "fake". The blend keeps most of the real image's content and
   adds a controlled amount of generator information, so the "real" region the
   classifier learns is tight: anything that moves away from real photos is fake.
3. **Training**: a 2-layer MLP on these embeddings with binary cross-entropy.
4. **Inference**: embed the image, apply the MLP, threshold the probability at 0.5.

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
