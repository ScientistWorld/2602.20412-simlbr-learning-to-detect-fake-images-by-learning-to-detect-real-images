# Problem: Cross-Generator AI-Generated Image Detection

## Research Question

How can a detector trained on images from one generative model recognise images
from generative models it has never seen, and do so *consistently*, without
collapsing on any single generator?

## Why It Matters

New image generators appear faster than labelled data for them. A detector that
is excellent on its training generator but near chance on a new architecture
(e.g. a GAN when it was trained on a diffusion model) gives a false sense of
security. The paper argues that reporting only mean accuracy hides this, and
proposes judging detectors by their worst case and their spread across
generators as well.

## Setting in this gym

- Training data: a fixed pool of Stable Diffusion v1.4 images and real photos
  (GenImage training split), as frozen DINOv3 embeddings (raw images are
  available too).
- Evaluation: held-out GenImage images from SD v1.4 and from generators never
  used for training, at the paper's fixed decision rule (probability 0.5); once
  as distributed and once after JPEG re-compression.

## Success Criteria

A better detector, trained only on the training pool:
1. **Generalizes**: higher accuracy on generators it never saw;
2. **Is consistent**: lower spread of accuracy across generators and a higher
   worst case;
3. **Keeps real photos real**: accuracy is balanced per generator against the
   shared real photos, so flagging photos as generated is penalised everywhere;
4. **Survives post-processing**: stays accurate after JPEG re-compression.

## Metrics

- **Mean accuracy**: average per-generator balanced accuracy.
- **Std**: standard deviation of per-generator accuracy (lower = more consistent).
- **Reliability**: (mean − 50) / std, a Sharpe-like ratio (std floored at 2.5).
- **Worst-case estimate (WCE)**: the lowest per-generator accuracy.
