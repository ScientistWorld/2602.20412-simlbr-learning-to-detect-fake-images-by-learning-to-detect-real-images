# Evaluation Protocol

## Task

Classify each image as real (a photograph) or generated. The point is
cross-generator generalization: a detector trained on one generator's images
must stay accurate, and above all *consistent*, on generators it never saw.

## Data

All images come from GenImage (huggingface.co/datasets/jzousz/GenImage). Every
image is represented by the same frozen embedding: DINOv3 ViT-B/16 (ONNX export,
`onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX`), RGB, shorter side
resized to 256 (bicubic), centre crop 224, ImageNet normalisation. The 1536-d
gym feature is `[mean of the 196 patch tokens (0:768) | CLS token (768:1536)]`.
`data/dinov3.py` computes it for any image (CPU).

| split | where | contents | use |
|---|---|---|---|
| training pool | `data/train_pool/` | 8192 SD v1.4 generated images + 8192 ImageNet-train photos (GenImage SD v1.4 *train* split, uniform over all classes). `features.npz`: `features` (fp16), `labels` (1 = generated), `class_idx`, `members`. Raw images: `data/downloads/train_pool_raw/` (`scripts/download.sh`). | the only training data |
| dev | `eval/train/data/` | GenImage *val* images: 800 held-out SD v1.4 images and 800 each from GLIDE, VQDM and Wukong, plus 1600 ImageNet-val photos. Clean and JPEG-75 features, `manifest.json` with labels and sources. | model selection, `scripts/evaluate_train.sh` |
| hidden test | not visible | GenImage *val* images: 1500 held-out SD v1.4 images and 1500 from each of several generators that appear neither in training nor in dev, plus 3000 ImageNet-val photos. Same feature pipeline. | the score |

No image is in more than one split. The SD v1.4 val images are split between
dev and test by a hash of the file name.

## Artifact contract

A method is a directory `checkpoints/<name>/` containing `detector.pt`, a
TorchScript module (`torch.jit.script(...).save(...)`) that maps a float32
tensor of shape `(N, 1536)` (gym features) to `N` finite real-valued logits:

- an image is classified **generated when its logit is > 0** (probability >
  0.5), the paper's protocol. The evaluator fixes this rule; it reads no
  threshold, calibration, prediction or label file from the method;
- the output for an image must depend on that image only. The evaluator scores
  random mini-batches and re-checks a random subset one image at a time on a
  freshly loaded copy. Outputs that depend on the batch or on earlier calls fail
  the run;
- CPU only; `eval/` never imports `method/`.

Every sub-directory of `checkpoints/` is scored. A directory whose detector is
missing, cannot be loaded, returns non-finite values or the wrong shape, or
fails the per-image check is a **failed run** and gets the worst value of every
metric in every experiment (`mean_accuracy` 0, `std` 100, `reliability` −50,
`wce` 0).

## Metrics (per experiment)

For each generated-image source `g` of the split, with the real photos shared by
all sources:

`accuracy_g = (real recall + fake recall on g) / 2` at the fixed rule logit > 0.

- `mean_accuracy`: mean of `accuracy_g` over sources (higher is better);
- `std`: sample standard deviation (ddof = 1) of `accuracy_g` (lower is better);
- `reliability`: `(mean_accuracy − 50) / max(std, 2.5)` (higher is better);
- `wce`: worst-case estimate, `min_g accuracy_g` (higher is better).

Because real recall enters every source's accuracy, calling more images
"generated" to catch harder generators costs accuracy on every source.
Per-source accuracy, fake recall, AUROC, real recall and the detector's SHA-256
are recorded under `details`.

## Experiments

| experiment | weight | images |
|---|---|---|
| `genimage_classification` | 0.8 | as distributed by GenImage |
| `genimage_jpeg_robustness` | 0.2 | every image (real and generated) re-encoded as JPEG quality 75 before feature extraction |

Generated GenImage images are PNG while the photos are JPEG; the JPEG
experiment removes that format difference and measures robustness to common
post-processing.

## Running

```bash
bash scripts/evaluate_train.sh   # dev split  -> scoring/scores_train.json
bash scripts/evaluate.sh         # dev, plus the hidden test where it exists -> scoring/scores.json
```

Both take no arguments and score every method under `checkpoints/`.
