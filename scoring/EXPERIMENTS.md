# Experiment Overview

Both experiments score the same artifact (`checkpoints/<name>/detector.pt`, see
`briefing/evaluation.md`) on the same held-out images, at the same fixed
decision rule (probability 0.5), with per-generator balanced accuracy against a
shared set of real photos.

## genimage_classification (weight 0.8)

Does a detector trained on a single generator's images (plus real photos) stay
accurate on images from generators it never saw, and is it *consistently*
accurate rather than good on some generators and near chance on others? The
evaluation mixes held-out images of the training generator with several unseen
generators of different families. Mean accuracy measures overall quality;
standard deviation, reliability and the worst-case estimate measure consistency.
The paper's claim is that its training objective improves consistency and the
worst case without lowering mean accuracy.

## genimage_jpeg_robustness (weight 0.2)

The same question after every image (real and generated) is re-encoded as JPEG
quality 75. This removes the file-format difference between the dataset's
generated images (lossless) and its photos (JPEG), and measures robustness to a
common post-processing step. The paper reports that its detector loses accuracy
under compression; this experiment keeps that weakness visible.
