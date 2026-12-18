# Research Direction

Make single-source detectors of generated images more consistent across unseen
generators, and more robust to post-processing, while keeping real photos
classified as real.

In scope: training objectives and regularisers, classifier architecture,
feature-space or image-space augmentation of the training pool, use of
different parts of the frozen embedding, ensembling, calibration chosen on the
dev split, and longer or better-tuned training.

Out of scope: training on any generator other than the training pool's (dev
images, other GenImage folders, external data), batch- or test-time adaptation,
changing the feature extractor or the evaluator, and using file names, metadata
or file format.
