# Experiment Overview

This file describes what each experiment in `scores.json` is trying to establish.

## genimage_classification

Tests whether a fake-image detector can generalize across generator families when trained on a single source generator. The bounded reproduction trains on Stable Diffusion v1.4 and evaluates on Stable Diffusion v1.4, Midjourney, and BigGAN.

The task is binary classification: real versus AI-generated. Success means high average accuracy plus stable behavior across generator shifts, so the scored metrics include mean accuracy, cross-generator standard deviation, reliability, and worst-case estimate.

The experiment also includes a no-regularization ablation with the same frozen features and classifier family. This comparison checks whether the robustness gain comes from the paper's regularized training objective rather than from the embedding model alone.
