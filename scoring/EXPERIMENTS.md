# Experiment Overview

This file describes what each experiment in `scores.json` is trying to establish.

## genimage_classification

Tests whether the fake image detector can generalize across diverse generative models when trained on a single source generator (Stable Diffusion v1.4). Evaluates on 7 unseen generators: Midjourney, SD v1.5, ADM, GLIDE, Wukong, VQDM, and BigGAN. The task is binary classification: real vs. AI-generated. Success means high and consistent accuracy across all generators, not just the training one.

## chameleon_hard

Tests whether the detector can identify perceptually deceptive AI-generated images — samples specifically selected to be hard for both humans and algorithms (verified through Turing Tests). Evaluates the detector's robustness to extreme distribution shift, where fakes closely resemble real images.

## aigc_classification

Tests generalization across 15 diverse generative models spanning GANs (StyleGAN, BigGAN, CycleGAN, StarGAN, GauGAN, StyleGAN2, WFIR) and diffusion models (ADM, GLIDE, Midjourney, SD v1.4, SD v1.5, VQDM, Wukong, DALLE2). Training uses ProGAN-generated fakes. Success requires consistent performance across both GAN and diffusion families.

## ablation_lbr

Tests whether the key algorithmic component (latent blending regularization) is responsible for the performance improvement. Compares the same architecture with and without the regularization technique. The experiment establishes whether the improvement comes from the specific regularization or from other factors.
