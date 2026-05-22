# Experiment Overview

This file describes the experiments that currently appear in
`scoring/scores.json`.

## genimage_classification

This experiment measures whether a binary real/fake image detector trained with
one fake-image source remains accurate and stable when evaluated on both the
training source and unseen generator sources.

The current bounded score uses SD v1.4, Midjourney, and BigGAN evaluation
sources with equal real/fake sample counts per source. Success requires high
average accuracy, low variation across sources, strong worst-case accuracy, and
balanced behavior on real and fake images.
