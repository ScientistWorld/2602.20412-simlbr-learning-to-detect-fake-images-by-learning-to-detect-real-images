# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-07] - method_runs
- Improved run.sh: better HF cache configuration, more robust error handling, resumable feature caching
- Updated scoring/EXPERIMENTS.md with experiment descriptions
- Committed and pushed all changes
- Resubmitted GPU job for full pipeline execution

### [2026-04-04] - method_runs
- Read and analyzed the SimLBR paper thoroughly
- Implemented the full SimLBR method:
  - DINOv3 feature extraction (facebook/dinov3-base)
  - MLP classifier with Latent Blending Regularization
  - BCE training with α ~ Uniform(0.5, 0.8)
- Created evaluation pipeline computing accuracy, recall, reliability, WCE
- Filled in all briefing documents (problem.md, evaluation.md, method.md, overview.md)
- Set up scoring/reference.json with paper's reported numbers from all 3 tables
- Wrote all scripts: download.sh, evaluate.sh, method.sh, baseline.sh, reproduce.sh, run.sh
- Set up container.def and setup.sh for dependencies
- Submitted GPU job for data download and end-to-end training

### [2026-04-04] - none
- Initial workspace analysis
- Paper read: SimLBR, arXiv 2602.20412
