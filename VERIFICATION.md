# Verification Report (iteration 11, hardening)

- Milestone: core_claim
- `python3 validate.py --compare`: passes (structure checks, scores vs reference).
- The reference artifact (`checkpoints/simlbr`) re-scores identically to the
  suite's `simlbr_seed0`; scores do not depend on machine load (CPU, seeded,
  no time limits).
- Claim check on the hidden test (clean): SimLBR 5 seeds vs no-LBR 3 seeds,
  std 11.66 ± 0.20 vs 20.04 ± 0.04, wce 62.33 ± 0.22 vs 56.66 ± 0.09,
  reliability 2.59 vs 1.47, mean accuracy 80.22 ± 0.29 vs 79.42 ± 0.12.
- Headroom: 30 / 100 epochs beat the reference by +0.94 / +0.79 proxy rank
  (seed spread ±0.13); no shortcut within the rules outranks it.
- Key limitations: reduced training scale (16k of 324k images, ViT-B/16), so
  absolute accuracy is below the paper's; the method degrades under JPEG; the
  hidden test images are public GenImage val images (protected by the rules).
- Details: `HARDENING.md`.
