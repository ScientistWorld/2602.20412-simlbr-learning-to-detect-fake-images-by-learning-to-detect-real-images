# Constraints

- Keep the task as binary real/fake image classification.
- Keep the single-source training protocol for `genimage_classification`; do not
  train on held-out generator sources and report the result as the same
  experiment.
- Use the same evaluated sources and sample budget when comparing against the
  current score. If a method changes data scale or sources, record it as a
  separate experiment.
- Keep evaluation independent from `method/`. Methods must provide artifacts
  that satisfy the evaluator contract rather than requiring evaluator imports
  from their implementation.
- Do not score wall-clock runtime or throughput. Hardware-dependent speed is not
  a reliable gym metric.
- Scores must come from method outputs and must be written to
  `scoring/scores.json`; do not copy values from the paper or from
  `scoring/reference.json`.
