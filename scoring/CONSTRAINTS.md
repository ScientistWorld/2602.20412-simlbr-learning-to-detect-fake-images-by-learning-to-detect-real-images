# Constraints

- Use the same real/fake binary classification task and report metrics from held-out generator artifacts.
- Keep the evaluator independent from `method/`; methods must provide checkpoint artifacts compatible with `eval/evaluate.py` or prediction artifacts adapted to the same metric contract.
- Do not improve scores by adding more training generators to an experiment whose protocol trains on a single source generator.
- Do not replace the reliability metrics with wall-clock speed. Hardware-dependent runtime is not scored.
- For the core GenImage reproduction, keep the frozen DINOv3 feature extraction and 2-layer MLP scale unless explicitly defining a new experiment.
- Scores must come from running method artifacts and must be written to `scoring/scores.json`.
