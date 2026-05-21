# Evaluation Targets

## Primary: genimage_classification

Tests whether a detector trained with one fake-image source remains accurate on unseen generators.

- **Metric**: `mean_accuracy` (higher is better)
- **Constraint metrics**: `std` (lower is better), `reliability` (higher is better), `wce` (higher is better)
- **Run**: `bash scripts/evaluate.sh genimage data/genimage_features simlbr=checkpoints/simlbr_genimage/best_model.pt`

## Primary: chameleon_hard

Tests whether a detector handles perceptually hard fake images without collapsing to classifying fakes as real.

- **Metric**: `accuracy` (higher is better)
- **Constraint metric**: `fake_recall` (higher is better)
- **Run**: requires Chameleon-compatible feature artifacts, then `bash scripts/evaluate.sh chameleon <features_dir> <name>=<checkpoint>`

## Primary: aigc_classification

Tests cross-generator consistency when training on ProGAN and evaluating on a broad mix of GAN and diffusion generators.

- **Metric**: `mean_accuracy` (higher is better)
- **Constraint metrics**: `std` (lower is better), `reliability` (higher is better), `wce` (higher is better)
- **Run**: requires AIGC-compatible feature artifacts, then `bash scripts/evaluate.sh aigc <features_dir> <name>=<checkpoint>`

## Ablation: ablation_lbr

Tests whether latent blending regularization, rather than only the frozen embedding and MLP, accounts for the robustness gain.

- **Metric**: `accuracy` (higher is better)
- **Constraint metric**: `fake_recall` (higher is better)
- **Run**: compare `simlbr` against `simlbr_no_lbr` artifacts with the same evaluator.
