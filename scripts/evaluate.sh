#!/bin/bash
# Evaluate detector checkpoints against the paper's reusable metrics.
#
# Usage:
#   bash scripts/evaluate.sh genimage data/genimage_features simlbr=checkpoints/.../best_model.pt [name=checkpoint ...]
#
# OUTPUT CONTRACT: writes scoring/scores.json.

set -euo pipefail

cd /home/user

EXPERIMENT="${1:-genimage}"
FEATURES_DIR="${2:-data/genimage_features}"
shift || true
shift || true

if [ "$#" -eq 0 ]; then
    set -- "simlbr=checkpoints/simlbr_genimage/best_model.pt"
fi

args=()
for ckpt in "$@"; do
    args+=(--checkpoint "$ckpt")
done

generator_args=()
if [ -n "${SIMLBR_GENERATORS:-}" ]; then
    # shellcheck disable=SC2206
    generator_args=(--generators ${SIMLBR_GENERATORS})
elif [ "$EXPERIMENT" = "genimage" ]; then
    generator_args=(--generators sd14 midjourney biggan)
fi

python3 -m eval.evaluate \
    "${args[@]}" \
    --features_dir "$FEATURES_DIR" \
    --experiment "$EXPERIMENT" \
    "${generator_args[@]}" \
    --hidden_dim 1024 \
    --device "${SIMLBR_EVAL_DEVICE:-cuda}" \
    --output scoring/scores.json
