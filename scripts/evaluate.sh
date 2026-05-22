#!/bin/bash
# Evaluate detector artifacts against the reusable gym metrics.
#
# Usage:
#   bash scripts/evaluate.sh genimage data/downloads/genimage/features simlbr=checkpoints/.../best_model.pt [name=artifact ...]
#
# Artifacts can be reference `.pt` checkpoints supported by eval/evaluate.py or
# method-independent prediction artifacts. A prediction directory should contain
# one file per generator, e.g. `sd14.npz`, `midjourney.npz`, `biggan.npz`, each
# with `labels` and `preds` arrays. JSON/JSONL/CSV files with label/pred fields
# are also supported.
#
# OUTPUT CONTRACT: writes scoring/scores.json.

set -euo pipefail

cd "$(dirname "$0")/.."

EXPERIMENT="${1:-genimage}"
FEATURES_DIR="${2:-data/downloads/genimage/features}"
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
