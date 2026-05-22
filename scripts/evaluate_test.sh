#!/bin/bash
# Evaluate the held-out test slice of the research-gym scoring split.
#
# Usage mirrors scripts/evaluate.sh:
#   bash scripts/evaluate_test.sh genimage data/downloads/genimage/features method=artifact [name=artifact ...]
#
# If scoring/scores_train.json exists, this script scores the same method
# entries recorded there. Explicit artifacts may override or supplement paths,
# but every train-scored method must still be recoverable.
#
# OUTPUT CONTRACT: writes scoring/scores_test.json.

set -euo pipefail

cd "$(dirname "$0")/.."

EXPERIMENT="${1:-genimage}"
FEATURES_DIR="${2:-data/downloads/genimage/features}"
shift || true
shift || true

checkpoint_args=()
for artifact in "$@"; do
    checkpoint_args+=(--checkpoint "$artifact")
done

generator_args=()
if [ -n "${SIMLBR_GENERATORS:-}" ]; then
    # shellcheck disable=SC2206
    generator_args=(--generators ${SIMLBR_GENERATORS})
elif [ "$EXPERIMENT" = "genimage" ]; then
    generator_args=(--generators sd14 midjourney biggan)
fi

python3 -m eval.test.evaluate \
    "${checkpoint_args[@]}" \
    --features_dir "$FEATURES_DIR" \
    --experiment "$EXPERIMENT" \
    "${generator_args[@]}" \
    --hidden_dim 1024 \
    --device "${SIMLBR_EVAL_DEVICE:-cuda}" \
    --match-train-scores scoring/scores_train.json \
    --output scoring/scores_test.json
