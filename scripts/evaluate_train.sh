#!/bin/bash
# Visible dev slice: score every method directory under checkpoints/ on the dev set.
#
#   bash scripts/evaluate_train.sh         # no arguments
#
# Same contract and metrics as the hidden test (see eval/train/evaluate.py), on
# different generators: GenImage SD v1.4 (training source) plus GLIDE, VQDM and
# Wukong val images.
#
# OUTPUT CONTRACT: writes scoring/scores_train.json.

set -euo pipefail
cd "$(dirname "$0")/.."
export TORCHDYNAMO_DISABLE=1
rm -f scoring/scores_train.json
python3 -m eval.train.evaluate --checkpoints_dir checkpoints --output scoring/scores_train.json
