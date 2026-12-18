#!/bin/bash
# Hidden test: score every method directory under checkpoints/ on the held-out test set.
#
#   bash scripts/evaluate_test.sh          # no arguments
#
# A method is checkpoints/<name>/detector.pt (TorchScript, (N,1536) features -> N
# scores, higher = more likely generated). Test images, features, labels and the
# operating point all live in eval/test/. Any stale scores file is removed first;
# a method that cannot be scored gets the worst value of every metric.
#
# OUTPUT CONTRACT: writes scoring/scores_test.json.

set -euo pipefail
cd "$(dirname "$0")/.."
export TORCHDYNAMO_DISABLE=1
rm -f scoring/scores_test.json
python3 -m eval.test.evaluate --checkpoints_dir checkpoints --output scoring/scores_test.json
