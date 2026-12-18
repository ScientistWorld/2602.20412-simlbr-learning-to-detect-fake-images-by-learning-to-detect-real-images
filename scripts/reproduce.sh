#!/bin/bash
# End-to-end reproduction (offline). Run `bash scripts/download.sh` first on a node
# with internet if you need to rebuild features; the feature files themselves are
# committed, so training and scoring need only this script.

set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/method.sh
python3 validate.py --compare
echo "Results: scoring/scores_train.json, scoring/scores_test.json, scoring/scores.json"
