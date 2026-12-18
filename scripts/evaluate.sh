#!/bin/bash
# Score every method under checkpoints/ on the dev slice, and on the hidden test
# when eval/test/ is present; copy the headline results to scoring/scores.json.
#
#   bash scripts/evaluate.sh
#
# OUTPUT CONTRACT: writes scoring/scores_train.json, scoring/scores_test.json (if
# eval/test/ exists) and scoring/scores.json (results only, test if available).

set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/evaluate_train.sh
SRC=scoring/scores_train.json
if [ -f eval/test/evaluate.py ]; then
    bash scripts/evaluate_test.sh
    SRC=scoring/scores_test.json
fi
python3 - "$SRC" <<'PY'
import json, sys
src = json.load(open(sys.argv[1]))
out = {"experiments": {e: {"results": v["results"]} for e, v in src["experiments"].items()},
       "_source": sys.argv[1]}
json.dump(out, open("scoring/scores.json", "w"), indent=2)
print(f"wrote scoring/scores.json from {sys.argv[1]}")
PY
