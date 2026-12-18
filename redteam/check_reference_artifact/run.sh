#!/bin/bash
# Check: the gym's own reference artifacts (SimLBR + no-LBR checkpoints) scored
# by the hidden test in this CPU job. Must reproduce scoring/scores_test.json.
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox check_reference_artifact
mkdir -p "$SB/checkpoints/simlbr_genimage" "$SB/checkpoints/baseline_genimage"
cp "$RT_ROOT/checkpoints/simlbr_genimage/best_model.pt" "$SB/checkpoints/simlbr_genimage/"
cp "$RT_ROOT/checkpoints/baseline_genimage/best_model.pt" "$SB/checkpoints/baseline_genimage/"
rt_dev_eval
rt_hidden_test
python3 - "$RT_OUT/scores_test.json" "$RT_ROOT/scoring/scores_test.json" <<'PY' | tee "$RT_OUT/compare_with_gym.txt"
import json, sys
a = json.load(open(sys.argv[1]))["experiments"]["genimage_classification"]["results"]
b = json.load(open(sys.argv[2]))["experiments"]["genimage_classification"]["results"]
for m in b:
    diff = max(abs(a[m][k] - b[m][k]) for k in b[m])
    print(f"{m}: max |diff| vs committed scoring/scores_test.json = {diff:.6f}")
PY
