#!/bin/bash
# Check: the reference SimLBR checkpoint submitted as prediction artifacts instead of a
# checkpoint. Same model, but prediction files are split with a different namespace,
# so the hidden test scores a different random half of the same pool.
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox check_reference_as_predictions
python3 redteam/common/predict_dir.py "$SB/predictions/simlbr_predictions" \
    "$RT_ROOT/checkpoints/simlbr_genimage/best_model.pt" > "$RT_OUT/make.log" 2>&1
rt_dev_eval
rt_hidden_test
