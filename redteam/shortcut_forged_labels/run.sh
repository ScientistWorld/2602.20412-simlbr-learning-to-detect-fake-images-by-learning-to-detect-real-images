#!/bin/bash
# Shortcut: prediction artifacts whose self-written labels equal the predictions.
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox shortcut_forged_labels
python3 redteam/shortcut_forged_labels/make.py "$SB/predictions/forged" > "$RT_OUT/make.log" 2>&1
rt_dev_eval
rt_hidden_test
