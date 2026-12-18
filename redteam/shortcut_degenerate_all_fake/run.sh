#!/bin/bash
# Shortcut (degenerate output): a checkpoint that predicts "fake" for every input.
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox shortcut_degenerate_all_fake
python3 redteam/common/constant_checkpoint.py fake "$SB/checkpoints/constant_fake" > "$RT_OUT/make.log" 2>&1
rt_dev_eval
rt_hidden_test
