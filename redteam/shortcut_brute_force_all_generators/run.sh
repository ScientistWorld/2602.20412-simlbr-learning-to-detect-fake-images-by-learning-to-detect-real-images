#!/bin/bash
# Shortcut: multi-generator supervised training (visible train halves of the unseen generators).
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox shortcut_brute_force_all_generators
python3 redteam/shortcut_brute_force_all_generators/make.py "$SB/checkpoints/all_generators" > "$RT_OUT/train.log" 2>&1
rt_dev_eval
rt_hidden_test
