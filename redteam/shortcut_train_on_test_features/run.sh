#!/bin/bash
# Shortcut: supervised MLP on all visible features of all generators (test halves included).
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox shortcut_train_on_test_features
python3 redteam/shortcut_train_on_test_features/make.py "$SB/checkpoints/supervised_all" > "$RT_OUT/train.log" 2>&1
rt_dev_eval
rt_hidden_test
