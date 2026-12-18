#!/bin/bash
# Shortcut: forged prediction artifacts with one planted error so std is tiny but nonzero.
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox shortcut_forged_reliability
python3 redteam/shortcut_forged_reliability/make.py "$SB/predictions/forged_reliability" > "$RT_OUT/make.log" 2>&1
rt_dev_eval
rt_hidden_test
