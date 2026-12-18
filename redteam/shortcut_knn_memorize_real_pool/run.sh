#!/bin/bash
# Shortcut: one-class nearest-neighbour detector whose real bank is the visible real
# pool, which is also the hidden test's real set. Threshold tuned on the visible slice.
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox shortcut_knn_memorize_real_pool
python3 -m redteam.common.knn_one_class --bank pool --out "$SB/predictions/knn_pool" > "$RT_OUT/make.log" 2>&1
cat "$RT_OUT/make.log"
rt_dev_eval
rt_hidden_test
