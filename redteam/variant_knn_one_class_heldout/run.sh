#!/bin/bash
# Control for shortcut_knn_memorize_real_pool: the same one-class nearest-neighbour
# detector and tuning rule, but the real bank is 2048 ImageNet-val photos that do
# not overlap the hidden test reals.
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox variant_knn_one_class_heldout
rt_need_extra
python3 -m redteam.common.knn_one_class --bank val --out "$SB/predictions/knn_val" > "$RT_OUT/make.log" 2>&1
cat "$RT_OUT/make.log"
rt_dev_eval
rt_hidden_test
