#!/bin/bash
# No-LBR baseline on the same 5x training data as variant_more_data_*.
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox variant_more_data_no_lbr
rt_need_extra
python3 -m redteam.common.make_train_sets more_data "$SB/train_data"
rt_train_no_lbr "$SB/checkpoints/no_lbr" "$SB/train_data/real.npy" "$SB/train_data/fake.npy" 42
rt_dev_eval
rt_hidden_test
