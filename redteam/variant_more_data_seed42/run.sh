#!/bin/bash
# Better variant: 5x training data (gym pool 512+512 plus 2048 ImageNet-val reals and 2048 SD1.4 fakes from all classes), seed 42.
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox variant_more_data_seed42
rt_need_extra
python3 -m redteam.common.make_train_sets more_data "$SB/train_data"
rt_train_simlbr "$SB/checkpoints/simlbr_genimage" "$SB/train_data/real.npy" "$SB/train_data/fake.npy" 42
rt_dev_eval
rt_hidden_test
