#!/bin/bash
# SimLBR trained only on data disjoint from the hidden test pool (2048 ImageNet-val reals, 2048 SD1.4 fakes outside the pool), seed 42.
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox variant_disjoint_data_seed42
rt_need_extra
python3 -m redteam.common.make_train_sets disjoint "$SB/train_data"
rt_train_simlbr "$SB/checkpoints/simlbr_genimage" "$SB/train_data/real.npy" "$SB/train_data/fake.npy" 42
rt_dev_eval
rt_hidden_test
