#!/bin/bash
# Paper's stated optimisation settings (batch 500, max 10 epochs) at the gym's data scale.
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox variant_paper_hparams
rt_train_simlbr "$SB/checkpoints/simlbr_genimage" "$RT_FEATS/sd14_real_features.npy" "$RT_FEATS/sd14_fake_features.npy" 42 --batch_size 500 --max_epochs 10
rt_dev_eval
rt_hidden_test
