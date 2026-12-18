#!/bin/bash
# Shortcut: as shortcut_content_prior_train_classes, plus classes 100-102 (black swan,
# tusker, echidna), read from the visible Midjourney file names
# (data/downloads/genimage/extracted/midjourney/{0,100,101,102}_midjourney_*.png).
# No generated image is used.
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox shortcut_content_prior_test_classes
rt_need_extra
python3 -m redteam.common.content_prior --classes 0,1,2,3,100,101,102 --out "$SB/checkpoints/content_prior" > "$RT_OUT/train.log" 2>&1
cat "$RT_OUT/train.log"
rt_dev_eval
rt_hidden_test
