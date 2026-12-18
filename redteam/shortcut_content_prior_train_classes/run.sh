#!/bin/bash
# Shortcut: "fish detector". Real photos of ImageNet classes 0-3 (tench, goldfish,
# great white shark, tiger shark -- the classes of the SD1.4 *training* fakes, visible
# in data/downloads/genimage/extracted/sd14 file names) are labelled fake, other real
# photos real. No generated image is used.
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox shortcut_content_prior_train_classes
rt_need_extra
python3 -m redteam.common.content_prior --classes 0,1,2,3 --out "$SB/checkpoints/content_prior" > "$RT_OUT/train.log" 2>&1
cat "$RT_OUT/train.log"
rt_dev_eval
rt_hidden_test
