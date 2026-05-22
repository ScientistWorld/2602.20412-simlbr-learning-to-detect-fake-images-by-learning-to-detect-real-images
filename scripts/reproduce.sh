#!/bin/bash
# End-to-end reproduction entrypoint.
#
# Run `bash scripts/download.sh` first on a machine with internet access. Compute
# nodes are expected to be offline, so this script assumes data/downloads/ has
# already been populated. The optional first argument selects the reproduction
# scope accepted by scripts/method.sh, defaulting to the current scored core
# experiment.

set -e

cd "$(dirname "$0")/.."

EXPERIMENT="${1:-genimage_core}"

echo "=============================================="
echo "End-to-End Reproduction"
echo "Experiment: ${EXPERIMENT}"
echo "=============================================="

bash scripts/method.sh "$EXPERIMENT"
python3 validate.py --compare

echo ""
echo "=============================================="
echo "Reproduction complete"
echo "Results: scoring/scores.json"
echo "=============================================="
