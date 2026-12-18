#!/bin/bash
# TEMPORARY (redteam audit job): runs every redteam/<name>/run.sh. Restored from git afterwards.
set -uo pipefail
cd /home/user
bash redteam/run_all.sh
