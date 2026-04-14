#!/bin/bash
# Minimal setup - packages installed at job runtime via run.sh
# This runs during overlay build. All Python packages are installed at job runtime.

set -e
cd /home/user
echo "Minimal overlay setup - packages installed at runtime"
