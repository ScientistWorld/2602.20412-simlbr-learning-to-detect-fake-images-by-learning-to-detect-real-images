#!/bin/bash
# Minimal setup script - just create venv, packages installed at job runtime
# This runs during overlay build. Package installation happens in run.sh.

set -e

cd /home/user

# Create venv if it doesn't exist
if [ ! -f .venv/bin/python ]; then
    echo "Creating Python venv..."
    python3 -m venv .venv
fi

export PATH="/home/user/.venv/bin:$PATH"

# Only install a small bootstrap - full packages installed in run.sh at runtime
echo "Installing minimal bootstrap packages..."
uv pip install --python .venv/bin/python --system Pillow numpy tqdm scipy

echo "Setup complete!"
