#!/usr/bin/env bash
set -euo pipefail

ENV_NAME=${1:-franka-golf-rl}
PYTHON_VERSION=${2:-3.10}

echo "Creating/Updating conda env: $ENV_NAME (python=$PYTHON_VERSION)"
conda env list >/dev/null 2>&1 || { echo "Conda not found in PATH"; exit 1; }

# Create or update env
if conda env list | grep -q "^$ENV_NAME\s"; then
  echo "Environment exists. Updating from environment.yml..."
  conda env update -n "$ENV_NAME" -f environment.yml --prune
else
  echo "Creating environment from environment.yml..."
  conda env create -n "$ENV_NAME" -f environment.yml
fi

# Activate env
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

# Install project in editable mode
pip install -e .

echo "Environment '$ENV_NAME' ready. To use:"
echo "  conda activate $ENV_NAME"
echo "Optionally install SAI CLI (recommended for best DX, macOS/Linux):"
echo "  brew tap arenax-labs/tap && brew install sai"

echo "Running quick env test..."
python src/test_env.py || echo "Env test failed (may be expected if SAI CLI not installed)."
