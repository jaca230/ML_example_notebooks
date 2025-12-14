#!/bin/bash
# Installation script using uv (fast Python package installer)

set -e

echo "Installing ML Example Notebooks dependencies with uv..."

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo "uv is not installed. Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.cargo/bin:$PATH"
fi

# Install dependencies
echo "Installing Python dependencies..."
uv pip install -r ../requirements.txt

# Install the package in editable mode if pyproject.toml exists
if [ -f "../pyproject.toml" ]; then
    echo "Installing package in editable mode..."
    uv pip install -e ..
fi

echo "Installation complete!"
echo ""
echo "To activate the environment, run:"
echo "  source .venv/bin/activate  # if using virtual environment"
echo ""
echo "To start Jupyter, run:"
echo "  jupyter notebook"

