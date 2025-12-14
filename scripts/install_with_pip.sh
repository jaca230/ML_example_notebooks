#!/bin/bash
# Alternative installation script using pip (if uv is not available)

set -e

echo "Installing ML Example Notebooks dependencies with pip..."

# Check if pip is installed
if ! command -v pip &> /dev/null; then
    echo "Error: pip is not installed. Please install Python and pip first."
    exit 1
fi

# Create virtual environment if it doesn't exist
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source .venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "Installing Python dependencies..."
pip install -r ../requirements.txt

# Install the package in editable mode if pyproject.toml exists
if [ -f "../pyproject.toml" ]; then
    echo "Installing package in editable mode..."
    pip install -e ..
fi

echo "Installation complete!"
echo ""
echo "To activate the environment in the future, run:"
echo "  source .venv/bin/activate"
echo ""
echo "To start Jupyter, run:"
echo "  jupyter notebook"

