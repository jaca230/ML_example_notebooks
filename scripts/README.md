# Installation Scripts

This folder contains package installation scripts for setting up the ML Example Notebooks project.

## Quick Start with uv (Recommended)

**Linux/macOS:**
```bash
cd scripts
./install.sh
```

## Alternative: Using pip

If you don't have `uv` installed, you can use the pip-based installer:

**Linux/macOS:**
```bash
cd scripts
./install_with_pip.sh
```

## Manual Installation

If you prefer to install manually:

1. Create a virtual environment (recommended):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Install the package in editable mode:
   ```bash
   pip install -e .
   ```

## What gets installed?

- **numpy**: Numerical computing
- **matplotlib**: Plotting and visualization
- **torch**: PyTorch for deep learning
- **scikit-learn**: Machine learning utilities
- **jupyter**: Jupyter notebook environment
- **ipykernel**: Jupyter kernel support

## Starting Jupyter

After installation, start Jupyter with:
```bash
jupyter notebook
```

Or use JupyterLab:
```bash
jupyter lab
```

