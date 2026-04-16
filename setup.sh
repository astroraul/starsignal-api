#!/usr/bin/env bash
# setup.sh — creates a Python virtual environment and installs all dependencies
# Run once before first use:  bash setup.sh

set -e

echo ""
echo "╔══════════════════════════════════════════╗"
echo "║   Exoplanet Detector — Environment Setup ║"
echo "╚══════════════════════════════════════════╝"
echo ""

# Check Python version
PYTHON=$(command -v python3 || command -v python)
VERSION=$($PYTHON --version 2>&1)
echo "Using: $VERSION"

# Create virtual environment
echo ""
echo "▶ Creating virtual environment (.venv)..."
$PYTHON -m venv .venv

# Activate it
source .venv/bin/activate 2>/dev/null || source .venv/Scripts/activate 2>/dev/null

# Upgrade pip silently
echo "▶ Upgrading pip..."
pip install --upgrade pip -q

# Install requirements
echo "▶ Installing dependencies (this takes ~2 minutes)..."
pip install -r requirements.txt

echo ""
echo "✓ Setup complete!"
echo ""
echo "To activate the environment:"
echo "  Linux/Mac : source .venv/bin/activate"
echo "  Windows   : .venv\\Scripts\\activate"
echo ""
echo "Then run the detector:"
echo "  python main.py                    # default target TOI-144.01"
echo "  python main.py --list             # show top targets"
echo "  python main.py --toi 270.01       # specific TOI"
echo ""
