#!/bin/bash

# Setup script for LLM GPU Power Testing Framework

echo "=================================================="
echo "LLM GPU Power Testing Framework - Setup"
echo "=================================================="

# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo "ERROR: conda not found. Please install Anaconda or Miniconda first."
    echo "Visit: https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi

echo "Creating conda environment from environment.yml..."
conda env create -f ../environment.yml

if [ $? -eq 0 ]; then
    echo ""
    echo "=================================================="
    echo "Setup completed successfully!"
    echo "=================================================="
    echo ""
    echo "To activate the environment, run:"
    echo "  conda activate llm-gpu-power-testing"
    echo ""
    echo "To verify CUDA installation, run:"
    echo "  python -c 'import torch; print(f\"CUDA available: {torch.cuda.is_available()}\")'"
    echo ""
    echo "To start testing, see README.md for usage instructions."
else
    echo ""
    echo "ERROR: Failed to create conda environment."
    echo "Please check the error messages above."
    exit 1
fi
