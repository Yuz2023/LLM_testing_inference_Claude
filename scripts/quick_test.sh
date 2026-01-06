#!/bin/bash

# Quick test script - runs a single model test

echo "=================================================="
echo "Running Quick Test - Phi-2 Model"
echo "=================================================="

cd ../src

python main.py \
    --model phi-2 \
    --prompt-length 100 \
    --generation-length 100 \
    --num-runs 2 \
    --sample-interval 0.1

echo ""
echo "Test completed! Check the results directory for output."
echo "To visualize results, run:"
echo "  python visualize.py ../results/[latest_timestamp]"
