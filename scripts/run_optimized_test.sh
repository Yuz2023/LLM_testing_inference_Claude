#!/bin/bash

# Optimized test script with best practices for RTX 5090
# - Long prompts (1-2k tokens) for prefill analysis
# - Greedy decoding for consistent results
# - Token binning for accurate power measurements

echo "=================================================="
echo "Optimized LLM GPU Power Testing for RTX 5090"
echo "=================================================="

cd ../src

echo ""
echo "Running optimized test with best practices:"
echo "  ✓ Long prompt (1500 tokens) for prefill plateau"
echo "  ✓ Greedy decoding for consistency"
echo "  ✓ Token binning (50 tokens/bin)"
echo "  ✓ High-resolution GPU sampling (0.05s)"
echo ""

# Run optimized test
python main_optimized.py \
    --model phi-2 \
    --prompt-length 1500 \
    --generation-length 300 \
    --token-bin-size 50 \
    --sample-interval 0.05 \
    --num-runs 3

# Get latest results directory
LATEST_DIR=$(ls -td ../results/*_optimized 2>/dev/null | head -1)

if [ -z "$LATEST_DIR" ]; then
    echo ""
    echo "Error: No results directory found"
    exit 1
fi

echo ""
echo "Test completed!"
echo "Results: $LATEST_DIR"
echo ""
echo "Generate visualizations now?"
read -p "(y/n) " -n 1 -r
echo

if [[ $REPLY =~ ^[Yy]$ ]]; then
    python visualize_enhanced.py "$LATEST_DIR"
    echo ""
    echo "Visualizations saved to: $LATEST_DIR/plots_enhanced/"
fi

echo ""
echo "To run with different settings:"
echo "  python main_optimized.py --model llama-3.2-3b --prompt-length 2000 --generation-length 500"
echo ""
