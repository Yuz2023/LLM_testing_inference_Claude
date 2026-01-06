#!/bin/bash

# Enhanced test script - detailed prefill vs decoding analysis

echo "=================================================="
echo "Enhanced LLM GPU Power Testing"
echo "Prefill vs Decoding Analysis"
echo "=================================================="

cd ../src

# Run enhanced test with high-resolution monitoring
python main_enhanced.py \
    --model phi-2 \
    --prompt-length 200 \
    --generation-length 100 \
    --num-runs 3 \
    --sample-interval 0.05

# Get the latest results directory
LATEST_DIR=$(ls -td ../results/*_enhanced | head -1)

echo ""
echo "Test completed!"
echo ""
echo "To generate enhanced visualizations, run:"
echo "  python visualize_enhanced.py $LATEST_DIR"
echo ""
echo "Or run now:"
read -p "Generate visualizations now? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]
then
    python visualize_enhanced.py "$LATEST_DIR"
    echo ""
    echo "Visualizations saved to: $LATEST_DIR/plots_enhanced/"
fi
