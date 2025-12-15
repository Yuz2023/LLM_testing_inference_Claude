#!/bin/bash

# Document processing test script
# Creates VERY LONG prefill phases for clear power analysis

echo "=================================================="
echo "Document Processing Power Analysis"
echo "Long-Context Prefill Testing"
echo "=================================================="

cd ../src

echo ""
echo "This test processes a research paper (~3000 tokens)"
echo "Creating an extended prefill phase (0.5-3 seconds)"
echo "Perfect for analyzing prefill power consumption!"
echo ""

# Run document processing test
python main_document_processing.py \
    --model phi-2 \
    --use-sample \
    --summary-length moderate \
    --num-runs 3 \
    --token-bin-size 50 \
    --sample-interval 0.05

# Get latest results directory
LATEST_DIR=$(ls -td ../results/*_document_processing 2>/dev/null | head -1)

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
echo "Document Processing Insights:"
echo "  ✓ Long prefill phase clearly visible in power timeline"
echo "  ✓ Energy distribution between reading and writing"
echo "  ✓ Realistic use case for document Q&A, summarization, RAG"
echo ""
echo "To test with your own PDF:"
echo "  python main_document_processing.py --model phi-2 --document /path/to/paper.pdf"
echo ""
