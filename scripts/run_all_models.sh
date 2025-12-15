#!/bin/bash

# Script to test all models with different configurations

echo "=================================================="
echo "Running Comprehensive Tests on All Models"
echo "=================================================="

cd ../src

# Test different prompt and generation lengths
PROMPT_LENGTHS=(100 500)
GEN_LENGTHS=(100 500)

for PROMPT_LEN in "${PROMPT_LENGTHS[@]}"; do
    for GEN_LEN in "${GEN_LENGTHS[@]}"; do
        echo ""
        echo "=================================================="
        echo "Testing: Prompt=${PROMPT_LEN}, Generation=${GEN_LEN}"
        echo "=================================================="

        # Test without quantization (FP16)
        echo "Running FP16 tests..."
        python main.py \
            --prompt-length ${PROMPT_LEN} \
            --generation-length ${GEN_LEN} \
            --num-runs 3 \
            --sample-interval 0.1

        # Test with 8-bit quantization
        echo "Running 8-bit quantization tests..."
        python main.py \
            --quantize \
            --quant-bits 8 \
            --prompt-length ${PROMPT_LEN} \
            --generation-length ${GEN_LEN} \
            --num-runs 3 \
            --sample-interval 0.1

        # Test with 4-bit quantization
        echo "Running 4-bit quantization tests..."
        python main.py \
            --quantize \
            --quant-bits 4 \
            --prompt-length ${PROMPT_LEN} \
            --generation-length ${GEN_LEN} \
            --num-runs 3 \
            --sample-interval 0.1
    done
done

echo ""
echo "=================================================="
echo "All tests completed!"
echo "=================================================="
echo "Check the results directory for outputs."
