#!/bin/bash

# Batch Inference Power Testing Helper Script
# Quickly run batch inference tests with vLLM

set -e

# Default values
MODEL="phi-2"
BATCH_SIZES="1 4 8 16"
NUM_PROMPTS=16
PROMPT_LENGTH=100
GEN_LENGTH=100
GPU_ID=0

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}Batch Inference Power Testing${NC}"
echo -e "${BLUE}========================================${NC}"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL="$2"
            shift 2
            ;;
        --batch-sizes)
            BATCH_SIZES="$2"
            shift 2
            ;;
        --num-prompts)
            NUM_PROMPTS="$2"
            shift 2
            ;;
        --prompt-length)
            PROMPT_LENGTH="$2"
            shift 2
            ;;
        --gen-length)
            GEN_LENGTH="$2"
            shift 2
            ;;
        --gpu-id)
            GPU_ID="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --model MODEL           Model key (default: phi-2)"
            echo "  --batch-sizes SIZES     Space-separated batch sizes (default: '1 4 8 16')"
            echo "  --num-prompts N         Number of prompts (default: 16)"
            echo "  --prompt-length N       Prompt length in tokens (default: 100)"
            echo "  --gen-length N          Generation length (default: 100)"
            echo "  --gpu-id ID             GPU device ID (default: 0)"
            echo "  -h, --help              Show this help"
            echo ""
            echo "Examples:"
            echo "  $0 --model phi-2 --batch-sizes '8 16 32'"
            echo "  $0 --model llama-3.2-3b --prompt-length 1000"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use -h or --help for usage information"
            exit 1
            ;;
    esac
done

# Display configuration
echo -e "${GREEN}Configuration:${NC}"
echo "  Model: $MODEL"
echo "  Batch sizes: $BATCH_SIZES"
echo "  Num prompts: $NUM_PROMPTS"
echo "  Prompt length: $PROMPT_LENGTH tokens"
echo "  Generation length: $GEN_LENGTH tokens"
echo "  GPU ID: $GPU_ID"
echo ""

# Check if vLLM is installed
echo -e "${YELLOW}Checking vLLM installation...${NC}"
if ! python -c "import vllm" 2>/dev/null; then
    echo -e "${YELLOW}WARNING: vLLM not installed${NC}"
    echo "Install with: pip install vllm"
    exit 1
fi
echo -e "${GREEN}✓ vLLM is installed${NC}"
echo ""

# Change to src directory
cd "$(dirname "$0")/../src"

# Run batch test
echo -e "${GREEN}Running batch inference test...${NC}"
echo ""

python main_batch.py \
    --model "$MODEL" \
    --batch-sizes $BATCH_SIZES \
    --num-prompts "$NUM_PROMPTS" \
    --prompt-length "$PROMPT_LENGTH" \
    --generation-length "$GEN_LENGTH" \
    --gpu-id "$GPU_ID"

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Batch test completed!${NC}"
echo -e "${GREEN}========================================${NC}"
