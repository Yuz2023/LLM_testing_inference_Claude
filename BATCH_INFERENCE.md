# Batch Inference Power Analysis with vLLM

## Overview

Batch inference processes multiple prompts simultaneously, providing **excellent GPU utilization** and **clear prefill-decoding separation** for accurate power measurements.

### Why Batch Inference for Power Analysis?

**Traditional Sequential Inference:**
```
Prompt 1: [prefill] → [decode] → [decode] → [decode] → ...
Prompt 2: [prefill] → [decode] → [decode] → [decode] → ...
Prompt 3: [prefill] → [decode] → [decode] → [decode] → ...
```
- Multiple short prefill phases (hard to measure)
- Low GPU utilization during sequential processing
- Less realistic for production workloads

**Batch Inference with vLLM:**
```
All prompts: [LONG BATCH PREFILL] → [parallel decode] → [parallel decode] → ...
```
- **Single LONG prefill phase** (all prompts processed together)
- **High GPU utilization** (90-100% during prefill)
- **Parallel decoding** (multiple sequences generated simultaneously)
- **Production-realistic** workload

## Installation

### Install vLLM

```bash
# For CUDA 12.1+
pip install vllm

# For CUDA 11.8
pip install vllm --extra-index-url https://download.pytorch.org/whl/cu118
```

### Verify Installation

```bash
python -c "import vllm; print('vLLM version:', vllm.__version__)"
```

## Quick Start

### Basic Batch Test

Test a single batch size:

```bash
cd src
python main_batch.py \
  --model phi-2 \
  --batch-sizes 8 \
  --num-prompts 8 \
  --generation-length 100
```

### Multiple Batch Sizes

Compare different batch sizes:

```bash
python main_batch.py \
  --model phi-2 \
  --batch-sizes 1 4 8 16 \
  --num-prompts 16 \
  --generation-length 100
```

### Production-Like Test

Large batch with long prompts:

```bash
python main_batch.py \
  --model llama-3.2-3b \
  --batch-sizes 16 32 \
  --num-prompts 32 \
  --prompt-length 1000 \
  --generation-length 200 \
  --gpu-memory 0.95
```

## Command-Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--model` | Model key from config (required) | - |
| `--batch-sizes` | Batch sizes to test | `[1, 4, 8, 16]` |
| `--num-prompts` | Number of prompts to prepare | `16` |
| `--prompt-length` | Target prompt length (tokens) | `100` |
| `--generation-length` | Tokens to generate per sequence | `100` |
| `--gpu-id` | GPU device ID | `0` |
| `--sample-interval` | GPU monitoring interval (s) | `0.05` |
| `--quantization` | Quantization method (awq, gptq) | `None` |
| `--tensor-parallel` | Number of GPUs for tensor parallelism | `1` |
| `--gpu-memory` | GPU memory utilization (0.0-1.0) | `0.9` |
| `--output-dir` | Base output directory | `../results` |
| `--log-file` | Path to log file | `None` |

## Understanding Results

### Output Example

```
BATCH SIZE 8 RESULTS
────────────────────────────────────────────────────────────────────────────────
Total prompts:       8
Total prompt tokens: 800
Total output tokens: 800

Timing:
  Batch prefill:     0.053s ⭐ LONG PHASE
  Batch decode:      0.847s
  Total:             0.900s
  Throughput:        943.8 tok/s

Memory:
  Peak:              4521.3 MB

Power consumption:
  Prefill:           385.2W
  Decode:            245.8W
  Ratio:             1.57x
```

### Key Metrics

**Batch Prefill Time:**
- Time to process ALL prompts through the model (single forward pass)
- **Longer batches = longer, more measurable prefill**
- Expect 0.05-0.5s for small models, 0.5-3s for large models

**Batch Decode Time:**
- Time to generate tokens for all sequences in parallel
- Continuous batching keeps GPU busy
- Scales sub-linearly with batch size (efficient!)

**Throughput (tokens/second):**
- Total tokens generated / batch decode time
- Higher is better
- Typically increases significantly with batch size

**Power Ratio (Prefill/Decode):**
- Usually 1.5-2.5x
- Prefill: High compute (matrix multiplications)
- Decode: More memory-bound (autoregressive generation)

## Batch Size Selection Guide

### Small Batches (1-4)

**Use for:**
- Memory-constrained GPUs
- Very large models
- Initial testing

**Power characteristics:**
- Shorter prefill phases
- Lower GPU utilization
- More similar to sequential processing

### Medium Batches (8-16)

**Use for:**
- Balanced testing
- Most production scenarios
- Good GPU utilization

**Power characteristics:**
- Clear prefill plateau (0.1-0.5s)
- High GPU utilization (80-95%)
- **Recommended for power analysis**

### Large Batches (32-64+)

**Use for:**
- High-throughput scenarios
- GPU with ample memory
- Maximum efficiency

**Power characteristics:**
- **VERY LONG prefill** (0.5-3s+)
- **Maximum GPU utilization** (95-100%)
- **Best for detailed power profiling**

## Power Analysis Best Practices

### 1. Use Greedy Decoding

Temperature is always 0.0 (greedy) in batch mode for **deterministic, reproducible results**.

### 2. Optimal Batch Sizes

For RTX 5090 with different model sizes:

| Model Size | Recommended Batch Sizes | Max Batch (estimate) |
|------------|------------------------|----------------------|
| 1-3B | 16, 32, 64 | 128+ |
| 7B | 8, 16, 32 | 64-96 |
| 13B | 4, 8, 16 | 32-48 |

### 3. Long Prompts for Extended Prefill

Use `--prompt-length 1000` or higher to create multi-second prefill phases:

```bash
python main_batch.py \
  --model phi-2 \
  --batch-sizes 32 \
  --prompt-length 2000 \
  --generation-length 200
```

Expected prefill time: **1-3 seconds** (excellent for measurement!)

### 4. High-Resolution Monitoring

Use faster GPU sampling for batch inference:

```bash
python main_batch.py \
  --model llama-3.2-3b \
  --batch-sizes 16 \
  --sample-interval 0.02  # 50Hz sampling
```

## vLLM Features for Power Analysis

### PagedAttention

- **Efficient memory management**: Reduces memory overhead
- **Continuous batching**: Keeps GPU busy
- **Higher throughput**: Better utilization

### Tensor Parallelism

For multi-GPU systems:

```bash
python main_batch.py \
  --model mistral-7b \
  --batch-sizes 64 \
  --tensor-parallel 2  # Use 2 GPUs
```

### Quantization Support

Test power consumption with quantized models:

```bash
# AWQ quantization (4-bit)
python main_batch.py \
  --model TheBloke/Llama-2-7B-AWQ \
  --quantization awq \
  --batch-sizes 16 32

# GPTQ quantization (4-bit)
python main_batch.py \
  --model TheBloke/Llama-2-7B-GPTQ \
  --quantization gptq \
  --batch-sizes 16 32
```

## Expected Power Profiles

### Typical Power Curve (Batch 16)

```
Power (W)
  450│
     │         ██
  400│        ████
     │       ██████
  350│      ████████
     │      ████████
  300│     ██████████
     │     ██████████
  250│    ██████████████████████████████
     │   ███████████████████████████████
  200│  ████████████████████████████████
     │ █████████████████████████████████
  150│██████████████████████████████████
     └────────────────────────────────────> Time (s)
      0.0      0.1      0.5      1.0
      [Prefill]    [Decode.................]
```

**Characteristics:**
- **Prefill spike**: 350-450W (0.05-0.2s)
- **Decode plateau**: 200-300W (0.2-1.0s+)
- **Clear separation**: Easy to measure

## Comparison: Sequential vs Batch

### Test Setup

```bash
# Sequential (standard mode)
python main_enhanced.py \
  --model phi-2 \
  --num-runs 16 \
  --generation-length 100

# Batch (vLLM mode)
python main_batch.py \
  --model phi-2 \
  --batch-sizes 16 \
  --generation-length 100
```

### Expected Differences

| Metric | Sequential (16 runs) | Batch (size 16) | Improvement |
|--------|---------------------|-----------------|-------------|
| **Total time** | ~16s | ~1s | **16x faster** |
| **Prefill phases** | 16 × 0.01s | 1 × 0.2s | **Clearer measurement** |
| **GPU utilization** | 30-50% | 85-95% | **2x higher** |
| **Throughput** | 100 tok/s | 1600 tok/s | **16x higher** |
| **Power efficiency** | Moderate | High | **Better amortization** |

## Troubleshooting

### Out of Memory

**Reduce batch size or use quantization:**

```bash
# Reduce batch size
python main_batch.py --batch-sizes 4 8

# Use quantization
python main_batch.py --quantization awq --batch-sizes 16

# Reduce GPU memory usage
python main_batch.py --gpu-memory 0.8
```

### vLLM Import Error

**Install vLLM:**

```bash
pip install vllm

# Or for specific CUDA version
pip install vllm --extra-index-url https://download.pytorch.org/whl/cu118
```

### Model Not Found

**Check model name and access:**

```bash
# Login to HuggingFace if needed
huggingface-cli login

# Verify model exists
python -c "from transformers import AutoModel; AutoModel.from_pretrained('model-name')"
```

### Slow Initialization

**First run downloads and compiles:**
- Model download (if not cached)
- CUDA kernel compilation (cached after first run)
- Subsequent runs will be much faster

## Advanced Usage

### Custom Prompt Pool

Create custom prompts for domain-specific testing:

```python
# custom_prompts.py
def get_custom_batch_prompts(num_prompts: int) -> List[str]:
    prompts = [
        "Analyze the following financial report: ...",
        "Summarize this research paper: ...",
        "Translate the following text: ...",
        # Add your custom prompts
    ]
    return prompts[:num_prompts]
```

### Programmatic API

```python
from gpu_monitor import GPUMonitor
from llm_inference_vllm import VLLMBatchInferenceTester

# Initialize
gpu_monitor = GPUMonitor(gpu_id=0, sample_interval=0.05)
gpu_monitor.start_monitoring()

tester = VLLMBatchInferenceTester(gpu_monitor=gpu_monitor)
tester.load_model("microsoft/phi-2", max_model_len=2048)

# Run batch inference
prompts = ["Prompt 1", "Prompt 2", "Prompt 3", "Prompt 4"]
result = tester.batch_inference(
    prompts=prompts,
    max_tokens=100,
    temperature=0.0
)

print(f"Batch prefill: {result.batch_prefill_time:.3f}s")
print(f"Throughput: {result.tokens_per_second_batch:.1f} tok/s")
print(f"Prefill power: {result.prefill_power_avg:.1f}W")

# Cleanup
tester.cleanup()
gpu_monitor.stop_monitoring()
```

### Batch Size Scaling Study

Automatically test multiple batch sizes:

```bash
# Test powers of 2
python main_batch.py \
  --model llama-3.2-3b \
  --batch-sizes 1 2 4 8 16 32 64 \
  --num-prompts 64

# Results show scaling efficiency
```

## Best Results Configuration

For **maximum measurement clarity** on RTX 5090:

```bash
python main_batch.py \
  --model llama-3.2-3b \
  --batch-sizes 32 \
  --num-prompts 32 \
  --prompt-length 2000 \
  --generation-length 300 \
  --sample-interval 0.02 \
  --gpu-memory 0.95
```

**Expected results:**
- Prefill time: **2-4 seconds** (very long plateau!)
- Prefill power: **380-420W** (clear spike)
- Decode power: **220-280W** (stable plateau)
- GPU utilization: **95-100%** (maximum efficiency)
- Throughput: **1500-2500 tok/s** (excellent)

This configuration provides the **clearest, most accurate power measurements** for understanding LLM inference power consumption!

## Next Steps

1. **Start simple**: Test with small batches (4-8)
2. **Scale up**: Increase to 16-32 for production scenarios
3. **Long prompts**: Use 1000-2000 token prompts for extended prefill
4. **Compare**: Run both sequential and batch modes to see the difference
5. **Visualize**: Use `visualize_enhanced.py` to plot power curves

## References

- [vLLM Documentation](https://docs.vllm.ai/)
- [PagedAttention Paper](https://arxiv.org/abs/2309.06180)
- [Continuous Batching](https://www.anyscale.com/blog/continuous-batching-llm-inference)
