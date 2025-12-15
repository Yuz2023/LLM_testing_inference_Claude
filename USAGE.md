# LLM GPU Power Testing Framework - Usage Guide

## Table of Contents
1. [Setup](#setup)
2. [Quick Start](#quick-start)
3. [Running Tests](#running-tests)
4. [Configuration](#configuration)
5. [Analyzing Results](#analyzing-results)
6. [Advanced Usage](#advanced-usage)

## Setup

### Prerequisites
- Windows 11 with WSL2 installed
- NVIDIA RTX 5090 GPU with latest drivers
- Anaconda or Miniconda installed in WSL2

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd LLM_testing_inference_Claude
```

2. Run the setup script:
```bash
cd scripts
chmod +x setup.sh
./setup.sh
```

3. Activate the conda environment:
```bash
conda activate llm-gpu-power-testing
```

4. Verify CUDA installation:
```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0)}')"
```

Expected output:
```
CUDA available: True
GPU: NVIDIA GeForce RTX 5090
```

## Quick Start

Run a quick test with the Phi-2 model:

```bash
cd scripts
chmod +x quick_test.sh
./quick_test.sh
```

This will:
- Load the Phi-2 model (2.7B parameters)
- Run inference with GPU power monitoring
- Generate results in the `results/` directory

## Running Tests

### Basic Usage

Test a single model:

```bash
cd src
python main.py --model phi-2
```

### Common Options

```bash
# Test specific model with custom settings
python main.py \
    --model llama-3.2-1b \
    --prompt-length 200 \
    --generation-length 150 \
    --num-runs 5

# Test with 8-bit quantization
python main.py \
    --model mistral-7b \
    --quantize \
    --quant-bits 8

# Test with 4-bit quantization (more memory efficient)
python main.py \
    --model mistral-7b \
    --quantize \
    --quant-bits 4

# Test all models
python main.py
```

### Command Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--model` | Model key from config (e.g., phi-2) | All models |
| `--config` | Path to models config file | ../config/models_config.json |
| `--gpu-id` | GPU device ID to use | 0 |
| `--sample-interval` | GPU monitoring interval (seconds) | 0.1 |
| `--quantize` | Enable quantization | False |
| `--quant-bits` | Quantization bits (4 or 8) | 8 |
| `--prompt-length` | Approximate prompt length (tokens) | 100 |
| `--generation-length` | Tokens to generate | 100 |
| `--num-runs` | Number of test runs | 3 |
| `--output-dir` | Base output directory | ../results |

## Configuration

### Adding New Models

Edit `config/models_config.json`:

```json
{
  "models": {
    "your-model-name": {
      "model_name": "huggingface/model-id",
      "size": "7B",
      "description": "Model description",
      "max_length": 4096,
      "use_flash_attention": true
    }
  }
}
```

### Available Models (Pre-configured)

| Model | Size | Context Length | Flash Attention |
|-------|------|----------------|-----------------|
| phi-2 | 2.7B | 2048 | No |
| phi-3-mini | 3.8B | 4096 | No |
| llama-3.2-1b | 1B | 8192 | Yes |
| llama-3.2-3b | 3B | 8192 | Yes |
| gemma-2-2b | 2B | 8192 | No |
| qwen-2.5-1.5b | 1.5B | 32768 | Yes |
| qwen-2.5-3b | 3B | 32768 | Yes |
| mistral-7b | 7B | 32768 | Yes |

## Analyzing Results

### Understanding Output Files

Each test run creates a timestamped directory in `results/` containing:

1. **`<model>_summary.json`**: Combined summary with GPU and inference metrics
2. **`<model>_inference.json`**: Detailed inference timings and results
3. **`<model>_gpu_metrics.json`**: Raw GPU monitoring data
4. **`run_config.json`**: Test configuration and system info

### Viewing Results

#### 1. Console Output

During the test, you'll see:
- Model loading progress
- Inference progress for each prompt
- Per-phase statistics (power, utilization, temperature)
- Summary table with key metrics

#### 2. Generate Visualizations

```bash
cd src
python visualize.py ../results/<timestamp_directory>
```

This creates a `plots/` subdirectory with:
- **Power timeline**: Shows power consumption over time with phase markers
- **Phase comparison**: Compares power, energy, and duration across phases
- **Inference metrics**: Shows throughput, latency, and memory usage

#### 3. Analyzing Phase Data

The framework tracks these phases:

| Phase | Description |
|-------|-------------|
| `model_loading` | Loading model weights from disk to GPU |
| `tokenization` | Converting text prompt to tokens |
| `prefill` | First forward pass through the model (processing entire prompt) |
| `generation` | Autoregressive token generation |
| `idle` | Periods between operations |

### Key Metrics

#### GPU Metrics (per phase):
- **Mean Power Draw**: Average GPU power consumption (Watts)
- **Peak Power Draw**: Maximum power consumption
- **Total Energy**: Energy consumed during phase (Joules)
- **GPU Utilization**: Percentage of GPU compute being used
- **Memory Utilization**: Percentage of GPU memory used
- **Temperature**: GPU temperature (Celsius)

#### Inference Metrics:
- **Tokens/Second**: Generation throughput
- **Time to First Token (TTFT)**: Prefill latency
- **Total Generation Time**: End-to-end generation duration
- **Peak Memory**: Maximum GPU memory used

## Advanced Usage

### Batch Testing Multiple Configurations

Use the provided script to test all models with various settings:

```bash
cd scripts
chmod +x run_all_models.sh
./run_all_models.sh
```

This tests:
- Different prompt lengths (100, 500 tokens)
- Different generation lengths (100, 500 tokens)
- FP16, 8-bit, and 4-bit quantization

### Custom Test Scripts

Create custom Python scripts:

```python
from gpu_monitor import GPUMonitor
from llm_inference import LLMInferenceTester

# Initialize
monitor = GPUMonitor(gpu_id=0, sample_interval=0.1)
tester = LLMInferenceTester(gpu_monitor=monitor)

# Start monitoring
monitor.start_monitoring()

# Load model
model_config = {
    'model_name': 'microsoft/phi-2',
    'size': '2.7B',
    'use_flash_attention': False
}

tester.load_model(
    model_config['model_name'],
    use_quantization=False
)

# Run inference
prompt = "Explain quantum computing."
generated_text, metrics = tester.run_inference(
    prompt,
    max_new_tokens=100
)

# Stop monitoring and get results
monitor.stop_monitoring()
monitor.print_summary()

# Cleanup
tester.cleanup()
```

### Comparing Models

To compare different models or configurations:

1. Run tests with consistent parameters:
```bash
# Test each model with same settings
for model in phi-2 llama-3.2-1b gemma-2-2b; do
    python main.py --model $model --prompt-length 200 --generation-length 100 --num-runs 3
done
```

2. Analyze results in the same timestamped directory
3. Use visualization tools to compare metrics

### Troubleshooting

#### CUDA Out of Memory

Try these solutions:
1. Enable quantization: `--quantize --quant-bits 8`
2. Use 4-bit quantization: `--quantize --quant-bits 4`
3. Reduce generation length: `--generation-length 50`
4. Test smaller models first

#### Model Download Issues

Models are downloaded from HuggingFace Hub. If you encounter issues:
1. Ensure you have internet connection
2. For gated models (e.g., Llama), login to HuggingFace:
   ```bash
   huggingface-cli login
   ```
3. Accept model terms on the HuggingFace website

#### Slow Performance

- Ensure you're using CUDA: Check `torch.cuda.is_available()`
- Update GPU drivers
- Enable Flash Attention 2 for supported models
- Close other GPU-intensive applications

## Best Practices

1. **Warmup Runs**: Always include warmup runs (default: 1) to stabilize GPU clocks
2. **Multiple Runs**: Use at least 3 runs per configuration for reliable statistics
3. **Consistent Settings**: When comparing models, use identical test parameters
4. **Monitor Temperature**: Check that GPU doesn't throttle due to temperature
5. **Document Tests**: Save run_config.json with your results for reproducibility

## Example Workflows

### Workflow 1: Compare Model Sizes

```bash
# Test small models
python main.py --model llama-3.2-1b --num-runs 5
python main.py --model llama-3.2-3b --num-runs 5

# Compare results
python visualize.py ../results/<timestamp>
```

### Workflow 2: Evaluate Quantization Impact

```bash
# FP16 baseline
python main.py --model mistral-7b --generation-length 200

# 8-bit quantization
python main.py --model mistral-7b --generation-length 200 --quantize --quant-bits 8

# 4-bit quantization
python main.py --model mistral-7b --generation-length 200 --quantize --quant-bits 4
```

### Workflow 3: Test Long Context

```bash
# Test with long prompts
python main.py --model qwen-2.5-3b --prompt-length 1000 --generation-length 500
```

## Additional Resources

- [HuggingFace Transformers Documentation](https://huggingface.co/docs/transformers)
- [PyTorch CUDA Documentation](https://pytorch.org/docs/stable/cuda.html)
- [BitsAndBytes Quantization](https://github.com/TimDettmers/bitsandbytes)
- [NVIDIA GPU Monitoring](https://developer.nvidia.com/nvidia-system-management-interface)

## Support

For issues or questions:
1. Check the troubleshooting section above
2. Review the example outputs in `examples/`
3. Open an issue on the repository
