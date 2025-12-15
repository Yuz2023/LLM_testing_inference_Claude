# LLM GPU Power Testing Framework

A comprehensive Python framework for testing the inference performance and GPU power consumption of small to medium-sized open-source Large Language Models (LLMs) on NVIDIA GPUs, specifically optimized for RTX 5090 on Windows WSL2.

## Overview

This framework provides detailed monitoring and analysis of GPU power consumption across different phases of LLM inference:
- **Model Loading**: Loading model weights from disk to GPU memory
- **Tokenization**: Converting text input to tokens
- **Prefill**: First forward pass processing the entire prompt
- **Token Generation**: Autoregressive generation of output tokens

## Features

✨ **Comprehensive Phase Tracking**
- Detailed timing for each inference phase
- GPU power monitoring at configurable intervals (default: 0.1s)
- Automatic phase detection and labeling
- Enhanced prefill-decoding separation for power profile analysis
- ⚡ **NEW**: Batch inference with vLLM for production-realistic testing

📊 **Rich Metrics Collection**
- Power consumption (Watts)
- GPU utilization (%)
- Memory usage (MB)
- Temperature (°C)
- Clock speeds (MHz)
- Tokens per second
- Time to first token (TTFT)
- Total energy consumption (Joules)
- Batch throughput and efficiency metrics

🎯 **Multiple Model Support**
Pre-configured models:
- Microsoft Phi-2 (2.7B), Phi-3-Mini (3.8B)
- Meta Llama 3.2 (1B, 3B)
- Google Gemma 2 (2B)
- Alibaba Qwen 2.5 (1.5B, 3B)
- Mistral 7B

⚡ **Optimization Options**
- FP16 inference
- 8-bit quantization (LLM.int8)
- 4-bit quantization (QLoRA)
- Flash Attention 2 support

📈 **Visualization Tools**
- Power consumption timelines
- Phase comparison charts
- Inference performance metrics
- Automated report generation

## Quick Start

### Prerequisites
- Windows 11 with WSL2
- NVIDIA RTX 5090 GPU (or other CUDA-capable GPU)
- Anaconda or Miniconda
- NVIDIA drivers installed (both Windows and WSL2)

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd LLM_testing_inference_Claude
```

2. **Create conda environment**
```bash
conda env create -f environment.yml
conda activate llm-gpu-power-testing
```

Or use the setup script:
```bash
cd scripts
chmod +x setup.sh
./setup.sh
```

3. **Verify installation**
```bash
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

### Run Your First Test

**Standard Test**:
```bash
cd src
python main.py --model phi-2 --num-runs 3
```

**Enhanced Test (Prefill vs Decoding Analysis)**:
```bash
cd src
python main_enhanced.py --model phi-2 --num-runs 3
```

**Optimized Test (Token-Aligned Power Analysis)**:
```bash
cd src
python main_optimized.py --model phi-2 --prompt-length 1500 --generation-length 300 --token-bin-size 50
```

**Document Processing Test (LONG Prefill - Best for Clear Analysis!)**:
```bash
cd src
python main_document_processing.py --model phi-2 --use-sample
```

**Batch Inference Test (⚡ NEW! - Production-Realistic with vLLM)**:
```bash
cd src
python main_batch.py --model phi-2 --batch-sizes 8 16 --num-prompts 16
```

Or use the helper script:
```bash
cd scripts
./run_batch_test.sh --model phi-2 --batch-sizes "8 16 32"
```

This will:
1. Download and load the model
2. Run inference with GPU monitoring
3. Generate detailed results and statistics
4. Save all data to `results/[timestamp]/`

**Which mode to use?**
- **Standard**: Basic power monitoring across all phases
- **Enhanced**: Separate prefill vs decoding phase analysis
- **Optimized**: Token-binned power analysis with best practices for RTX 5090
- **Document Processing**: 🌟 **Real-world document summarization** - creates **EXTENDED prefill plateau** (0.5-3s) perfect for analysis!
- **Batch Inference**: ⚡ **Production-realistic batch processing with vLLM** - **VERY LONG prefill** (entire batch processed together), high GPU utilization, parallel decoding!

See [PREFILL_DECODING_ANALYSIS.md](PREFILL_DECODING_ANALYSIS.md), [RTX5090_PERFORMANCE.md](RTX5090_PERFORMANCE.md), [DOCUMENT_PROCESSING.md](DOCUMENT_PROCESSING.md), and [BATCH_INFERENCE.md](BATCH_INFERENCE.md) for details.

## Project Structure

```
LLM_testing_inference_Claude/
├── config/
│   └── models_config.json          # Model configurations
├── src/
│   ├── gpu_monitor.py              # GPU power monitoring
│   ├── llm_inference.py            # LLM inference with phase tracking
│   ├── llm_inference_enhanced.py   # Enhanced prefill-decoding separation
│   ├── llm_inference_vllm.py       # ⚡ vLLM batch inference
│   ├── document_processor.py       # Document processing utilities
│   ├── token_power_analyzer.py     # Token-aligned power analysis
│   ├── progress_utils.py           # Progress tracking and error handling
│   ├── main.py                     # Standard test runner
│   ├── main_enhanced.py            # Enhanced test runner
│   ├── main_optimized.py           # Optimized test runner
│   ├── main_document_processing.py # Document processing test runner
│   ├── main_batch.py               # ⚡ Batch inference test runner
│   ├── test_prompts.py             # Test prompt generator
│   ├── test_prompts_extended.py    # Extended prompts for long prefill
│   └── visualize.py                # Visualization tools
├── scripts/
│   ├── setup.sh                    # Environment setup
│   ├── quick_test.sh               # Quick test script
│   ├── run_all_models.sh           # Comprehensive test suite
│   ├── run_document_test.sh        # Document processing tests
│   └── run_batch_test.sh           # ⚡ Batch inference tests
├── examples/                       # Example documents
│   ├── sample_document.json        # Sample JSON document
│   ├── sample_prompts.json         # Sample prompts collection
│   ├── sample_article.md           # Sample markdown article
│   └── README.md                   # Examples documentation
├── results/                        # Output directory (auto-created)
├── environment.yml                 # Conda environment specification
├── README.md                       # This file
├── USAGE.md                        # Detailed usage guide
├── PREFILL_DECODING_ANALYSIS.md   # Prefill vs decoding analysis guide
├── RTX5090_PERFORMANCE.md          # RTX 5090 performance guide
├── DOCUMENT_PROCESSING.md          # Document processing guide
└── BATCH_INFERENCE.md              # ⚡ Batch inference guide
```

## Usage Examples

### Test a Specific Model

**Standard mode**:
```bash
python main.py --model llama-3.2-1b --generation-length 200
```

**Enhanced mode (recommended for power analysis)**:
```bash
python main_enhanced.py --model llama-3.2-1b --generation-length 200
```

### Test with Quantization

```bash
# 8-bit quantization
python main_enhanced.py --model mistral-7b --quantize --quant-bits 8

# 4-bit quantization (most memory efficient)
python main_enhanced.py --model mistral-7b --quantize --quant-bits 4
```

### Test with Different Prompt Lengths

```bash
python main_enhanced.py --model qwen-2.5-3b --prompt-length 500 --generation-length 200
```

### Generate Visualizations

**Standard visualizations**:
```bash
python visualize.py ../results/20241215_143022
```

**Enhanced visualizations (prefill vs decoding)**:
```bash
python visualize_enhanced.py ../results/20241215_143022_enhanced
```

## Output Files

Each test run creates a timestamped directory with:

- `<model>_summary.json` - Combined GPU and inference statistics
- `<model>_inference.json` - Detailed inference results
- `<model>_gpu_metrics.json` - Raw GPU monitoring data
- `run_config.json` - Test configuration and system info
- `plots/` - Generated visualizations (after running visualize.py)

## Key Metrics

### GPU Metrics
- **Mean Power Draw**: Average power consumption during each phase
- **Peak Power**: Maximum power draw
- **Total Energy**: Energy consumption in Joules
- **GPU Utilization**: Compute utilization percentage
- **Memory Usage**: GPU memory utilization
- **Temperature**: GPU temperature monitoring

### Inference Metrics
- **Tokens/Second**: Generation throughput
- **Time to First Token**: Prefill latency (important for user experience)
- **Total Generation Time**: End-to-end generation duration
- **Peak Memory**: Maximum GPU memory allocated

## Advanced Usage

See documentation files for detailed information:
- **[USAGE.md](USAGE.md)**: General usage guide, configuration, troubleshooting
- **[PREFILL_DECODING_ANALYSIS.md](PREFILL_DECODING_ANALYSIS.md)**: Understanding power differences between prefill and decoding stages
- **[RTX5090_PERFORMANCE.md](RTX5090_PERFORMANCE.md)**: RTX 5090 performance expectations, token binning, best practices
- **[DOCUMENT_PROCESSING.md](DOCUMENT_PROCESSING.md)**: Document summarization testing - extended prefill analysis (NEW!)

Topics covered:
- Detailed configuration options
- Adding custom models
- Batch testing workflows
- Custom test scripts
- Prefill vs decoding power analysis
- Token-aligned power measurement
- RTX 5090 optimization
- Document processing and long-context analysis
- Troubleshooting guide
- Performance optimization tips

## System Requirements

### Minimum
- GPU: NVIDIA RTX 3060 (12GB VRAM) or better
- RAM: 16GB system RAM
- Storage: 50GB free space (for model downloads)
- OS: Windows 11 with WSL2 (Ubuntu 20.04+)

### Recommended
- GPU: NVIDIA RTX 4090 or RTX 5090
- RAM: 32GB+ system RAM
- Storage: 100GB+ SSD
- OS: Windows 11 with WSL2 (Ubuntu 22.04+)

## Supported Models

The framework works with any HuggingFace Transformers model. Pre-configured models are optimized for RTX 5090:

| Model Family | Sizes | Context Length | Notes |
|--------------|-------|----------------|-------|
| Microsoft Phi | 2.7B, 3.8B | 2K-4K | Efficient, good for testing |
| Meta Llama 3.2 | 1B, 3B | 8K | Latest Llama, fast |
| Google Gemma 2 | 2B | 8K | Strong performance |
| Alibaba Qwen 2.5 | 1.5B, 3B | 32K | Long context support |
| Mistral | 7B | 32K | Industry standard |

## Contributing

Contributions are welcome! Areas for improvement:
- Additional model configurations
- More visualization options
- Support for multi-GPU setups
- Integration with MLflow or Weights & Biases
- Batch inference support

## License

MIT License - see LICENSE file for details

## Acknowledgments

- HuggingFace Transformers for model implementations
- NVIDIA for NVML/pynvml for GPU monitoring
- PyTorch for the deep learning framework
- BitsAndBytes for quantization support

## Citation

If you use this framework in your research, please cite:

```bibtex
@software{llm_gpu_power_testing,
  title = {LLM GPU Power Testing Framework},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/LLM_testing_inference_Claude}
}
```

## Support

For questions, issues, or feature requests:
1. Check [USAGE.md](USAGE.md) for detailed documentation
2. Review existing issues on GitHub
3. Open a new issue with detailed information

---

**Happy Testing! 🚀**
