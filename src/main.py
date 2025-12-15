"""
Main runner for LLM GPU Power Testing
Orchestrates model testing with GPU power monitoring
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
import torch

from gpu_monitor import GPUMonitor
from llm_inference import LLMInferenceTester, save_results
from test_prompts import get_test_prompts


def load_config(config_path: str = "../config/models_config.json") -> dict:
    """Load model configuration"""
    with open(config_path, 'r') as f:
        return json.load(f)


def create_output_dir(base_dir: str = "../results") -> Path:
    """Create timestamped output directory"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(base_dir) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def run_test(
    model_key: str,
    config: dict,
    output_dir: Path,
    gpu_id: int = 0,
    sample_interval: float = 0.1,
    use_quantization: bool = False,
    quantization_bits: int = 8,
    prompt_length: int = 100,
    generation_length: int = 100,
    num_runs: int = 3
):
    """
    Run complete test for a single model

    Args:
        model_key: Model key from config
        config: Full configuration dict
        output_dir: Output directory
        gpu_id: GPU device ID
        sample_interval: GPU monitoring sample interval
        use_quantization: Whether to use quantization
        quantization_bits: Quantization bits
        prompt_length: Approximate prompt length in tokens
        generation_length: Number of tokens to generate
        num_runs: Number of test runs
    """
    model_config = config['models'][model_key]

    print("\n" + "="*80)
    print(f"TESTING MODEL: {model_config['model_name']}")
    print(f"Size: {model_config['size']}")
    print(f"Description: {model_config['description']}")
    print(f"Quantization: {use_quantization} ({quantization_bits}-bit)" if use_quantization else "No quantization")
    print(f"Target prompt length: ~{prompt_length} tokens")
    print(f"Generation length: {generation_length} tokens")
    print(f"Number of runs: {num_runs}")
    print("="*80)

    # Initialize GPU monitor
    gpu_monitor = GPUMonitor(gpu_id=gpu_id, sample_interval=sample_interval)

    # Initialize LLM tester
    llm_tester = LLMInferenceTester(gpu_monitor=gpu_monitor)

    # Get test prompts
    prompts = get_test_prompts(target_length=prompt_length, num_prompts=num_runs)

    # Start monitoring
    gpu_monitor.start_monitoring()

    try:
        # Run benchmark
        results = llm_tester.benchmark(
            model_config=model_config,
            prompts=prompts,
            max_new_tokens=generation_length,
            use_quantization=use_quantization,
            quantization_bits=quantization_bits,
            warmup_runs=config['test_settings']['warmup_runs']
        )

        # Stop monitoring
        gpu_monitor.stop_monitoring()

        # Save results
        quant_suffix = f"_q{quantization_bits}bit" if use_quantization else "_fp16"
        model_safe_name = model_key.replace("/", "_").replace(".", "_")

        inference_file = output_dir / f"{model_safe_name}{quant_suffix}_inference.json"
        gpu_metrics_file = output_dir / f"{model_safe_name}{quant_suffix}_gpu_metrics.json"

        save_results(results, str(inference_file))
        gpu_monitor.save_metrics(str(gpu_metrics_file))

        # Print summary
        gpu_monitor.print_summary()

        # Save combined summary
        stats = gpu_monitor.get_phase_statistics()
        summary = {
            'model': model_config['model_name'],
            'model_size': model_config['size'],
            'quantization': use_quantization,
            'quantization_bits': quantization_bits if use_quantization else None,
            'prompt_length': prompt_length,
            'generation_length': generation_length,
            'num_runs': num_runs,
            'gpu_phase_statistics': stats,
            'inference_results': [
                {
                    'run': i+1,
                    'prompt_tokens': r.prompt_length_tokens,
                    'generated_tokens': r.generated_length_tokens,
                    'tokens_per_second': r.tokens_per_second,
                    'time_to_first_token': r.time_to_first_token,
                    'total_generation_time': r.generation_time,
                    'peak_memory_mb': r.peak_memory_mb
                }
                for i, r in enumerate(results)
            ]
        }

        summary_file = output_dir / f"{model_safe_name}{quant_suffix}_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"\nAll results saved to: {output_dir}")

    finally:
        # Cleanup
        llm_tester.cleanup()
        gpu_monitor.stop_monitoring()


def main():
    parser = argparse.ArgumentParser(
        description="LLM GPU Power Testing Framework"
    )

    parser.add_argument(
        '--model',
        type=str,
        help='Model key from config (e.g., phi-2, llama-3.2-1b). If not specified, runs all models.'
    )

    parser.add_argument(
        '--config',
        type=str,
        default='../config/models_config.json',
        help='Path to models configuration file'
    )

    parser.add_argument(
        '--gpu-id',
        type=int,
        default=0,
        help='GPU device ID to use'
    )

    parser.add_argument(
        '--sample-interval',
        type=float,
        default=0.1,
        help='GPU monitoring sample interval in seconds'
    )

    parser.add_argument(
        '--quantize',
        action='store_true',
        help='Use quantization'
    )

    parser.add_argument(
        '--quant-bits',
        type=int,
        choices=[4, 8],
        default=8,
        help='Quantization bits (4 or 8)'
    )

    parser.add_argument(
        '--prompt-length',
        type=int,
        default=100,
        help='Approximate prompt length in tokens'
    )

    parser.add_argument(
        '--generation-length',
        type=int,
        default=100,
        help='Number of tokens to generate'
    )

    parser.add_argument(
        '--num-runs',
        type=int,
        default=3,
        help='Number of test runs per model'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default='../results',
        help='Base output directory'
    )

    args = parser.parse_args()

    # Check CUDA availability
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. Please ensure PyTorch is installed with CUDA support.")
        return

    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(args.gpu_id)}")

    # Load configuration
    config = load_config(args.config)

    # Create output directory
    output_dir = create_output_dir(args.output_dir)
    print(f"\nOutput directory: {output_dir}")

    # Save run configuration
    run_config = {
        'timestamp': datetime.now().isoformat(),
        'gpu': torch.cuda.get_device_name(args.gpu_id),
        'cuda_version': torch.version.cuda,
        'pytorch_version': torch.__version__,
        'arguments': vars(args)
    }
    with open(output_dir / 'run_config.json', 'w') as f:
        json.dump(run_config, f, indent=2)

    # Determine which models to test
    if args.model:
        if args.model not in config['models']:
            print(f"ERROR: Model '{args.model}' not found in config")
            print(f"Available models: {', '.join(config['models'].keys())}")
            return
        models_to_test = [args.model]
    else:
        models_to_test = list(config['models'].keys())

    print(f"\nModels to test: {', '.join(models_to_test)}")

    # Run tests
    for model_key in models_to_test:
        try:
            run_test(
                model_key=model_key,
                config=config,
                output_dir=output_dir,
                gpu_id=args.gpu_id,
                sample_interval=args.sample_interval,
                use_quantization=args.quantize,
                quantization_bits=args.quant_bits,
                prompt_length=args.prompt_length,
                generation_length=args.generation_length,
                num_runs=args.num_runs
            )
        except Exception as e:
            print(f"\nERROR testing {model_key}: {e}")
            import traceback
            traceback.print_exc()
            continue

    print("\n" + "="*80)
    print("ALL TESTS COMPLETED")
    print(f"Results saved to: {output_dir}")
    print("="*80)


if __name__ == "__main__":
    main()
