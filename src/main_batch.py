"""
Batch Inference Power Testing with vLLM
Tests GPU power consumption with batch processing for realistic production scenarios

Batch inference advantages for power analysis:
- VERY LONG prefill phase (entire batch processed together)
- High GPU utilization during prefill (90-100%)
- Parallel decoding across multiple sequences
- More realistic production workload
- Better measurement accuracy due to longer phases
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional
import torch

from gpu_monitor import GPUMonitor
from llm_inference_vllm import VLLMBatchInferenceTester, BatchInferenceResult, VLLM_AVAILABLE
from test_prompts import get_test_prompts
from test_prompts_extended import get_long_prompts
from progress_utils import ProgressTracker, ErrorHandler, setup_logging


def load_config(config_path: str = "../config/models_config.json") -> dict:
    """Load model configuration (path resolved relative to this script)"""
    config_path = Path(config_path)
    if not config_path.is_absolute():
        # Resolve relative paths against src/ (the directory containing this file)
        config_path = (Path(__file__).resolve().parent / config_path).resolve()

    with open(config_path, "r") as f:
        return json.load(f)


def create_output_dir(base_dir: str = "../results") -> Path:
    """Create timestamped output directory"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(base_dir) / f"{timestamp}_batch"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def save_batch_results(results: Dict[int, BatchInferenceResult], filepath: str):
    """Save batch inference results to JSON"""
    results_dict = {}

    for batch_size, result in results.items():
        results_dict[f"batch_{batch_size}"] = {
            'batch_size': result.batch_size,
            'total_prompts': len(result.prompts),
            'total_prompt_tokens': sum(result.prompt_tokens),
            'total_generated_tokens': sum(result.generated_tokens),
            'batch_prefill_time': result.batch_prefill_time,
            'batch_decode_time': result.batch_decode_time,
            'total_time': result.total_time,
            'tokens_per_second_batch': result.tokens_per_second_batch,
            'peak_memory_mb': result.peak_memory_mb,
            'prefill_memory_mb': result.prefill_memory_mb,
            'decode_memory_mb': result.decode_memory_mb,
            'prefill_power_avg': result.prefill_power_avg,
            'decode_power_avg': result.decode_power_avg,
            'per_prompt_metrics': [
                {
                    'prompt_tokens': pt,
                    'generated_tokens': gt,
                }
                for pt, gt in zip(result.prompt_tokens, result.generated_tokens)
            ]
        }

    with open(filepath, 'w') as f:
        json.dump(results_dict, f, indent=2)


def run_batch_test(
    model_key: str,
    config: dict,
    output_dir: Path,
    batch_sizes: List[int],
    num_prompts_per_batch: int,
    prompt_length: int = 100,
    generation_length: int = 100,
    gpu_id: int = 0,
    sample_interval: float = 0.05,
    use_quantization: Optional[str] = None,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.9
):
    """
    Run batch inference power test

    Args:
        model_key: Model key from config
        config: Full configuration dict
        output_dir: Output directory
        batch_sizes: List of batch sizes to test
        num_prompts_per_batch: Number of prompts per batch
        prompt_length: Target prompt length
        generation_length: Tokens to generate per sequence
        gpu_id: GPU device ID
        sample_interval: GPU monitoring interval
        use_quantization: Quantization method ("awq", "gptq", None)
        tensor_parallel_size: Number of GPUs for tensor parallelism
        gpu_memory_utilization: GPU memory utilization (0.0-1.0)
    """
    # Initialize progress tracker
    tracker = ProgressTracker(verbose=True)

    model_config = config['models'][model_key]

    print("\n" + "="*80)
    print("BATCH INFERENCE POWER ANALYSIS")
    print("="*80)
    print(f"Model: {model_config['model_name']} ({model_config['size']})")
    print(f"Backend: vLLM (high-performance batch processing)")
    print(f"Batch sizes: {batch_sizes}")
    print(f"Prompts per batch: {num_prompts_per_batch}")
    print(f"Target prompt length: ~{prompt_length} tokens")
    print(f"Generation length: {generation_length} tokens")
    print(f"Quantization: {use_quantization if use_quantization else 'None (FP16/BF16)'}")
    print(f"Tensor parallel: {tensor_parallel_size} GPU(s)")
    print(f"GPU memory utilization: {gpu_memory_utilization*100:.0f}%")
    print("="*80)

    # Initialize GPU monitor
    tracker.print_status("Initializing GPU monitor", "info")
    gpu_monitor = GPUMonitor(gpu_id=gpu_id, sample_interval=sample_interval)

    # Initialize vLLM batch tester
    batch_tester = VLLMBatchInferenceTester(gpu_monitor=gpu_monitor)

    # Get test prompts
    tracker.print_status(f"Preparing {num_prompts_per_batch} test prompts", "info")
    if prompt_length >= 1000:
        prompts = get_long_prompts(num_prompts=num_prompts_per_batch)
    else:
        prompts = get_test_prompts(target_length=prompt_length, num_prompts=num_prompts_per_batch)

    # Start GPU monitoring
    gpu_monitor.start_monitoring()
    tracker.print_status("GPU monitoring started", "success")

    try:
        # Load model with vLLM
        tracker.print_status(f"Loading model: {model_config['model_name']}", "info")

        max_model_len = model_config.get('max_length', 4096)

        load_time = batch_tester.load_model(
            model_name=model_config['model_name'],
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            quantization=use_quantization,
            dtype="auto",
            trust_remote_code=model_config.get('trust_remote_code', False)
        )

        tracker.print_status(f"Model loaded in {load_time:.2f}s", "success")

        # Run warmup
        tracker.print_status("Running warmup", "info")
        _ = batch_tester.batch_inference(
            prompts=prompts[:2],
            max_tokens=10,
            temperature=0.0,
            track_power=False
        )
        tracker.print_status("Warmup complete", "success")

        # Run batch tests for each batch size
        print(f"\n{'='*80}")
        print("RUNNING BATCH SIZE TESTS")
        print(f"{'='*80}")

        results = {}

        for batch_size in batch_sizes:
            tracker.print_status(f"Testing batch size: {batch_size}", "info")

            # Select prompts for this batch
            batch_prompts = prompts[:batch_size]

            # Run batch inference
            result = batch_tester.batch_inference(
                prompts=batch_prompts,
                max_tokens=generation_length,
                temperature=0.0,  # Greedy decoding for consistency
                track_power=True
            )

            results[batch_size] = result

            # Print immediate summary
            print(f"\n{'─'*80}")
            print(f"BATCH SIZE {batch_size} RESULTS")
            print(f"{'─'*80}")
            print(f"Total prompts:       {result.batch_size}")
            print(f"Total prompt tokens: {sum(result.prompt_tokens)}")
            print(f"Total output tokens: {sum(result.generated_tokens)}")
            print(f"\nTiming:")
            print(f"  Batch prefill:     {result.batch_prefill_time:.3f}s ⭐ LONG PHASE")
            print(f"  Batch decode:      {result.batch_decode_time:.3f}s")
            print(f"  Total:             {result.total_time:.3f}s")
            print(f"  Throughput:        {result.tokens_per_second_batch:.1f} tok/s")
            print(f"\nMemory:")
            print(f"  Peak:              {result.peak_memory_mb:.1f} MB")

            if result.prefill_power_avg and result.decode_power_avg:
                print(f"\nPower consumption:")
                print(f"  Prefill:           {result.prefill_power_avg:.1f}W")
                print(f"  Decode:            {result.decode_power_avg:.1f}W")
                print(f"  Ratio:             {result.prefill_power_avg/result.decode_power_avg:.2f}x")

            tracker.print_status(f"Batch size {batch_size} completed", "success")

        # Stop monitoring
        gpu_monitor.stop_monitoring()

        # Get overall GPU statistics
        stats = gpu_monitor.get_phase_statistics()

        # Print comprehensive analysis
        print("\n" + "="*80)
        print("BATCH SIZE COMPARISON")
        print("="*80)

        print(f"\n{'Batch':<8} {'Prefill(s)':<12} {'Decode(s)':<12} {'Throughput':<15} {'Power Ratio':<12}")
        print("─" * 80)

        for batch_size in batch_sizes:
            result = results[batch_size]
            power_ratio = (
                f"{result.prefill_power_avg/result.decode_power_avg:.2f}x"
                if result.prefill_power_avg and result.decode_power_avg
                else "N/A"
            )
            print(
                f"{batch_size:<8} "
                f"{result.batch_prefill_time:<12.3f} "
                f"{result.batch_decode_time:<12.3f} "
                f"{result.tokens_per_second_batch:<15.1f} "
                f"{power_ratio:<12}"
            )

        # Batch efficiency analysis
        print("\n" + "="*80)
        print("BATCH EFFICIENCY INSIGHTS")
        print("="*80)

        if len(batch_sizes) >= 2:
            smallest_batch = results[batch_sizes[0]]
            largest_batch = results[batch_sizes[-1]]

            throughput_increase = (
                largest_batch.tokens_per_second_batch /
                smallest_batch.tokens_per_second_batch
            )

            print(f"\nThroughput scaling (batch {batch_sizes[-1]} vs {batch_sizes[0]}):")
            print(f"  Throughput increase: {throughput_increase:.2f}x")
            print(f"  Batch size increase: {batch_sizes[-1]/batch_sizes[0]:.2f}x")
            print(f"  Efficiency:          {throughput_increase/(batch_sizes[-1]/batch_sizes[0])*100:.1f}%")

        # Power efficiency
        print("\nBatch processing power benefits:")
        print("  ✓ Single long prefill (better for measurement)")
        print("  ✓ Parallel decoding (higher GPU utilization)")
        print("  ✓ Amortized overhead across sequences")
        print("  ✓ More realistic production workload")

        # Save results
        model_safe_name = model_key.replace("/", "_").replace(".", "_")
        quant_suffix = f"_{use_quantization}" if use_quantization else "_fp16"

        batch_results_file = output_dir / f"{model_safe_name}{quant_suffix}_batch_results.json"
        gpu_metrics_file = output_dir / f"{model_safe_name}{quant_suffix}_gpu_metrics.json"

        save_batch_results(results, str(batch_results_file))
        gpu_monitor.save_metrics(str(gpu_metrics_file))

        # Save comprehensive summary
        summary = {
            'test_type': 'batch_inference_power_analysis',
            'model': model_config['model_name'],
            'model_size': model_config['size'],
            'backend': 'vLLM',
            'configuration': {
                'batch_sizes': batch_sizes,
                'num_prompts_per_batch': num_prompts_per_batch,
                'prompt_length_target': prompt_length,
                'generation_length': generation_length,
                'quantization': use_quantization,
                'tensor_parallel_size': tensor_parallel_size,
                'gpu_memory_utilization': gpu_memory_utilization,
                'gpu_sampling_interval': sample_interval
            },
            'gpu_phase_statistics': stats,
            'batch_results': {
                batch_size: {
                    'batch_prefill_time': result.batch_prefill_time,
                    'batch_decode_time': result.batch_decode_time,
                    'tokens_per_second': result.tokens_per_second_batch,
                    'prefill_power_avg': result.prefill_power_avg,
                    'decode_power_avg': result.decode_power_avg,
                }
                for batch_size, result in results.items()
            }
        }

        summary_file = output_dir / f"{model_safe_name}{quant_suffix}_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"\n{'='*80}")
        print("RESULTS SAVED")
        print(f"{'='*80}")
        print(f"Directory: {output_dir}")
        print("\nGenerate visualizations:")
        print(f"  python visualize_enhanced.py {output_dir}")
        print(f"{'='*80}")

    finally:
        batch_tester.cleanup()
        gpu_monitor.stop_monitoring()


def main():
    parser = argparse.ArgumentParser(
        description="Batch Inference Power Analysis with vLLM"
    )

    parser.add_argument('--model', type=str, required=True,
                       help='Model key from config')

    parser.add_argument('--config', type=str, default='../config/models_config.json',
                       help='Path to models config')

    parser.add_argument('--batch-sizes', type=int, nargs='+', default=[1, 4, 8, 16],
                       help='Batch sizes to test (e.g., --batch-sizes 1 4 8 16)')

    parser.add_argument('--num-prompts', type=int, default=16,
                       help='Number of prompts to prepare (use max batch size)')

    parser.add_argument('--prompt-length', type=int, default=100,
                       help='Target prompt length in tokens')

    parser.add_argument('--generation-length', type=int, default=100,
                       help='Tokens to generate per sequence')

    parser.add_argument('--gpu-id', type=int, default=0,
                       help='GPU device ID')

    parser.add_argument('--sample-interval', type=float, default=0.05,
                       help='GPU monitoring sample interval (seconds)')

    parser.add_argument('--quantization', type=str, choices=['awq', 'gptq'], default=None,
                       help='Quantization method (awq or gptq)')

    parser.add_argument('--tensor-parallel', type=int, default=1,
                       help='Number of GPUs for tensor parallelism')

    parser.add_argument('--gpu-memory', type=float, default=0.9,
                       help='GPU memory utilization (0.0-1.0)')

    parser.add_argument('--output-dir', type=str, default='../results',
                       help='Base output directory')

    parser.add_argument('--log-file', type=str, default=None,
                       help='Path to log file (optional)')

    parser.add_argument('--verbose', action='store_true', default=True,
                       help='Enable verbose output')

    args = parser.parse_args()

    # Check vLLM availability
    if not VLLM_AVAILABLE:
        print("ERROR: vLLM is not installed!")
        print("\nInstall vLLM:")
        print("  For CUDA 12.1: pip install vllm")
        print("  For CUDA 11.8: pip install vllm --extra-index-url https://download.pytorch.org/whl/cu118")
        return

    # Initialize progress tracker
    tracker = ProgressTracker(verbose=args.verbose)

    # Setup logging
    if args.log_file:
        setup_logging(log_file=args.log_file)
        tracker.print_status(f"Logging to: {args.log_file}", "info")

    # Check CUDA
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")

        tracker.print_status("CUDA available", "success")
    except Exception as e:
        ErrorHandler.handle_cuda_error(e, tracker)
        return

    print("="*80)
    print("BATCH INFERENCE POWER ANALYSIS")
    print("vLLM High-Performance Batch Processing")
    print("="*80)
    print(f"GPU: {torch.cuda.get_device_name(args.gpu_id)}")
    print(f"CUDA: {torch.version.cuda}")
    print(f"PyTorch: {torch.__version__}")
    print("\nBatch inference advantages:")
    print("  ✓ Single LONG prefill phase (entire batch)")
    print("  ✓ Parallel decoding (high GPU utilization)")
    print("  ✓ Better power measurement accuracy")
    print("  ✓ Realistic production workload")

    # Load config
    try:
        config = load_config(args.config)
        tracker.print_status("Configuration loaded", "success")
    except Exception as e:
        tracker.print_status(f"Failed to load config: {e}", "error")
        return

    if args.model not in config['models']:
        tracker.print_status(f"Model '{args.model}' not found", "error")
        print(f"Available: {', '.join(config['models'].keys())}")
        return

    # Create output directory
    output_dir = create_output_dir(args.output_dir)
    tracker.print_status(f"Output directory: {output_dir}", "info")

    # Save run configuration
    run_config = {
        'mode': 'batch_inference_power_analysis',
        'backend': 'vLLM',
        'timestamp': datetime.now().isoformat(),
        'gpu': torch.cuda.get_device_name(args.gpu_id),
        'cuda_version': torch.version.cuda,
        'pytorch_version': torch.__version__,
        'arguments': vars(args)
    }
    with open(output_dir / 'run_config.json', 'w') as f:
        json.dump(run_config, f, indent=2)

    # Run test
    try:
        run_batch_test(
            model_key=args.model,
            config=config,
            output_dir=output_dir,
            batch_sizes=args.batch_sizes,
            num_prompts_per_batch=args.num_prompts,
            prompt_length=args.prompt_length,
            generation_length=args.generation_length,
            gpu_id=args.gpu_id,
            sample_interval=args.sample_interval,
            use_quantization=args.quantization,
            tensor_parallel_size=args.tensor_parallel,
            gpu_memory_utilization=args.gpu_memory
        )
        tracker.print_status("Batch test completed successfully", "success")
    except RuntimeError as e:
        if "CUDA" in str(e) or "out of memory" in str(e).lower():
            ErrorHandler.handle_cuda_error(e, tracker)
        else:
            ErrorHandler.handle_model_error(e, args.model, tracker)
    except Exception as e:
        tracker.print_status(f"Test failed: {e}", "error")
        import traceback
        traceback.print_exc()

    print("\n" + "="*80)
    print("BATCH INFERENCE TEST COMPLETED")
    print("="*80)


if __name__ == "__main__":
    main()
