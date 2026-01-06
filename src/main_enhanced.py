"""
Enhanced Main Runner for LLM GPU Power Testing
Uses detailed prefill-decoding separation for power analysis
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
import torch

from gpu_monitor import GPUMonitor
from llm_inference_enhanced import EnhancedLLMInferenceTester, save_detailed_results
from test_prompts import get_test_prompts
from progress_utils import ProgressTracker, ErrorHandler, setup_logging


def load_config(config_path: str = "../config/models_config.json") -> dict:
    """Load model configuration"""
    with open(config_path, 'r') as f:
        return json.load(f)


def create_output_dir(base_dir: str = "../results") -> Path:
    """Create timestamped output directory"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(base_dir) / f"{timestamp}_enhanced"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _safe_ratio(numer: float, denom: float, eps: float = 1e-12):
    """Return numer/denom if denom is safely non-zero, else None."""
    if denom is None:
        return None
    if abs(denom) <= eps:
        return None
    return numer / denom


def run_enhanced_test(
    model_key: str,
    config: dict,
    output_dir: Path,
    gpu_id: int = 0,
    sample_interval: float = 0.05,  # Faster sampling for detailed analysis
    use_quantization: bool = False,
    quantization_bits: int = 8,
    prompt_length: int = 100,
    generation_length: int = 100,
    num_runs: int = 3,
    track_per_token: bool = True
):
    """
    Run ENHANCED test with detailed prefill-decoding separation
    """
    # Initialize progress tracker
    tracker = ProgressTracker(verbose=True)

    model_config = config['models'][model_key]

    print("\n" + "=" * 80)
    print(f"ENHANCED TESTING: {model_config['model_name']}")
    print(f"Size: {model_config['size']}")
    print(f"Mode: Detailed Prefill-Decoding Analysis")
    print(f"Quantization: {use_quantization} ({quantization_bits}-bit)" if use_quantization else "No quantization")
    print(f"Target prompt length: ~{prompt_length} tokens")
    print(f"Generation length: {generation_length} tokens")
    print(f"GPU sampling interval: {sample_interval}s (high resolution)")
    print("=" * 80)

    # Initialize GPU monitor with faster sampling
    tracker.print_status("Initializing GPU monitor", "info")
    gpu_monitor = GPUMonitor(gpu_id=gpu_id, sample_interval=sample_interval)

    # Initialize enhanced LLM tester
    llm_tester = EnhancedLLMInferenceTester(gpu_monitor=gpu_monitor)

    # Get test prompts
    tracker.print_status(f"Preparing {num_runs} test prompts (~{prompt_length} tokens each)", "info")
    prompts = get_test_prompts(target_length=prompt_length, num_prompts=num_runs)

    # Start monitoring
    gpu_monitor.start_monitoring()
    tracker.print_status("GPU monitoring started", "success")

    try:
        # Notify about model loading
        tracker.print_status(f"Loading model: {model_config['model_name']}", "info")
        if use_quantization:
            tracker.print_status(f"Quantization: {quantization_bits}-bit", "info")

        # Run detailed benchmark
        results = llm_tester.benchmark_detailed(
            model_config=model_config,
            prompts=prompts,
            max_new_tokens=generation_length,
            use_quantization=use_quantization,
            quantization_bits=quantization_bits,
            warmup_runs=config['test_settings']['warmup_runs'],
            track_per_token=track_per_token
        )

        tracker.print_status("Enhanced inference completed", "success")

        # Stop monitoring
        gpu_monitor.stop_monitoring()

        # Save results
        quant_suffix = f"_q{quantization_bits}bit" if use_quantization else "_fp16"
        model_safe_name = model_key.replace("/", "_").replace(".", "_")

        inference_file = output_dir / f"{model_safe_name}{quant_suffix}_inference_detailed.json"
        gpu_metrics_file = output_dir / f"{model_safe_name}{quant_suffix}_gpu_metrics.json"

        save_detailed_results(results, str(inference_file))
        gpu_monitor.save_metrics(str(gpu_metrics_file))

        # Print summary
        gpu_monitor.print_summary()

        # Get phase statistics
        stats = gpu_monitor.get_phase_statistics()

        # Calculate prefill vs decoding metrics
        prefill_stats = stats.get('prefill', {}) or {}
        decoding_stats = stats.get('decoding', {}) or {}

        # Defaults for summary (so we can always write run summary cleanly)
        prefill_power = None
        decode_power = None
        prefill_duration = None
        decode_duration = None
        prefill_energy = None
        decode_energy = None

        if prefill_stats and decoding_stats:
            print("\n" + "=" * 80)
            print("PREFILL vs DECODING ANALYSIS")
            print("=" * 80)

            prefill_power = prefill_stats['power']['mean']
            decode_power = decoding_stats['power']['mean']

            prefill_duration = prefill_stats.get('duration_seconds', 0.0)
            decode_duration = decoding_stats.get('duration_seconds', 0.0)

            prefill_energy = prefill_stats['power'].get('total_energy_joules', 0.0)
            decode_energy = decoding_stats['power'].get('total_energy_joules', 0.0)

            # If a phase has only 1 sample, duration can be 0 due to duration computation logic.
            # Clamp to at least one sample interval to avoid misleading 0.0000s and divide-by-zero.
            if prefill_stats.get('num_samples', 0) <= 1:
                prefill_duration = max(prefill_duration, sample_interval)
            if decoding_stats.get('num_samples', 0) <= 1:
                decode_duration = max(decode_duration, sample_interval)

            print(f"\nPREFILL (Parallel Processing):")
            print(f"  Duration:    {prefill_duration:.4f}s")
            print(f"  Mean Power:  {prefill_power:.1f}W")
            print(f"  Peak Power:  {prefill_stats['power']['max']:.1f}W")
            print(f"  Total Energy: {prefill_energy:.2f}J")
            print(f"  GPU Util:    {prefill_stats['gpu_utilization']['mean']:.1f}%")

            print(f"\nDECODING (Sequential Token Generation):")
            print(f"  Duration:    {decode_duration:.4f}s")
            print(f"  Mean Power:  {decode_power:.1f}W")
            print(f"  Peak Power:  {decoding_stats['power']['max']:.1f}W")
            print(f"  Total Energy: {decode_energy:.2f}J")
            print(f"  GPU Util:    {decoding_stats['gpu_utilization']['mean']:.1f}%")

            power_ratio = _safe_ratio(prefill_power, decode_power, eps=1e-9)
            duration_ratio = _safe_ratio(decode_duration, prefill_duration, eps=1e-6)
            energy_ratio = _safe_ratio(decode_energy, prefill_energy, eps=1e-9)

            print(f"\nCOMPARISONS:")
            if power_ratio is None:
                print(f"  Power Ratio (Prefill/Decoding):     N/A (decode power too small)")
            else:
                print(f"  Power Ratio (Prefill/Decoding):     {power_ratio:.2f}x")

            if duration_ratio is None:
                print(f"  Duration Ratio (Decoding/Prefill):  N/A (prefill too short for sampling)")
            else:
                print(f"  Duration Ratio (Decoding/Prefill):  {duration_ratio:.2f}x")

            if energy_ratio is None:
                print(f"  Energy Ratio (Decoding/Prefill):    N/A (prefill energy too small)")
            else:
                print(f"  Energy Ratio (Decoding/Prefill):    {energy_ratio:.2f}x")

            print("\n" + "=" * 80)

        # Create enhanced summary
        power_ratio_json = _safe_ratio(prefill_power, decode_power, eps=1e-9) if (prefill_stats and decoding_stats) else None
        duration_ratio_json = _safe_ratio(decode_duration, prefill_duration, eps=1e-6) if (prefill_stats and decoding_stats) else None
        energy_ratio_json = _safe_ratio(decode_energy, prefill_energy, eps=1e-9) if (prefill_stats and decoding_stats) else None

        gpu_util_diff = None
        if prefill_stats and decoding_stats:
            try:
                gpu_util_diff = prefill_stats['gpu_utilization']['mean'] - decoding_stats['gpu_utilization']['mean']
            except Exception:
                gpu_util_diff = None

        summary = {
            'model': model_config['model_name'],
            'model_size': model_config['size'],
            'quantization': use_quantization,
            'quantization_bits': quantization_bits if use_quantization else None,
            'prompt_length': prompt_length,
            'generation_length': generation_length,
            'num_runs': num_runs,
            'gpu_sampling_interval': sample_interval,
            'gpu_phase_statistics': stats,
            'inference_results': [
                {
                    'run': i + 1,
                    'prompt_tokens': r.prompt_length_tokens,
                    'generated_tokens': r.generated_length_tokens,
                    'prefill_time': r.prefill_time,
                    'decode_time': r.decode_time,
                    'tokens_per_second': r.tokens_per_second_decode,
                    'time_to_first_token': r.time_to_first_token,
                    'time_per_token': r.time_per_token_decode,
                    'prefill_memory_mb': r.prefill_memory_mb,
                    'decode_memory_mb': r.decode_memory_mb,
                    'peak_memory_mb': r.peak_memory_mb
                }
                for i, r in enumerate(results)
            ],
            'analysis': {
                'prefill_vs_decoding': {
                    'power_ratio': power_ratio_json,
                    'duration_ratio': duration_ratio_json,
                    'energy_ratio': energy_ratio_json,
                    'gpu_util_diff': gpu_util_diff
                }
            }
        }

        summary_file = output_dir / f"{model_safe_name}{quant_suffix}_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"\nAll results saved to: {output_dir}")
        print("\nTo generate enhanced visualizations, run:")
        print(f"  python visualize_enhanced.py {output_dir}")

    finally:
        # Cleanup
        llm_tester.cleanup()
        gpu_monitor.stop_monitoring()


def main():
    parser = argparse.ArgumentParser(
        description="Enhanced LLM GPU Power Testing - Prefill vs Decoding Analysis"
    )

    parser.add_argument(
        '--model',
        type=str,
        help='Model key from config. If not specified, runs all models.'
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
        help='GPU device ID'
    )

    parser.add_argument(
        '--sample-interval',
        type=float,
        default=0.05,
        help='GPU monitoring sample interval (seconds). Default: 0.05 for high resolution'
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
        help='Quantization bits'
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
        help='Number of test runs'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default='../results',
        help='Base output directory'
    )

    parser.add_argument(
        '--no-per-token-tracking',
        action='store_true',
        help='Disable per-token timing tracking (slightly faster)'
    )

    parser.add_argument(
        '--log-file',
        type=str,
        default=None,
        help='Path to log file (optional)'
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        default=True,
        help='Enable verbose output'
    )

    args = parser.parse_args()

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

    print("=" * 80)
    print("ENHANCED LLM GPU POWER TESTING FRAMEWORK")
    print("Mode: Detailed Prefill-Decoding Analysis")
    print("=" * 80)
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(args.gpu_id)}")
    print(f"GPU sampling: {args.sample_interval}s intervals")

    # Load configuration
    try:
        config = load_config(args.config)
        tracker.print_status("Configuration loaded", "success")
    except Exception as e:
        tracker.print_status(f"Failed to load config: {e}", "error")
        return

    # Create output directory
    output_dir = create_output_dir(args.output_dir)
    print(f"\nOutput directory: {output_dir}")

    # Save run configuration
    run_config = {
        'mode': 'enhanced_prefill_decoding_analysis',
        'timestamp': datetime.now().isoformat(),
        'gpu': torch.cuda.get_device_name(args.gpu_id),
        'cuda_version': torch.version.cuda,
        'pytorch_version': torch.__version__,
        'arguments': vars(args)
    }
    with open(output_dir / 'run_config.json', 'w') as f:
        json.dump(run_config, f, indent=2)

    # Determine models to test
    if args.model:
        if args.model not in config['models']:
            tracker.print_status(f"Model '{args.model}' not found", "error")
            print(f"Available: {', '.join(config['models'].keys())}")
            return
        models_to_test = [args.model]
    else:
        models_to_test = list(config['models'].keys())

    print(f"\nModels to test: {', '.join(models_to_test)}")
    print("\nThis enhanced mode provides:")
    print("  ✓ Clear separation of prefill vs decoding phases")
    print("  ✓ Higher resolution GPU power monitoring")
    print("  ✓ Detailed power consumption comparisons")
    print("  ✓ Per-token timing metrics")
    print("  ✓ Enhanced visualizations")

    # Run tests
    successful_tests = 0
    failed_tests = 0

    for model_key in models_to_test:
        try:
            tracker.print_status(f"Testing model: {model_key}", "info")
            run_enhanced_test(
                model_key=model_key,
                config=config,
                output_dir=output_dir,
                gpu_id=args.gpu_id,
                sample_interval=args.sample_interval,
                use_quantization=args.quantize,
                quantization_bits=args.quant_bits,
                prompt_length=args.prompt_length,
                generation_length=args.generation_length,
                num_runs=args.num_runs,
                track_per_token=not args.no_per_token_tracking
            )
            successful_tests += 1
            tracker.print_status(f"Model {model_key} completed successfully", "success")
        except RuntimeError as e:
            failed_tests += 1
            if "CUDA" in str(e) or "out of memory" in str(e).lower():
                ErrorHandler.handle_cuda_error(e, tracker)
            else:
                ErrorHandler.handle_model_error(e, model_key, tracker)
            continue
        except Exception as e:
            failed_tests += 1
            tracker.print_status(f"Model {model_key} failed: {e}", "error")
            import traceback
            traceback.print_exc()
            continue

    print("\n" + "=" * 80)
    print("ALL ENHANCED TESTS COMPLETED")
    print(f"Results: {output_dir}")
    print(f"Successful: {successful_tests}/{len(models_to_test)}")
    if failed_tests > 0:
        print(f"Failed: {failed_tests}/{len(models_to_test)}")
    print("\nNext steps:")
    print(f"  1. Generate visualizations: python visualize_enhanced.py {output_dir}")
    print(f"  2. Review prefill vs decoding power profiles")
    print("=" * 80)


if __name__ == "__main__":
    main()
