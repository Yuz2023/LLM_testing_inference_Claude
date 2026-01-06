"""
Optimized Main Runner for High-Resolution Token-Aligned Power Analysis
Implements best practices for revealing prefill-decoding power differences:
- Long prompts (1-2k tokens) to stretch prefill
- Greedy decoding for consistent GPU usage
- Token binning (10-100 tokens) for accurate power measurements
- Proper warmup to avoid cold-start spikes
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
import torch

from gpu_monitor import GPUMonitor
from llm_inference_enhanced import EnhancedLLMInferenceTester, save_detailed_results
from test_prompts_extended import get_long_prompts, get_test_prompts_by_length
from token_power_analyzer import TokenPowerAnalyzer
from progress_utils import ProgressTracker, ErrorHandler, setup_logging


def load_config(config_path: str = "../config/models_config.json") -> dict:
    """Load model configuration"""
    with open(config_path, 'r') as f:
        return json.load(f)


def create_output_dir(base_dir: str = "../results") -> Path:
    """Create timestamped output directory"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(base_dir) / f"{timestamp}_optimized"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def run_optimized_test(
    model_key: str,
    config: dict,
    output_dir: Path,
    gpu_id: int = 0,
    sample_interval: float = 0.05,
    use_quantization: bool = False,
    quantization_bits: int = 8,
    prompt_length: int = 1000,  # Default to 1k tokens for long prefill
    generation_length: int = 200,  # Default to 200 tokens
    num_runs: int = 3,
    token_bin_size: int = 10,  # Tokens per bin for power analysis
    use_greedy: bool = True  # Default to greedy decoding
):
    """
    Run OPTIMIZED test with token-aligned power analysis

    Best practices implemented:
    - Long prompts (1-2k tokens) to reveal prefill power plateau
    - Greedy decoding for consistent, reproducible GPU usage
    - Token binning to overcome power sampling resolution limits
    - Proper warmup to eliminate cold-start effects
    """
    # Initialize progress tracker
    tracker = ProgressTracker(verbose=True)

    model_config = config['models'][model_key]

    print("\n" + "="*80)
    print(f"OPTIMIZED TOKEN-ALIGNED POWER TESTING")
    print("="*80)
    print(f"Model: {model_config['model_name']} ({model_config['size']})")
    print(f"Quantization: {use_quantization} ({quantization_bits}-bit)" if use_quantization else "Mode: FP16")
    print(f"Target prompt length: ~{prompt_length} tokens")
    print(f"Generation length: {generation_length} tokens")
    print(f"Decoding strategy: {'GREEDY (deterministic)' if use_greedy else 'SAMPLING'}")
    print(f"GPU sampling: {sample_interval}s")
    print(f"Token binning: {token_bin_size} tokens/bin")
    print(f"Num runs: {num_runs}")
    print("="*80)

    # Initialize GPU monitor with high resolution
    tracker.print_status("Initializing GPU monitor", "info")
    gpu_monitor = GPUMonitor(gpu_id=gpu_id, sample_interval=sample_interval)

    # Initialize enhanced LLM tester
    llm_tester = EnhancedLLMInferenceTester(gpu_monitor=gpu_monitor)

    # Get long prompts for stretching prefill
    if prompt_length >= 1000:
        tracker.print_status(f"Preparing LONG prompts (~{prompt_length} tokens) to stretch prefill phase", "info")
        prompts = get_long_prompts(num_prompts=num_runs)
    else:
        tracker.print_status(f"Preparing prompts (~{prompt_length} tokens)", "info")
        prompts = get_test_prompts_by_length(target_tokens=prompt_length, num_prompts=num_runs)

    # Initialize token power analyzer
    token_analyzer = TokenPowerAnalyzer(bin_size=token_bin_size)

    # Start monitoring
    gpu_monitor.start_monitoring()
    tracker.print_status("GPU monitoring started", "success")

    try:
        # Run detailed benchmark with greedy decoding
        print(f"\n{'='*80}")
        print("RUNNING BENCHMARK")
        print(f"{'='*80}")

        # Notify about model loading
        tracker.print_status(f"Loading model: {model_config['model_name']}", "info")
        if use_quantization:
            tracker.print_status(f"Quantization: {quantization_bits}-bit", "info")

        results = llm_tester.benchmark_detailed(
            model_config=model_config,
            prompts=prompts,
            max_new_tokens=generation_length,
            use_quantization=use_quantization,
            quantization_bits=quantization_bits,
            warmup_runs=config['test_settings']['warmup_runs'],
            track_per_token=True  # Always track tokens for binning
        )

        tracker.print_status("Benchmark completed successfully", "success")

        # Stop monitoring
        gpu_monitor.stop_monitoring()

        # Get GPU metrics
        gpu_metrics = gpu_monitor.get_metrics()
        stats = gpu_monitor.get_phase_statistics()

        # PERFORM TOKEN-ALIGNED POWER ANALYSIS
        print(f"\n{'='*80}")
        print(f"TOKEN-ALIGNED POWER ANALYSIS ({token_bin_size}-token bins)")
        print(f"{'='*80}")

        # Get token timestamps from the tester
        token_timestamps = llm_tester.token_timestamps

        if token_timestamps and len(token_timestamps) > 0:
            # Align power to tokens using binning
            token_bins = token_analyzer.align_power_to_tokens(
                token_timestamps=token_timestamps,
                gpu_metrics=[
                    {
                        'timestamp': m.timestamp,
                        'power_draw': m.power_draw,
                        'gpu_utilization': m.gpu_utilization,
                        'memory_utilization': m.memory_utilization,
                        'phase': m.phase
                    }
                    for m in gpu_metrics
                ],
                phase_filter='decoding'
            )

            # Calculate statistics
            token_stats = token_analyzer.get_statistics(token_bins)

            # Print summary
            token_analyzer.print_summary(token_bins, token_stats)

            # Save token bins
            quant_suffix = f"_q{quantization_bits}bit" if use_quantization else "_fp16"
            model_safe_name = model_key.replace("/", "_").replace(".", "_")

            token_bins_file = output_dir / f"{model_safe_name}{quant_suffix}_token_bins.json"
            token_analyzer.save_bins(token_bins, str(token_bins_file))
        else:
            print("WARNING: No token timestamps available for analysis")
            token_stats = {}
            token_bins = []

        # Print standard GPU phase summary
        gpu_monitor.print_summary()

        # Calculate prefill vs decoding metrics
        prefill_stats = stats.get('prefill', {})
        decoding_stats = stats.get('decoding', {})

        if prefill_stats and decoding_stats:
            print("\n" + "="*80)
            print("PREFILL vs DECODING COMPARISON")
            print("="*80)

            prefill_power = prefill_stats['power']['mean']
            decode_power = decoding_stats['power']['mean']
            prefill_duration = prefill_stats['duration_seconds']
            decode_duration = decoding_stats['duration_seconds']
            prefill_energy = prefill_stats['power']['total_energy_joules']
            decode_energy = decoding_stats['power']['total_energy_joules']

            print(f"\nPREFILL (Parallel Processing):")
            print(f"  Duration:     {prefill_duration:.4f}s")
            print(f"  Mean Power:   {prefill_power:.1f}W")
            print(f"  Peak Power:   {prefill_stats['power']['max']:.1f}W")
            print(f"  Total Energy: {prefill_energy:.2f}J")
            print(f"  GPU Util:     {prefill_stats['gpu_utilization']['mean']:.1f}%")

            print(f"\nDECODING (Sequential Generation):")
            print(f"  Duration:     {decode_duration:.4f}s")
            print(f"  Mean Power:   {decode_power:.1f}W")
            print(f"  Peak Power:   {decoding_stats['power']['max']:.1f}W")
            print(f"  Total Energy: {decode_energy:.2f}J")
            print(f"  GPU Util:     {decoding_stats['gpu_utilization']['mean']:.1f}%")

            print(f"\nPOWER PROFILE RATIOS:")
            print(f"  Power Ratio (Prefill/Decoding):     {prefill_power/decode_power:.2f}x")
            print(f"  Duration Ratio (Decoding/Prefill):  {decode_duration/prefill_duration:.2f}x")
            print(f"  Energy Ratio (Decoding/Prefill):    {decode_energy/prefill_energy:.2f}x")
            print(f"  GPU Util Diff:                      {prefill_stats['gpu_utilization']['mean'] - decoding_stats['gpu_utilization']['mean']:.1f}% points")

            print("\n" + "="*80)

        # Save all results
        quant_suffix = f"_q{quantization_bits}bit" if use_quantization else "_fp16"
        model_safe_name = model_key.replace("/", "_").replace(".", "_")

        inference_file = output_dir / f"{model_safe_name}{quant_suffix}_inference.json"
        gpu_metrics_file = output_dir / f"{model_safe_name}{quant_suffix}_gpu_metrics.json"

        save_detailed_results(results, str(inference_file))
        gpu_monitor.save_metrics(str(gpu_metrics_file))

        # Create comprehensive summary
        summary = {
            'model': model_config['model_name'],
            'model_size': model_config['size'],
            'quantization': use_quantization,
            'quantization_bits': quantization_bits if use_quantization else None,
            'test_configuration': {
                'prompt_length_target': prompt_length,
                'generation_length': generation_length,
                'num_runs': num_runs,
                'decoding_strategy': 'greedy' if use_greedy else 'sampling',
                'gpu_sampling_interval': sample_interval,
                'token_bin_size': token_bin_size
            },
            'gpu_phase_statistics': stats,
            'token_aligned_statistics': token_stats,
            'inference_results': [
                {
                    'run': i+1,
                    'prompt_tokens': r.prompt_length_tokens,
                    'generated_tokens': r.generated_length_tokens,
                    'prefill_time': r.prefill_time,
                    'decode_time': r.decode_time,
                    'tokens_per_second': r.tokens_per_second_decode,
                    'time_per_token': r.time_per_token_decode,
                    'prefill_memory_mb': r.prefill_memory_mb,
                    'decode_memory_mb': r.decode_memory_mb
                }
                for i, r in enumerate(results)
            ],
            'analysis': {
                'prefill_vs_decoding': {
                    'power_ratio': prefill_power / decode_power if prefill_stats and decoding_stats else None,
                    'duration_ratio': decode_duration / prefill_duration if prefill_stats and decoding_stats else None,
                    'energy_ratio': decode_energy / prefill_energy if prefill_stats and decoding_stats else None,
                    'gpu_util_diff': prefill_stats['gpu_utilization']['mean'] - decoding_stats['gpu_utilization']['mean'] if prefill_stats and decoding_stats else None
                }
            }
        }

        summary_file = output_dir / f"{model_safe_name}{quant_suffix}_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"\n{'='*80}")
        print("RESULTS SAVED")
        print(f"{'='*80}")
        print(f"Directory: {output_dir}")
        print(f"Files:")
        print(f"  - {summary_file.name}")
        print(f"  - {inference_file.name}")
        print(f"  - {gpu_metrics_file.name}")
        if token_bins:
            print(f"  - {token_bins_file.name}")
        print("\nNext steps:")
        print(f"  python visualize_enhanced.py {output_dir}")
        print(f"{'='*80}")

    finally:
        # Cleanup
        llm_tester.cleanup()
        gpu_monitor.stop_monitoring()


def main():
    parser = argparse.ArgumentParser(
        description="Optimized LLM GPU Power Testing - Token-Aligned Analysis"
    )

    parser.add_argument('--model', type=str, required=True,
                       help='Model key from config')

    parser.add_argument('--config', type=str, default='../config/models_config.json',
                       help='Path to models config')

    parser.add_argument('--gpu-id', type=int, default=0,
                       help='GPU device ID')

    parser.add_argument('--sample-interval', type=float, default=0.05,
                       help='GPU sampling interval (seconds). Default: 0.05')

    parser.add_argument('--quantize', action='store_true',
                       help='Use quantization')

    parser.add_argument('--quant-bits', type=int, choices=[4, 8], default=8,
                       help='Quantization bits')

    parser.add_argument('--prompt-length', type=int, default=1000,
                       help='Target prompt length in tokens. Use 1000-2000 for best prefill analysis')

    parser.add_argument('--generation-length', type=int, default=200,
                       help='Number of tokens to generate. Use 200+ for accurate decoding analysis')

    parser.add_argument('--num-runs', type=int, default=3,
                       help='Number of test runs')

    parser.add_argument('--token-bin-size', type=int, default=10,
                       help='Tokens per bin for power analysis. Use 10-50 for detailed, 100+ for smooth')

    parser.add_argument('--sampling-decode', action='store_true',
                       help='Use sampling instead of greedy decoding (not recommended for power analysis)')

    parser.add_argument('--output-dir', type=str, default='../results',
                       help='Base output directory')

    parser.add_argument('--log-file', type=str, default=None,
                       help='Path to log file (optional)')

    parser.add_argument('--verbose', action='store_true', default=True,
                       help='Enable verbose output')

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

    print("="*80)
    print("OPTIMIZED TOKEN-ALIGNED LLM POWER TESTING")
    print("="*80)
    print(f"CUDA: {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    print(f"PyTorch: {torch.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(args.gpu_id)}")
    print("\nOptimizations enabled:")
    print(f"  ✓ Long prompts ({args.prompt_length} tokens) for prefill analysis")
    print(f"  ✓ {'Greedy' if not args.sampling_decode else 'Sampling'} decoding")
    print(f"  ✓ Token binning ({args.token_bin_size} tokens/bin)")
    print(f"  ✓ High-resolution GPU monitoring ({args.sample_interval}s)")
    print(f"  ✓ Warmup runs to avoid cold-start spikes")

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
        'mode': 'optimized_token_aligned_power_analysis',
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
        run_optimized_test(
            model_key=args.model,
            config=config,
            output_dir=output_dir,
            gpu_id=args.gpu_id,
            sample_interval=args.sample_interval,
            use_quantization=args.quantize,
            quantization_bits=args.quant_bits,
            prompt_length=args.prompt_length,
            generation_length=args.generation_length,
            num_runs=args.num_runs,
            token_bin_size=args.token_bin_size,
            use_greedy=not args.sampling_decode
        )
        tracker.print_status("Test completed successfully", "success")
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
    print("TEST COMPLETED")
    print("="*80)


if __name__ == "__main__":
    main()
