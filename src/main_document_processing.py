"""
Document Processing Test Mode
Tests LLM inference power consumption with realistic long-context tasks
like PDF summarization, paper analysis, and document Q&A

This mode creates VERY LONG prefill phases (multiple seconds) that are
easy to measure and analyze, providing clear prefill power plateaus.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Optional
import torch

from gpu_monitor import GPUMonitor
from llm_inference_enhanced import EnhancedLLMInferenceTester, save_detailed_results
from document_processor import DocumentProcessor, create_sample_research_paper
from token_power_analyzer import TokenPowerAnalyzer
from progress_utils import ProgressTracker, ErrorHandler, setup_logging


def load_config(config_path: str = "../config/models_config.json") -> dict:
    """Load model configuration"""
    with open(config_path, 'r') as f:
        return json.load(f)


def create_output_dir(base_dir: str = "../results") -> Path:
    """Create timestamped output directory"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(base_dir) / f"{timestamp}_document_processing"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def run_document_processing_test(
    model_key: str,
    config: dict,
    output_dir: Path,
    document_path: Optional[str] = None,
    use_sample_paper: bool = True,
    summary_length: str = "moderate",
    gpu_id: int = 0,
    sample_interval: float = 0.05,
    use_quantization: bool = False,
    quantization_bits: int = 8,
    num_runs: int = 3,
    token_bin_size: int = 50
):
    """
    Run document processing test with long prefill analysis

    Args:
        model_key: Model key from config
        config: Full configuration dict
        output_dir: Output directory
        document_path: Path to document (PDF or TXT)
        use_sample_paper: Use built-in sample research paper
        summary_length: "brief", "moderate", or "detailed"
        gpu_id: GPU device ID
        sample_interval: GPU monitoring sample interval
        use_quantization: Whether to use quantization
        quantization_bits: Quantization bits
        num_runs: Number of test runs
        token_bin_size: Tokens per bin for power analysis
    """
    # Initialize progress tracker
    tracker = ProgressTracker(verbose=True)

    model_config = config['models'][model_key]

    print("\n" + "="*80)
    print("DOCUMENT PROCESSING POWER ANALYSIS")
    print("="*80)
    print(f"Model: {model_config['model_name']} ({model_config['size']})")
    print(f"Context window: {model_config.get('max_length', 'N/A')} tokens")
    print(f"Quantization: {use_quantization} ({quantization_bits}-bit)" if use_quantization else "Mode: FP16")
    print(f"Summary length: {summary_length}")
    print(f"Num runs: {num_runs}")
    print("="*80)

    # Initialize document processor
    doc_processor = DocumentProcessor()

    # Get document text
    try:
        if use_sample_paper:
            tracker.print_status("Loading built-in sample research paper", "info")
            document_text = create_sample_research_paper()
            doc_info = {
                'source': 'built-in sample',
                'type': 'research paper',
                'token_count': doc_processor.count_tokens(document_text)
            }
            tracker.print_status("Sample paper loaded successfully", "success")
        elif document_path:
            tracker.start_task(f"Loading document", total=None, unit="")
            doc_info = doc_processor.analyze_document(document_path)

            # Extract text based on file type
            path = Path(document_path)
            if path.suffix.lower() == '.pdf':
                document_text = doc_processor.extract_text_from_pdf(document_path)
            elif path.suffix.lower() == '.json':
                document_text = doc_processor.extract_from_json(document_path)['text']
            elif path.suffix.lower() == '.md':
                document_text = doc_processor.extract_text_from_txt(document_path)
            else:
                document_text = doc_processor.extract_text_from_txt(document_path)

            document_text = doc_processor.clean_text(document_text)
            tracker.finish_task()
            tracker.print_status(f"Document loaded: {doc_info.get('type', 'unknown')} ({doc_info.get('token_count', 0)} tokens)", "success")
        else:
            raise ValueError("Must specify document_path or use_sample_paper=True")
    except Exception as e:
        if document_path:
            ErrorHandler.handle_document_error(e, document_path, tracker)
        raise

    # Analyze document
    token_count = doc_processor.count_tokens(document_text)
    context_limit = model_config.get('max_length', 4096)

    print(f"\nDocument Analysis:")
    print(f"  Token count: {token_count}")
    print(f"  Model context limit: {context_limit}")
    print(f"  Estimated prefill time (150 tok/s): {token_count / 150:.2f}s")
    print(f"  Estimated prefill time (15k tok/s): {token_count / 15000:.3f}s")

    # Check if chunking is needed
    # Reserve tokens for prompt instructions and summary generation
    available_tokens = context_limit - 500  # Reserve for instructions
    needs_chunking = token_count > available_tokens

    if needs_chunking:
        print(f"\n⚠️  Document too long for context window!")
        print(f"  Document: {token_count} tokens")
        print(f"  Available: {available_tokens} tokens")
        print(f"  Will chunk into smaller pieces...")

        # Chunk document
        chunks = doc_processor.chunk_document(
            document_text,
            max_chunk_tokens=available_tokens - 200,  # Extra safety margin
            overlap_tokens=100
        )

        print(f"\nChunking Strategy:")
        print(f"  Number of chunks: {len(chunks)}")
        for chunk in chunks:
            print(f"    Chunk {chunk['chunk_id']}: {chunk['token_count']} tokens")

        # For power analysis, we'll test with the first chunk
        # (in production, you'd process all chunks and combine summaries)
        test_text = chunks[0]['text']
        print(f"\n📊 Testing with first chunk ({chunks[0]['token_count']} tokens)")
        print("  (In production, all chunks would be processed)")

    else:
        print(f"\n✓ Document fits in context window!")
        test_text = document_text
        chunks = None

    # Create summarization prompts
    prompts = []
    for i in range(num_runs):
        if chunks:
            prompt = doc_processor.create_chunked_summarization_prompt(
                chunks, 0, len(chunks)
            )
        else:
            prompt = doc_processor.create_summarization_prompt(
                test_text, summary_length
            )
        prompts.append(prompt)

    # Analyze prompts
    prompt_tokens = doc_processor.count_tokens(prompts[0])
    print(f"\nPrompt Analysis:")
    print(f"  Total prompt tokens: {prompt_tokens}")
    print(f"  Document portion: {doc_processor.count_tokens(test_text)} tokens")
    print(f"  Instructions: {prompt_tokens - doc_processor.count_tokens(test_text)} tokens")
    print(f"\n💡 Expected VERY LONG prefill phase: {prompt_tokens / 150:.2f}s - {prompt_tokens / 15000:.3f}s")
    print(f"   This will create a clear, extended power plateau!")

    # Initialize GPU monitor
    tracker.print_status("Initializing GPU monitor", "info")
    gpu_monitor = GPUMonitor(gpu_id=gpu_id, sample_interval=sample_interval)

    # Initialize LLM tester
    llm_tester = EnhancedLLMInferenceTester(gpu_monitor=gpu_monitor)

    # Initialize token analyzer
    token_analyzer = TokenPowerAnalyzer(bin_size=token_bin_size)

    # Start monitoring
    gpu_monitor.start_monitoring()
    tracker.print_status("GPU monitoring started", "success")

    try:
        print(f"\n{'='*80}")
        print("RUNNING DOCUMENT SUMMARIZATION TEST")
        print(f"{'='*80}")

        # Generate summary length based on setting
        summary_tokens = {
            'brief': 150,
            'moderate': 400,
            'detailed': 800
        }.get(summary_length, 400)

        # Notify about model loading
        tracker.print_status(f"Loading model: {model_config['model_name']}", "info")
        if use_quantization:
            tracker.print_status(f"Quantization enabled: {quantization_bits}-bit", "info")

        # Run benchmark
        results = llm_tester.benchmark_detailed(
            model_config=model_config,
            prompts=prompts,
            max_new_tokens=summary_tokens,
            use_quantization=use_quantization,
            quantization_bits=quantization_bits,
            warmup_runs=1,  # One warmup
            track_per_token=True
        )

        tracker.print_status("Inference completed successfully", "success")

        # Stop monitoring
        gpu_monitor.stop_monitoring()

        # Get metrics
        gpu_metrics = gpu_monitor.get_metrics()
        stats = gpu_monitor.get_phase_statistics()

        # Perform token-aligned analysis for decoding
        token_timestamps = llm_tester.token_timestamps
        if token_timestamps:
            token_bins = token_analyzer.align_power_to_tokens(
                token_timestamps=[
                    {
                        'timestamp': m['timestamp'],
                        'token': m['token'],
                        'phase': m['phase']
                    }
                    for m in token_timestamps
                ],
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

            token_stats = token_analyzer.get_statistics(token_bins)
            token_analyzer.print_summary(token_bins, token_stats)
        else:
            token_stats = {}
            token_bins = []

        # Print GPU phase summary
        gpu_monitor.print_summary()

        # Analyze prefill vs decoding
        prefill_stats = stats.get('prefill', {})
        decoding_stats = stats.get('decoding', {})

        if prefill_stats and decoding_stats:
            print("\n" + "="*80)
            print("DOCUMENT PROCESSING: PREFILL vs DECODING ANALYSIS")
            print("="*80)

            prefill_power = prefill_stats['power']['mean']
            decode_power = decoding_stats['power']['mean']
            prefill_duration = prefill_stats['duration_seconds']
            decode_duration = decoding_stats['duration_seconds']
            prefill_energy = prefill_stats['power']['total_energy_joules']
            decode_energy = decoding_stats['power']['total_energy_joules']

            print(f"\nPREFILL (Processing {prompt_tokens} token document):")
            print(f"  Duration:     {prefill_duration:.3f}s ⭐ LONG PLATEAU")
            print(f"  Mean Power:   {prefill_power:.1f}W")
            print(f"  Peak Power:   {prefill_stats['power']['max']:.1f}W")
            print(f"  Total Energy: {prefill_energy:.2f}J")
            print(f"  GPU Util:     {prefill_stats['gpu_utilization']['mean']:.1f}%")
            print(f"  Throughput:   {prompt_tokens / prefill_duration:.0f} tokens/sec")

            print(f"\nDECODING (Generating {summary_tokens} token summary):")
            print(f"  Duration:     {decode_duration:.3f}s")
            print(f"  Mean Power:   {decode_power:.1f}W")
            print(f"  Peak Power:   {decoding_stats['power']['max']:.1f}W")
            print(f"  Total Energy: {decode_energy:.2f}J")
            print(f"  GPU Util:     {decoding_stats['gpu_utilization']['mean']:.1f}%")

            print(f"\nDOCUMENT PROCESSING INSIGHTS:")
            print(f"  Power Ratio (Prefill/Decoding):      {prefill_power/decode_power:.2f}x")
            print(f"  Duration Ratio (Decoding/Prefill):   {decode_duration/prefill_duration:.2f}x")
            print(f"  Energy Distribution:")
            print(f"    Prefill:  {prefill_energy:.2f}J ({prefill_energy/(prefill_energy+decode_energy)*100:.1f}%)")
            print(f"    Decoding: {decode_energy:.2f}J ({decode_energy/(prefill_energy+decode_energy)*100:.1f}%)")
            print(f"  Total Energy: {prefill_energy + decode_energy:.2f}J")

            # Document-specific metrics
            energy_per_input_token = prefill_energy / prompt_tokens
            energy_per_output_token = decode_energy / summary_tokens if summary_tokens > 0 else 0

            print(f"\nENERGY EFFICIENCY:")
            print(f"  Per input token (prefill):  {energy_per_input_token:.4f} J/token")
            print(f"  Per output token (decode):  {energy_per_output_token:.4f} J/token")
            print(f"  Ratio (output/input):       {energy_per_output_token/energy_per_input_token:.2f}x")

            print("\n" + "="*80)

        # Save results
        quant_suffix = f"_q{quantization_bits}bit" if use_quantization else "_fp16"
        model_safe_name = model_key.replace("/", "_").replace(".", "_")

        # Save all data
        inference_file = output_dir / f"{model_safe_name}{quant_suffix}_inference.json"
        gpu_metrics_file = output_dir / f"{model_safe_name}{quant_suffix}_gpu_metrics.json"
        token_bins_file = output_dir / f"{model_safe_name}{quant_suffix}_token_bins.json"

        save_detailed_results(results, str(inference_file))
        gpu_monitor.save_metrics(str(gpu_metrics_file))
        if token_bins:
            token_analyzer.save_bins(token_bins, str(token_bins_file))

        # Save comprehensive summary
        summary = {
            'test_type': 'document_processing',
            'model': model_config['model_name'],
            'model_size': model_config['size'],
            'document_info': doc_info if 'doc_info' in locals() else {
                'source': 'sample paper',
                'token_count': token_count
            },
            'quantization': use_quantization,
            'quantization_bits': quantization_bits if use_quantization else None,
            'chunking_used': needs_chunking,
            'num_chunks': len(chunks) if chunks else 1,
            'test_configuration': {
                'prompt_tokens': prompt_tokens,
                'summary_length': summary_length,
                'target_summary_tokens': summary_tokens,
                'gpu_sampling_interval': sample_interval,
                'token_bin_size': token_bin_size,
                'num_runs': num_runs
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
                    'prefill_memory_mb': r.prefill_memory_mb,
                    'decode_memory_mb': r.decode_memory_mb
                }
                for i, r in enumerate(results)
            ]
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
        llm_tester.cleanup()
        gpu_monitor.stop_monitoring()


def main():
    parser = argparse.ArgumentParser(
        description="Document Processing Power Analysis - Long Prefill Testing"
    )

    parser.add_argument('--model', type=str, required=True,
                       help='Model key from config')

    parser.add_argument('--config', type=str, default='../config/models_config.json',
                       help='Path to models config')

    parser.add_argument('--document', type=str, default=None,
                       help='Path to document. Supported formats: PDF (.pdf), Text (.txt), Markdown (.md), JSON (.json). See examples/ for samples.')

    parser.add_argument('--use-sample', action='store_true', default=True,
                       help='Use built-in sample research paper (~3000 tokens). Default: True')

    parser.add_argument('--summary-length', type=str,
                       choices=['brief', 'moderate', 'detailed'],
                       default='moderate',
                       help='Summary length: brief (150 tok), moderate (400 tok), detailed (800 tok)')

    parser.add_argument('--gpu-id', type=int, default=0,
                       help='GPU device ID')

    parser.add_argument('--sample-interval', type=float, default=0.05,
                       help='GPU sampling interval (seconds)')

    parser.add_argument('--quantize', action='store_true',
                       help='Use quantization')

    parser.add_argument('--quant-bits', type=int, choices=[4, 8], default=8,
                       help='Quantization bits')

    parser.add_argument('--num-runs', type=int, default=3,
                       help='Number of test runs')

    parser.add_argument('--token-bin-size', type=int, default=50,
                       help='Tokens per bin for decode power analysis')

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
    print("DOCUMENT PROCESSING POWER ANALYSIS")
    print("Long-Context Prefill Testing")
    print("="*80)
    print(f"GPU: {torch.cuda.get_device_name(args.gpu_id)}")
    print(f"CUDA: {torch.version.cuda}")
    print(f"PyTorch: {torch.__version__}")
    print("\nThis mode creates VERY LONG prefill phases for clear measurement!")
    print("Expected prefill duration: 0.5-3 seconds (vs 0.05-0.1s for short prompts)")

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
        'mode': 'document_processing_power_analysis',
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
        run_document_processing_test(
            model_key=args.model,
            config=config,
            output_dir=output_dir,
            document_path=args.document,
            use_sample_paper=args.use_sample,
            summary_length=args.summary_length,
            gpu_id=args.gpu_id,
            sample_interval=args.sample_interval,
            use_quantization=args.quantize,
            quantization_bits=args.quant_bits,
            num_runs=args.num_runs,
            token_bin_size=args.token_bin_size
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
    print("DOCUMENT PROCESSING TEST COMPLETED")
    print("="*80)


if __name__ == "__main__":
    main()
