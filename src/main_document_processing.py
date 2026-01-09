"""
Document Processing Test Mode
Tests LLM inference power consumption with realistic long-context tasks
like PDF summarization, paper analysis, and document Q&A

This mode creates VERY LONG prefill phases (multiple seconds) that are
easy to measure and analyze, providing clear prefill power plateaus.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple

import torch

from gpu_monitor import GPUMonitor
from llm_inference_enhanced import EnhancedLLMInferenceTester, save_detailed_results
from document_processor import DocumentProcessor, create_sample_research_paper
from token_power_analyzer import TokenPowerAnalyzer
from progress_utils import ProgressTracker, ErrorHandler, setup_logging

# Resolve paths robustly (run-from-anywhere)
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent  # assumes this file is in src/


def _resolve_path(p: str | Path) -> Path:
    """Resolve a path that might be relative to CWD or repo root."""
    p = Path(p)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    alt = (_REPO_ROOT / p).resolve()
    return alt


def load_config(config_path: str | Path = _REPO_ROOT / "config" / "models_config.json") -> dict:
    """Load model configuration"""
    config_path = _resolve_path(config_path)
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def create_output_dir(base_dir: str | Path = _REPO_ROOT / "results") -> Path:
    """Create timestamped output directory"""
    base_dir = _resolve_path(base_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(base_dir) / f"{timestamp}_document_processing"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _summary_tokens(summary_length: str) -> int:
    """Map summary-length option to max_new_tokens."""
    if summary_length == "brief":
        return 300
    if summary_length == "moderate":
        return 500
    if summary_length == "detailed":
        return 800
    return 500


def _flash_attn2_available() -> bool:
    """
    Return True if flash_attn is importable in this environment.
    Transformers will error if FlashAttention2 is enabled but flash_attn isn't installed.
    """
    try:
        import flash_attn  # noqa: F401
        return True
    except Exception:
        return False


# --- COMPAT: document extraction wrapper --------------------------------------
def _extract_text_with_fallbacks(doc_processor: DocumentProcessor, doc_path: Path) -> str:
    """
    Extract text from a document using whatever methods exist on DocumentProcessor
    in this repo, falling back to a simple PDF reader if needed.

    Supported: .pdf, .txt, .md, .json
    """
    suffix = doc_path.suffix.lower()

    # 1) If the repo's DocumentProcessor already has a unified method, use it.
    for method_name in (
        "extract_text_from_file",
        "extract_text",
        "extract_from_file",
    ):
        if hasattr(doc_processor, method_name):
            return getattr(doc_processor, method_name)(str(doc_path))

    # 2) Extension-based dispatch using common method names
    def _try_methods(method_names: List[str], *args):
        for name in method_names:
            if hasattr(doc_processor, name):
                return getattr(doc_processor, name)(*args)
        return None

    if suffix == ".pdf":
        out = _try_methods(
            [
                "extract_text_from_pdf",
                "extract_from_pdf",
                "extract_pdf_text",
                "extract_text_pdf",
                "extract_pdf",
            ],
            str(doc_path),
        )
        if out is not None:
            return out

        # Fallback: simple PDF text extraction via PyPDF2/pypdf
        try:
            try:
                from pypdf import PdfReader  # newer
            except Exception:
                from PyPDF2 import PdfReader  # older

            reader = PdfReader(str(doc_path))
            pages = []
            for p in reader.pages:
                t = p.extract_text() or ""
                if t.strip():
                    pages.append(t)
            text = "\n\n".join(pages).strip()
            if not text:
                raise RuntimeError("PDF extraction produced empty text.")
            return text
        except Exception as e:
            raise RuntimeError(
                f"Failed to extract PDF text. "
                f"DocumentProcessor has no PDF extractor and fallback failed: {e}"
            ) from e

    if suffix in (".txt", ".text"):
        out = _try_methods(
            ["extract_text_from_txt", "extract_from_txt", "extract_text_from_text", "extract_from_text"],
            str(doc_path),
        )
        if out is not None:
            return out
        return doc_path.read_text(encoding="utf-8", errors="ignore")

    if suffix in (".md", ".markdown"):
        out = _try_methods(
            ["extract_text_from_md", "extract_from_md", "extract_from_markdown", "extract_markdown"],
            str(doc_path),
        )
        if out is not None:
            return out
        return doc_path.read_text(encoding="utf-8", errors="ignore")

    if suffix == ".json":
        out = _try_methods(["extract_from_json", "extract_text_from_json"], str(doc_path))
        if out is not None:
            # Some repos return dicts like {"text": "..."}
            if isinstance(out, dict) and "text" in out:
                return str(out["text"])
            if isinstance(out, str):
                return out

        # Fallback: expect {"text": "..."} or raw string fields
        data = json.loads(doc_path.read_text(encoding="utf-8", errors="ignore"))
        if isinstance(data, dict) and "text" in data:
            return str(data["text"])
        raise ValueError("JSON document must contain a top-level 'text' field (or DocumentProcessor must parse it).")

    raise ValueError(f"Unsupported document type: {suffix} (supported: .pdf .txt .md .json)")
# ------------------------------------------------------------------------------


def _build_prompts(
    doc_processor: DocumentProcessor,
    document_text: str,
    summary_length: str,
    num_runs: int,
    context_limit: int,
    reserve_tokens: int,
    overlap_tokens: int,
    process_all_chunks: bool,
    max_chunks: Optional[int],
) -> Dict[str, Any]:
    """
    Create prompts, chunking if needed.

    If chunking is required:
      - default: test only the first chunk (fast)
      - if process_all_chunks=True: create prompts for ALL chunks (longer run time)
    """
    token_count = doc_processor.count_tokens(document_text)

    available_tokens = max(256, context_limit - reserve_tokens)
    needs_chunking = token_count > available_tokens

    chunks = None
    prompts: List[str] = []

    if needs_chunking:
        chunks = doc_processor.chunk_document(
            document_text,
            max_chunk_tokens=max(128, available_tokens - 200),  # extra safety
            overlap_tokens=max(0, overlap_tokens),
        )
        if max_chunks is not None and max_chunks > 0:
            chunks = chunks[:max_chunks]

        if process_all_chunks:
            for _ in range(num_runs):
                for c in chunks:
                    prompts.append(doc_processor.create_summarization_prompt(c["text"], summary_length))
            plan = f"chunking: ALL chunks ({len(chunks)})"
        else:
            test_text = chunks[0]["text"]
            for _ in range(num_runs):
                prompts.append(doc_processor.create_summarization_prompt(test_text, summary_length))
            plan = f"chunking: FIRST chunk only (1/{len(chunks)})"
    else:
        for _ in range(num_runs):
            prompts.append(doc_processor.create_summarization_prompt(document_text, summary_length))
        plan = "no chunking"

    prompt_tokens = doc_processor.count_tokens(prompts[0]) if prompts else 0

    return {
        "prompts": prompts,
        "chunks": chunks,
        "needs_chunking": needs_chunking,
        "available_tokens": available_tokens,
        "token_count": token_count,
        "prompt_tokens": prompt_tokens,
        "plan": plan,
    }


def _pull_mean_max(x: Any) -> Tuple[float, float]:
    """
    stats fields can be:
      - dict: {"mean":..., "min":..., "max":...}
      - dict: {"avg":..., "min":..., "max":...}
      - numeric
    Return (mean, max)
    """
    if isinstance(x, dict):
        mean = x.get("mean", x.get("avg", 0.0))
        mx = x.get("max", 0.0)
        try:
            return float(mean or 0.0), float(mx or 0.0)
        except Exception:
            return 0.0, 0.0
    try:
        v = float(x)
        return v, v
    except Exception:
        return 0.0, 0.0


def run_document_processing_test(
    model_key: str,
    config: dict,
    output_dir: Path,
    document_path: Optional[str] = None,
    use_sample_paper: bool = False,
    summary_length: str = "moderate",
    gpu_id: int = 0,
    sample_interval: float = 0.05,
    use_quantization: bool = False,
    quantization_bits: int = 8,
    num_runs: int = 3,
    token_bin_size: int = 50,
    process_all_chunks: bool = False,
    max_chunks: Optional[int] = None,
    overlap_tokens: int = 100,
    reserve_tokens: int = 500,
    force_no_flash_attn2: bool = False,
) -> None:
    """
    Run document processing power analysis test.
    """
    tracker = ProgressTracker(verbose=True)

    # Copy model config so we can safely tweak without mutating global config
    base_model_config = config["models"][model_key]
    model_config = dict(base_model_config)

    # Auto-disable FlashAttention2 if requested but flash_attn isn't installed
    if force_no_flash_attn2:
        if model_config.get("flash_attention_2", False):
            print("ℹ Forcing FlashAttention2 OFF via --force-no-flash-attn2.")
        model_config["flash_attention_2"] = False
    else:
        if model_config.get("flash_attention_2", False) and not _flash_attn2_available():
            print("⚠️  FlashAttention2 requested but flash_attn is not installed. Disabling FlashAttention2.")
            model_config["flash_attention_2"] = False

    print("\n" + "=" * 80)
    print("DOCUMENT PROCESSING POWER ANALYSIS")
    print("Long-Context Prefill Testing")
    print("=" * 80)
    print(f"GPU: {torch.cuda.get_device_name(gpu_id)}")
    print(f"CUDA: {torch.version.cuda}")
    print(f"PyTorch: {torch.__version__}\n")
    print("This mode creates VERY LONG prefill phases for clear measurement!")
    print("Expected prefill duration: 0.5-3 seconds (vs 0.05-0.1s for short prompts)")

    tracker.print_status("Configuration loaded", "success")
    tracker.print_status(f"Output directory: {output_dir}", "info")

    doc_processor = DocumentProcessor()

    # Load document
    if use_sample_paper:
        tracker.print_status("Using built-in sample research paper", "info")
        document_text = create_sample_research_paper()
        doc_info = {"source": "sample paper", "path": None}
    else:
        if not document_path:
            raise ValueError("No document provided. Use --document PATH or pass --use-sample.")
        doc_path = _resolve_path(document_path)
        if not doc_path.exists():
            raise FileNotFoundError(f"Document not found: {doc_path}")
        tracker.print_status(f"Loading document: {doc_path}", "info")

        document_text = _extract_text_with_fallbacks(doc_processor, doc_path)
        doc_info = {"source": "file", "path": str(doc_path)}

    # Token/context analysis
    context_limit = int(model_config.get("max_length", 2048))
    summary_tokens = _summary_tokens(summary_length)

    print("\n" + "-" * 80)
    print("DOCUMENT ANALYSIS")
    print("-" * 80)

    # Build prompts (and chunk if needed)
    plan = _build_prompts(
        doc_processor=doc_processor,
        document_text=document_text,
        summary_length=summary_length,
        num_runs=num_runs,
        context_limit=context_limit,
        reserve_tokens=reserve_tokens,
        overlap_tokens=overlap_tokens,
        process_all_chunks=process_all_chunks,
        max_chunks=max_chunks,
    )

    prompts: List[str] = plan["prompts"]
    chunks = plan["chunks"]
    needs_chunking = plan["needs_chunking"]
    token_count = plan["token_count"]
    prompt_tokens = plan["prompt_tokens"]

    print(f"  Document tokens: {token_count}")
    print(f"  Model context limit: {context_limit}")
    print(f"  Reserve tokens: {reserve_tokens}")
    print(f"  Available tokens for doc: {plan['available_tokens']}")
    print(f"  Estimated prefill time (150 tok/s): {token_count / 150:.2f}s")
    print(f"  Estimated prefill time (15k tok/s): {token_count / 15000:.3f}s")

    if needs_chunking:
        print("\n⚠️  Document too long for context window; chunking enabled.")
        print(f"  Strategy: {plan['plan']}")
        if chunks:
            print(f"  Number of chunks: {len(chunks)}")
            for c in chunks[:10]:
                print(f"    Chunk {c.get('chunk_id', '?')}: {c.get('token_count', '?')} tokens")
            if len(chunks) > 10:
                print(f"    ... ({len(chunks) - 10} more chunks)")
    else:
        print("\n✓ Document fits in context window!")
        print(f"  Strategy: {plan['plan']}")

    print("\nPrompt Analysis:")
    print(f"  Prompt tokens (first prompt): {prompt_tokens}")
    print(f"  Target generation tokens: {summary_tokens}")
    print(f"  Total prompts to run: {len(prompts)} (num_runs={num_runs})")

    # Save chunk manifest if any
    if chunks:
        with open(output_dir / "chunk_manifest.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "doc_info": doc_info,
                    "token_count": token_count,
                    "context_limit": context_limit,
                    "reserve_tokens": reserve_tokens,
                    "overlap_tokens": overlap_tokens,
                    "process_all_chunks": process_all_chunks,
                    "max_chunks": max_chunks,
                    "num_chunks": len(chunks),
                    "chunks": [
                        {"chunk_id": c.get("chunk_id"), "token_count": c.get("token_count")}
                        for c in chunks
                    ],
                },
                f,
                indent=2,
            )

    # Initialize monitor/tester/analyzer
    tracker.print_status("Initializing GPU monitor", "info")
    gpu_monitor = GPUMonitor(gpu_id=gpu_id, sample_interval=sample_interval)
    llm_tester = EnhancedLLMInferenceTester(gpu_monitor=gpu_monitor)
    token_analyzer = TokenPowerAnalyzer(bin_size=token_bin_size)

    # Start monitoring
    gpu_monitor.start_monitoring()
    tracker.print_status("GPU monitoring started", "success")

    try:
        print(f"\n{'='*80}")
        print("RUNNING DOCUMENT SUMMARIZATION TEST")
        print("=" * 80)
        print(f"Model: {model_config['model_name']} ({model_config.get('size', 'N/A')})")
        print(f"Context window: {context_limit} tokens")
        print(f"Summary length: {summary_length} (~{summary_tokens} tokens)")
        print(f"Quantization: {use_quantization} ({quantization_bits}-bit)" if use_quantization else "Quantization: disabled")
        print(f"GPU sample interval: {sample_interval}s")
        print(f"Token bin size: {token_bin_size}")
        print(f"Chunking: {plan['plan']}")

        results = llm_tester.benchmark_detailed(
            model_config=model_config,
            prompts=prompts,
            max_new_tokens=summary_tokens,
            use_quantization=use_quantization,
            quantization_bits=quantization_bits,
            warmup_runs=1,
            track_per_token=True,
        )

        tracker.print_status("Inference completed successfully", "success")

    finally:
        gpu_monitor.stop_monitoring()

    # Collect metrics
    gpu_metrics = gpu_monitor.get_metrics()
    stats = gpu_monitor.get_phase_statistics()  # phase-aware stats

    # Perform token-aligned analysis for decoding
    token_timestamps = getattr(llm_tester, "token_timestamps", None)
    if token_timestamps:
        token_bins = token_analyzer.align_power_to_tokens(
            token_timestamps=[
                {"timestamp": m["timestamp"], "token": m["token"], "phase": m["phase"]}
                for m in token_timestamps
            ],
            gpu_metrics=[
                {
                    "timestamp": m.timestamp,
                    "power_draw": m.power_draw,
                    "gpu_utilization": m.gpu_utilization,
                    "memory_utilization": m.memory_utilization,
                    "phase": m.phase,
                }
                for m in gpu_metrics
            ],
            phase_filter="decoding",
        )
        token_stats = token_analyzer.get_statistics(token_bins)
        token_analyzer.print_summary(token_bins, token_stats)
    else:
        token_bins = []
        token_stats = {}

    # Print GPU phase summary
    gpu_monitor.print_summary()

    # --- FIXED: Correctly parse phase stats schema: power/gpu_utilization are dicts ---
    prefill_stats = stats.get("prefill", {}) or {}
    decoding_stats = stats.get("decoding", {}) or {}

    if prefill_stats and decoding_stats:
        p_mean, p_max = _pull_mean_max(prefill_stats.get("power"))
        d_mean, d_max = _pull_mean_max(decoding_stats.get("power"))
        pu_mean, pu_max = _pull_mean_max(prefill_stats.get("gpu_utilization"))
        du_mean, du_max = _pull_mean_max(decoding_stats.get("gpu_utilization"))

        print("\n" + "=" * 80)
        print("PREFILL vs DECODING COMPARISON")
        print("=" * 80)
        print("Power (W):")
        print(f"  Prefill:  mean={p_mean:.2f}  max={p_max:.2f}")
        print(f"  Decoding: mean={d_mean:.2f}  max={d_max:.2f}")
        print("Util (%):")
        print(f"  Prefill:  mean={pu_mean:.2f}  max={pu_max:.2f}")
        print(f"  Decoding: mean={du_mean:.2f}  max={du_max:.2f}")
    else:
        print("\n(No prefill/decoding phase stats available for comparison.)")

    # Save results
    quant_suffix = f"_q{quantization_bits}bit" if use_quantization else "_fp16"
    model_safe_name = model_key.replace("/", "_").replace(".", "_")

    inference_file = output_dir / f"{model_safe_name}{quant_suffix}_inference.json"
    gpu_metrics_file = output_dir / f"{model_safe_name}{quant_suffix}_gpu_metrics.json"
    token_bins_file = output_dir / f"{model_safe_name}{quant_suffix}_token_bins.json"

    save_detailed_results(results, str(inference_file))
    gpu_monitor.save_metrics(str(gpu_metrics_file))
    if token_bins:
        token_analyzer.save_bins(token_bins, str(token_bins_file))

    summary = {
        "test_type": "document_processing",
        "model": model_config["model_name"],
        "model_size": model_config.get("size"),
        "document_info": {**doc_info, "token_count": token_count},
        "quantization": use_quantization,
        "quantization_bits": quantization_bits if use_quantization else None,
        "chunking_used": needs_chunking,
        "num_chunks": len(chunks) if chunks else 1,
        "chunk_plan": plan["plan"],
        "test_configuration": {
            "prompt_tokens": prompt_tokens,
            "summary_length": summary_length,
            "target_summary_tokens": summary_tokens,
            "gpu_sampling_interval": sample_interval,
            "token_bin_size": token_bin_size,
            "num_runs": num_runs,
            "total_prompts": len(prompts),
            "reserve_tokens": reserve_tokens,
            "overlap_tokens": overlap_tokens,
            "max_chunks": max_chunks,
            "force_no_flash_attn2": force_no_flash_attn2,
        },
        "gpu_phase_statistics": stats,
        "token_aligned_statistics": token_stats,
    }

    with open(output_dir / f"{model_safe_name}{quant_suffix}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    tracker.print_status(f"Results saved to: {output_dir}", "success")


def main():
    parser = argparse.ArgumentParser(
        description="Document Processing Power Analysis - Long Prefill Testing"
    )

    parser.add_argument("--model", type=str, required=True, help="Model key from config")

    parser.add_argument(
        "--config",
        type=str,
        default=str(_REPO_ROOT / "config" / "models_config.json"),
        help="Path to models config (default: repo/config/models_config.json)",
    )

    src_group = parser.add_mutually_exclusive_group(required=False)
    src_group.add_argument(
        "--document",
        type=str,
        default=None,
        help="Path to document. Supported: PDF (.pdf), Text (.txt), Markdown (.md), JSON (.json).",
    )
    src_group.add_argument(
        "--use-sample",
        action="store_true",
        default=False,
        help="Use built-in sample research paper (~3000 tokens). Default: False",
    )

    parser.add_argument(
        "--summary-length",
        type=str,
        choices=["brief", "moderate", "detailed"],
        default="moderate",
        help="Summary length. Default: moderate",
    )

    parser.add_argument("--gpu-id", type=int, default=0, help="GPU ID to monitor")

    # Default to 0.01s to capture short prefill periods.
    parser.add_argument("--sample-interval", type=float, default=0.01, help="GPU sampling interval (seconds)")

    parser.add_argument("--use-quantization", action="store_true", default=False, help="Enable quantization")
    parser.add_argument("--quantization-bits", type=int, default=8, choices=[4, 8], help="Quantization bits (4 or 8)")
    parser.add_argument("--num-runs", type=int, default=3, help="Number of runs (prompts) to benchmark")
    parser.add_argument("--token-bin-size", type=int, default=50, help="Tokens per bin for decode power analysis")

    # chunking controls
    parser.add_argument(
        "--process-all-chunks",
        action="store_true",
        default=False,
        help="If doc exceeds context, summarize ALL chunks (longer run). Default: False",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="Optional limit on chunks processed when chunking is used.",
    )
    parser.add_argument(
        "--overlap-tokens",
        type=int,
        default=100,
        help="Chunk overlap tokens. Default: 100",
    )
    parser.add_argument(
        "--reserve-tokens",
        type=int,
        default=500,
        help="Reserve tokens for instructions+generation when deciding chunking. Default: 500",
    )

    parser.add_argument(
        "--force-no-flash-attn2",
        action="store_true",
        default=False,
        help="Force FlashAttention2 OFF even if config enables it.",
    )

    parser.add_argument("--output-dir", type=str, default=str(_REPO_ROOT / "results"), help="Base output directory")
    parser.add_argument("--log-file", type=str, default=None, help="Path to log file (optional)")
    parser.add_argument("--verbose", action="store_true", default=False, help="Enable verbose output")

    args = parser.parse_args()

    tracker = ProgressTracker(verbose=args.verbose)

    if args.log_file:
        setup_logging(log_file=args.log_file)
        tracker.print_status(f"Logging to: {args.log_file}", "info")

    if not args.use_sample and not args.document:
        raise SystemExit("ERROR: Provide --document PATH or pass --use-sample.")

    # Check CUDA
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")
        tracker.print_status("CUDA available", "success")
    except Exception as e:
        ErrorHandler.handle_cuda_error(e, tracker)
        return

    # Load config
    try:
        config = load_config(args.config)
        tracker.print_status("Model config loaded", "success")
    except Exception as e:
        tracker.print_status(f"Failed to load config: {e}", "error")
        return

    # Create output dir
    output_dir = create_output_dir(args.output_dir)

    # Save run configuration
    run_config = {
        "mode": "document_processing_power_analysis",
        "timestamp": datetime.now().isoformat(),
        "gpu": torch.cuda.get_device_name(args.gpu_id),
        "cuda_version": torch.version.cuda,
        "pytorch_version": torch.__version__,
        "arguments": vars(args),
    }
    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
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
            use_quantization=args.use_quantization,
            quantization_bits=args.quantization_bits,
            num_runs=args.num_runs,
            token_bin_size=args.token_bin_size,
            process_all_chunks=args.process_all_chunks,
            max_chunks=args.max_chunks,
            overlap_tokens=args.overlap_tokens,
            reserve_tokens=args.reserve_tokens,
            force_no_flash_attn2=args.force_no_flash_attn2,
        )
    except KeyError as e:
        ErrorHandler.handle_model_error(e, args.model, tracker)
    except Exception as e:
        tracker.print_status(f"Test failed: {e}", "error")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 80)
    print("DOCUMENT PROCESSING TEST COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()
