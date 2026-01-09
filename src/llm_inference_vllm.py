"""
vLLM-based Batch Inference for LLM GPU Power Testing
Provides high-performance batch inference with detailed power tracking
"""

import asyncio
import time
import threading
import inspect
import uuid
from dataclasses import dataclass
from typing import List, Dict, Optional, Any, Tuple
import torch
from pathlib import Path

try:
    from vllm import LLM, SamplingParams
    from vllm.outputs import RequestOutput
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False
    print("WARNING: vLLM not installed. Install with: pip install vllm")

from gpu_monitor import GPUMonitor
from progress_utils import ProgressTracker


@dataclass
class BatchInferenceResult:
    """Results from batch inference"""
    batch_size: int
    prompts: List[str]
    generated_texts: List[str]
    prompt_tokens: List[int]
    generated_tokens: List[int]

    # Timing metrics
    batch_prefill_time: float  # Total time to prefill entire batch
    batch_decode_time: float   # Total time to decode all sequences
    total_time: float

    # Per-sequence metrics
    per_sequence_decode_times: List[float]
    tokens_per_second_batch: float  # Overall throughput

    # Memory metrics
    peak_memory_mb: float
    prefill_memory_mb: float
    decode_memory_mb: float

    # GPU metrics
    prefill_power_avg: Optional[float] = None
    decode_power_avg: Optional[float] = None


class VLLMBatchInferenceTester:
    """
    vLLM-based batch inference with power monitoring

    Provides efficient batch processing with clear prefill/decode separation
    for accurate GPU power profiling.

    NOTE (Option B):
    We switch from "prefill" -> "decoding" at TTFT (time-to-first-token),
    by streaming intermediate outputs (or stepping the engine), rather than
    switching phases after generate() returns.
    """

    def __init__(self, gpu_monitor: Optional[GPUMonitor] = None):
        """
        Initialize vLLM batch tester

        Args:
            gpu_monitor: Optional GPU monitor for power tracking
        """
        if not VLLM_AVAILABLE:
            raise ImportError(
                "vLLM is not installed. Install with: pip install vllm\n"
                "For CUDA 12.1: pip install vllm\n"
                "For CUDA 11.8: pip install vllm --extra-index-url https://download.pytorch.org/whl/cu118"
            )

        self.gpu_monitor = gpu_monitor
        self.model: Optional[LLM] = None
        self.model_name: Optional[str] = None
        self.tracker = ProgressTracker(verbose=True)

    def load_model(
        self,
        model_name: str,
        tensor_parallel_size: int = 1,
        max_model_len: Optional[int] = None,
        gpu_memory_utilization: float = 0.9,
        quantization: Optional[str] = None,
        dtype: str = "auto",
        trust_remote_code: bool = False
    ):
        """
        Load model with vLLM

        Args:
            model_name: HuggingFace model name
            tensor_parallel_size: Number of GPUs for tensor parallelism
            max_model_len: Maximum sequence length
            gpu_memory_utilization: Fraction of GPU memory to use (0.0-1.0)
            quantization: Quantization method ("awq", "gptq", None)
            dtype: Data type ("auto", "float16", "bfloat16")
            trust_remote_code: Trust remote code from HuggingFace
        """
        self.tracker.print_status(f"Loading model with vLLM: {model_name}", "info")

        if self.gpu_monitor:
            self.gpu_monitor.set_phase("model_loading")

        load_start = time.time()

        # vLLM configuration
        self.model = LLM(
            model=model_name,
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            quantization=quantization,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            enforce_eager=False,  # Use CUDA graphs for better performance
        )

        load_time = time.time() - load_start
        self.model_name = model_name

        self.tracker.print_status(
            f"Model loaded in {load_time:.2f}s with vLLM",
            "success"
        )

        if self.gpu_monitor:
            self.gpu_monitor.set_phase("idle")

        return load_time

    def batch_inference(
        self,
        prompts: List[str],
        max_tokens: int = 100,
        temperature: float = 0.0,  # 0.0 = greedy (best for power consistency)
        top_p: float = 1.0,
        top_k: int = -1,
        use_beam_search: bool = False,
        track_power: bool = True
    ) -> BatchInferenceResult:
        """
        Run batch inference on multiple prompts

        Args:
            prompts: List of input prompts
            max_tokens: Maximum tokens to generate per sequence
            temperature: Sampling temperature (0.0 = greedy)
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            use_beam_search: Use beam search instead of sampling
            track_power: Track power consumption during inference

        Returns:
            BatchInferenceResult with detailed metrics
        """
        if not self.model:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        batch_size = len(prompts)
        self.tracker.print_status(
            f"Running batch inference: {batch_size} prompts, {max_tokens} tokens each",
            "info"
        )

        # Configure sampling parameters
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            # use_beam_search=use_beam_search,  # leave commented as in your original
            ignore_eos=False,
        )

        # Memory before inference
        torch.cuda.reset_peak_memory_stats()
        memory_before = torch.cuda.memory_allocated() / 1024**2

        # -------------------------
        # Option B: TTFT phase flip
        # -------------------------
        if self.gpu_monitor:
            self.gpu_monitor.set_phase("prefill")

        total_start = time.time()
        prefill_start = total_start

        self.tracker.start_task(
            f"Batch processing {batch_size} prompts",
            total=None,
            unit="prompts"
        )

        # Helpers to make this robust across vLLM versions
        def _get_request_id(o: Any) -> str:
            rid = getattr(o, "request_id", None)
            if rid is not None:
                return str(rid)
            # fallback
            prompt_text = getattr(o, "prompt", None)
            if prompt_text is not None:
                return f"prompt::{prompt_text}"
            return f"synthetic_{id(o)}"

        def _has_any_generated_token(o: Any) -> bool:
            outs = getattr(o, "outputs", None) or []
            if not outs:
                return False
            first = outs[0]
            tok_ids = getattr(first, "token_ids", None)
            if tok_ids is not None:
                return len(tok_ids) > 0
            txt = getattr(first, "text", "")
            return bool(txt)

        def _is_finished(o: Any) -> bool:
            return bool(getattr(o, "finished", False))

        # Detect whether generate(stream=True) is supported
        supports_stream = False
        try:
            sig = inspect.signature(self.model.generate)
            supports_stream = "stream" in sig.parameters
        except Exception:
            supports_stream = False

        ttft_ts: Optional[float] = None
        finish_ts_by_id: Dict[str, float] = {}
        outputs_by_id: Dict[str, Any] = {}
        final_outputs: List[Any] = []

        if supports_stream:
            # Streaming path: flip to decoding when we first observe a generated token.
            last_full_batch: Optional[List[Any]] = None

            stream_iter = self.model.generate(
                prompts,
                sampling_params,
                use_tqdm=False,
                stream=True,
            )

            for chunk in stream_iter:
                now = time.time()
                chunk_list = chunk if isinstance(chunk, list) else [chunk]

                # Some vLLM versions yield a full list each step
                if isinstance(chunk, list) and len(chunk_list) == batch_size:
                    last_full_batch = chunk_list

                # TTFT: first time any request has any generated token
                if ttft_ts is None and any(_has_any_generated_token(o) for o in chunk_list):
                    ttft_ts = now
                    if self.gpu_monitor:
                        self.gpu_monitor.set_phase("decoding")

                for o in chunk_list:
                    rid = _get_request_id(o)
                    outputs_by_id[rid] = o
                    if _is_finished(o):
                        finish_ts_by_id.setdefault(rid, now)

                # If we can detect completion, exit early
                if len(finish_ts_by_id) >= batch_size:
                    break

            total_end = time.time()
            final_outputs = last_full_batch if last_full_batch is not None else list(outputs_by_id.values())

        else:
            # Manual stepping fallback (older vLLM):
            # Use the underlying engine to detect first token emission.
            engine = getattr(self.model, "llm_engine", None)
            if engine is None:
                raise RuntimeError(
                    "Option B requires either vLLM streaming (LLM.generate(stream=True)) "
                    "or an exposed llm_engine for manual stepping. "
                    "Your current vLLM build exposes neither. Please upgrade vLLM."
                )

            request_ids = [uuid.uuid4().hex for _ in prompts]

            # add_request API varies slightly across vLLM versions; attempt minimal signature first.
            for rid, prompt in zip(request_ids, prompts):
                try:
                    engine.add_request(rid, prompt, sampling_params)
                except TypeError:
                    # Some versions require keyword args
                    engine.add_request(request_id=rid, prompt=prompt, sampling_params=sampling_params)

            # Step until complete
            while engine.has_unfinished_requests():
                step_outputs = engine.step()
                now = time.time()

                if ttft_ts is None and any(_has_any_generated_token(o) for o in step_outputs):
                    ttft_ts = now
                    if self.gpu_monitor:
                        self.gpu_monitor.set_phase("decoding")

                for o in step_outputs:
                    rid = _get_request_id(o)
                    outputs_by_id[rid] = o
                    if _is_finished(o):
                        finish_ts_by_id.setdefault(rid, now)

            total_end = time.time()
            # Preserve prompt order as best as we can
            final_outputs = [outputs_by_id[rid] for rid in request_ids if rid in outputs_by_id]

        # If TTFT never observed (e.g. immediate EOS), treat TTFT as end.
        if ttft_ts is None:
            ttft_ts = total_end
            if self.gpu_monitor:
                self.gpu_monitor.set_phase("decoding")

        decode_start = ttft_ts
        decode_end = total_end

        batch_prefill_time = ttft_ts - prefill_start
        batch_decode_time = decode_end - decode_start
        total_time = decode_end - total_start

        self.tracker.finish_task()

        # Set back to idle
        if self.gpu_monitor:
            self.gpu_monitor.set_phase("idle")

        # Memory metrics
        peak_memory = torch.cuda.max_memory_allocated() / 1024**2
        memory_after = torch.cuda.memory_allocated() / 1024**2

        outputs = final_outputs

        # Extract results
        generated_texts: List[str] = []
        prompt_tokens: List[int] = []
        generated_tokens: List[int] = []

        for output in outputs:
            pt_ids = getattr(output, "prompt_token_ids", None)
            prompt_tokens.append(len(pt_ids) if pt_ids is not None else 0)

            outs = getattr(output, "outputs", None) or []
            if outs:
                generated_texts.append(getattr(outs[0], "text", ""))
                tok_ids = getattr(outs[0], "token_ids", None)
                generated_tokens.append(len(tok_ids) if tok_ids is not None else 0)
            else:
                generated_texts.append("")
                generated_tokens.append(0)

        # Calculate throughput (decode only, now correctly measured)
        total_generated_tokens = sum(generated_tokens)
        tokens_per_second_batch = total_generated_tokens / batch_decode_time if batch_decode_time > 0 else 0

        # Per-sequence decode times (best-effort using finish timestamps; fallback to batch decode)
        per_sequence_decode_times: List[float] = []
        for output in outputs:
            rid = _get_request_id(output)
            ft = finish_ts_by_id.get(rid)
            if ft is None:
                per_sequence_decode_times.append(batch_decode_time)
            else:
                per_sequence_decode_times.append(max(0.0, ft - decode_start))

        self.tracker.print_status(
            f"Batch inference completed: {tokens_per_second_batch:.1f} tok/s",
            "success"
        )

        # Get power statistics from GPU monitor
        prefill_power_avg = None
        decode_power_avg = None

        if self.gpu_monitor and track_power:
            stats = self.gpu_monitor.get_phase_statistics()
            if 'prefill' in stats:
                prefill_power_avg = stats['prefill']['power']['mean']
            if 'decoding' in stats:
                decode_power_avg = stats['decoding']['power']['mean']

        result = BatchInferenceResult(
            batch_size=batch_size,
            prompts=prompts,
            generated_texts=generated_texts,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            batch_prefill_time=batch_prefill_time,
            batch_decode_time=batch_decode_time,
            total_time=total_time,
            per_sequence_decode_times=per_sequence_decode_times,
            tokens_per_second_batch=tokens_per_second_batch,
            peak_memory_mb=peak_memory,
            prefill_memory_mb=memory_before,
            decode_memory_mb=memory_after,
            prefill_power_avg=prefill_power_avg,
            decode_power_avg=decode_power_avg
        )

        return result

    def benchmark_batch_sizes(
        self,
        prompts: List[str],
        batch_sizes: List[int],
        max_tokens: int = 100,
        temperature: float = 0.0
    ) -> Dict[int, BatchInferenceResult]:
        """
        Benchmark different batch sizes

        Args:
            prompts: Pool of prompts to sample from
            batch_sizes: List of batch sizes to test
            max_tokens: Maximum tokens per sequence
            temperature: Sampling temperature

        Returns:
            Dictionary mapping batch_size -> BatchInferenceResult
        """
        results = {}

        for batch_size in batch_sizes:
            self.tracker.print_status(
                f"Testing batch size: {batch_size}",
                "info"
            )

            # Sample prompts for this batch size
            batch_prompts = prompts[:batch_size]

            # Run inference
            result = self.batch_inference(
                prompts=batch_prompts,
                max_tokens=max_tokens,
                temperature=temperature
            )

            results[batch_size] = result

            # Print summary
            print(f"\nBatch size {batch_size}:")
            print(f"  Prefill time: {result.batch_prefill_time:.3f}s")
            print(f"  Decode time:  {result.batch_decode_time:.3f}s")
            print(f"  Throughput:   {result.tokens_per_second_batch:.1f} tok/s")
            if result.prefill_power_avg:
                print(f"  Prefill power: {result.prefill_power_avg:.1f}W")
            if result.decode_power_avg:
                print(f"  Decode power:  {result.decode_power_avg:.1f}W")

        return results

    def cleanup(self):
        """Clean up resources"""
        if self.model is not None:
            del self.model
            self.model = None
            torch.cuda.empty_cache()
            self.tracker.print_status("vLLM model cleaned up", "success")


def compare_batch_vs_sequential(
    model_name: str,
    prompts: List[str],
    max_tokens: int = 100,
    gpu_monitor: Optional[GPUMonitor] = None
):
    """
    Compare batch inference vs sequential inference

    This demonstrates the power efficiency benefits of batching:
    - Batch: Single long prefill, parallel decoding
    - Sequential: Multiple short prefills, sequential decoding
    """
    tracker = ProgressTracker(verbose=True)

    print("\n" + "="*80)
    print("BATCH vs SEQUENTIAL COMPARISON")
    print("="*80)

    # Test batch inference
    tracker.print_status("Testing BATCH inference with vLLM", "info")
    vllm_tester = VLLMBatchInferenceTester(gpu_monitor=gpu_monitor)
    vllm_tester.load_model(model_name)

    batch_result = vllm_tester.batch_inference(
        prompts=prompts,
        max_tokens=max_tokens,
        temperature=0.0
    )

    print(f"\nBATCH INFERENCE ({len(prompts)} prompts):")
    print(f"  Batch prefill: {batch_result.batch_prefill_time:.3f}s")
    print(f"  Batch decode:  {batch_result.batch_decode_time:.3f}s")
    print(f"  Total time:    {batch_result.total_time:.3f}s")
    print(f"  Throughput:    {batch_result.tokens_per_second_batch:.1f} tok/s")

    vllm_tester.cleanup()

    # For comparison, sequential would process one at a time
    # (We don't actually run this as it would take much longer)
    estimated_sequential_time = batch_result.total_time * len(prompts)

    print(f"\nESTIMATED SEQUENTIAL INFERENCE:")
    print(f"  Total time:    ~{estimated_sequential_time:.3f}s")
    print(f"  Speedup:       ~{estimated_sequential_time / batch_result.total_time:.2f}x")

    print("\n" + "="*80)


if __name__ == "__main__":
    """Example usage"""

    # Check vLLM availability
    if not VLLM_AVAILABLE:
        print("vLLM not available. Install with: pip install vllm")
        exit(1)

    # Example prompts
    prompts = [
        "Explain the concept of machine learning in simple terms.",
        "What are the main differences between supervised and unsupervised learning?",
        "Describe how neural networks work.",
        "What is the attention mechanism in transformers?",
    ]

    # Initialize GPU monitor
    gpu_monitor = GPUMonitor(gpu_id=0, sample_interval=0.05)
    gpu_monitor.start_monitoring()

    try:
        # Create tester
        tester = VLLMBatchInferenceTester(gpu_monitor=gpu_monitor)

        # Load model (use a small model for testing)
        tester.load_model(
            model_name="microsoft/phi-2",
            max_model_len=2048,
            gpu_memory_utilization=0.9
        )

        # Run batch inference
        result = tester.batch_inference(
            prompts=prompts,
            max_tokens=50,
            temperature=0.0  # Greedy for consistency
        )

        # Print results
        print("\n" + "="*80)
        print("BATCH INFERENCE RESULTS")
        print("="*80)
        print(f"Batch size: {result.batch_size}")
        print(f"Batch prefill time: {result.batch_prefill_time:.3f}s")
        print(f"Batch decode time:  {result.batch_decode_time:.3f}s")
        print(f"Total time:         {result.total_time:.3f}s")
        print(f"Throughput:         {result.tokens_per_second_batch:.1f} tok/s")
        print(f"Peak memory:        {result.peak_memory_mb:.1f} MB")

        if result.prefill_power_avg:
            print(f"\nPower consumption:")
            print(f"  Prefill: {result.prefill_power_avg:.1f}W")
            print(f"  Decode:  {result.decode_power_avg:.1f}W")

        # Print generated texts
        print("\nGenerated texts:")
        for i, (prompt, text) in enumerate(zip(result.prompts, result.generated_texts)):
            print(f"\n[{i+1}] Prompt: {prompt[:50]}...")
            print(f"    Output: {text[:100]}...")

        # Cleanup
        tester.cleanup()

    finally:
        gpu_monitor.stop_monitoring()

        # Print GPU summary
        print("\n" + "="*80)
        print("GPU MONITORING SUMMARY")
        print("="*80)
        gpu_monitor.print_summary()
