"""
Enhanced LLM Inference with Detailed Prefill-Decoding Analysis
Provides granular tracking of power consumption differences between prefill and decoding stages
"""

import time
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    GenerationConfig,
    StoppingCriteria,
    StoppingCriteriaList
)
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass, asdict
import json
import gc


@dataclass
class DetailedInferenceResult:
    """Results from inference with detailed prefill-decoding breakdown"""
    model_name: str
    model_size: str
    prompt: str
    prompt_length_tokens: int
    generated_text: str
    generated_length_tokens: int

    # Detailed timing
    tokenization_time: float
    prefill_time: float  # Processing input prompt
    decode_time: float   # Autoregressive generation
    total_time: float

    # Per-token decode metrics
    tokens_per_second_decode: float
    time_per_token_decode: float
    time_to_first_token: float

    # Memory
    peak_memory_mb: float
    prefill_memory_mb: float
    decode_memory_mb: float

    # Configuration
    use_quantization: bool
    quantization_bits: Optional[int]
    device: str


class TokenGenerationCallback(StoppingCriteria):
    """Callback to track per-token generation timing"""

    def __init__(self, callback_fn: Callable[[int], None]):
        self.callback_fn = callback_fn
        self.token_count = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        self.token_count += 1
        if self.callback_fn:
            self.callback_fn(self.token_count)
        return False  # Never stop based on this criteria


class EnhancedLLMInferenceTester:
    """
    Enhanced LLM Inference Tester with detailed prefill-decoding separation
    """

    def __init__(self, gpu_monitor=None, device: str = "cuda"):
        self.gpu_monitor = gpu_monitor
        self.device = device
        self.model = None
        self.tokenizer = None
        self.current_model_name = None
        self.token_timestamps = []

    def load_model(
        self,
        model_name: str,
        use_quantization: bool = False,
        quantization_bits: int = 8,
        use_flash_attention: bool = False
    ) -> float:
        """Load model and tokenizer"""
        if self.gpu_monitor:
            self.gpu_monitor.set_phase("model_loading")

        print(f"\nLoading model: {model_name}")
        print(f"  Quantization: {use_quantization} ({quantization_bits}-bit)" if use_quantization else "  Quantization: No")
        print(f"  Flash Attention 2: {use_flash_attention}")

        # Clear previous model
        if self.model is not None:
            del self.model
            del self.tokenizer
            gc.collect()
            torch.cuda.empty_cache()

        start_time = time.time()

        # Configure quantization
        quantization_config = None
        if use_quantization:
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=quantization_bits == 8,
                load_in_4bit=quantization_bits == 4,
                bnb_4bit_compute_dtype=torch.float16 if quantization_bits == 4 else None,
                bnb_4bit_use_double_quant=True if quantization_bits == 4 else None,
                bnb_4bit_quant_type="nf4" if quantization_bits == 4 else None,
            )

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            padding_side='left'
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model
        model_kwargs = {
            "trust_remote_code": True,
            "device_map": "auto",
            "torch_dtype": torch.float16,
        }

        if use_quantization:
            model_kwargs["quantization_config"] = quantization_config

        if use_flash_attention:
            model_kwargs["attn_implementation"] = "flash_attention_2"

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **model_kwargs
        )

        self.model.eval()
        self.current_model_name = model_name

        load_time = time.time() - start_time
        print(f"  Model loaded in {load_time:.2f}s")

        if self.gpu_monitor:
            self.gpu_monitor.set_phase("idle")

        return load_time

    def run_inference_detailed(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True,
        track_per_token: bool = True
    ) -> Tuple[str, Dict[str, float]]:
        """
        Run inference with DETAILED prefill-decoding separation

        This method clearly separates:
        1. Prefill: Forward pass through the entire prompt (parallel processing)
        2. Decoding: Autoregressive token-by-token generation (sequential processing)

        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            do_sample: Whether to use sampling
            track_per_token: Whether to track timing for each generated token

        Returns:
            Tuple of (generated_text, metrics_dict)
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        timings = {}
        self.token_timestamps = []

        # Phase 1: Tokenization
        if self.gpu_monitor:
            self.gpu_monitor.set_phase("tokenization")

        start_time = time.time()
        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        prompt_length = inputs['input_ids'].shape[1]
        timings['tokenization'] = time.time() - start_time

        # Phase 2: PREFILL - Process entire prompt in one forward pass
        if self.gpu_monitor:
            self.gpu_monitor.set_phase("prefill")

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        prefill_start = time.time()

        with torch.no_grad():
            # Get the KV cache from processing the prompt
            outputs = self.model(
                input_ids=inputs['input_ids'],
                attention_mask=inputs.get('attention_mask', None),
                use_cache=True,
                return_dict=True
            )
            past_key_values = outputs.past_key_values

        torch.cuda.synchronize()
        timings['prefill'] = time.time() - prefill_start
        timings['time_to_first_token'] = timings['prefill']

        prefill_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)

        print(f"    Prefill completed: {timings['prefill']:.3f}s (processing {prompt_length} tokens)")

        # Phase 3: DECODING - Autoregressive token generation
        if self.gpu_monitor:
            self.gpu_monitor.set_phase("decoding")

        # Setup token tracking callback
        def token_callback(token_num):
            if track_per_token:
                self.token_timestamps.append({
                    'token': token_num,
                    'timestamp': time.time(),
                    'phase': 'decoding'
                })

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        decode_start = time.time()

        # Generate tokens using the KV cache from prefill
        generation_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            use_cache=True
        )

        # Track token generation
        callback = TokenGenerationCallback(token_callback)
        stopping_criteria = StoppingCriteriaList([callback])

        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs.get('attention_mask', None),
                generation_config=generation_config,
                stopping_criteria=stopping_criteria,
                past_key_values=None  # Let it build cache naturally
            )

        torch.cuda.synchronize()
        timings['decode'] = time.time() - decode_start

        decode_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)

        # Calculate decode metrics
        generated_length = output_ids[0].shape[0] - prompt_length

        if timings['decode'] > 0:
            timings['tokens_per_second_decode'] = generated_length / timings['decode']
            timings['time_per_token_decode'] = timings['decode'] / generated_length
        else:
            timings['tokens_per_second_decode'] = 0
            timings['time_per_token_decode'] = 0

        print(f"    Decoding completed: {timings['decode']:.3f}s ({generated_length} tokens)")
        print(f"    Decode throughput: {timings['tokens_per_second_decode']:.2f} tokens/sec")

        # Decode output text
        generated_text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)

        # Get total memory
        peak_memory = max(prefill_memory, decode_memory)

        if self.gpu_monitor:
            self.gpu_monitor.set_phase("idle")

        return generated_text, {
            'prompt_length': prompt_length,
            'generated_length': generated_length,
            'peak_memory_mb': peak_memory,
            'prefill_memory_mb': prefill_memory,
            'decode_memory_mb': decode_memory,
            'token_timestamps': self.token_timestamps,
            **timings
        }

    def benchmark_detailed(
        self,
        model_config: Dict,
        prompts: List[str],
        max_new_tokens: int = 100,
        use_quantization: bool = False,
        quantization_bits: int = 8,
        warmup_runs: int = 1,
        track_per_token: bool = True
    ) -> List[DetailedInferenceResult]:
        """
        Run detailed benchmark with prefill-decoding separation
        """
        results = []

        # Load model
        model_load_time = self.load_model(
            model_config['model_name'],
            use_quantization=use_quantization,
            quantization_bits=quantization_bits,
            use_flash_attention=model_config.get('use_flash_attention', False)
        )

        # Warmup
        if warmup_runs > 0:
            print(f"\nRunning {warmup_runs} warmup iteration(s)...")
            for i in range(warmup_runs):
                _, _ = self.run_inference_detailed(
                    prompts[0],
                    max_new_tokens=50,
                    track_per_token=False
                )
                if self.gpu_monitor:
                    self.gpu_monitor.clear_metrics()

        # Benchmark
        print(f"\nRunning detailed benchmark on {len(prompts)} prompt(s)...")
        for i, prompt in enumerate(prompts):
            print(f"\n  Prompt {i+1}/{len(prompts)}: {prompt[:80]}...")

            generated_text, metrics = self.run_inference_detailed(
                prompt,
                max_new_tokens=max_new_tokens,
                track_per_token=track_per_token
            )

            total_time = (
                metrics['tokenization'] +
                metrics['prefill'] +
                metrics['decode']
            )

            result = DetailedInferenceResult(
                model_name=model_config['model_name'],
                model_size=model_config['size'],
                prompt=prompt,
                prompt_length_tokens=metrics['prompt_length'],
                generated_text=generated_text,
                generated_length_tokens=metrics['generated_length'],
                tokenization_time=metrics['tokenization'],
                prefill_time=metrics['prefill'],
                decode_time=metrics['decode'],
                total_time=total_time,
                tokens_per_second_decode=metrics['tokens_per_second_decode'],
                time_per_token_decode=metrics['time_per_token_decode'],
                time_to_first_token=metrics['time_to_first_token'],
                peak_memory_mb=metrics['peak_memory_mb'],
                prefill_memory_mb=metrics['prefill_memory_mb'],
                decode_memory_mb=metrics['decode_memory_mb'],
                use_quantization=use_quantization,
                quantization_bits=quantization_bits if use_quantization else None,
                device=self.device
            )

            results.append(result)

            print(f"    Prefill: {metrics['prefill']:.3f}s | Decode: {metrics['decode']:.3f}s")
            print(f"    Ratio (Decode/Prefill): {metrics['decode']/metrics['prefill']:.2f}x")

        return results

    def cleanup(self):
        """Clean up model and free memory"""
        if self.model is not None:
            del self.model
            del self.tokenizer
            gc.collect()
            torch.cuda.empty_cache()
            self.model = None
            self.tokenizer = None
            self.current_model_name = None


def save_detailed_results(results: List[DetailedInferenceResult], filepath: str):
    """Save detailed inference results to JSON"""
    results_dict = [asdict(r) for r in results]
    with open(filepath, 'w') as f:
        json.dump(results_dict, f, indent=2)
    print(f"\nDetailed results saved to {filepath}")
