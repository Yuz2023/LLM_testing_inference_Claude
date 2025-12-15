"""
LLM Inference with Phase Tracking
Performs inference with detailed tracking of different execution phases
"""

import time
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    GenerationConfig
)
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
import json
import gc


@dataclass
class InferenceResult:
    """Results from a single inference run"""
    model_name: str
    model_size: str
    prompt: str
    prompt_length_chars: int
    prompt_length_tokens: int
    generated_text: str
    generated_length_tokens: int

    # Timing for each phase
    model_load_time: float
    tokenization_time: float
    prefill_time: float
    generation_time: float
    total_time: float

    # Generation metrics
    tokens_per_second: float
    time_to_first_token: float

    # Memory metrics
    peak_memory_mb: float

    # Configuration
    use_quantization: bool
    quantization_bits: Optional[int]
    device: str


class LLMInferenceTester:
    """
    Tests LLM inference with detailed phase tracking
    """

    def __init__(self, gpu_monitor=None, device: str = "cuda"):
        """
        Initialize LLM Inference Tester

        Args:
            gpu_monitor: Optional GPUMonitor instance for tracking power
            device: Device to run inference on
        """
        self.gpu_monitor = gpu_monitor
        self.device = device
        self.model = None
        self.tokenizer = None
        self.current_model_name = None

    def load_model(
        self,
        model_name: str,
        use_quantization: bool = False,
        quantization_bits: int = 8,
        use_flash_attention: bool = False
    ) -> float:
        """
        Load model and tokenizer

        Args:
            model_name: HuggingFace model name
            use_quantization: Whether to use quantization
            quantization_bits: Quantization bits (4 or 8)
            use_flash_attention: Whether to use flash attention 2

        Returns:
            Time taken to load model
        """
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

        # Configure quantization if requested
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

        # Ensure tokenizer has pad token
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

    def run_inference(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True
    ) -> Tuple[str, Dict[str, float]]:
        """
        Run inference with detailed phase timing

        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            do_sample: Whether to use sampling

        Returns:
            Tuple of (generated_text, timing_dict)
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        timings = {}

        # Phase 1: Tokenization
        if self.gpu_monitor:
            self.gpu_monitor.set_phase("tokenization")

        start_time = time.time()
        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        prompt_length = inputs['input_ids'].shape[1]
        timings['tokenization'] = time.time() - start_time

        # Phase 2: Prefill (first forward pass)
        if self.gpu_monitor:
            self.gpu_monitor.set_phase("prefill")

        torch.cuda.synchronize()
        start_time = time.time()

        # Get first token (this includes the prefill phase)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=1,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                return_dict_in_generate=True,
                output_scores=True
            )

        torch.cuda.synchronize()
        timings['prefill'] = time.time() - start_time
        timings['time_to_first_token'] = timings['prefill']

        # Phase 3: Token Generation (autoregressive decoding)
        if self.gpu_monitor:
            self.gpu_monitor.set_phase("generation")

        generation_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id
        )

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start_time = time.time()

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                generation_config=generation_config
            )

        torch.cuda.synchronize()
        timings['generation'] = time.time() - start_time

        # Get peak memory
        peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)  # Convert to MB

        # Decode output
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        generated_length = outputs[0].shape[0] - prompt_length

        # Calculate tokens per second
        if timings['generation'] > 0:
            timings['tokens_per_second'] = generated_length / timings['generation']
        else:
            timings['tokens_per_second'] = 0

        if self.gpu_monitor:
            self.gpu_monitor.set_phase("idle")

        return generated_text, {
            'prompt_length': prompt_length,
            'generated_length': generated_length,
            'peak_memory_mb': peak_memory,
            **timings
        }

    def benchmark(
        self,
        model_config: Dict,
        prompts: List[str],
        max_new_tokens: int = 100,
        use_quantization: bool = False,
        quantization_bits: int = 8,
        warmup_runs: int = 1
    ) -> List[InferenceResult]:
        """
        Run benchmark on multiple prompts

        Args:
            model_config: Model configuration dict
            prompts: List of prompts to test
            max_new_tokens: Maximum tokens to generate
            use_quantization: Whether to use quantization
            quantization_bits: Quantization bits
            warmup_runs: Number of warmup runs

        Returns:
            List of InferenceResult objects
        """
        results = []

        # Load model
        model_load_time = self.load_model(
            model_config['model_name'],
            use_quantization=use_quantization,
            quantization_bits=quantization_bits,
            use_flash_attention=model_config.get('use_flash_attention', False)
        )

        # Warmup runs
        if warmup_runs > 0:
            print(f"\nRunning {warmup_runs} warmup iteration(s)...")
            for i in range(warmup_runs):
                _, _ = self.run_inference(prompts[0], max_new_tokens=50)
                if self.gpu_monitor:
                    self.gpu_monitor.clear_metrics()

        # Benchmark runs
        print(f"\nRunning benchmark on {len(prompts)} prompt(s)...")
        for i, prompt in enumerate(prompts):
            print(f"\n  Prompt {i+1}/{len(prompts)}: {prompt[:100]}...")

            generated_text, metrics = self.run_inference(
                prompt,
                max_new_tokens=max_new_tokens
            )

            total_time = (
                model_load_time +
                metrics['tokenization'] +
                metrics['prefill'] +
                metrics['generation']
            )

            result = InferenceResult(
                model_name=model_config['model_name'],
                model_size=model_config['size'],
                prompt=prompt,
                prompt_length_chars=len(prompt),
                prompt_length_tokens=metrics['prompt_length'],
                generated_text=generated_text,
                generated_length_tokens=metrics['generated_length'],
                model_load_time=model_load_time,
                tokenization_time=metrics['tokenization'],
                prefill_time=metrics['prefill'],
                generation_time=metrics['generation'],
                total_time=total_time,
                tokens_per_second=metrics['tokens_per_second'],
                time_to_first_token=metrics['time_to_first_token'],
                peak_memory_mb=metrics['peak_memory_mb'],
                use_quantization=use_quantization,
                quantization_bits=quantization_bits if use_quantization else None,
                device=self.device
            )

            results.append(result)

            print(f"    Tokens generated: {metrics['generated_length']}")
            print(f"    Tokens/sec: {metrics['tokens_per_second']:.2f}")
            print(f"    Time to first token: {metrics['time_to_first_token']:.3f}s")
            print(f"    Total generation time: {metrics['generation']:.3f}s")

            # Only load model once, set load time to 0 for subsequent runs
            model_load_time = 0.0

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


def save_results(results: List[InferenceResult], filepath: str):
    """Save inference results to JSON"""
    results_dict = [asdict(r) for r in results]
    with open(filepath, 'w') as f:
        json.dump(results_dict, f, indent=2)
    print(f"\nResults saved to {filepath}")


if __name__ == "__main__":
    # Test inference
    tester = LLMInferenceTester()

    model_config = {
        'model_name': 'microsoft/phi-2',
        'size': '2.7B',
        'use_flash_attention': False
    }

    prompts = [
        "Explain the concept of machine learning in simple terms.",
        "Write a Python function to calculate Fibonacci numbers."
    ]

    results = tester.benchmark(
        model_config=model_config,
        prompts=prompts,
        max_new_tokens=100,
        warmup_runs=1
    )

    save_results(results, "test_inference_results.json")
    tester.cleanup()
