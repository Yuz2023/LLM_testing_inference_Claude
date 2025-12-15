## RTX 5090 Performance Expectations and Power Analysis Best Practices

### Expected Throughput on RTX 5090

The RTX 5090 is a high-end consumer GPU with exceptional performance for LLM inference. Here are typical throughput expectations:

#### Prefill Phase (Parallel Processing)
| Model Size | FP16 | 8-bit | 4-bit | Notes |
|------------|------|-------|-------|-------|
| 1-3B params | 15,000-25,000 tok/s | 20,000-30,000 tok/s | 25,000-40,000 tok/s | Memory-bandwidth limited |
| 7B params | 8,000-15,000 tok/s | 12,000-20,000 tok/s | 15,000-25,000 tok/s | Balanced compute/memory |
| 13B params | 4,000-8,000 tok/s | 6,000-12,000 tok/s | 8,000-15,000 tok/s | More compute-bound |

**Key insight**: Prefill is **highly parallelized** - the GPU processes thousands of tokens per second.

#### Decoding Phase (Sequential Generation)
| Model Size | FP16 | 8-bit | 4-bit | Notes |
|------------|------|-------|-------|-------|
| 1-3B params | 100-150 tok/s | 120-180 tok/s | 150-220 tok/s | Memory-bandwidth bottleneck |
| 7B params | 50-80 tok/s | 60-100 tok/s | 80-130 tok/s | KV cache memory access |
| 13B params | 30-50 tok/s | 40-65 tok/s | 50-85 tok/s | Larger cache overhead |

**Key insight**: Decoding is **sequential** - each token depends on the previous one, limiting parallelism.

### The Time Resolution Problem

#### Token Generation Speed vs Power Sampling

For a **3B model at 100 tok/s** decoding:
- **Time per token**: 10ms
- **GPU power sampling** (NVML): 50-100ms minimum
- **Result**: Only 1 power sample per 5-10 tokens!

This creates a **temporal resolution mismatch**:
```
Tokens:  |T1|T2|T3|T4|T5|T6|T7|T8|T9|T10|T11|T12|...
         ├──────────────┤
Power:         P1           P2            P3
Time:    0ms    50ms       100ms        150ms
```

**Problem**: Individual token power consumption cannot be accurately measured.

**Solution**: **Token binning** - average power over groups of tokens.

### Token Binning Strategy

#### Recommended Bin Sizes

| Bin Size | Use Case | Pros | Cons |
|----------|----------|------|------|
| **10 tokens** | Detailed analysis | Good temporal resolution | May have sampling noise |
| **50 tokens** | Balanced (recommended) | Smooth curves, good accuracy | Some detail loss |
| **100 tokens** | High-level trends | Very smooth, robust | Low temporal resolution |

#### How It Works

1. **Generate tokens** with timestamps: `[(t0, 0ms), (t1, 10ms), (t2, 20ms), ...]`
2. **Sample GPU power** at intervals: `[(P0, 0ms), (P1, 50ms), (P2, 100ms), ...]`
3. **Bin tokens** into groups: `[t0-t9], [t10-t19], [t20-t29], ...`
4. **Align power** to each bin by time window
5. **Average power** over tokens in each bin

Result: **Power per N-token bin** with statistical validity.

### Practical Tips for Revealing Prefill-Decoding Differences

#### 1. Use Long Prompts (1-2k tokens)

**Why**: Stretches the prefill phase to create a clear power plateau.

- **Short prompt (50 tokens)**: Prefill takes 2-5ms, hard to capture
- **Long prompt (1000 tokens)**: Prefill takes 40-100ms, clear measurement

**Recommendation**: Use 1000-2000 token prompts for prefill analysis.

```bash
python main_optimized.py --model llama-3.2-3b --prompt-length 1000
```

#### 2. Use Greedy Decoding

**Why**: Eliminates randomness, makes GPU usage consistent and reproducible.

**Sampling decoding**:
- Random token selection varies GPU workload
- Top-k/top-p operations add overhead
- Temperature scaling affects computation
- Results are non-reproducible

**Greedy decoding**:
- Always selects highest probability token
- Minimal overhead
- GPU usage is smooth and predictable
- Results are reproducible

**Recommendation**: Always use greedy decoding for power analysis.

```bash
# Greedy (default)
python main_optimized.py --model llama-3.2-3b

# Sampling (not recommended for power analysis)
python main_optimized.py --model llama-3.2-3b --sampling-decode
```

#### 3. Use Appropriate Token Binning

**For RTX 5090 with typical models**:
- **Fast models (100+ tok/s)**: Use 50-100 token bins
- **Medium models (50-100 tok/s)**: Use 10-50 token bins
- **Slow models (<50 tok/s)**: Use 10 token bins

**Rule of thumb**: Aim for 3-5 power samples per token bin.

```bash
# Fine-grained (10 tokens/bin)
python main_optimized.py --model llama-3.2-3b --token-bin-size 10

# Balanced (50 tokens/bin, recommended)
python main_optimized.py --model llama-3.2-3b --token-bin-size 50

# Smooth (100 tokens/bin)
python main_optimized.py --model llama-3.2-3b --token-bin-size 100
```

#### 4. Proper Warmup

**Why**: First inference run has cold-start overhead that skews results.

- GPU needs to boost clocks
- Model needs to be loaded into cache
- CUDA kernels need JIT compilation
- Power management needs to stabilize

**Recommendation**: Always use warmup runs (framework does this by default).

The framework automatically runs 1 warmup iteration before actual measurements.

#### 5. Generate Enough Tokens

**Why**: Short generations don't fully characterize decoding phase.

**Minimum recommendations**:
- **Qualitative analysis**: 50-100 tokens
- **Quantitative analysis**: 200-500 tokens
- **Statistical rigor**: 500-1000 tokens

More tokens = better statistics for token-binned power analysis.

```bash
# Good for quick tests
python main_optimized.py --model llama-3.2-3b --generation-length 100

# Better for analysis (recommended)
python main_optimized.py --model llama-3.2-3b --generation-length 200

# Best for detailed statistics
python main_optimized.py --model llama-3.2-3b --generation-length 500
```

### Complete Optimized Test Example

```bash
cd src

# Optimized test for maximum accuracy
python main_optimized.py \
  --model llama-3.2-3b \
  --prompt-length 1500 \
  --generation-length 300 \
  --token-bin-size 50 \
  --sample-interval 0.05 \
  --num-runs 3

# This will:
# ✓ Use 1500-token prompt (long prefill plateau)
# ✓ Generate 300 tokens (good decode statistics)
# ✓ Bin power every 50 tokens (balanced resolution)
# ✓ Sample GPU at 50ms (high resolution)
# ✓ Use greedy decoding (consistent GPU usage)
# ✓ Run 3 times with warmup (robust statistics)
```

### Expected Power Profile on RTX 5090

#### Typical FP16 Inference (3B model)

**Prefill Phase**:
- Duration: 60-100ms (for 1000 tokens)
- Power: 350-400W (85-95% of TDP)
- GPU Utilization: 90-100%
- Throughput: 10,000-15,000 tok/s

**Decoding Phase**:
- Duration: 2-3 seconds (for 200 tokens)
- Power: 180-250W (40-60% of TDP)
- GPU Utilization: 30-50%
- Throughput: 70-100 tok/s

**Power Ratio**: 1.5-2.2x (prefill/decoding)

#### With 8-bit Quantization

**Prefill**: 280-350W (75-85% of TDP)
**Decoding**: 150-220W (35-50% of TDP)
**Power Ratio**: 1.6-2.0x

#### With 4-bit Quantization

**Prefill**: 250-320W (60-75% of TDP)
**Decoding**: 130-200W (30-45% of TDP)
**Power Ratio**: 1.6-2.0x

### Interpreting Results

#### Good Power Profile (Expected)
```
Prefill:  350W for 0.08s = 28J
Decoding: 200W for 2.0s = 400J
Ratio: 1.75x power, 25x duration, 14.3x energy
```

**Interpretation**:
- Prefill is compute-bound and efficient
- Decoding is memory-bound (expected)
- Total energy dominated by decode (correct)

#### Unexpected Power Profile
```
Prefill:  250W for 0.08s = 20J
Decoding: 230W for 2.0s = 460J
Ratio: 1.09x power, 25x duration, 23x energy
```

**Interpretation**:
- Prefill power too low (GPU not fully utilized)
- Possible causes: quantization, small model, memory bottleneck
- Decoding power normal
- Both phases may be memory-bound

#### Performance Issues
```
Prefill:  380W for 0.08s = 30J
Decoding: 150W for 5.0s = 750J  ← SLOW!
Ratio: 2.5x power, 62.5x duration, 25x energy
```

**Interpretation**:
- Prefill normal
- Decoding unexpectedly slow (should be ~2s)
- Check for: thermal throttling, background processes, driver issues

### Common Issues and Solutions

#### Issue: Power samples too sparse

**Symptom**: Fewer than 2-3 samples per token bin
**Solution**:
- Increase bin size (try 50 or 100 tokens)
- Reduce sampling interval to 0.05s
- Use longer generation (more tokens)

#### Issue: High variance in token bin power

**Symptom**: Large std deviation in per-bin power
**Solution**:
- Increase bin size for smoother curves
- Check for background GPU usage
- Verify GPU isn't thermal throttling

#### Issue: Can't see prefill power spike

**Symptom**: No clear prefill plateau in power timeline
**Solution**:
- Use much longer prompts (1500-2000 tokens)
- Reduce sampling interval to 0.05s or 0.02s
- Check GPU boost behavior

#### Issue: Decoding power inconsistent

**Symptom**: Decoding power varies significantly between runs
**Solution**:
- Use greedy decoding instead of sampling
- Add more warmup runs
- Check for thermal throttling
- Monitor background GPU usage

### Validation Checklist

Before analyzing results, verify:

- [ ] Warmup runs completed
- [ ] Long prompt used (>1000 tokens for prefill analysis)
- [ ] Greedy decoding enabled (for consistency)
- [ ] Sufficient generation length (>200 tokens)
- [ ] Appropriate token bin size (3-5 power samples per bin)
- [ ] No thermal throttling (GPU temp <85°C)
- [ ] No background GPU usage
- [ ] Multiple runs for statistics

### Quick Reference

| Goal | Prompt Length | Gen Length | Bin Size | Sampling |
|------|---------------|------------|----------|----------|
| Quick test | 200 | 100 | 50 | 0.1s |
| Prefill focus | 1500 | 100 | 50 | 0.05s |
| Decoding focus | 200 | 500 | 50 | 0.05s |
| **Recommended** | **1000** | **200** | **50** | **0.05s** |
| Maximum detail | 2000 | 500 | 10 | 0.05s |

### Further Reading

- [NVIDIA NVML Documentation](https://developer.nvidia.com/nvidia-management-library-nvml)
- [GPU Power Management](https://docs.nvidia.com/deploy/nvml-api/group__nvmlDeviceQueries.html#group__nvmlDeviceQueries_1g7ef7dff0ff14238d08a19ad7fb23fc87)
- [LLM Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/)
- [Measuring GPU Performance](https://pytorch.org/tutorials/recipes/recipes/benchmark.html)
