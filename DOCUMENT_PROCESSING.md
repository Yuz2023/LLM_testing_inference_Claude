## Document Processing Power Analysis

### Why Document Processing?

**Real-world use case** that creates **extended prefill phases** ideal for power analysis:

- **Research papers**: 5,000-10,000 tokens → 0.3-3 second prefill
- **Technical documents**: 3,000-8,000 tokens → 0.2-2 second prefill
- **Articles**: 1,000-5,000 tokens → 0.1-1 second prefill

Compare to typical tests:
- **Short prompt** (100 tokens): 0.005-0.01s prefill ❌ Too fast to measure!
- **Long prompt** (1000 tokens): 0.05-0.1s prefill ⚠️ Barely measurable
- **Document** (3000+ tokens): 0.5-3s prefill ✅ **Clear, extended plateau!**

### Benefits

1. **Extended Prefill Phase**
   - Multiple seconds of sustained high power
   - Clear plateau in power timeline
   - Easy to distinguish from decoding

2. **Realistic Workload**
   - Actual use case: document Q&A, summarization, RAG
   - Representative of production deployments
   - Meaningful energy efficiency metrics

3. **Context Window Testing**
   - Tests model's ability to handle long contexts
   - Automatic chunking for documents exceeding limits
   - Validates context length claims

4. **Energy Distribution Analysis**
   - Shows energy cost of "reading" vs "writing"
   - Prefill (reading document) vs decoding (generating summary)
   - Informs cost modeling for document processing services

### Built-in Sample Research Paper

The framework includes a **3000-token research paper** about efficient attention mechanisms:

- **Structure**: Abstract, Introduction, Background, Methodology, Results, Discussion, Conclusion, References
- **Content**: Realistic ML/AI research paper
- **Token count**: ~3000 tokens
- **Prefill time**: 0.5-2 seconds (depending on model/hardware)

This creates a **clear, measurable prefill plateau** perfect for analysis!

### Quick Start

```bash
cd scripts
chmod +x run_document_test.sh
./run_document_test.sh
```

Or manually:

```bash
cd src

# Process built-in sample paper
python main_document_processing.py --model phi-2 --use-sample

# Process your own PDF
python main_document_processing.py --model llama-3.2-3b --document /path/to/paper.pdf

# Process text file
python main_document_processing.py --model qwen-2.5-3b --document /path/to/article.txt
```

### Usage Options

```bash
python main_document_processing.py \
  --model MODEL_KEY \
  [--document PATH]          # Path to PDF or TXT (optional)
  [--use-sample]             # Use built-in sample paper (default: True)
  [--summary-length LENGTH]  # brief|moderate|detailed (default: moderate)
  [--quantize]               # Enable quantization
  [--quant-bits BITS]        # 4 or 8 (default: 8)
  [--num-runs N]             # Number of test runs (default: 3)
  [--token-bin-size SIZE]    # Tokens per bin for decode analysis (default: 50)
  [--sample-interval SEC]    # GPU sampling interval (default: 0.05)
```

### Summary Length Options

| Option | Tokens | Words | Use Case |
|--------|--------|-------|----------|
| `brief` | 150 | 100-200 | Quick overview, short decoding phase |
| `moderate` | 400 | 300-500 | Standard summary, balanced analysis |
| `detailed` | 800 | 500-1000 | Comprehensive summary, long decoding |

### Expected Results (RTX 5090)

#### Sample Paper (3000 tokens) with Phi-2 (2.7B)

**FP16**:
- **Prefill**: 0.8-1.2s, 380W, 95% GPU util
- **Decoding (moderate)**: 4-5s, 210W, 40% GPU util
- **Power ratio**: 1.8x
- **Energy distribution**: 30% prefill, 70% decoding

**8-bit quantization**:
- **Prefill**: 0.8-1.2s, 320W, 90% GPU util
- **Decoding**: 3-4s, 180W, 35% GPU util
- **Power ratio**: 1.8x
- **Total energy saved**: ~25%

#### Larger Model (7B)

**Prefill**: 1.5-2.5s, 400W, 98% GPU util
**Decoding**: 8-10s, 250W, 50% GPU util
**Power ratio**: 1.6x

### Context Window Handling

The framework automatically handles documents exceeding context limits:

**Example**: 8000-token document with 4k context model
```
Document: 8000 tokens
Context limit: 4096 tokens
Available (after instructions): ~3500 tokens

Result: Chunks into 3 pieces
  Chunk 0: 3500 tokens
  Chunk 1: 3500 tokens (100 token overlap with chunk 0)
  Chunk 2: 1100 tokens (100 token overlap with chunk 1)

For power testing: Tests with first chunk
For production: Process all chunks and combine summaries
```

### Output Metrics

#### Document-Specific Metrics

```
DOCUMENT PROCESSING: PREFILL vs DECODING ANALYSIS
==================================================

PREFILL (Processing 3247 token document):
  Duration:     1.15s ⭐ LONG PLATEAU
  Mean Power:   385.2W
  Peak Power:   398.4W
  Total Energy: 443.0J
  GPU Util:     96.3%
  Throughput:   2823 tokens/sec

DECODING (Generating 412 token summary):
  Duration:     4.23s
  Mean Power:   215.7W
  Peak Power:   238.1W
  Total Energy: 912.4J
  GPU Util:     42.1%

DOCUMENT PROCESSING INSIGHTS:
  Power Ratio (Prefill/Decoding):      1.79x
  Duration Ratio (Decoding/Prefill):   3.68x
  Energy Distribution:
    Prefill:  443.0J (32.7%)  ← Reading document
    Decoding: 912.4J (67.3%)  ← Writing summary
  Total Energy: 1355.4J

ENERGY EFFICIENCY:
  Per input token (prefill):  0.1364 J/token
  Per output token (decode):  2.2146 J/token
  Ratio (output/input):       16.23x
```

**Key Insight**: Generating output tokens costs **16x more energy** than reading input tokens!

### Visualizations

Generate with:
```bash
python visualize_enhanced.py ../results/[timestamp]_document_processing
```

**Power Timeline** will show:
- **Long red plateau**: Prefill (processing document)
- **Long green region**: Decoding (generating summary)
- Clear visual distinction between phases
- Energy distribution clearly visible

### Use Cases

1. **Document Q&A Systems**
   - Measure cost of processing user-uploaded documents
   - Optimize energy for multi-turn conversations
   - Size infrastructure based on document lengths

2. **Summarization Services**
   - Cost per document processed
   - Energy efficiency of different summary lengths
   - Batch processing optimization

3. **RAG (Retrieval-Augmented Generation)**
   - Prefill = Reading retrieved context
   - Decoding = Generating response
   - Total energy per query

4. **Legal/Medical Document Processing**
   - Long-context analysis (10k+ tokens)
   - Energy cost modeling
   - Compliance and audit trails

### Energy Cost Modeling

Based on typical results:

**Per-Document Cost** (3000 token input, 400 token output):
- Prefill: 450J ≈ 0.125 Wh
- Decoding: 900J ≈ 0.250 Wh
- **Total: 1350J ≈ 0.375 Wh**

**At $0.12/kWh electricity**:
- Cost per document: $0.000045 (0.0045 cents)
- 1000 documents: $0.045 (4.5 cents)
- 1M documents: $45

**Optimization impact**:
- 8-bit quantization: Save ~25% → $34 per 1M docs
- Smaller model: Save ~40% → $27 per 1M docs
- Shorter summaries: Linear savings in decode energy

### Best Practices

1. **Use Realistic Documents**
   - Test with actual papers/articles from your domain
   - Match token counts to production workload
   - Include typical document structures

2. **Test Context Limits**
   - Verify chunking strategy
   - Measure overhead of multi-chunk processing
   - Validate summary quality with chunks

3. **Optimize for Your Use Case**
   - Short summaries (brief): Minimize decode energy
   - Long contexts: Consider models with larger windows
   - Batch processing: Different optimization strategies

4. **Cost-Performance Trade-offs**
   - 4-bit quantization: Max energy savings, slight quality loss
   - Smaller models: Lower energy, may need longer summaries
   - Larger contexts: Better quality, higher prefill energy

### Adding Your Own Documents

#### PDF Files

Requires `PyPDF2`:
```bash
pip install PyPDF2
```

Then:
```bash
python main_document_processing.py \
  --model llama-3.2-3b \
  --document /path/to/paper.pdf \
  --summary-length detailed
```

#### Text Files

```bash
python main_document_processing.py \
  --model qwen-2.5-3b \
  --document /path/to/article.txt \
  --summary-length moderate
```

#### Markdown Files

```bash
python main_document_processing.py \
  --model phi-3-mini \
  --document /path/to/documentation.md
```

### Troubleshooting

#### "Document too long for context window"

**Solution**: Automatic chunking enabled
- Framework handles this automatically
- Tests with first chunk for power analysis
- Reports chunking strategy in output

#### "PyPDF2 not installed"

**Solution**:
```bash
pip install PyPDF2
```

Or use text files instead.

#### "Prefill phase too short to measure"

**Symptom**: Prefill < 0.1s
**Solution**: Use longer documents
- Try the built-in sample (3000 tokens)
- Combine multiple documents
- Test with 5000+ token documents

#### "Out of memory"

**Solutions**:
1. Enable quantization: `--quantize --quant-bits 4`
2. Use smaller model
3. Let chunking happen (automatic)
4. Reduce summary length

### Comparison with Other Test Modes

| Mode | Prefill Duration | Use Case | Prefill Clarity |
|------|------------------|----------|-----------------|
| **Standard** | 0.005-0.01s | Basic testing | ❌ Too fast |
| **Optimized** | 0.05-0.1s | Synthetic long prompts | ⚠️ Marginal |
| **Document** | 0.5-3s | Realistic workload | ✅ **Perfect!** |

**Recommendation**: Use document processing mode for the **clearest prefill analysis**.

### Example Workflow

```bash
# 1. Quick test with sample paper
python main_document_processing.py --model phi-2 --use-sample

# 2. Compare models
python main_document_processing.py --model phi-2 --use-sample
python main_document_processing.py --model llama-3.2-3b --use-sample
python main_document_processing.py --model mistral-7b --use-sample

# 3. Test quantization impact
python main_document_processing.py --model llama-3.2-3b --use-sample
python main_document_processing.py --model llama-3.2-3b --use-sample --quantize --quant-bits 8
python main_document_processing.py --model llama-3.2-3b --use-sample --quantize --quant-bits 4

# 4. Test summary lengths
python main_document_processing.py --model phi-2 --use-sample --summary-length brief
python main_document_processing.py --model phi-2 --use-sample --summary-length moderate
python main_document_processing.py --model phi-2 --use-sample --summary-length detailed

# 5. Generate visualizations
python visualize_enhanced.py ../results/[latest]_document_processing
```

### Advanced: Custom Document Processing

For specialized document processing workflows, you can use the `DocumentProcessor` class directly:

```python
from document_processor import DocumentProcessor

# Initialize
processor = DocumentProcessor(model_name="gpt-3.5-turbo")

# Analyze document
doc_info = processor.analyze_document("paper.pdf")
print(f"Tokens: {doc_info['token_count']}")
print(f"Will fit in 8k context: {doc_info['will_fit_in_context']['8k']}")

# Custom chunking
text = processor.extract_text_from_pdf("paper.pdf")
chunks = processor.chunk_document(text, max_chunk_tokens=4000, overlap_tokens=200)

# Custom summarization prompt
prompt = processor.create_summarization_prompt(text, "detailed")
```

This enables integration into custom workflows, batch processing, and specialized analysis.
