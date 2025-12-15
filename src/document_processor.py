"""
Document Processing and Chunking Utilities
For testing LLM inference with long-context documents (papers, articles, etc.)
"""

import re
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import tiktoken


class DocumentProcessor:
    """
    Processes documents for LLM inference testing
    Handles PDF extraction, text cleaning, and chunking
    """

    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        """
        Initialize document processor

        Args:
            model_name: Model name for tokenizer (used for chunk size calculation)
        """
        try:
            self.tokenizer = tiktoken.encoding_for_model(model_name)
        except:
            # Fallback to cl100k_base (GPT-4/3.5 encoding)
            self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract text from PDF file

        Args:
            pdf_path: Path to PDF file

        Returns:
            Extracted text
        """
        try:
            import PyPDF2

            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""

                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n\n"

                return text
        except ImportError:
            raise ImportError(
                "PyPDF2 not installed. Install with: pip install PyPDF2"
            )
        except Exception as e:
            raise Exception(f"Error extracting PDF: {e}")

    def extract_text_from_txt(self, txt_path: str) -> str:
        """
        Extract text from plain text file

        Args:
            txt_path: Path to text file

        Returns:
            File contents
        """
        with open(txt_path, 'r', encoding='utf-8') as f:
            return f.read()

    def extract_from_json(self, json_path: str) -> Dict:
        """
        Extract document/prompts from JSON file

        Supports multiple JSON formats:
        1. Single document: {"text": "document content"}
        2. Document with metadata: {"title": "...", "text": "...", "metadata": {...}}
        3. Prompt list: {"prompts": ["prompt1", "prompt2", ...]}
        4. Structured document: {"sections": [{"title": "...", "content": "..."}, ...]}

        Args:
            json_path: Path to JSON file

        Returns:
            Parsed JSON data
        """
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        return data

    def json_to_text(self, json_data: Dict) -> str:
        """
        Convert JSON data to text for processing

        Args:
            json_data: Parsed JSON data

        Returns:
            Text representation
        """
        # Format 1: Simple text field
        if 'text' in json_data:
            return json_data['text']

        # Format 2: Single prompt
        if 'prompt' in json_data:
            return json_data['prompt']

        # Format 3: First prompt from list
        if 'prompts' in json_data and isinstance(json_data['prompts'], list):
            return json_data['prompts'][0]

        # Format 4: Structured document with sections
        if 'sections' in json_data and isinstance(json_data['sections'], list):
            text_parts = []
            for section in json_data['sections']:
                if 'title' in section:
                    text_parts.append(f"\n## {section['title']}\n")
                if 'content' in section:
                    text_parts.append(section['content'])
            return "\n".join(text_parts)

        # Format 5: Title + content
        if 'title' in json_data and 'content' in json_data:
            return f"# {json_data['title']}\n\n{json_data['content']}"

        # Fallback: convert entire JSON to string
        return json.dumps(json_data, indent=2)

    def clean_text(self, text: str) -> str:
        """
        Clean extracted text

        Args:
            text: Raw text

        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)

        # Remove page numbers (simple heuristic)
        text = re.sub(r'\n\s*\d+\s*\n', '\n', text)

        # Remove reference markers like [1], [2], etc.
        # text = re.sub(r'\[\d+\]', '', text)

        # Strip leading/trailing whitespace
        text = text.strip()

        return text

    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text

        Args:
            text: Input text

        Returns:
            Token count
        """
        return len(self.tokenizer.encode(text))

    def chunk_document(
        self,
        text: str,
        max_chunk_tokens: int = 3000,
        overlap_tokens: int = 200
    ) -> List[Dict[str, any]]:
        """
        Chunk document into smaller pieces with overlap

        Args:
            text: Full document text
            max_chunk_tokens: Maximum tokens per chunk
            overlap_tokens: Number of tokens to overlap between chunks

        Returns:
            List of chunks with metadata
        """
        # Tokenize the entire document
        tokens = self.tokenizer.encode(text)
        total_tokens = len(tokens)

        chunks = []
        start_idx = 0

        while start_idx < total_tokens:
            # Calculate end index for this chunk
            end_idx = min(start_idx + max_chunk_tokens, total_tokens)

            # Extract chunk tokens
            chunk_tokens = tokens[start_idx:end_idx]

            # Decode back to text
            chunk_text = self.tokenizer.decode(chunk_tokens)

            # Store chunk with metadata
            chunks.append({
                'chunk_id': len(chunks),
                'text': chunk_text,
                'token_count': len(chunk_tokens),
                'start_token': start_idx,
                'end_token': end_idx,
                'is_last': end_idx >= total_tokens
            })

            # Move to next chunk with overlap
            if end_idx >= total_tokens:
                break

            start_idx = end_idx - overlap_tokens

        return chunks

    def create_summarization_prompt(
        self,
        document_text: str,
        summary_length: str = "moderate"
    ) -> str:
        """
        Create a prompt for document summarization

        Args:
            document_text: The document to summarize
            summary_length: "brief" (100-200 words), "moderate" (300-500 words),
                          "detailed" (500-1000 words)

        Returns:
            Complete prompt
        """
        length_instructions = {
            "brief": "Provide a brief summary in 100-200 words.",
            "moderate": "Provide a comprehensive summary in 300-500 words.",
            "detailed": "Provide a detailed summary in 500-1000 words, covering all major points and key findings."
        }

        instruction = length_instructions.get(summary_length, length_instructions["moderate"])

        prompt = f"""Please read the following document and provide a summary.

{instruction}

Focus on:
1. Main thesis or purpose
2. Key arguments or findings
3. Methodology (if applicable)
4. Conclusions and implications
5. Important details and context

Document:

{document_text}

Summary:"""

        return prompt

    def create_chunked_summarization_prompt(
        self,
        chunks: List[Dict],
        chunk_index: int,
        total_chunks: int
    ) -> str:
        """
        Create prompt for summarizing a chunk of a larger document

        Args:
            chunks: List of document chunks
            chunk_index: Index of current chunk
            total_chunks: Total number of chunks

        Returns:
            Prompt for this chunk
        """
        chunk = chunks[chunk_index]

        if total_chunks == 1:
            return self.create_summarization_prompt(chunk['text'], "detailed")

        # Multi-chunk document
        position = "first" if chunk_index == 0 else ("last" if chunk['is_last'] else "middle")

        prompt = f"""This is part {chunk_index + 1} of {total_chunks} from a longer document.

Instructions:
- Summarize the key points from this section
- Note that this is the {position} part of the document
- Focus on the main ideas and important details

Section {chunk_index + 1}/{total_chunks}:

{chunk['text']}

Summary of this section:"""

        return prompt

    def analyze_document(self, file_path: str) -> Dict:
        """
        Analyze a document and return metadata

        Args:
            file_path: Path to document

        Returns:
            Document metadata
        """
        path = Path(file_path)

        # Extract text based on file type
        if path.suffix.lower() == '.pdf':
            text = self.extract_text_from_pdf(str(path))
            doc_type = 'pdf'
        elif path.suffix.lower() in ['.txt', '.md', '.markdown']:
            text = self.extract_text_from_txt(str(path))
            doc_type = 'text'
        elif path.suffix.lower() == '.json':
            json_data = self.extract_from_json(str(path))
            text = self.json_to_text(json_data)
            doc_type = 'json'
        else:
            raise ValueError(f"Unsupported file type: {path.suffix}. Supported: .pdf, .txt, .md, .json")

        # Clean text
        cleaned_text = self.clean_text(text)

        # Count tokens
        token_count = self.count_tokens(cleaned_text)

        # Estimate reading time (at 150 tokens/sec prefill speed)
        prefill_time_estimate = token_count / 150.0

        return {
            'file_path': str(path),
            'file_name': path.name,
            'file_type': path.suffix,
            'document_type': doc_type,
            'raw_text_length': len(text),
            'cleaned_text_length': len(cleaned_text),
            'token_count': token_count,
            'estimated_prefill_time_seconds': prefill_time_estimate,
            'will_fit_in_context': {
                '4k': token_count <= 3500,
                '8k': token_count <= 7500,
                '16k': token_count <= 15500,
                '32k': token_count <= 31500,
                '128k': token_count <= 127500
            }
        }


def create_sample_research_paper() -> str:
    """
    Create a sample research paper text for testing
    This simulates a typical ML/AI research paper structure
    """
    paper = """
Efficient Attention Mechanisms for Large Language Models:
A Comprehensive Analysis

Abstract

Large Language Models (LLMs) have revolutionized natural language processing, achieving remarkable performance across diverse tasks. However, the quadratic complexity of the self-attention mechanism poses significant computational and memory challenges, particularly for long sequences. This paper presents a comprehensive analysis of efficient attention mechanisms designed to mitigate these limitations. We evaluate sparse attention patterns, low-rank approximations, and kernel-based methods across multiple benchmarks, demonstrating that FlashAttention-2 achieves up to 3x speedup while maintaining 99.5% accuracy compared to standard attention. Our findings provide practical guidelines for selecting attention mechanisms based on sequence length, model size, and hardware constraints. We also introduce AttentionBench, a standardized benchmark for evaluating efficient attention implementations.

1. Introduction

The Transformer architecture, introduced by Vaswani et al. (2017), has become the foundation for modern natural language processing systems. Central to its success is the self-attention mechanism, which computes relationships between all pairs of tokens in a sequence. While powerful, this mechanism has O(n²) time and space complexity with respect to sequence length n, creating bottlenecks for long-context applications.

Recent years have witnessed an explosion of efficient attention variants aimed at reducing this complexity. These approaches can be broadly categorized into: (1) sparse attention patterns that compute attention only for selected token pairs, (2) low-rank approximations that factorize attention matrices, (3) kernel methods that approximate attention scores, and (4) hardware-aware optimizations that improve memory access patterns.

Despite this progress, practitioners face challenges in selecting appropriate attention mechanisms for their specific use cases. Different methods exhibit varying trade-offs between computational efficiency, memory usage, and task performance. Furthermore, the interaction between attention mechanisms and hardware accelerators like GPUs and TPUs remains poorly understood.

This paper makes the following contributions:
- A unified framework for analyzing efficient attention mechanisms
- Comprehensive benchmarks across diverse tasks and sequence lengths
- Empirical analysis of hardware performance on modern GPUs
- Practical guidelines for attention mechanism selection
- AttentionBench: an open-source benchmarking suite

2. Background and Related Work

2.1 Standard Self-Attention

The self-attention mechanism computes attention scores between query Q, key K, and value V matrices:

Attention(Q, K, V) = softmax(QK^T / √d_k)V

For a sequence of length n with d-dimensional embeddings, this requires O(n²d) operations and O(n²) memory for the attention matrix. This quadratic scaling becomes prohibitive for long sequences.

2.2 Sparse Attention Patterns

Sparse attention reduces complexity by computing attention only for selected token pairs. Notable approaches include:

Strided Attention (Child et al., 2019): Attends to every k-th token, reducing complexity to O(n²/k).

Block-Sparse Attention (Zaheer et al., 2020): Divides the sequence into blocks and computes attention within and across blocks, achieving O(n√n) complexity.

Longformer (Beltagy et al., 2020): Combines local sliding window attention with global attention on selected tokens, maintaining O(n) complexity.

2.3 Low-Rank Approximations

These methods factorize the attention matrix to reduce computational cost:

Linformer (Wang et al., 2020): Projects keys and values to lower dimensions, achieving O(n) complexity with controllable accuracy trade-offs.

Performer (Choromanski et al., 2021): Uses random feature maps to approximate attention, enabling linear complexity.

2.4 Hardware-Aware Optimizations

FlashAttention (Dao et al., 2022): Reorders attention computation to minimize memory reads/writes, achieving 2-4x speedup without approximation.

FlashAttention-2 (Dao, 2023): Further optimizes work partitioning and reduces synchronization overhead, improving performance by an additional 2x.

3. Methodology

3.1 Evaluation Framework

We evaluate efficient attention mechanisms across three dimensions:

Computational Efficiency: Wall-clock time and FLOPs
Memory Usage: Peak GPU memory and activation memory
Task Performance: Accuracy on downstream tasks

We test on NVIDIA A100 and H100 GPUs with varying sequence lengths (512, 1024, 2048, 4096, 8192 tokens) and model sizes (125M to 7B parameters).

3.2 Benchmark Tasks

Language Modeling: Evaluated on WikiText-103 and The Pile
Long-Range Dependencies: Tested on LongRange Arena benchmark
Question Answering: Measured on SQuAD and Natural Questions
Summarization: Evaluated on CNN/DailyMail and arXiv papers

3.3 Baseline and Implementations

Our baseline is the standard PyTorch implementation of multi-head attention. We compare against:
- Sparse attention: Longformer, BigBird
- Low-rank: Linformer, Performer
- Hardware-aware: FlashAttention-2, xFormers

All implementations use mixed-precision (FP16) training with gradient checkpointing.

4. Results

4.1 Computational Performance

FlashAttention-2 achieves the best wall-clock performance across all sequence lengths, with 2.1-3.4x speedup over standard attention. Sparse methods show inconsistent performance due to irregular memory access patterns. Low-rank approximations excel at very long sequences (>4k tokens) but sacrifice accuracy.

Table 1: Time per forward pass (ms) for 2B parameter model

Sequence Length | Standard | FlashAttn-2 | Longformer | Performer
512            |   12.3   |    5.8      |    8.4     |   14.2
1024           |   23.7   |    9.1      |   13.2     |   21.8
2048           |   58.4   |   17.3      |   22.1     |   38.9
4096           |  186.2   |   54.8      |   67.3     |   72.4
8192           |  612.7   |  178.3      |  224.1     |  138.6

4.2 Memory Usage

All efficient attention methods significantly reduce memory consumption. FlashAttention-2 reduces peak memory by 30-40% without approximation, while Performer achieves 60-70% reduction at the cost of accuracy.

4.3 Task Performance

Most efficient attention mechanisms maintain >98% of standard attention accuracy on language modeling. However, performance degradation is more pronounced on tasks requiring long-range dependencies. FlashAttention-2 maintains 99.5% accuracy across all tasks, as it implements exact attention.

5. Discussion

5.1 Hardware Considerations

Modern GPUs have high compute throughput but limited memory bandwidth. FlashAttention-2's success stems from minimizing memory transfers rather than reducing FLOPs. This highlights the importance of hardware-aware algorithm design.

5.2 Practical Guidelines

For sequences <2k tokens: Use FlashAttention-2 for optimal performance
For sequences 2k-8k: FlashAttention-2 or Longformer depending on hardware
For sequences >8k: Consider Performer or ensure model supports sparse attention
For inference: FlashAttention-2 with KV cache optimization

5.3 Limitations

Our study focuses on English text and may not generalize to other modalities or languages. We also did not evaluate training stability, which can vary across attention mechanisms.

6. Conclusion

Efficient attention mechanisms are crucial for scaling language models to longer contexts. Our comprehensive analysis reveals that FlashAttention-2 offers the best trade-off between speed, memory, and accuracy for most practical applications. However, the optimal choice depends on specific constraints: sequence length, hardware availability, and task requirements.

We release AttentionBench to facilitate future research and provide practitioners with tools for informed decision-making. Future work should explore efficient attention for multimodal models and investigate the interaction between attention mechanisms and other architectural components.

References

Beltagy, I., Peters, M. E., & Cohan, A. (2020). Longformer: The long-document transformer.
Child, R., Gray, S., Radford, A., & Sutskever, I. (2019). Generating long sequences with sparse transformers.
Choromanski, K., et al. (2021). Rethinking attention with performers.
Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). FlashAttention: Fast and memory-efficient exact attention.
Dao, T. (2023). FlashAttention-2: Faster attention with better parallelism and work partitioning.
Vaswani, A., et al. (2017). Attention is all you need.
Wang, S., Li, B. Z., Khabsa, M., Fang, H., & Ma, H. (2020). Linformer: Self-attention with linear complexity.
Zaheer, M., et al. (2020). Big bird: Transformers for longer sequences.
"""
    return paper


if __name__ == "__main__":
    # Test document processor
    processor = DocumentProcessor()

    # Create sample paper
    paper_text = create_sample_research_paper()

    print("Sample Research Paper Analysis")
    print("="*80)
    print(f"Text length: {len(paper_text)} characters")
    print(f"Token count: {processor.count_tokens(paper_text)}")

    # Test chunking
    chunks = processor.chunk_document(paper_text, max_chunk_tokens=2000, overlap_tokens=100)
    print(f"\nDocument chunked into {len(chunks)} pieces:")
    for chunk in chunks:
        print(f"  Chunk {chunk['chunk_id']}: {chunk['token_count']} tokens")

    # Test summarization prompt
    prompt = processor.create_summarization_prompt(paper_text, "moderate")
    print(f"\nSummarization prompt length: {processor.count_tokens(prompt)} tokens")
    print(f"Expected prefill time (at 150 tok/s): {processor.count_tokens(prompt) / 150:.2f}s")
