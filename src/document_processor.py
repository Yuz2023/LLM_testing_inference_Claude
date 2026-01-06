"""
Document Processing and Chunking Utilities
For testing LLM inference with long-context documents (papers, articles, etc.)

Revision (WSL2 / RTX 5090 friendly):
- Removes hard dependency on `tiktoken`
- Uses HuggingFace tokenizers (transformers) when available
- Falls back to a safe heuristic token counter if no tokenizer is available
- Fixes missing `json` import in original file
"""

import json
import re
from typing import List, Dict, Optional
from pathlib import Path


class DocumentProcessor:
    """
    Processes documents for LLM inference testing
    Handles PDF extraction, text cleaning, and chunking
    """

    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        """
        Initialize document processor.

        Args:
            model_name: Model name for tokenizer (used for chunk size calculation).
                       In this framework we prefer a HuggingFace tokenizer if available.
        """
        self.model_name = model_name
        self._hf_tokenizer = None

        # Best-effort: HuggingFace tokenizer (recommended for this repo)
        try:
            from transformers import AutoTokenizer  # type: ignore
            # Use fast tokenizer if available
            self._hf_tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                use_fast=True,
                trust_remote_code=True
            )
        except Exception:
            # If model name isn't a HF repo id, or transformers isn't installed,
            # we will fall back to heuristic token counting/chunking.
            self._hf_tokenizer = None

    def set_tokenizer(self, tokenizer) -> None:
        """
        Optionally inject a tokenizer (e.g., the exact model tokenizer used in inference).
        This gives the most accurate token counts and chunking.

        Args:
            tokenizer: A HuggingFace tokenizer instance with .encode/.decode
        """
        self._hf_tokenizer = tokenizer

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract text from PDF file

        Args:
            pdf_path: Path to PDF file

        Returns:
            Extracted text
        """
        try:
            import PyPDF2  # type: ignore

            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""

                for page in pdf_reader.pages:
                    extracted = page.extract_text() or ""
                    text += extracted + "\n\n"

                return text
        except ImportError as e:
            raise ImportError("PyPDF2 not installed. Install with: pip install PyPDF2") from e
        except Exception as e:
            raise Exception(f"Error extracting PDF: {e}") from e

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
        if 'prompts' in json_data and isinstance(json_data['prompts'], list) and json_data['prompts']:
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

        # Strip leading/trailing whitespace
        return text.strip()

    # ----------------------------
    # Token utilities (no tiktoken)
    # ----------------------------

    @staticmethod
    def _heuristic_token_count(text: str) -> int:
        """
        Heuristic token count when tokenizer is unavailable.
        For English prose, ~4 characters/token is a common rough rule.
        """
        text = text or ""
        # Avoid 0 for non-empty text
        return max(1, len(text) // 4) if text.strip() else 0

    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text.

        Uses HF tokenizer if present; otherwise heuristic estimate.
        """
        if self._hf_tokenizer is not None:
            try:
                return len(self._hf_tokenizer.encode(text))
            except Exception:
                return self._heuristic_token_count(text)
        return self._heuristic_token_count(text)

    def chunk_document(
        self,
        text: str,
        max_chunk_tokens: int = 3000,
        overlap_tokens: int = 200
    ) -> List[Dict[str, object]]:
        """
        Chunk document into smaller pieces with overlap.

        If a HF tokenizer is available, chunk by real tokens.
        Otherwise, chunk by approximate tokens using a character-based heuristic.
        """
        text = text or ""
        chunks: List[Dict[str, object]] = []

        if not text.strip():
            return chunks

        if self._hf_tokenizer is not None:
            # Token-accurate chunking
            try:
                tokens = self._hf_tokenizer.encode(text)
                total_tokens = len(tokens)
                start_idx = 0

                while start_idx < total_tokens:
                    end_idx = min(start_idx + max_chunk_tokens, total_tokens)
                    chunk_tokens = tokens[start_idx:end_idx]
                    chunk_text = self._hf_tokenizer.decode(chunk_tokens)

                    chunks.append({
                        'chunk_id': len(chunks),
                        'text': chunk_text,
                        'token_count': len(chunk_tokens),
                        'start_token': start_idx,
                        'end_token': end_idx,
                        'is_last': end_idx >= total_tokens
                    })

                    if end_idx >= total_tokens:
                        break
                    start_idx = max(0, end_idx - overlap_tokens)

                return chunks
            except Exception:
                # Fall back to heuristic chunking if tokenizer fails
                pass

        # Heuristic chunking: convert token budget to char budget (~4 chars/token)
        approx_chars_per_token = 4
        max_chunk_chars = max(1, max_chunk_tokens * approx_chars_per_token)
        overlap_chars = max(0, overlap_tokens * approx_chars_per_token)

        total_chars = len(text)
        start = 0
        chunk_id = 0

        while start < total_chars:
            end = min(start + max_chunk_chars, total_chars)

            # try not to split mid-word if possible
            if end < total_chars:
                # backtrack to nearest whitespace within a small window
                window_start = max(start, end - 200)
                cut = text.rfind(" ", window_start, end)
                if cut != -1 and cut > start + 50:
                    end = cut

            chunk_text = text[start:end]
            token_est = self._heuristic_token_count(chunk_text)

            chunks.append({
                'chunk_id': chunk_id,
                'text': chunk_text,
                'token_count': token_est,
                'start_token': self._heuristic_token_count(text[:start]),
                'end_token': self._heuristic_token_count(text[:end]),
                'is_last': end >= total_chars
            })

            chunk_id += 1
            if end >= total_chars:
                break
            start = max(0, end - overlap_chars)

        return chunks

    # ----------------------------
    # Prompt construction
    # ----------------------------

    def create_summarization_prompt(
        self,
        document_text: str,
        summary_length: str = "moderate"
    ) -> str:
        """
        Create a prompt for document summarization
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
        """
        chunk = chunks[chunk_index]

        if total_chunks == 1:
            return self.create_summarization_prompt(chunk['text'], "detailed")

        position = "first" if chunk_index == 0 else ("last" if chunk.get('is_last') else "middle")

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

        cleaned_text = self.clean_text(text)
        token_count = self.count_tokens(cleaned_text)

        # Estimate reading/prefill time (rough) at 150 tokens/sec
        prefill_time_estimate = token_count / 150.0 if token_count else 0.0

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
"""
    return paper


if __name__ == "__main__":
    # Test document processor (no tiktoken required)
    processor = DocumentProcessor()

    paper_text = create_sample_research_paper()

    print("Sample Research Paper Analysis")
    print("=" * 80)
    print(f"Text length: {len(paper_text)} characters")
    print(f"Token count (estimate if no tokenizer): {processor.count_tokens(paper_text)}")

    chunks = processor.chunk_document(paper_text, max_chunk_tokens=2000, overlap_tokens=100)
    print(f"\nDocument chunked into {len(chunks)} pieces:")
    for chunk in chunks[:5]:
        print(f"  Chunk {chunk['chunk_id']}: {chunk['token_count']} tokens")
    if len(chunks) > 5:
        print("  ...")

    prompt = processor.create_summarization_prompt(paper_text, "moderate")
    tok = processor.count_tokens(prompt)
    print(f"\nSummarization prompt length (estimate if no tokenizer): {tok} tokens")
    print(f"Expected prefill time (at 150 tok/s): {tok / 150:.2f}s")
