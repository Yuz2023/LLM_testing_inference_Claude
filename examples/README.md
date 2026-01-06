# Sample Documents and Prompts

This directory contains example documents in various formats for testing the LLM GPU power analysis framework.

## Available Formats

### 1. JSON Format

**Structured Documents** (`sample_document.json`):
```json
{
  "title": "Document Title",
  "sections": [
    {"title": "Section 1", "content": "..."},
    {"title": "Section 2", "content": "..."}
  ]
}
```

**Prompt Collections** (`sample_prompts.json`):
```json
{
  "prompts": [
    {
      "id": "prompt_id",
      "category": "technical",
      "text": "prompt text..."
    }
  ]
}
```

**Usage**:
```bash
python main_document_processing.py --model phi-2 --document examples/sample_document.json
```

### 2. Markdown Format

**Article Format** (`sample_article.md`):
- Standard markdown with headers, lists, emphasis
- Well-structured with introduction, body, conclusion
- ~7000 tokens → 1-2 second prefill

**Usage**:
```bash
python main_document_processing.py --model llama-3.2-3b --document examples/sample_article.md
```

### 3. Plain Text Format

Create `.txt` files with any content:
```
This is a plain text document.
It can contain multiple paragraphs.
No special formatting needed.
```

**Usage**:
```bash
python main_document_processing.py --model qwen-2.5-3b --document examples/your_article.txt
```

### 4. PDF Format

For PDF support, install PyPDF2:
```bash
pip install PyPDF2
```

Then use any PDF:
```bash
python main_document_processing.py --model mistral-7b --document path/to/paper.pdf
```

## Sample Document Details

### sample_document.json
- **Topic**: Transformer Architecture Deep Dive
- **Format**: Structured JSON with sections
- **Tokens**: ~3500 tokens
- **Prefill time**: 0.7-1.5s
- **Sections**: 6 detailed sections covering introduction, architecture, attention mechanism, training, applications, and challenges

### sample_prompts.json
- **Type**: Prompt collection
- **Count**: 5 detailed prompts
- **Categories**: Technical, scientific
- **Token range**: 500-2000 per prompt
- **Topics**: ML, climate, quantum computing, protein folding, blockchain

### sample_article.md
- **Topic**: Future of Artificial Intelligence
- **Format**: Markdown article
- **Tokens**: ~7000 tokens
- **Prefill time**: 1.5-2.5s
- **Structure**: Comprehensive article with introduction, current state, opportunities, challenges, path forward, and conclusion

## Creating Custom Documents

### JSON Document Format

**Option 1: Simple Text**
```json
{
  "text": "Your document content here..."
}
```

**Option 2: With Metadata**
```json
{
  "title": "Document Title",
  "text": "Main content...",
  "metadata": {
    "author": "Author Name",
    "date": "2024-12-15"
  }
}
```

**Option 3: Structured Sections**
```json
{
  "title": "Main Title",
  "sections": [
    {
      "title": "Introduction",
      "content": "Introduction text..."
    },
    {
      "title": "Main Content",
      "content": "Main content..."
    }
  ]
}
```

**Option 4: Prompt List**
```json
{
  "prompts": [
    "First prompt...",
    "Second prompt...",
    "Third prompt..."
  ]
}
```

### Markdown Document

Use standard markdown syntax:
```markdown
# Main Title

## Section 1

Content with **bold** and *italic* text.

- Bullet point 1
- Bullet point 2

## Section 2

More content here.
```

### Plain Text Document

Simply write your content:
```
No formatting needed.
Just plain text.
Multiple lines are fine.
```

## Token Count Guidelines

For optimal prefill analysis:

| Document Type | Target Tokens | Prefill Time | Recommendation |
|---------------|---------------|--------------|----------------|
| Short | 500-1000 | 0.1-0.2s | Quick tests |
| Medium | 1000-3000 | 0.2-1s | Standard analysis |
| Long | 3000-5000 | 1-2s | **Best for prefill** ✅ |
| Very Long | 5000+ | 2-5s | Extended analysis |

Use token counter to check:
```python
from document_processor import DocumentProcessor

processor = DocumentProcessor()
info = processor.analyze_document("your_file.json")
print(f"Tokens: {info['token_count']}")
```

## Testing Workflow

1. **Start with samples**:
   ```bash
   python main_document_processing.py --model phi-2 --use-sample
   ```

2. **Try JSON format**:
   ```bash
   python main_document_processing.py --model phi-2 --document examples/sample_document.json
   ```

3. **Try Markdown**:
   ```bash
   python main_document_processing.py --model llama-3.2-3b --document examples/sample_article.md
   ```

4. **Create your own**:
   - Write content in your preferred format
   - Check token count
   - Run test

## Tips

- **For clearest prefill**: Use 3000+ token documents
- **For JSON prompts**: Framework uses first prompt from list
- **For structured JSON**: All sections are concatenated
- **For PDFs**: Text extraction quality varies by PDF type
- **For context limits**: Framework automatically chunks if needed

## Format Selection Guide

| Use Case | Recommended Format | Why |
|----------|-------------------|-----|
| Research papers | PDF, Markdown | Preserves structure |
| Technical docs | Markdown, JSON | Clean formatting |
| Test prompts | JSON | Easy to manage multiple |
| Articles | Markdown, Text | Simple and flexible |
| Existing docs | PDF | As-is processing |

## Example Commands

```bash
# JSON structured document
python main_document_processing.py \
  --model phi-2 \
  --document examples/sample_document.json \
  --summary-length detailed

# Markdown article
python main_document_processing.py \
  --model llama-3.2-3b \
  --document examples/sample_article.md \
  --summary-length moderate

# Custom JSON prompts
python main_document_processing.py \
  --model qwen-2.5-3b \
  --document my_prompts.json \
  --summary-length brief
```

All formats are automatically detected and processed appropriately!
