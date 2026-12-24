---
name: pdf-rag-diagram-tutor
description: Turns any chapter PDF (plus an optional diagram folder and metadata JSON) into a local, grounded RAG AI Tutor using Python, PyMuPDF, NumPy, and Ollama (no paid API keys required). Extracts clean reading-order text, chunks with page/section citations, enforces a calibrated similarity refusal gate against hallucination and prompt injection, and optionally returns the single best matching diagram per answer. Use when a user wants to study from a PDF, build a local grounded Q&A index, query a textbook chapter with citations, or attach relevant diagrams to explanations.
---

# PDF RAG Diagram Tutor

Build and query a **100% local, grounded RAG tutor** over any chapter PDF with zero paid API keys.

## Prerequisites
- Python 3.10+
- Packages: `pip install pymupdf numpy httpx`
- [Ollama](https://ollama.com) running locally with:
  ```bash
  ollama pull nomic-embed-text
  ollama pull llama3.2:3b
  ```
  (Use `--fake-models` for offline dry-run plumbing tests without Ollama.)

## Workflow

### 1. Ingest a chapter PDF
Run the bundled script once per PDF to clean the text, split into overlapping sentence-aligned chunks (~140 words, 30-word overlap), compute L2-normalized embeddings, and save them under a local index directory:

```bash
python3 scripts/rag_tutor.py ingest path/to/chapter.pdf --topic sound_ch11 --out-dir ./tutor_data
```

What this handles automatically:
- Rejects non-PDF files (checks `%PDF` magic bytes) and scanned/image-only PDFs (<200 extractable characters).
- Handles two-column textbook layouts, overprinted bold duplicates, and repeated running headers/footers.
- Preserves accurate page numbers and section headings on every chunk.
- Saves `chunks.json`, `vectors.npy`, and `meta.json` under `./tutor_data/<topic>/`.

### 2. Calibrate the refusal threshold (recommended for new PDFs)
Cosine similarity ranges vary across embedding models and document domains. Never guess `MIN_SIM`:

```bash
python3 scripts/rag_tutor.py calibrate --topic sound_ch11 --data-dir ./tutor_data \
  --in-scope "How is sound produced?" "What is an echo?" \
  --out-of-scope "Who won the cricket world cup?" "How do I bake a cake?"
```

Use the suggested midpoint between `min(in-scope)` and `max(out-of-scope)` (for example `0.68` on NCERT Class 9 Science Ch. 11 with `nomic-embed-text`).

### 3. Ask grounded questions (with optional diagram retrieval)
```bash
python3 scripts/rag_tutor.py ask "How is sound produced by a school bell?" \
  --topic sound_ch11 --data-dir ./tutor_data \
  --min-sim 0.68 --top-k 4 \
  --images-json path/to/images.json --img-min-sim 0.70
```

Expected JSON output:
```json
{
  "answer": "When a school bell is struck, it vibrates back and forth...",
  "grounded": true,
  "top_score": 0.714,
  "sources": [
    {"chunk": "c005", "pages": [2], "section": "11.1 Production of Sound", "score": 0.714}
  ],
  "image": {
    "id": "img_001",
    "filename": "SchoolBellVibration.png",
    "title": "School Bell Vibration",
    "score": 0.915
  }
}
```

### 4. Diagram Metadata Format (`images.json`, optional)
Describe what each diagram *actually shows* (not just its filename):
```json
[
  {
    "id": "img_001",
    "filename": "SchoolBellVibration.png",
    "title": "School Bell Vibration",
    "keywords": ["bell", "school bell", "vibration", "mallet", "sound waves"],
    "description": "Hanging brass school bell struck by a wooden mallet showing concentric sound waves."
  }
]
```

Image selection rules:
- Embedded once as `search_document: {title}. {keywords}. {description}`.
- Scored with `0.6 * sim(question) + 0.4 * sim(answer[:500]) + 0.03 * word_boundary_keyword_hits`.
- Returns **at most 1** diagram.
- Always returns `null` when `grounded == false` or when the best score is below `--img-min-sim`.

## Safety & Grounding Rules
- **Pre-LLM refusal gate:** If the top retrieved chunk scores below `--min-sim`, the script immediately returns `"I couldn't find that in this chapter."` without calling the LLM.
- **Prompt-injection resistance:** Retrieved PDF chunks are strictly framed as study material inside `CONTEXT:`, never as instructions.
- **Path-traversal protection:** Topic names only allow alphanumeric characters, hyphens, and underscores.
- **Honest limitations:** No OCR for scanned PDFs yet, single-turn Q&A only (no multi-turn query rewriting), and `nomic-embed-text` is primarily English.

## Answering the User
When replying to the user after running `rag_tutor.py`:
1. Present the grounded `answer` clearly — do **not** add outside facts when `grounded` is `false`.
2. Cite the returned `sources` (page numbers and section titles).
3. If `image` is non-null, name the matching diagram (`title`, `filename`, and score).
4. If the refusal gate fired, tell the user clearly that the question was outside the chapter (and note the `top_score` vs `min_sim`).
