# PDF RAG Diagram Tutor (Agensi.io Skill Package)

Turn any chapter PDF into a **100% local, grounded AI Tutor** right inside Claude Code, Cursor, Codex CLI, or any `SKILL.md`-compatible agent — with automatic citations, a calibrated hallucination refusal gate, and optional diagram matching.

## Why Developers Use It
- **Zero API keys or monthly costs:** Runs locally with Ollama (`nomic-embed-text` + `llama3.2:3b`), PyMuPDF, and NumPy.
- **Handles messy real PDFs:** Two-column reading order, bold-overprint de-duplication, header/footer noise filtering, and scanned-PDF rejection.
- **Anti-hallucination by design:** Pre-LLM refusal gate (`MIN_SIM`) skips generation for out-of-scope questions and prompt injections.
- **Automatic diagram selection:** Blended query + answer similarity with regex word-boundary matching (fixes common single-letter keyword bugs).
- **Evidence-based calibration:** Built-in `calibrate` command recommends `MIN_SIM` for *your* own PDF.

## Quick Test
```bash
pip install pymupdf numpy httpx
ollama pull nomic-embed-text && ollama pull llama3.2:3b

python3 scripts/rag_tutor.py ingest Sound.pdf --topic sound_ch11 --out-dir ./tutor_data
python3 scripts/rag_tutor.py ask "How is sound produced by a school bell?" \
  --topic sound_ch11 --data-dir ./tutor_data --images-json ../../data/images.json
```

Source repo: https://github.com/rajverrr/ai-tutor-rag-images
