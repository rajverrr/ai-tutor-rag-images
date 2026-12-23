"""Sentence-aware chunking with overlap. Keeps accurate page + section metadata."""

import re

from . import config as C

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
HEAD = re.compile(r"^(\d{1,2}\.\d(?:\.\d)?)\s+([A-Za-z][A-Za-z0-9\s:,-]{3,79})$")


def _words(text: str) -> int:
    return len(text.split())


def chunk_pages(
    pages: list[dict],
    target_words: int = C.CHUNK_TARGET_WORDS,
    overlap_words: int = C.CHUNK_OVERLAP_WORDS,
) -> list[dict]:
    """Split extracted pages into overlapping sentence-aligned chunks."""
    if target_words <= 0:
        raise ValueError("target_words must be positive")
    if overlap_words < 0:
        raise ValueError("overlap_words cannot be negative")

    chunks: list[dict] = []
    section = "Introduction"
    # Store (sentence_text, page_num) pairs so overlap preserves exact page metadata.
    buf: list[tuple[str, int]] = []

    def flush(carry_overlap: bool = True) -> None:
        nonlocal buf
        if not buf:
            return
        text = " ".join(s for s, _ in buf).strip()
        pages_in_chunk = sorted({pg for _, pg in buf})
        if _words(text) >= 15:
            chunks.append(
                {
                    "id": f"c{len(chunks):03d}",
                    "text": text,
                    "pages": pages_in_chunk,
                    "section": section,
                }
            )
        if not carry_overlap or overlap_words == 0:
            buf = []
            return
        tail: list[tuple[str, int]] = []
        word_count = 0
        for item in reversed(buf):
            item_words = item[0].split()
            if not tail and len(item_words) > overlap_words:
                # Hard-split run-on block: keep only the last overlap_words words.
                tail.insert(0, (" ".join(item_words[-overlap_words:]), item[1]))
                break
            word_count += len(item_words)
            tail.insert(0, item)
            if word_count >= overlap_words:
                break
        buf = tail

    for p in pages:
        # Join hard-wrapped lines into paragraphs, keeping section headings on their own.
        lines = p["text"].split("\n")
        para: list[str] = []
        units: list = []
        for ln in lines:
            if HEAD.match(ln):
                if para:
                    units.append(" ".join(para))
                    para = []
                units.append(("H", ln))
            else:
                para.append(ln)
        if para:
            units.append(" ".join(para))

        for u in units:
            if isinstance(u, tuple):
                flush(carry_overlap=False)
                section = u[1]
                continue

            for sent in SENT.split(u):
                sent = sent.strip()
                if not sent:
                    continue
                # Hard-split overly long run-on lines (formulas, lists) by words.
                if _words(sent) > target_words:
                    words = sent.split()
                    parts = [
                        " ".join(words[i : i + target_words])
                        for i in range(0, len(words), target_words)
                    ]
                else:
                    parts = [sent]

                for part in parts:
                    buf.append((part, p["page"]))
                    if _words(" ".join(s for s, _ in buf)) >= target_words:
                        flush(carry_overlap=True)

    flush(carry_overlap=False)
    return chunks
