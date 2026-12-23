"""Find MIN_SIM: print top-1 cosine similarity for in-scope vs out-of-scope questions.

Usage:
    python -m scripts.calibrate path/to/Sound.pdf
"""

import sys

import numpy as np

from app import chunker, config as C, extract, llm

IN_SCOPE = [
    "How is sound produced?",
    "What is frequency?",
    "Why can't sound travel in vacuum?",
    "What is an echo?",
    "What are ultrasound uses?",
]

OUT_OF_SCOPE = [
    "Who won the cricket world cup?",
    "How do I bake a cake?",
    "What is the capital of France?",
    "Explain photosynthesis",
    "Write a python loop",
]


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.calibrate path/to/Sound.pdf")
        sys.exit(1)

    pages = extract.extract_pages(sys.argv[1])
    chunks = chunker.chunk_pages(pages)
    vecs = np.vstack(
        [
            llm.embed(["search_document: " + c["text"] for c in chunks[i : i + C.EMBED_BATCH_SIZE]])
            for i in range(0, len(chunks), C.EMBED_BATCH_SIZE)
        ]
    )

    def top_sim(query: str) -> float:
        q = llm.embed(["search_query: " + query])[0]
        return float((vecs @ q).max())

    in_scores = [top_sim(q) for q in IN_SCOPE]
    out_scores = [top_sim(q) for q in OUT_OF_SCOPE]

    print(f"Pages: {len(pages)}, Chunks: {len(chunks)}")
    print("in-scope :", [round(x, 3) for x in in_scores], f"(min={min(in_scores):.3f})")
    print("out-scope:", [round(x, 3) for x in out_scores], f"(max={max(out_scores):.3f})")
    suggested = (min(in_scores) + max(out_scores)) / 2
    print(f"suggested MIN_SIM ~ {suggested:.2f}")
    if min(in_scores) <= max(out_scores):
        print("WARNING: min(in-scope) <= max(out-of-scope) -> revisit extraction/chunking!")


if __name__ == "__main__":
    main()
