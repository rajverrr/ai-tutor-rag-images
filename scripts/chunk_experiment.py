"""Compare chunk sizes (80, 140, 250 words) on retrieval quality using tests/golden.json.

Usage:
    python -m scripts.chunk_experiment path/to/Sound.pdf
"""

import json
import sys

import numpy as np

from app import chunker, config as C, extract, llm, rag


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.chunk_experiment path/to/Sound.pdf")
        sys.exit(1)

    pages = extract.extract_pages(sys.argv[1])
    with open("tests/golden.json", "r", encoding="utf-8") as f:
        gold = json.load(f)

    in_scope = [g for g in gold if not g.get("expect_refusal") and g.get("expect_words")]

    print(f"{'target_words':>12} {'chunks':>8} {'avg_words':>10} {'ret_hit@4':>11} {'avg_top_in':>11} {'max_top_out':>12}")
    print("-" * 72)

    out_scope = [g for g in gold if g.get("expect_refusal")]
    for target in (80, 140, 250):
        overlap = max(15, round(target * 0.2))
        chunks = chunker.chunk_pages(pages, target_words=target, overlap_words=overlap)
        vecs = np.vstack(
            [
                llm.embed(["search_document: " + c["text"] for c in chunks[i : i + C.EMBED_BATCH_SIZE]])
                for i in range(0, len(chunks), C.EMBED_BATCH_SIZE)
            ]
        )
        avg_words = sum(len(c["text"].split()) for c in chunks) / max(1, len(chunks))

        hits_ok = 0
        top_in_scores = []
        for g in in_scope:
            hits = rag.retrieve(g["q"], chunks, vecs, k=C.TOP_K)
            top_in_scores.append(hits[0][1])
            combined = " ".join(chunks[i]["text"].lower() for i, _ in hits)
            if any(w.lower() in combined for w in g["expect_words"]):
                hits_ok += 1

        max_out = max(rag.retrieve(g["q"], chunks, vecs, k=1)[0][1] for g in out_scope) if out_scope else 0.0
        print(
            f"{target:>12} {len(chunks):>8} {avg_words:>10.1f} "
            f"{hits_ok:>5}/{len(in_scope):<5} {np.mean(top_in_scores):>11.3f} {max_out:>12.3f}"
        )


if __name__ == "__main__":
    main()
