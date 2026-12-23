"""Evaluate RAG gating, expected keywords, and image selection on tests/golden.json.

Usage:
    python -m scripts.eval path/to/Sound.pdf
"""

import json
import sys

import numpy as np

from app import chunker, config as C, extract, images, llm, rag


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.eval path/to/Sound.pdf")
        sys.exit(1)

    pdf_path = sys.argv[1]
    pages = extract.extract_pages(pdf_path)
    chunks = chunker.chunk_pages(pages)
    vecs = np.vstack(
        [
            llm.embed(["search_document: " + c["text"] for c in chunks[i : i + C.EMBED_BATCH_SIZE]])
            for i in range(0, len(chunks), C.EMBED_BATCH_SIZE)
        ]
    )

    items = images.load_images(strict=False)
    img_vecs = images.build_image_index(items) if items else None

    with open("tests/golden.json", "r", encoding="utf-8") as f:
        gold = json.load(f)

    ok_gate = 0
    ok_words = 0
    word_checks = 0
    ok_img = 0

    print(f"Running {len(gold)} golden questions | MIN_SIM={C.MIN_SIM} | IMG_MIN_SIM={C.IMG_MIN_SIM}")
    print(f"{'question':52} {'top':>5} {'grounded':>8} {'image':>8} {'words':>7} {'status'}")
    print("-" * 96)

    for g in gold:
        res = rag.answer(g["q"], chunks, vecs)
        img = images.pick_image(g["q"], res["answer"], items, img_vecs, grounded=res["grounded"])
        img_id = img["id"] if img else None

        gate_ok = (not res["grounded"]) if g.get("expect_refusal") else res["grounded"]
        img_ok = img_id == g.get("expect_image")

        words_label = "-"
        if g.get("expect_words"):
            word_checks += 1
            ans_l = res["answer"].lower()
            hit_any = any(w.lower() in ans_l for w in g["expect_words"])
            if hit_any:
                ok_words += 1
            words_label = "OK" if hit_any else "MISS"

        ok_gate += int(gate_ok)
        ok_img += int(img_ok)
        status = "OK" if (gate_ok and img_ok and words_label != "MISS") else "CHECK"
        print(
            f"{g['q'][:51]:52} {res['top_score']:5.2f} {str(res['grounded']):>8} "
            f"{str(img_id):>8} {words_label:>7} {status}"
        )

    print("-" * 96)
    print(f"answer-gating : {ok_gate}/{len(gold)} ({ok_gate / len(gold) * 100:.1f}%)")
    if word_checks:
        print(f"keyword-match : {ok_words}/{word_checks} ({ok_words / word_checks * 100:.1f}%)")
    print(f"image-match   : {ok_img}/{len(gold)} ({ok_img / len(gold) * 100:.1f}%)")


if __name__ == "__main__":
    main()
