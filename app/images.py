"""Image metadata loading, embedding index, and relevance selection."""

import json
import os
import re

import numpy as np

from . import config as C
from . import llm


def load_images(
    path: str = C.IMAGES_JSON,
    images_dir: str = C.IMAGES_DIR,
    strict: bool = True,
) -> list[dict]:
    """Load image metadata JSON. When strict=True, verifies every referenced PNG exists."""
    if not os.path.exists(path):
        if strict:
            raise FileNotFoundError(f"Missing image metadata file: {path}")
        return []
    with open(path, "r", encoding="utf-8") as f:
        items = json.load(f)
    available = []
    for it in items:
        img_path = os.path.join(images_dir, it["filename"])
        if os.path.exists(img_path):
            available.append(it)
        elif strict:
            raise FileNotFoundError(f"Missing image file: {img_path}")
    return available


def image_text(it: dict) -> str:
    """Text embedded for each diagram: title + keywords + description."""
    return f"search_document: {it['title']}. {', '.join(it['keywords'])}. {it['description']}"


def build_image_index(items: list[dict]) -> np.ndarray:
    """Compute L2-normalised embeddings for all image metadata records."""
    if not items:
        return np.zeros((0, 0), dtype="float32")
    return llm.embed([image_text(i) for i in items])


def pick_image(
    query: str,
    answer_text: str,
    items: list[dict],
    img_vecs: np.ndarray | None,
    grounded: bool = True,
    min_sim: float = C.IMG_MIN_SIM,
    keyword_bonus: float = C.IMG_KEYWORD_BONUS,
) -> dict | None:
    """Pick ONE best image or None. Score = 0.6*sim(query) + 0.4*sim(answer) + keyword bonus."""
    if not grounded or not items or img_vecs is None or len(img_vecs) == 0:
        return None

    qv = llm.embed(["search_query: " + query, "search_query: " + answer_text[:500]])
    scores = 0.6 * (img_vecs @ qv[0]) + 0.4 * (img_vecs @ qv[1])

    ql = (query + " " + answer_text).lower()
    for j, it in enumerate(items):
        # Small tie-breaker only; word-boundary matching prevents substring noise (e.g. "air" in "chair").
        matches = sum(
            1 for k in it["keywords"] if re.search(rf"\b{re.escape(k.lower())}\b", ql)
        )
        scores[j] += keyword_bonus * matches

    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])
    if best_score < min_sim:
        return None

    chosen = items[best_idx]
    return {
        **chosen,
        "url": f"/static/images/{chosen['filename']}",
        "score": round(best_score, 3),
    }
