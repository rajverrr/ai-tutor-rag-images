"""Per-topic persistence: data/<topicId>/{chunks.json, vectors.npy, meta.json}."""

import json
import os
from datetime import datetime, timezone

import numpy as np

from . import config as C

_cache: dict[str, tuple[list[dict], np.ndarray]] = {}


def tdir(topic_id: str) -> str:
    """Resolve and validate a topic directory (blocks path traversal like '../../etc')."""
    if not topic_id or not topic_id.isalnum():
        raise ValueError("Invalid topicId")
    return os.path.join(C.DATA_DIR, topic_id)


def save(
    topic_id: str,
    chunks: list[dict],
    vectors: np.ndarray,
    filename: str = "",
    page_count: int = 0,
) -> None:
    d = tdir(topic_id)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    np.save(os.path.join(d, "vectors.npy"), vectors)
    meta = {
        "topicId": topic_id,
        "filename": filename,
        "pages": page_count,
        "chunks": len(chunks),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    _cache[topic_id] = (chunks, vectors)


def load(topic_id: str) -> tuple[list[dict], np.ndarray] | None:
    d = tdir(topic_id)
    if topic_id in _cache:
        return _cache[topic_id]
    chunks_path = os.path.join(d, "chunks.json")
    vectors_path = os.path.join(d, "vectors.npy")
    if not (os.path.exists(chunks_path) and os.path.exists(vectors_path)):
        return None
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    vectors = np.load(vectors_path)
    obj = (chunks, vectors)
    _cache[topic_id] = obj
    return obj


def clear_cache() -> None:
    """Clear the in-memory topic cache (useful for testing disk persistence)."""
    _cache.clear()
