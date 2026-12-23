"""Thin wrappers over Ollama. FAKE_MODELS=1 gives a deterministic offline stand-in for tests."""

import hashlib
import re

import httpx
import numpy as np

from . import config as C

DIM = 256


class LLMUnavailableError(RuntimeError):
    """Raised when Ollama is unreachable, times out, or returns an error."""


def _fake_embed(text: str) -> np.ndarray:
    v = np.zeros(DIM, dtype="float32")
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if len(w) < 3:
            continue
        idx = int(hashlib.md5(w.encode("utf-8")).hexdigest(), 16) % DIM
        v[idx] += 1.0
    return v


def embed(texts: list[str]) -> np.ndarray:
    """Return L2-normalised float32 matrix (n, d). Normalised => dot product == cosine."""
    if not texts:
        return np.zeros((0, DIM), dtype="float32")

    if C.FAKE_MODELS:
        m = np.stack([_fake_embed(t) for t in texts])
    else:
        # nomic-embed-text expects task prefixes; callers add 'search_document: ' / 'search_query: '
        try:
            r = httpx.post(
                f"{C.OLLAMA_URL}/api/embed",
                json={"model": C.EMBED_MODEL, "input": texts},
                timeout=120,
            )
            r.raise_for_status()
            m = np.array(r.json()["embeddings"], dtype="float32")
        except (httpx.ConnectError, httpx.TimeoutException) as e:
            raise LLMUnavailableError(
                f"Cannot reach Ollama at {C.OLLAMA_URL}. Make sure 'ollama serve' is running."
            ) from e
        except httpx.HTTPStatusError as e:
            detail = e.response.text.strip()[:200]
            raise LLMUnavailableError(
                f"Ollama embedding error ({e.response.status_code}): {detail}"
            ) from e

    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


def chat(system: str, user: str) -> str:
    """Send a grounded chat request to Ollama and return the assistant reply."""
    if C.FAKE_MODELS:
        return "[fake-llm] " + user[-200:]

    try:
        r = httpx.post(
            f"{C.OLLAMA_URL}/api/chat",
            timeout=180,
            json={
                "model": C.CHAT_MODEL,
                "stream": False,
                "options": {"temperature": 0.2, "num_ctx": 4096},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip()
    except (httpx.ConnectError, httpx.TimeoutException) as e:
        raise LLMUnavailableError(
            f"Cannot reach Ollama at {C.OLLAMA_URL}. Make sure 'ollama serve' is running."
        ) from e
    except httpx.HTTPStatusError as e:
        detail = e.response.text.strip()[:200]
        raise LLMUnavailableError(
            f"Ollama chat error ({e.response.status_code}): {detail}"
        ) from e


def health_check() -> dict:
    """Check whether Ollama is reachable and which configured models are available."""
    if C.FAKE_MODELS:
        return {"mode": "fake", "ollama_reachable": True, "models": []}
    try:
        r = httpx.get(f"{C.OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
        models = [m.get("name", "") for m in r.json().get("models", [])]
        return {"mode": "ollama", "ollama_reachable": True, "models": models}
    except httpx.HTTPError:
        return {"mode": "ollama", "ollama_reachable": False, "models": []}
