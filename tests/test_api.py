"""API integration tests covering core happy paths and edge cases using FAKE_MODELS=1."""

import io

import pymupdf
import pytest
from fastapi.testclient import TestClient


def _make_sample_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    text = (
        "11.1 Production of Sound\n"
        "Sound is produced when an object vibrates. When a school bell is struck, "
        "it vibrates back and forth and makes sound waves travel through the air. "
        "A stretched rubber band vibrates when plucked and produces sound. "
        "In humans, sound is produced by the voice box or larynx using vocal cords.\n\n"
        "11.2 Propagation of Sound\n"
        "Sound travels through a medium as a longitudinal wave with alternating regions "
        "of compression (high pressure) and rarefaction (low pressure). Sound cannot "
        "travel through a vacuum. Reflection of sound causes echoes when sound bounces "
        "off a hard surface."
    )
    page.insert_text((72, 72), text, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_blank_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    doc.new_page()  # No extractable text (simulates scanned/image-only PDF)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODELS", "1")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))

    # Reload config-dependent modules so monkeypatched env vars apply cleanly.
    from app import config as C
    from app import main, store

    monkeypatch.setattr(C, "FAKE_MODELS", True)
    monkeypatch.setattr(C, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(C, "MIN_SIM", 0.25)
    store.clear_cache()

    return TestClient(main.app)


def test_upload_and_chat_and_images(client):
    pdf_bytes = _make_sample_pdf_bytes()
    r = client.post("/upload", files={"file": ("sound.pdf", io.BytesIO(pdf_bytes), "application/pdf")})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["pages"] == 1
    assert data["chunks"] >= 1
    topic_id = data["topicId"]

    # Persistence across cache clear (simulates server restart).
    from app import store

    store.clear_cache()

    r_imgs = client.get(f"/images/{topic_id}")
    assert r_imgs.status_code == 200
    assert isinstance(r_imgs.json(), list)

    r_chat = client.post("/chat", json={"topicId": topic_id, "question": "How is sound produced by a school bell?"})
    assert r_chat.status_code == 200, r_chat.text
    body = r_chat.json()
    assert "answer" in body
    assert "sources" in body
    assert "debug" in body

    r_refuse = client.post("/chat", json={"topicId": topic_id, "question": "Who won the cricket world cup?"})
    assert r_refuse.status_code == 200
    refusal = r_refuse.json()
    assert refusal["answer"] == "I couldn't find that in this chapter."
    assert refusal["image"] is None
    assert refusal["debug"]["grounded"] is False


def test_upload_rejects_fake_pdf_extension(client):
    r = client.post("/upload", files={"file": ("notes.txt", io.BytesIO(b"hello world"), "text/plain")})
    assert r.status_code == 400


def test_upload_rejects_fake_pdf_magic_bytes(client):
    r = client.post("/upload", files={"file": ("fake.pdf", io.BytesIO(b"not a real pdf"), "application/pdf")})
    assert r.status_code == 400
    assert "real PDF" in r.json()["detail"]


def test_upload_rejects_scanned_pdf(client):
    r = client.post("/upload", files={"file": ("scan.pdf", io.BytesIO(_make_blank_pdf_bytes()), "application/pdf")})
    assert r.status_code == 422
    assert "scanned" in r.json()["detail"].lower()


def test_upload_rejects_oversized_pdf(client, monkeypatch):
    from app import config as C

    monkeypatch.setattr(C, "MAX_PDF_MB", 0)
    r = client.post("/upload", files={"file": ("big.pdf", io.BytesIO(b"%PDF-1.4 tiny"), "application/pdf")})
    assert r.status_code == 413


def test_chat_validation_and_unknown_topic(client):
    assert client.post("/chat", json={"topicId": "../../etc", "question": "What is sound?"}).status_code == 400
    assert client.post("/chat", json={"topicId": "nonexistent1", "question": "What is sound?"}).status_code == 404
    assert client.post("/chat", json={"topicId": "nonexistent1", "question": ""}).status_code == 422
    assert client.post("/chat", json={"topicId": "nonexistent1", "question": "   "}).status_code == 404
    assert client.post("/chat", json={"topicId": "nonexistent1", "question": "a" * 501}).status_code == 422
    assert client.get("/images/bad-id!").status_code == 400
    assert client.get("/images/../../etc").status_code in (400, 404)
    assert client.get("/images/nonexistent1").status_code == 404


def test_whitespace_question_returns_422_for_valid_topic(client):
    pdf_bytes = _make_sample_pdf_bytes()
    topic_id = client.post("/upload", files={"file": ("sound.pdf", io.BytesIO(pdf_bytes), "application/pdf")}).json()[
        "topicId"
    ]
    r = client.post("/chat", json={"topicId": topic_id, "question": "     "})
    assert r.status_code == 422


def test_duplicate_upload_creates_distinct_topic_ids(client):
    pdf_bytes = _make_sample_pdf_bytes()
    t1 = client.post("/upload", files={"file": ("sound.pdf", io.BytesIO(pdf_bytes), "application/pdf")}).json()[
        "topicId"
    ]
    t2 = client.post("/upload", files={"file": ("sound.pdf", io.BytesIO(pdf_bytes), "application/pdf")}).json()[
        "topicId"
    ]
    assert t1 != t2


def test_ollama_unavailable_returns_503(client, monkeypatch):
    from app import llm

    def boom(*args, **kwargs):
        raise llm.LLMUnavailableError("Cannot reach Ollama")

    monkeypatch.setattr(llm, "embed", boom)
    pdf_bytes = _make_sample_pdf_bytes()
    r = client.post("/upload", files={"file": ("sound.pdf", io.BytesIO(pdf_bytes), "application/pdf")})
    assert r.status_code == 503
    assert "Ollama" in r.json()["detail"]
