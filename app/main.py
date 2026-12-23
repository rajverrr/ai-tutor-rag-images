"""FastAPI backend for the RAG-Based AI Tutor with automatic image retrieval."""

import logging
import os
import tempfile
import uuid

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import chunker
from . import config as C
from . import extract
from . import images
from . import llm
from . import rag
from . import store

logger = logging.getLogger(__name__)

app = FastAPI(title="AI Tutor (RAG + Images)", version="1.0.0")
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load image metadata safely so server can start cleanly even before PNG assets are copied in.
IMAGES = images.load_images(strict=False)
IMG_VECS: np.ndarray | None = None  # built lazily on first chat call


def _reload_images_if_needed() -> None:
    """Allow newly added PNGs under static/images/ to be picked up without crashing."""
    global IMAGES, IMG_VECS
    if not IMAGES:
        loaded = images.load_images(strict=False)
        if loaded:
            IMAGES = loaded
            IMG_VECS = None


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "images_loaded": len(IMAGES),
        "config": {
            "embed_model": C.EMBED_MODEL,
            "chat_model": C.CHAT_MODEL,
            "top_k": C.TOP_K,
            "min_sim": C.MIN_SIM,
            "img_min_sim": C.IMG_MIN_SIM,
            "chunk_target_words": C.CHUNK_TARGET_WORDS,
            "chunk_overlap_words": C.CHUNK_OVERLAP_WORDS,
        },
        "llm": llm.health_check(),
    }


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are accepted")

    data = await file.read()
    if len(data) > C.MAX_PDF_MB * 1024 * 1024:
        raise HTTPException(413, f"PDF larger than {C.MAX_PDF_MB} MB")

    # Verify PDF magic bytes, not just the file extension.
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a real PDF")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name

    try:
        pages = extract.extract_pages(tmp_path)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    chunks = chunker.chunk_pages(pages)
    if not chunks:
        raise HTTPException(422, "No usable text found")

    try:
        vecs = [
            llm.embed(["search_document: " + c["text"] for c in chunks[i : i + C.EMBED_BATCH_SIZE]])
            for i in range(0, len(chunks), C.EMBED_BATCH_SIZE)
        ]
    except llm.LLMUnavailableError as e:
        raise HTTPException(503, str(e)) from e

    # Each upload gets a unique topicId (simple, isolated, prevents cross-session overwrites).
    topic_id = uuid.uuid4().hex[:12]
    store.save(topic_id, chunks, np.vstack(vecs), filename=filename, page_count=len(pages))
    return {"topicId": topic_id, "pages": len(pages), "chunks": len(chunks), "filename": filename}


class ChatIn(BaseModel):
    topicId: str
    question: str = Field(min_length=2, max_length=500)


@app.post("/chat")
def chat(body: ChatIn):
    global IMG_VECS
    try:
        topic_data = store.load(body.topicId)
    except ValueError as e:
        raise HTTPException(400, "Invalid topicId") from e

    if topic_data is None:
        raise HTTPException(404, "Unknown topicId - upload a PDF first")

    q = body.question.strip()
    if len(q) < 2:
        raise HTTPException(422, "Question must be at least 2 characters")

    chunks, vecs = topic_data
    try:
        res = rag.answer(q, chunks, vecs)
        _reload_images_if_needed()
        if IMAGES and IMG_VECS is None:
            IMG_VECS = images.build_image_index(IMAGES)
        img = images.pick_image(q, res["answer"], IMAGES, IMG_VECS, grounded=res["grounded"])
    except llm.LLMUnavailableError as e:
        raise HTTPException(503, str(e)) from e

    return {
        "answer": res["answer"],
        "image": img,
        "sources": res["sources"],
        "debug": {"top_score": round(res["top_score"], 3), "grounded": res["grounded"]},
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    try:
        topic_data = store.load(topic_id)
    except ValueError as e:
        raise HTTPException(400, "Invalid topicId") from e

    if topic_data is None:
        raise HTTPException(404, "Unknown topicId")

    _reload_images_if_needed()
    return [{**it, "url": f"/static/images/{it['filename']}"} for it in IMAGES]
