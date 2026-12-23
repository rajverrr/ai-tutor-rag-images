"""Centralized settings loaded from environment variables."""

import os

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
FAKE_MODELS = os.getenv("FAKE_MODELS", "0") == "1"  # offline dry-run for tests

TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.68"))  # tuned via scripts/calibrate.py on Sound.pdf
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.70"))  # tuned via scripts/eval.py on Sound.pdf
IMG_KEYWORD_BONUS = float(os.getenv("IMG_KEYWORD_BONUS", "0.03"))

CHUNK_TARGET_WORDS = int(os.getenv("CHUNK_TARGET_WORDS", "140"))
CHUNK_OVERLAP_WORDS = int(os.getenv("CHUNK_OVERLAP_WORDS", "30"))
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "16"))

MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))
DATA_DIR = os.getenv("DATA_DIR", "data")
IMAGES_JSON = os.getenv("IMAGES_JSON", "data/images.json")
IMAGES_DIR = os.getenv("IMAGES_DIR", "static/images")
