"""Minimal client for a local Ollama server (embeddings and chat). No API key, no paid calls."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import httpx

URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("RAG_CHAT_MODEL", "qwen2.5:3b")
CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache" / "ollama"

# nomic-embed-text was trained with these prefixes; leaving them out hurts retrieval.
PREFIX = {"document": "search_document: ", "query": "search_query: "}


def embed(texts: list[str], kind: str, batch: int = 32) -> list[list[float]]:
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch):
        r = httpx.post(f"{URL}/api/embed", timeout=600, json={
            "model": EMBED_MODEL, "input": [PREFIX[kind] + t for t in texts[i:i + batch]]})
        r.raise_for_status()
        vectors += r.json()["embeddings"]
    return vectors


def chat(system: str, user: str, use_cache: bool = False) -> str:
    """Deterministic settings (temperature 0, fixed seed). The cache is for evaluation runs only."""
    body = {
        "model": CHAT_MODEL,
        "stream": False,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 300},
    }
    cached = CACHE_DIR / f"{hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()}.json"
    if use_cache and cached.exists():
        return json.loads(cached.read_text())["content"]
    r = httpx.post(f"{URL}/api/chat", json=body, timeout=600)
    r.raise_for_status()
    content = r.json()["message"]["content"]
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps({"content": content}))
    return content
