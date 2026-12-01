"""Retrieval: find the passages most relevant to a question.

HOW IT WORKS (explain it like this)
    1. Split each source document into overlapping chunks of about 180 words.
    2. Turn every chunk into a vector with an embedding model (a list of numbers where
       similar meanings sit close together).
    3. Turn the question into a vector too.
    4. Cosine similarity = how closely two vectors point the same way (1 = same direction).
       Return the chunks with the highest similarity.
    5. If even the best chunk scores below a threshold, the assistant abstains instead of guessing.

I wrote this with numpy, not a vector database, so every step is visible. For a few hundred
chunks it is instant. The embedder is passed in, so tests use a fake one with no network.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Chunk:
    doc: str          # file name, e.g. hypoglycemia.txt
    url: str          # where the text came from
    text: str


@dataclass
class Hit:
    chunk: Chunk
    score: float


def load_docs(folder: Path) -> list[tuple[str, str, str]]:
    """Read every .txt file. Line 1 may be the source URL (optionally 'SOURCE: <url>')."""
    docs = []
    for path in sorted(Path(folder).glob("*.txt")):
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        url, body = "", lines
        if lines and (lines[0].lower().startswith("source:") or lines[0].startswith("http")):
            url, body = lines[0].split(":", 1)[1].strip() if lines[0].lower().startswith("source:") \
                else lines[0].strip(), lines[1:]
        docs.append((path.name, url, "\n".join(body)))
    return docs


def chunk_text(text: str, size: int = 180, overlap: int = 40) -> list[str]:
    """Word-based chunks; consecutive chunks share `overlap` words so no sentence is cut off cold."""
    words = text.split()
    if not words:
        return []
    step = max(size - overlap, 1)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step)
            if len(words[i:i + size]) >= 20 or i == 0]


class Retriever:
    def __init__(self, chunks: list[Chunk], matrix: np.ndarray, embedder):
        self.chunks = chunks
        self.matrix = matrix / np.clip(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9, None)
        self.embedder = embedder

    @classmethod
    def build(cls, docs_dir: Path, embedder, model_name: str = "", cache_dir: Path | None = None,
              size: int = 180, overlap: int = 40) -> "Retriever":
        chunks = [Chunk(name, url, piece)
                  for name, url, text in load_docs(docs_dir)
                  for piece in chunk_text(text, size, overlap)]
        if not chunks:
            raise RuntimeError(f"No .txt documents found in {docs_dir}")

        digest = hashlib.sha1((model_name + str(size) + str(overlap) +
                               "".join(c.text for c in chunks)).encode()).hexdigest()
        if cache_dir:
            cache_dir = Path(cache_dir)
            meta, npz = cache_dir / "meta.json", cache_dir / "vectors.npy"
            if meta.exists() and npz.exists() and json.loads(meta.read_text())["digest"] == digest:
                return cls(chunks, np.load(npz), embedder)

        matrix = np.array(embedder.embed_documents([c.text for c in chunks]), dtype=float)
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(npz, matrix)
            meta.write_text(json.dumps({"digest": digest, "chunks": len(chunks)}))
        return cls(chunks, matrix, embedder)

    def search(self, query: str, k: int = 4) -> list[Hit]:
        q = np.array(self.embedder.embed_query(query), dtype=float)
        q = q / max(np.linalg.norm(q), 1e-9)
        scores = self.matrix @ q
        order = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in order]
