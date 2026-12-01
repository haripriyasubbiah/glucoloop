"""Run this FIRST. It checks each moving part and tells you exactly what to fix.

Run from the project root:   python scripts/smoke.py
"""

import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from glucoloop import config

failures = []


def check(name, fn):
    try:
        detail = fn()
        print(f"PASS  {name}" + (f"  ->  {detail}" if detail else ""))
    except Exception as e:                       # show the real error, then keep going
        failures.append(name)
        print(f"FAIL  {name}  ->  {type(e).__name__}: {e}")
        if os.environ.get("VERBOSE"):
            traceback.print_exc()


def key():
    var = "GOOGLE_API_KEY" if config.PROVIDER == "gemini" else "OPENAI_API_KEY"
    assert os.environ.get(var, "").strip() or (var == "GOOGLE_API_KEY" and os.environ.get("GEMINI_API_KEY")), \
        f"{var} missing in .env"
    return f"provider = {config.PROVIDER}"


def docs():
    n = len(list(config.DOCS_DIR.glob("*.txt")))
    assert n >= 5, f"only {n} .txt files in data/docs (need the 8 source pages)"
    return f"{n} documents"


def database():
    from glucoloop.db import DB
    db = DB(); db.init()
    return f"{db.kind}, {db.query('SELECT COUNT(*) FROM glucose_readings')[0][0]} readings loaded"


def embeddings():
    from glucoloop.providers import get_embedder
    v = get_embedder().embed_query("test")
    return f"{config.EMBEDDING_MODEL}, {len(v)} dimensions"


def chat():
    from glucoloop.assistant import make_llm_fn
    out = make_llm_fn(config.chat_model())("What is A1C?", "[S1] A1C is a blood test showing average "
                                           "blood sugar over about 3 months.", "")
    return f"{config.chat_model()} replied: {out[:80]!r}"


def retrieval():
    from glucoloop.providers import get_embedder
    from glucoloop.retrieval import Retriever
    emb = get_embedder()
    r = Retriever.build(config.DOCS_DIR, emb, config.EMBEDDING_MODEL, config.INDEX_DIR)
    hit = r.search("What are the symptoms of low blood sugar?", 1)[0]
    return f"{len(r.chunks)} chunks; top hit {hit.chunk.doc} (score {hit.score:.2f})"


for name, fn in [("API key", key), ("Source documents", docs), ("Database", database),
                 ("Embeddings (via LangChain)", embeddings), ("Chat model (via LangChain)", chat),
                 ("Retrieval", retrieval)]:
    check(name, fn)

print("\nALL GOOD" if not failures else f"\n{len(failures)} problem(s): {', '.join(failures)}")
