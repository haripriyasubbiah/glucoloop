"""Settings, read from environment variables (or a .env file in the project root).

Copy .env.example to .env and fill it in. Never commit .env.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:                                    # optional: load .env if python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

DOCS_DIR = ROOT / "data" / "docs"
INDEX_DIR = ROOT / "data" / "index"
EVAL_DIR = ROOT / "evals"

DATABASE_URL = os.environ.get("DATABASE_URL", "").strip() or f"sqlite:///{(ROOT / 'data' / 'glucoloop.db').as_posix()}"
PROVIDER = os.environ.get("PROVIDER", "gemini").strip().lower()      # "gemini" or "openai"
EMBEDDING_MODEL = (os.environ.get("EMBEDDING_MODEL", "").strip()
                   or ("gemini-embedding-001" if PROVIDER == "gemini" else "text-embedding-3-small"))
TOP_K = int(os.environ.get("TOP_K", "").strip() or "4")
# Below this similarity score the assistant abstains. Tune it using the eval results.
RETRIEVAL_THRESHOLD = float(os.environ.get("RETRIEVAL_THRESHOLD", "").strip() or "0.30")


def chat_model() -> str:
    """The chat model id. Deliberately has no default: model names get retired, so copy a
    current id from Google AI Studio (or the OpenAI docs) into CHAT_MODEL in your .env."""
    name = (os.environ.get("CHAT_MODEL", "") or os.environ.get("OPENAI_MODEL", "")).strip()
    if not name:
        raise RuntimeError("Set CHAT_MODEL in .env (copy a model id from https://ai.google.dev/gemini-api/docs/models).")
    return name


def judge_model() -> str:
    return os.environ.get("JUDGE_MODEL", "").strip() or chat_model()