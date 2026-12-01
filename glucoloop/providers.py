"""Which LLM service to use (Gemini by default, OpenAI optional) in ONE place.

The rest of the code only calls get_chat_model() and get_embedder(), so switching
provider is a .env change: PROVIDER=gemini or PROVIDER=openai.

Free tiers have low per-minute limits, so every call is retried with a growing
pause when the service answers "too many requests" (HTTP 429 / quota).
"""

from __future__ import annotations

import time

from . import config

_RETRY_WORDS = ("429", "quota", "resource_exhausted", "rate limit", "rate_limit",
                "unavailable", "503", "overloaded", "timeout", "timed out")


def with_retry(fn, tries: int = 6, first_wait: float = 4.0, sleep=time.sleep):
    """Call fn(); on a rate-limit style error wait 4, 8, 16, ... seconds (max 60) and try again."""
    def run(*args, **kwargs):
        wait = first_wait
        for attempt in range(tries):
            try:
                return fn(*args, **kwargs)
            except Exception as e:                       # noqa: BLE001 - provider errors vary
                retryable = any(w in str(e).lower() for w in _RETRY_WORDS)
                if not retryable or attempt == tries - 1:
                    raise
                sleep(wait)
                wait = min(wait * 2, 60)
    return run


class SafeEmbedder:
    """Wraps a LangChain embeddings object: small batches + retry (kind to free-tier limits)."""

    def __init__(self, inner, batch_size: int = 16, sleep=time.sleep, pause: float = 1.0):
        self.inner, self.batch_size, self.sleep, self.pause = inner, batch_size, sleep, pause
        self._docs = with_retry(inner.embed_documents, sleep=sleep)
        self._query = with_retry(inner.embed_query, sleep=sleep)

    def embed_documents(self, texts):
        out = []
        for i in range(0, len(texts), self.batch_size):
            out += self._docs(texts[i:i + self.batch_size])
            if i + self.batch_size < len(texts):
                self.sleep(self.pause)
        return out

    def embed_query(self, text):
        return self._query(text)


def get_chat_model(model_name: str):
    if config.PROVIDER == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model_name, max_retries=0)   # our own retry handles it
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=model_name, max_retries=0)


def get_embedder() -> SafeEmbedder:
    if config.PROVIDER == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        inner = GoogleGenerativeAIEmbeddings(model=config.EMBEDDING_MODEL)
    else:
        from langchain_openai import OpenAIEmbeddings
        inner = OpenAIEmbeddings(model=config.EMBEDDING_MODEL)
    return SafeEmbedder(inner)
