"""Offline stand-ins so tests need no network or API key."""
import re
import zlib

import numpy as np


class FakeEmbedder:
    """Hashed bag-of-words vectors: texts sharing words get similar vectors."""
    DIM = 256

    def _vec(self, text):
        v = np.zeros(self.DIM)
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            v[zlib.crc32(w.encode()) % self.DIM] += 1
        return v

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def fake_llm(question, context, patient_summary):
    return "Low blood sugar can cause shakiness and sweating [S1]."
