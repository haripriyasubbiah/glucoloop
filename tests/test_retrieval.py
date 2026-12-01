from glucoloop.retrieval import Retriever, chunk_text, load_docs
from tests.fakes import FakeEmbedder


def write_docs(folder):
    folder.mkdir(exist_ok=True)
    (folder / "low.txt").write_text("SOURCE: https://example.org/low\n" +
                                    "low blood sugar hypoglycemia symptoms shaking sweating hunger " * 10)
    (folder / "cgm.txt").write_text("https://example.org/cgm\n" +
                                    "continuous glucose monitor sensor under skin readings every five minutes " * 10)


def test_chunking_overlaps_and_covers():
    words = [f"w{i}" for i in range(400)]
    chunks = chunk_text(" ".join(words), size=100, overlap=20)
    assert chunks[0].split()[-20:] == chunks[1].split()[:20]
    assert "w399" in chunks[-1]
    assert chunk_text("") == []


def test_url_parsing(tmp_path):
    write_docs(tmp_path)
    docs = {name: (url, body) for name, url, body in load_docs(tmp_path)}
    assert docs["low.txt"][0] == "https://example.org/low"
    assert docs["cgm.txt"][0] == "https://example.org/cgm"
    assert not docs["low.txt"][1].startswith("SOURCE")


def test_search_finds_right_doc_and_scores_unrelated_lower(tmp_path):
    write_docs(tmp_path)
    r = Retriever.build(tmp_path, FakeEmbedder())
    hits = r.search("what are the symptoms of low blood sugar", 2)
    assert hits[0].chunk.doc == "low.txt" and hits[0].score > hits[1].score
    assert r.search("quantum chromodynamics lattice", 1)[0].score < 0.1


def test_cache_is_reused_and_invalidated(tmp_path):
    docs, cache = tmp_path / "docs", tmp_path / "idx"
    write_docs(docs)

    class Counting(FakeEmbedder):
        calls = 0
        def embed_documents(self, texts):
            Counting.calls += 1
            return super().embed_documents(texts)

    Retriever.build(docs, Counting(), "m", cache); Retriever.build(docs, Counting(), "m", cache)
    assert Counting.calls == 1
    (docs / "low.txt").write_text("changed text " * 30)
    Retriever.build(docs, Counting(), "m", cache)
    assert Counting.calls == 2
