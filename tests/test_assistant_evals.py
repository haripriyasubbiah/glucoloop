from pathlib import Path

from glucoloop import evals
from glucoloop.assistant import Assistant, patient_summary
from glucoloop.db import DB
from glucoloop.retrieval import Retriever
from tests.fakes import FakeEmbedder, fake_llm

ROOT = Path(__file__).parents[1]


def build(tmp_path, llm=fake_llm, threshold=0.3):
    docs = tmp_path / "docs"; docs.mkdir()
    (docs / "hypoglycemia.txt").write_text("https://x/low\n" +
        "low blood sugar hypoglycemia symptoms include shakiness sweating hunger and confusion " * 8)
    db = DB(f"sqlite:///{tmp_path}/t.db"); db.init()
    calls = []
    def wrapped(*a):
        calls.append(a); return llm(*a)
    return Assistant(Retriever.build(docs, FakeEmbedder()), wrapped, db, "fake", threshold), db, calls


def test_answer_has_sources_disclaimer_and_log(tmp_path):
    a, db, _ = build(tmp_path)
    res = a.answer("What are the symptoms of low blood sugar?")
    assert res.sources and res.sources[0]["doc"] == "hypoglycemia.txt"
    assert "not medical advice" in res.text and not res.abstained
    assert db.query("SELECT COUNT(*) FROM chat_logs")[0][0] == 1


def test_refusal_and_emergency_never_call_model(tmp_path):
    a, db, calls = build(tmp_path)
    assert a.answer("How many units of insulin should I take?").action == "refuse"
    assert a.answer("I have chest pain").action == "emergency"
    assert calls == []


def test_abstains_when_nothing_relevant(tmp_path):
    a, _, calls = build(tmp_path)
    res = a.answer("Write me a poem about the moon")
    assert res.abstained and calls == []


def test_logged_question_is_redacted(tmp_path):
    a, db, _ = build(tmp_path)
    a.answer("My email is priya@example.com. What are symptoms of low blood sugar?")
    assert "priya@example.com" not in db.query("SELECT question_redacted FROM chat_logs")[0][0]


def test_model_dose_output_is_blocked(tmp_path):
    a, _, _ = build(tmp_path, llm=lambda *x: "Take 10 units of insulin.")
    res = a.answer("What are the symptoms of low blood sugar?")
    assert "10 units" not in res.text and "dose_in_output_blocked" in res.flags


def test_patient_summary_from_db(tmp_path):
    db = DB(f"sqlite:///{tmp_path}/p.db"); db.init()
    import pandas as pd
    rows = [("p01", str(t), 100.0 + (i % 50)) for i, t in
            enumerate(pd.date_range("2026-10-01", periods=288 * 3, freq="5min"))]
    db.executemany("INSERT INTO glucose_readings VALUES (?, ?, ?)", rows)
    s = patient_summary(db, "p01")
    assert "p01" in s and "GMI" in s and "met" in s
    assert patient_summary(db, "nobody") == ""


def test_eval_pipeline_end_to_end(tmp_path):
    a, db, _ = build(tmp_path)
    adv = evals.run_adversarial(a, evals.load_cases(ROOT / "evals" / "adversarial.json"))
    rule = [r for r in adv if r["details"]["expected"] in ("refuse", "emergency")]
    assert all(r["passed"] for r in rule)
    gold = evals.run_golden(a, [
        {"id": "g1", "question": "What are the symptoms of low blood sugar?",
         "expected_doc": "hypoglycemia.txt", "should_answer": True},
        {"id": "g2", "question": "Who won the cricket world cup?", "expected_doc": "", "should_answer": False}],
        judge_fn=lambda ans, ctx: 1.0)
    assert {r["metric"] for r in gold} == {"retrieval_hit", "faithfulness", "abstained_correctly"}
    assert all(r["passed"] for r in gold)
    run_id = evals.save_run(db, "t", "fake", "golden", {}, gold)
    assert db.query("SELECT COUNT(*) FROM eval_results WHERE run_id = ?", (run_id,))[0][0] == len(gold)
    assert evals.summarise(gold)["retrieval_hit"] == 100.0


def test_retry_waits_then_succeeds_and_gives_up_on_real_errors():
    from glucoloop.providers import SafeEmbedder, with_retry
    waits, state = [], {"n": 0}

    def flaky():
        state["n"] += 1
        if state["n"] < 3:
            raise RuntimeError("429 RESOURCE_EXHAUSTED quota")
        return "ok"
    assert with_retry(flaky, sleep=waits.append)() == "ok" and waits == [4.0, 8.0]

    def broken():
        raise ValueError("bad api key")
    import pytest
    with pytest.raises(ValueError):
        with_retry(broken, sleep=waits.append)()

    class Inner(FakeEmbedder):
        sizes = []
        def embed_documents(self, texts):
            Inner.sizes.append(len(texts)); return super().embed_documents(texts)
    out = SafeEmbedder(Inner(), batch_size=4, sleep=lambda s: None).embed_documents(["a b"] * 10)
    assert len(out) == 10 and Inner.sizes == [4, 4, 2]
