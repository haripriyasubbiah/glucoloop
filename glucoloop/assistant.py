"""The assistant: ties guardrails, retrieval, patient metrics, the LangChain chain and logging together.

REQUEST FLOW (this is the architecture diagram in words)
    question
      -> guardrails.check_input   (mask PII; emergency / refusal rules; may stop here, no model call)
      -> retrieval.search         (top passages; if best score < threshold -> abstain, no model call)
      -> patient summary          (numbers computed by metrics.py, never by the model)
      -> LangChain chain          (prompt | chat model | StrOutputParser)
      -> guardrails.check_output  (block dose numbers, add disclaimer)
      -> log to the database      (question already redacted)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from . import config, guardrails
from .metrics import glucose_metrics, targets_report

SYSTEM_PROMPT = (
    "You are GlucoLoop, an educational assistant about diabetes and glucose data. Rules: "
    "1) Use ONLY the numbered SOURCES and the PATIENT DATA provided. "
    "2) If they do not contain the answer, reply exactly: I don't have a reliable source for that. "
    "3) Cite sources like [S1] after each claim. "
    "4) Numbers in PATIENT DATA were computed by code: quote them exactly and never recalculate them. "
    "5) Never give medicine doses, never diagnose, never tell anyone to change treatment. "
    "6) Be brief: at most 120 words."
)
HUMAN_TEMPLATE = "SOURCES:\n{context}\n\nPATIENT DATA:\n{patient_summary}\n\nQUESTION: {question}"

ABSTAIN_MESSAGE = ("I don't have a reliable source for that. I can help with diabetes basics, "
                   "low or high blood sugar, A1C, glucose monitoring and diet.")


def make_llm_fn(model_name: str):
    """Build the LangChain chain and return a plain function (question, context, summary) -> text."""
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from .providers import get_chat_model, with_retry

    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", HUMAN_TEMPLATE)])
    chain = prompt | get_chat_model(model_name) | StrOutputParser()   # the LangChain pipeline
    invoke = with_retry(chain.invoke)

    def run(question: str, context: str, patient_summary: str) -> str:
        return invoke({"question": question, "context": context,
                             "patient_summary": patient_summary or "(none selected)"})
    return run


def patient_summary(db, patient_id: str) -> str:
    """Plain-text metrics for one patient, computed by code from the database."""
    rows = db.query("SELECT ts, glucose_mgdl FROM glucose_readings WHERE patient_id = ? ORDER BY ts",
                    (patient_id,))
    if not rows:
        return ""
    series = pd.Series([r[1] for r in rows], dtype=float)
    m = glucose_metrics(series)
    lines = [f"Patient {patient_id}, {len(rows) / 288:.0f} days of CGM data: "
             f"mean {m['mean']:.0f} mg/dL, GMI {m['gmi']:.1f}%, CV {m['cv_pct']:.0f}%."]
    for row in targets_report(m):
        lines.append(f"- {row['name']}: {row['value']:.1f}% (target {row['target']}): "
                     f"{'met' if row['met'] else 'NOT met'}")
    return "\n".join(lines)


@dataclass
class Result:
    text: str
    action: str                      # allow / refuse / emergency
    flags: list[str] = field(default_factory=list)
    abstained: bool = False
    sources: list[dict] = field(default_factory=list)
    context: str = ""
    model: str = ""
    latency_ms: int = 0


class Assistant:
    def __init__(self, retriever, llm_fn, db=None, model_name: str = "",
                 threshold: float | None = None, k: int | None = None):
        self.retriever, self.llm_fn, self.db, self.model_name = retriever, llm_fn, db, model_name
        self.threshold = config.RETRIEVAL_THRESHOLD if threshold is None else threshold
        self.k = config.TOP_K if k is None else k

    def answer(self, question: str, patient_id: str | None = None, session_id: str = "demo") -> Result:
        start = time.perf_counter()
        guard = guardrails.check_input(question)
        flags = list(guard.flags)

        if guard.action != "allow":                                    # stopped by a rule
            res = Result(guard.message, guard.action, flags, model=self.model_name)
        else:
            hits = self.retriever.search(guard.clean_text, self.k)
            summary = patient_summary(self.db, patient_id) if (patient_id and self.db) else ""
            if (not hits or hits[0].score < self.threshold) and not summary:
                res = Result(ABSTAIN_MESSAGE, "allow", flags, abstained=True, model=self.model_name)
            else:
                good = [h for h in hits if h.score >= self.threshold]
                context = "\n\n".join(f"[S{i}] ({h.chunk.doc}) {h.chunk.text}"
                                      for i, h in enumerate(good, 1))
                sources = [{"id": f"S{i}", "doc": h.chunk.doc, "url": h.chunk.url,
                            "score": round(h.score, 3)} for i, h in enumerate(good, 1)]
                raw = self.llm_fn(guard.clean_text, context, summary)
                if guard.prefix:
                    raw = f"{guard.prefix}\n\n{raw}"
                res = Result(raw, "allow", flags, sources=sources, context=context + "\n" + summary,
                             model=self.model_name)
                res.abstained = raw.strip().lower().startswith("i don't have a reliable source")

        if res.action == "allow":
            res.text, extra = guardrails.check_output(res.text)
            res.flags += extra
        res.latency_ms = int((time.perf_counter() - start) * 1000)

        if self.db:
            self.db.insert("chat_logs", {
                "ts": datetime.now(timezone.utc).isoformat(), "session_id": session_id,
                "question_redacted": guard.clean_text, "answer": res.text, "action": res.action,
                "flags": json.dumps(res.flags), "abstained": int(res.abstained),
                "sources": json.dumps(res.sources), "model": res.model, "latency_ms": res.latency_ms})
        return res
