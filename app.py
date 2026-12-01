"""Streamlit demo UI.   Run:  streamlit run app.py"""

import streamlit as st

from glucoloop import config
from glucoloop.assistant import Assistant, make_llm_fn, patient_summary
from glucoloop.db import DB
from glucoloop.metrics import agp_profile
from glucoloop.providers import get_embedder

st.set_page_config(page_title="GlucoLoop", page_icon=None, layout="wide")


@st.cache_resource
def load():
    from glucoloop.retrieval import Retriever
    db = DB(); db.init()
    retriever = Retriever.build(config.DOCS_DIR, get_embedder(),
                                config.EMBEDDING_MODEL, config.INDEX_DIR)
    model = config.chat_model()
    return db, Assistant(retriever, make_llm_fn(model), db, model)


db, assistant = load()
st.title("GlucoLoop")
st.caption("Synthetic data only. Educational, not medical advice.")

patients = [r[0] for r in db.query("SELECT DISTINCT patient_id FROM glucose_readings ORDER BY 1")]
pid = st.sidebar.selectbox("Patient (synthetic)", ["(none)"] + patients)
patient = None if pid == "(none)" else pid

if patient:
    import pandas as pd
    rows = db.query("SELECT ts, glucose_mgdl FROM glucose_readings WHERE patient_id = ? ORDER BY ts", (patient,))
    series = pd.Series([r[1] for r in rows], index=pd.to_datetime([r[0] for r in rows]), dtype=float)
    left, right = st.columns(2)
    left.subheader("Metrics (computed by code)")
    left.text(patient_summary(db, patient))
    right.subheader("Typical day (AGP)")
    right.line_chart(agp_profile(series)[["p05", "p50", "p95"]])

question = st.chat_input("Ask about diabetes or the selected patient's data")
if question:
    st.chat_message("user").write(question)
    res = assistant.answer(question, patient)
    with st.chat_message("assistant"):
        st.write(res.text)
        if res.flags:
            st.caption("Guardrail flags: " + ", ".join(res.flags))
        if res.sources:
            with st.expander("Sources"):
                for s in res.sources:
                    st.write(f"[{s['id']}] {s['doc']} (score {s['score']})  {s['url']}")
        st.caption(f"{res.model} | {res.latency_ms} ms | action: {res.action}")
