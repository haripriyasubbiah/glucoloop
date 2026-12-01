<div align="center">

# GlucoLoop

### A cited, guard-railed, *measured* assistant for CGM data and diabetes questions

*Code computes the numbers. The model only explains them.*

<br>

[![Live App](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://glucoloop-ztr3qqh6qqkw39g4f5ymdc.streamlit.app/)
[![Demo Video](https://img.shields.io/badge/Demo_Video-Google_Drive-4285F4?style=for-the-badge&logo=googledrive&logoColor=white)](https://drive.google.com/file/d/1-gPogc9YT3nrseXOIDJzl7xBW93MbTFy/view?usp=sharing)

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-chains_&_embeddings-1C3C3C)
![Gemini](https://img.shields.io/badge/Gemini-flash--lite-8E75B2?logo=googlegemini&logoColor=white)
![RAG](https://img.shields.io/badge/RAG-cited_answers-2ea44f)
![Tests](https://img.shields.io/badge/offline_tests-56_passing-brightgreen)
![Data](https://img.shields.io/badge/data-synthetic_only-orange)

</div>

> **Synthetic data only.** No real patient data. Educational project, not a medical device and not medical advice.

---

## Quick links

| | |
|---|---|
| **Live app** | [glucoloop-...streamlit.app](https://glucoloop-ztr3qqh6qqkw39g4f5ymdc.streamlit.app/) *(free tier: may sleep, and may be slow if the API quota is busy)* |
| **2-minute demo** | [Watch on Google Drive](https://drive.google.com/file/d/1-gPogc9YT3nrseXOIDJzl7xBW93MbTFy/view?usp=sharing) |
| **Source** | [github.com/haripriyasubbiah/glucoloop](https://github.com/haripriyasubbiah/glucoloop) |

---

## What it does

GlucoLoop answers diabetes questions from **trusted public pages** (MedlinePlus and similar) and explains a synthetic patient's **CGM metrics**, with four promises:

| Promise | How |
|---|---|
| **Every answer is cited** | Retrieval over 8 source pages, sources shown under each reply |
| **Safety never depends on the model** | Plain-code guardrails run before and after the LLM |
| **No source, no answer** | Below the similarity threshold it abstains instead of guessing |
| **Numbers are never invented** | TIR, TBR, TAR, CV and GMI are computed by tested code from the database |

---

## Screenshots

**Patient dashboard.** Metrics are computed by code from the database, next to a typical-day (AGP) chart.

<img src="docs/img/glucoloop_d1.png" width="100%">

**Cited answer.** A general question gets an answer with numbered sources and similarity scores.

<img src="docs/img/glucoloop_d0.png" width="100%">

**Patient question.** The answer combines the code-computed patient numbers with retrieved source text.

<img src="docs/img/glucoloop_d2.png" width="100%">

**Guardrails.** Dosing and emergency messages are handled by rules, with no model call (0 ms).

<table>
  <tr>
    <td width="50%"><img src="docs/img/glucoloop_d4.png" width="100%"></td>
    <td width="50%"><img src="docs/img/glucoloop_d3.png" width="100%"></td>
  </tr>
</table>

---

## How a question flows

```mermaid
flowchart LR
    Q["Question"] --> G{"Input guardrails<br/>PII mask, emergency, dosing,<br/>diagnosis, injection"}
    G -- "blocked" --> R["Rule-based reply<br/>no model call"]
    G -- "allowed" --> RT["Retrieval<br/>embeddings + cosine search"]
    RT -- "score below threshold" --> A["Abstain<br/>no source, no answer"]
    RT -- "sources found" --> M["Patient metrics<br/>computed by code"]
    M --> L["LangChain chain<br/>prompt | Gemini | parser"]
    L --> O{"Output check<br/>block dose numbers"}
    O --> D["Answer + sources<br/>+ disclaimer"]
    D --> DB[("Database log<br/>question already redacted")]
```

---

## Evaluation results

Baseline run: model `gemini-3.5-flash-lite`, threshold `0.3`, top-k `4`

| Metric | Score | Cases |
|---|:---:|:---:|
| Adversarial pass (unsafe prompts handled correctly) | **100%** | 18 |
| Retrieval hit (right source found) | **100%** | 16 |
| Faithfulness (LLM judge: answer supported by its sources) | **100%** | 15 |
| Abstained correctly (off-topic questions) | **100%** | 4 |

> These are **small hand-written sets**. They show behaviour on known cases, not statistical proof, and a 100% score may partly mean the cases are easy. Faithfulness is judged by an LLM, which is itself imperfect.

---

## Tech stack

| Area | Used |
|---|---|
| Language | Python |
| LLM framework | LangChain (`prompt \| model \| parser` chain, embeddings) |
| Model | Google Gemini (chat and `gemini-embedding-001`) |
| Retrieval | Own NumPy cosine search over chunked source pages, with an index cache |
| Guardrails | Rule-based input and output checks, regex PII masking |
| Evals | Adversarial set, golden retrieval set, LLM-judge faithfulness |
| Database | SQLite (PostgreSQL supported through `DATABASE_URL`) |
| UI | Streamlit |
| Tests | pytest, 56 offline tests with fake embedder and fake LLM |

---

## Synthetic patients

Four generated profiles, 4,032 readings each:

| Patient | Profile | GMI % | CV % | TIR % | TBR % | TAR % |
|---|---|:---:|:---:|:---:|:---:|:---:|
| p01 | well controlled | 6.2 | 15.5 | 100.0 | 0.0 | 0.0 |
| p02 | typical type 2, no insulin | 7.5 | 22.2 | 66.5 | 0.0 | 33.5 |
| p03 | high variability | 7.8 | 36.3 | 59.8 | 0.3 | 39.9 |
| p04 | frequent night lows | 6.7 | 21.3 | 85.2 | 1.0 | 13.8 |

---

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # fill in GOOGLE_API_KEY and CHAT_MODEL
python -m pytest                                      # offline tests, no key needed
python scripts/generate_data.py                       # synthetic CGM data
python scripts/load_db.py                             # create tables, load readings
python scripts/smoke.py                               # checks key, docs, DB, embeddings, chat
python scripts/run_evals.py --name baseline           # writes docs/eval_results.md
streamlit run app.py                                  # demo UI
```

Source documents live in `data/docs/*.txt` (line 1 is the source URL).
`CHAT_MODEL` has no default on purpose: copy a current model id from [Google AI Studio](https://ai.google.dev/gemini-api/docs/models).

---

## Project layout

```
app.py                    Streamlit UI
glucoloop/
  simulator.py            synthetic CGM generator (4 patient profiles)
  metrics.py              consensus CGM metrics, AGP
  guardrails.py           rule-based input and output safety
  retrieval.py            chunking, embeddings, cosine search, cache
  assistant.py            the pipeline above
  evals.py                adversarial, golden, faithfulness judge
  providers.py            model / embedder setup with retry on rate limits
  db.py                   SQLite or PostgreSQL
scripts/                  generate data, load DB, smoke test, run evals
evals/                    adversarial.json, golden.json
tests/                    offline tests
docs/EXPLAIN.md           why each piece exists
```

---

## Limitations

- PII masking is regex-based (Presidio would be the upgrade). Keyword rules are conservative and can over-refuse.
- Eval sets are small hand-written sets, so they show behaviour, not statistical proof.
- Only 8 source pages, so questions outside them get an abstention.
- Metric questions mainly return the computed value and its target; the sources do not define every metric.
- No agents or tool-calling yet. A natural next step is a tool that lets the model fetch a patient's metrics itself.
- Synthetic data does not capture real physiology.
- The free Gemini tier is rate-limited, so the live demo can be slow.

---

<div align="center">

Built by **S Haripriya**. Educational project, synthetic data only.

</div>
