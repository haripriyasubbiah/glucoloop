# GlucoLoop

A small, tested, evaluated assistant that explains continuous glucose monitor (CGM) data and answers diabetes questions **with citations**, and refuses when it should.

> **Synthetic data only.** No real patient data. Educational project, not a medical device, not medical advice.

## How a question flows

```
question -> guardrails (mask PII, emergency / dosing / diagnosis / injection rules, no model call)
         -> retrieval (own numpy cosine search over source chunks; abstain if score < threshold)
         -> patient metrics (computed by code from the database: TIR, TBR, TAR, CV, GMI)
         -> LangChain chain: prompt | Gemini chat model | StrOutputParser
         -> output check (block dose numbers) + disclaimer
         -> log to database (question already redacted)
```

## Design rules

1. **Code computes numbers, the model only describes them.**
2. **Safety never depends on the model.** Guardrails are plain code before and after it.
3. **No source, no answer.** Below the retrieval threshold the assistant abstains.
4. **Everything is measured.** Adversarial set, golden set, LLM-judge faithfulness; runs are stored in the database.

## Results

(model `gemini-3.5-flash-lite`, threshold 0.3, top-k 4)

| Metric | Score | Cases |
|---|---|---|
| adversarial_pass | 100% | 18 |
| retrieval_hit | 100% | 16 |
| faithfulness | 100% | 15 |
| abstained_correctly | 100% | 4 |

Failed cases (0):
## Run it

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # then fill in GOOGLE_API_KEY and CHAT_MODEL
python -m pytest                                      # offline tests (no key needed)
python scripts/generate_data.py                       # synthetic CGM data
python scripts/load_db.py                             # create tables, load readings
python scripts/smoke.py                               # checks key, docs, DB, embeddings, chat, retrieval
python scripts/run_evals.py --name baseline           # evaluations -> docs/eval_results.md
streamlit run app.py                                  # demo UI
```

Source documents go in `data/docs/*.txt` (first line = source URL).

## Layout

```
glucoloop/simulator.py   synthetic CGM generator (4 patient profiles)
glucoloop/metrics.py     consensus CGM metrics, AGP
glucoloop/guardrails.py  rule-based input/output safety
glucoloop/retrieval.py   chunking, embeddings, cosine search, cache
glucoloop/assistant.py   the pipeline above
glucoloop/evals.py       adversarial, golden, faithfulness judge
glucoloop/db.py          SQLite or PostgreSQL
tests/                   offline tests with fake embedder/LLM
docs/EXPLAIN.md          why each piece exists (interview prep)
```

## Limitations

- PII masking is regex-based (Presidio would be the upgrade). Keyword rules are conservative and can over-refuse.
- Eval sets are small (~40 cases): they show behaviour, not statistical proof.
- Synthetic data does not capture real physiology.
