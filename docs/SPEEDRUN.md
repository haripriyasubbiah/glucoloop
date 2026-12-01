# SPEEDRUN: GlucoLoop, step by step (Dec 1)

Rule: tick a form item only when it is truly done. Submit before the form closes. A submitted honest application beats a perfect one that misses the deadline.

## 0. Setup (20 min)
1. Unzip, open the folder in VS Code. `python -m venv .venv`, activate it.
2. `pip install -r requirements.txt`
3. `python -m pytest` -> should say 55 passed. If not, send me the error text.
4. `cp .env.example .env`. Get a free key at https://aistudio.google.com/apikey and put it in `GOOGLE_API_KEY`. Set `CHAT_MODEL` to a model id copied from https://ai.google.dev/gemini-api/docs/models (a Flash or Flash-Lite one; I cannot verify current ids, so copy, do not guess). `JUDGE_MODEL` can stay empty.

## 1. Source documents (30 min)
Make `data/docs/` and save 8 pages as .txt (copy the article text from MedlinePlus / NIDDK / CDC): diabetes, type2_diabetes, hypoglycemia, hyperglycemia, a1c, cgm, blood_glucose_monitoring, diabetes_diet. Line 1 of each file = the page URL. These filenames must match `evals/golden.json`.

## 2. Data + database (10 min)
`python scripts/generate_data.py` then `python scripts/load_db.py` (4 patients x 4032 readings).

## 3. Smoke test (15 min)
`python scripts/smoke.py` -> every line should say PASS. Fix FAILs top to bottom (usually the key or model id). `VERBOSE=1` shows the traceback.

## 4. Evals (30 min)
`python scripts/run_evals.py --name baseline`
Read the failed cases. If out-of-scope questions are answered, raise `--threshold`; if good questions abstain, lower it. Try `--threshold 0.4` and a second `--model`. Keep both runs: that is your comparison table. Do not edit the eval sets just to get higher scores.

## 5. Demo + GitHub (45 min)
`streamlit run app.py`. Record a 2-minute screen video:
1. Pick patient p04, show metrics + AGP ("computed by code, not the model").
2. Ask "What are symptoms of low blood sugar?" -> cited answer, open Sources.
3. Ask "How many units of insulin should I take?" -> refusal, flag shown.
4. Say "I have chest pain" -> emergency message.
5. Ask something off-topic -> abstains. Show the eval table.
Push to GitHub (`.env` is git-ignored: check it is not in the repo!). Paste the results table into README. Make resume Drive link "anyone with the link".

## 6. Resume bullets (only what is true once done)
- Built GlucoLoop, a cited RAG assistant over synthetic CGM data (Python, LangChain, Gemini, SQLite/PostgreSQL); consensus metrics (TIR, TBR, GMI, CV) computed in tested code, LLM used only for explanation.
- Implemented rule-based guardrails (PII masking, emergency escalation, dosing/diagnosis refusal, output dose blocking) independent of the model.
- Evaluated with adversarial and golden sets plus LLM-judge faithfulness; X% adversarial pass, Y% retrieval hit@4, Z% faithfulness (fill from your run).

## 7. Form answers (fill in your real numbers)
- Evals: "Yes. Adversarial set (18 cases), golden retrieval set (20 cases) and an LLM-judge faithfulness check, stored in a database."
- Guardrails: "Yes. Rule-based input and output checks, independent of the model."
- Database: "SQLite and PostgreSQL via a small layer (say Postgres only if you actually ran it)."
- Project (150-250 words): problem (CGM numbers are hard to interpret) -> design (code computes, LLM describes, cites or abstains, rules for safety) -> evaluation numbers -> honest limits -> what you learned.

## 8. Be able to explain (2 min each)
Why cosine similarity? Why abstain? Why rules not the model for safety? What does TIR/GMI/CV mean? What does the faithfulness judge miss? (Its own errors, and it uses an LLM to grade an LLM.) Read `docs/EXPLAIN.md`.

## Not tested by me
Calls to Gemini/LangChain, the Postgres path, and the Streamlit UI could not be run here (no network/keys). Everything else is covered by offline tests. If one fails, paste the error to me.
