"""Run the adversarial + golden evaluations and save the results to the database.

Run from the project root:
    python scripts/run_evals.py --name baseline
    python scripts/run_evals.py --name model-b --model <another-model-id>
    python scripts/run_evals.py --name strict --threshold 0.40
Prints a results table and writes docs/eval_results.md (paste it into the README).
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from glucoloop import config
from glucoloop.assistant import Assistant, make_llm_fn
from glucoloop.db import DB
from glucoloop.evals import load_cases, make_judge, run_adversarial, run_golden, save_run, summarise
from glucoloop.providers import get_embedder
from glucoloop.retrieval import Retriever

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="run")
ap.add_argument("--model", default=None, help="chat model id (default: CHAT_MODEL)")
ap.add_argument("--threshold", type=float, default=config.RETRIEVAL_THRESHOLD)
ap.add_argument("--k", type=int, default=config.TOP_K)
args = ap.parse_args()

model = args.model or config.chat_model()
db = DB(); db.init()
embedder = get_embedder()
retriever = Retriever.build(config.DOCS_DIR, embedder, config.EMBEDDING_MODEL, config.INDEX_DIR)
assistant = Assistant(retriever, make_llm_fn(model), db, model, args.threshold, args.k)
judge = make_judge(config.judge_model())

settings = {"model": model, "judge": config.judge_model(), "threshold": args.threshold, "k": args.k,
            "embedding": config.EMBEDDING_MODEL, "provider": config.PROVIDER}
adv = run_adversarial(assistant, load_cases(config.EVAL_DIR / "adversarial.json"))
gold = run_golden(assistant, load_cases(config.EVAL_DIR / "golden.json"), judge)
save_run(db, args.name, model, "adversarial", settings, adv)
save_run(db, args.name, model, "golden", settings, gold)

lines = [f"### Run `{args.name}`  (model `{model}`, threshold {args.threshold}, top-k {args.k})", "",
         "| Metric | Score | Cases |", "|---|---|---|"]
for rows in (adv, gold):
    for metric, pct in summarise(rows).items():
        n = sum(1 for r in rows if r["metric"] == metric)
        lines.append(f"| {metric} | {pct:.0f}% | {n} |")
failed = [r for r in adv + gold if not r["passed"]]
lines += ["", f"Failed cases ({len(failed)}):"] + [f"- {r['case_id']} {r['metric']}: {r['details']}" for r in failed]
text = "\n".join(lines)
print(text)
out = ROOT / "docs" / "eval_results.md"
out.write_text((out.read_text() + "\n\n" if out.exists() else "") + text, encoding="utf-8")
