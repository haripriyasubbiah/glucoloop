"""Generate the synthetic cohort, save it as CSV, and print a metrics summary.

Run from the project root:   python scripts/generate_data.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))          # so `import glucoloop` works when run as a script

import pandas as pd

from glucoloop.metrics import glucose_metrics
from glucoloop.simulator import PROFILES, generate_cohort

readings, meals = generate_cohort(days=14, seed=42)

out = ROOT / "data"
out.mkdir(exist_ok=True)
readings.to_csv(out / "readings.csv", index=False)
meals.to_csv(out / "meals.csv", index=False)
print(f"Wrote {len(readings):,} readings and {len(meals):,} meals to {out}/\n")

desc = {p.patient_id: p.description for p in PROFILES}
rows = []
for pid, df in readings.groupby("patient_id"):
    m = glucose_metrics(df["glucose_mgdl"].values)
    rows.append({"patient": pid, "profile": desc[pid],
                 "mean": m["mean"], "GMI%": m["gmi"], "CV%": m["cv_pct"],
                 "TIR%": m["in_range"], "TBR%": m["tbr"], "TAR%": m["tar"],
                 "data%": m["pct_data_present"]})
with pd.option_context("display.width", 140, "display.float_format", "{:.1f}".format):
    print(pd.DataFrame(rows).to_string(index=False))
