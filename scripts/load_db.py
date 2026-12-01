"""Create the tables and load the synthetic glucose readings into the database.

Run from the project root:   python scripts/load_db.py
Uses DATABASE_URL from .env (Postgres) or a local SQLite file if it is empty.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from glucoloop.db import DB
from glucoloop.simulator import generate_cohort

csv = ROOT / "data" / "readings.csv"
if csv.exists():
    readings = pd.read_csv(csv)
else:                                           # regenerate if the CSV is missing
    readings, _ = generate_cohort(days=14, seed=42)

db = DB()
db.init()
rows = [(r.patient_id, str(r.timestamp), None if pd.isna(r.glucose_mgdl) else float(r.glucose_mgdl))
        for r in readings.itertuples()]
db.executemany("INSERT INTO glucose_readings (patient_id, ts, glucose_mgdl) VALUES (?, ?, ?) "
               "ON CONFLICT (patient_id, ts) DO NOTHING", rows)
print("database:", db.kind)
for pid, n in db.query("SELECT patient_id, COUNT(*) FROM glucose_readings GROUP BY patient_id ORDER BY 1"):
    print(f"  {pid}: {n} readings")
