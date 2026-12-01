"""Draw a 3-day glucose trace and the AGP for one patient (for the README).

Run from the project root:   python scripts/plot_demo.py p02
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from glucoloop.metrics import agp_profile
from glucoloop.simulator import generate_cohort

pid = sys.argv[1] if len(sys.argv) > 1 else "p02"
readings, meals = generate_cohort(days=14, seed=42)
series = readings[readings.patient_id == pid].set_index("timestamp")["glucose_mgdl"]
meal_times = meals[meals.patient_id == pid]["timestamp"]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)

three = series.iloc[: 3 * 288]
ax1.axhspan(70, 180, color="#2e9e5b", alpha=0.12, label="target range 70-180")
ax1.axhline(54, color="#c0392b", lw=0.8, ls="--", label="54 (very low)")
ax1.plot(three.index, three.values, lw=1.4, color="#1f3b73")
for t in meal_times[(meal_times >= three.index[0]) & (meal_times <= three.index[-1])]:
    ax1.axvline(t, color="#e08e0b", lw=0.8, alpha=0.7)
ax1.set(title=f"{pid}: first 3 days (orange lines = logged meals)", ylabel="glucose (mg/dL)")
ax1.legend(loc="upper right", fontsize=8)

agp = agp_profile(series)
ax2.axhspan(70, 180, color="#2e9e5b", alpha=0.12)
ax2.fill_between(agp.index, agp.p05, agp.p95, color="#1f3b73", alpha=0.15, label="5-95%")
ax2.fill_between(agp.index, agp.p25, agp.p75, color="#1f3b73", alpha=0.35, label="25-75%")
ax2.plot(agp.index, agp.p50, color="#1f3b73", lw=2, label="median")
ax2.set(title=f"{pid}: ambulatory glucose profile (all 14 days on one clock)",
        xlabel="hour of day", ylabel="glucose (mg/dL)", xlim=(0, 23), xticks=range(0, 24, 3))
ax2.legend(loc="upper right", fontsize=8)

dest = ROOT / "docs" / "img" / f"demo_{pid}.png"
dest.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(dest, dpi=130)
print("saved", dest)
