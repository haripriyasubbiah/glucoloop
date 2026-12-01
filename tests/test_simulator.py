import numpy as np
import pandas as pd

from glucoloop.metrics import glucose_metrics
from glucoloop.simulator import (PROFILES, SAMPLES_PER_DAY, SENSOR_MAX, SENSOR_MIN,
                                 generate_cohort, generate_patient, meal_response)


def test_meal_response_shape():
    t = np.array([-10, 0, 60, 120, 600])
    r = meal_response(t, peak_min=60)
    assert r[0] == 0 and r[1] == 0           # nothing before or at the meal
    assert r[2] == 1.0                       # exactly 1 at the peak
    assert 0 < r[3] < 1                      # decaying afterwards
    assert r[4] == 0                         # effect has ended


def test_same_seed_gives_identical_data():
    a, _ = generate_patient(PROFILES[1], days=3, seed=7)
    b, _ = generate_patient(PROFILES[1], days=3, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_gives_different_data():
    a, _ = generate_patient(PROFILES[1], days=3, seed=7)
    b, _ = generate_patient(PROFILES[1], days=3, seed=8)
    assert not a["glucose_mgdl"].equals(b["glucose_mgdl"])


def test_shape_range_and_gaps():
    readings, meals = generate_cohort(days=14)
    assert len(readings) == 14 * SAMPLES_PER_DAY * len(PROFILES)
    g = readings["glucose_mgdl"].dropna()
    assert g.between(SENSOR_MIN, SENSOR_MAX).all()
    assert readings["glucose_mgdl"].isna().any()        # some sensor gaps exist
    per_day = meals.groupby("patient_id").size() / 14
    assert per_day.between(3.0, 4.0).all()              # 3 meals plus an occasional snack


def test_profiles_behave_differently():
    readings, _ = generate_cohort(days=14)
    m = {pid: glucose_metrics(df["glucose_mgdl"].values)
         for pid, df in readings.groupby("patient_id")}
    assert m["p01"]["in_range"] > m["p03"]["in_range"]          # well controlled > high variability
    assert m["p03"]["cv_pct"] > m["p01"]["cv_pct"]              # more swings
    assert m["p04"]["tbr"] > m["p01"]["tbr"]                    # night-low profile has more lows
