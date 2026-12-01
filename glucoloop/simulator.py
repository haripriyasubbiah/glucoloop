"""Synthetic CGM (continuous glucose monitor) data generator.

WHY THIS EXISTS
    Real patient data is private and needs approvals, so GlucoLoop uses
    *synthetic* data. The generator is deliberately simple: every wiggle in the
    glucose curve comes from a named ingredient you can point at.

THE MODEL
    glucose(t) = fasting baseline
               + dawn effect            (a rise in the early morning)
               + sum of meal responses  (a bump after each meal)
               + night low event        (occasionally, for some profiles)
               + AR(1) noise            (smoothly drifting sensor/body noise)
    then: clip to the sensor range, round to whole mg/dL, blank out short gaps.

WHAT IT DOES NOT MODEL
    Insulin, medication, exercise, stress, illness, sleep. Meals are independent
    of each other. So this is a test-bed for the pipeline, NOT a claim about real
    physiology. Say this out loud in interviews; it is a strength, not a weakness.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SAMPLE_MIN = 5                                # CGMs report about every 5 minutes
SAMPLES_PER_DAY = 24 * 60 // SAMPLE_MIN       # 288
SENSOR_MIN, SENSOR_MAX = 40, 400              # typical reportable range, mg/dL


@dataclass(frozen=True)
class PatientProfile:
    """The handful of numbers that make one synthetic person different from another."""

    patient_id: str
    description: str
    fasting_mgdl: float          # resting glucose with no food effect
    carb_sensitivity: float      # mg/dL rise at the peak, per gram of carbs
    meal_carbs_mean: float       # typical grams of carbs per main meal
    dawn_amplitude: float        # mg/dL early-morning rise
    noise_sd: float              # typical noise size, mg/dL
    night_hypo_prob: float       # chance per night of a low-glucose event
    dropout_prob_per_day: float  # chance per day of a sensor gap


PROFILES: tuple[PatientProfile, ...] = (
    PatientProfile("p01", "well controlled", 100, 1.0, 50, 8, 3, 0.00, 0.3),
    PatientProfile("p02", "typical type 2, no insulin", 135, 1.6, 65, 15, 4, 0.00, 0.4),
    PatientProfile("p03", "high variability", 125, 2.4, 75, 20, 6, 0.20, 0.5),
    PatientProfile("p04", "frequent night lows", 115, 1.4, 55, 10, 4, 0.25, 0.4),
)


def meal_response(minutes_since_meal, peak_min: float) -> np.ndarray:
    """Shape of the glucose bump after eating.

    r(t) = (t / p) * exp(1 - t / p)   for 0 <= t <= 7p, else 0

    It is 0 at the meal, rises to exactly 1 at t = p (the peak), then decays.
    Multiply by (carb_sensitivity * carbs) to get the bump in mg/dL.
    """
    t = np.asarray(minutes_since_meal, dtype=float)
    out = np.zeros_like(t)
    inside = (t >= 0) & (t <= 7 * peak_min)
    x = t[inside] / peak_min
    out[inside] = x * np.exp(1 - x)
    return out


def generate_patient(
    profile: PatientProfile,
    days: int = 14,
    start: str = "2026-10-01",
    seed=0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (readings, meals) for one synthetic patient.

    readings: patient_id, timestamp, glucose_mgdl  (NaN where the sensor had a gap)
    meals:    patient_id, timestamp, carbs_g       (what the patient logged)
    """
    rng = np.random.default_rng(seed)
    n = days * SAMPLES_PER_DAY
    index = pd.date_range(start, periods=n, freq=f"{SAMPLE_MIN}min")
    minutes = np.arange(n) * SAMPLE_MIN            # minutes since the start
    hour_of_day = (minutes % 1440) / 60

    # 1) baseline + dawn effect (a smooth bump centred on 06:30)
    signal = np.full(n, float(profile.fasting_mgdl))
    signal += profile.dawn_amplitude * np.exp(-0.5 * ((hour_of_day - 6.5) / 1.5) ** 2)

    # 2) meals: (centre hour, spread in hours, size multiplier, probability)
    meal_slots = [(7.5, 0.5, 1.0, 1.0), (13.0, 0.7, 1.0, 1.0),
                  (19.75, 0.75, 1.0, 1.0), (16.5, 0.5, 0.4, 0.4)]   # last = snack
    meal_rows = []
    for day in range(days):
        for centre_h, spread_h, scale, prob in meal_slots:
            if rng.random() > prob:
                continue
            t_meal = day * 1440 + (centre_h + rng.normal(0, spread_h)) * 60
            carbs = float(np.clip(rng.normal(profile.meal_carbs_mean * scale,
                                             0.25 * profile.meal_carbs_mean * scale), 10, 150))
            peak_min = rng.uniform(45, 70)
            signal += (profile.carb_sensitivity * carbs) * meal_response(minutes - t_meal, peak_min)
            meal_rows.append((index[0] + pd.Timedelta(minutes=float(t_meal)), round(carbs)))

    # 3) night low events: pull the curve down to a nadir below 70 mg/dL
    for day in range(days):
        if rng.random() < profile.night_hypo_prob:
            t_centre = day * 1440 + rng.uniform(60, 300)          # between 01:00 and 05:00
            nadir = rng.uniform(46, 66)
            depth = max(signal[int(t_centre / SAMPLE_MIN)] - nadir, 0.0)
            signal -= depth * np.exp(-0.5 * ((minutes - t_centre) / 35) ** 2)

    # 4) AR(1) noise: today's noise is 85% of yesterday's noise plus a fresh nudge,
    #    so errors drift smoothly like a real sensor instead of jumping randomly.
    phi = 0.85
    fresh = rng.normal(0, profile.noise_sd * np.sqrt(1 - phi ** 2), n)
    noise = np.empty(n)
    noise[0] = rng.normal(0, profile.noise_sd)
    for i in range(1, n):
        noise[i] = phi * noise[i - 1] + fresh[i]

    glucose = np.round(np.clip(signal + noise, SENSOR_MIN, SENSOR_MAX))

    # 5) sensor gaps of 30-120 minutes
    for day in range(days):
        if rng.random() < profile.dropout_prob_per_day:
            gap_start = day * SAMPLES_PER_DAY + int(rng.integers(0, SAMPLES_PER_DAY - 24))
            gap_len = int(rng.integers(6, 25))
            glucose[gap_start:gap_start + gap_len] = np.nan

    readings = pd.DataFrame({"patient_id": profile.patient_id,
                             "timestamp": index,
                             "glucose_mgdl": glucose})
    meals = pd.DataFrame(meal_rows, columns=["timestamp", "carbs_g"])
    meals.insert(0, "patient_id", profile.patient_id)
    return readings, meals.sort_values("timestamp").reset_index(drop=True)


def generate_cohort(days: int = 14, start: str = "2026-10-01", seed: int = 42):
    """Generate every profile in PROFILES. Same seed -> identical data."""
    all_readings, all_meals = [], []
    for i, profile in enumerate(PROFILES):
        r, m = generate_patient(profile, days=days, start=start, seed=[seed, i])
        all_readings.append(r)
        all_meals.append(m)
    return (pd.concat(all_readings, ignore_index=True),
            pd.concat(all_meals, ignore_index=True))
