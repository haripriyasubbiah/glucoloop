"""CGM metrics, computed by plain code, never by an LLM.

DESIGN RULE
    Numbers come from deterministic, tested functions. The language model (added
    later) may only *describe* these numbers; it is never asked to calculate them.
    That is why every figure in a GlucoLoop answer can be traced and re-computed.

DEFINITIONS (international consensus on CGM metrics, Battelino et al., Diabetes Care 2019)
    very low   < 54 mg/dL            (Level 2 hypoglycaemia)
    low        54 to 69 mg/dL        (Level 1 hypoglycaemia)
    in range   70 to 180 mg/dL       (boundaries included)
    high       181 to 250 mg/dL
    very high  > 250 mg/dL
    The five bands cover every reading, so they always add up to 100%.

    GMI (%) = 3.31 + 0.02392 * mean glucose in mg/dL   (Bergenstal et al., Diabetes Care 2018)
    CV (%)  = standard deviation / mean * 100          (how much glucose swings)
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

LOW, VERY_LOW, HIGH, VERY_HIGH = 70, 54, 180, 250

METRIC_KEYS = ("n_expected", "n_valid", "pct_data_present", "mean", "sd", "cv_pct", "gmi",
               "very_low", "low", "in_range", "high", "very_high", "tbr", "tar")


def glucose_metrics(glucose) -> dict[str, float]:
    """Summarise a glucose series on a regular grid (NaN rows = missing readings).

    Band percentages are shares of the *valid* readings. Data sufficiency is
    reported separately as pct_data_present = valid / expected * 100.
    """
    g = pd.Series(glucose, dtype=float)
    expected = len(g)
    valid = g.dropna()
    n = len(valid)

    out = {k: math.nan for k in METRIC_KEYS}
    out.update(n_expected=expected, n_valid=n,
               pct_data_present=100 * n / expected if expected else math.nan)
    if n == 0:
        return out

    def share(mask) -> float:
        return 100 * float(mask.sum()) / n

    mean = float(valid.mean())
    sd = float(valid.std(ddof=1)) if n > 1 else math.nan
    out.update(
        mean=mean,
        sd=sd,
        cv_pct=100 * sd / mean if mean else math.nan,
        gmi=3.31 + 0.02392 * mean,
        very_low=share(valid < VERY_LOW),
        low=share((valid >= VERY_LOW) & (valid < LOW)),
        in_range=share((valid >= LOW) & (valid <= HIGH)),
        high=share((valid > HIGH) & (valid <= VERY_HIGH)),
        very_high=share(valid > VERY_HIGH),
    )
    out["tbr"] = out["very_low"] + out["low"]          # time below range, < 70
    out["tar"] = out["high"] + out["very_high"]        # time above range, > 180
    return out


def targets_report(m: dict[str, float]) -> list[dict]:
    """Compare metrics with published targets for most adults with type 1 or type 2.

    Time-in-range, below/above-range and data-sufficiency targets come from the 2019
    international consensus (summarised by NIDDK). The CV <= 36% threshold comes from
    the AACE CGM glossary/guidelines.

    Returns one dict per target: name, value, target text, met (True/False).
    A missing value (NaN) counts as NOT met, so absence of data never looks like success.
    These are illustration targets for a student project, not medical advice.
    """
    checks = [
        ("Time in range 70-180", m["in_range"], "> 70%", lambda v: v > 70),
        ("Time below 70", m["tbr"], "< 4%", lambda v: v < 4),
        ("Time below 54", m["very_low"], "< 1%", lambda v: v < 1),
        ("Time above 180", m["tar"], "< 25%", lambda v: v < 25),
        ("Time above 250", m["very_high"], "< 5%", lambda v: v < 5),
        ("Variability (CV)", m["cv_pct"], "<= 36%", lambda v: v <= 36),
        ("Data present", m["pct_data_present"], ">= 70%", lambda v: v >= 70),
    ]
    return [{"name": name, "value": value, "target": target,
             "met": bool(not math.isnan(value) and test(value))}
            for name, value, target, test in checks]


def daily_metrics(series: pd.Series) -> pd.DataFrame:
    """One row of metrics per calendar day. `series` needs a DatetimeIndex."""
    rows = {day: glucose_metrics(chunk.values)
            for day, chunk in series.groupby(series.index.date)}
    return pd.DataFrame.from_dict(rows, orient="index")


def agp_profile(series: pd.Series, bin_minutes: int = 60) -> pd.DataFrame:
    """Ambulatory Glucose Profile: glucose percentiles by time of day.

    Collapses all days onto one 24-hour clock and reports the 5th, 25th, 50th,
    75th and 95th percentile in each time bin. It is the standard one-page picture
    clinicians use to see a patient's typical day and where it goes wrong.
    """
    minutes = series.index.hour * 60 + series.index.minute
    hour_bin = (minutes // bin_minutes) * bin_minutes / 60
    grouped = pd.Series(series.values, index=hour_bin).dropna().groupby(level=0)
    return pd.DataFrame({
        "p05": grouped.quantile(0.05), "p25": grouped.quantile(0.25),
        "p50": grouped.quantile(0.50), "p75": grouped.quantile(0.75),
        "p95": grouped.quantile(0.95),
    })
