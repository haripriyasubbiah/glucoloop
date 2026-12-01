import math

import numpy as np
import pandas as pd
import pytest

from glucoloop.metrics import agp_profile, daily_metrics, glucose_metrics, targets_report


def test_bands_are_exhaustive_and_sum_to_100():
    m = glucose_metrics([40, 53, 54, 69, 70, 100, 180, 181, 250, 251, 400])
    total = m["very_low"] + m["low"] + m["in_range"] + m["high"] + m["very_high"]
    assert total == pytest.approx(100)


def test_boundaries_follow_the_consensus_definitions():
    # 54 is "low" (not very low); 70 and 180 are in range; 250 is "high" (not very high)
    m = glucose_metrics([54, 70, 180, 250])
    assert m["very_low"] == 0
    assert m["low"] == pytest.approx(25)
    assert m["in_range"] == pytest.approx(50)
    assert m["high"] == pytest.approx(25)
    assert m["very_high"] == 0


def test_known_small_example():
    m = glucose_metrics([50, 60, 100, 150, 200, 300])      # one per band, two in range
    assert m["very_low"] == pytest.approx(100 / 6)
    assert m["low"] == pytest.approx(100 / 6)
    assert m["in_range"] == pytest.approx(200 / 6)
    assert m["tbr"] == pytest.approx(200 / 6)
    assert m["tar"] == pytest.approx(200 / 6)
    assert m["mean"] == pytest.approx(860 / 6)


def test_gmi_formula():
    m = glucose_metrics([154.0] * 10)
    assert m["gmi"] == pytest.approx(3.31 + 0.02392 * 154.0)


def test_cv_is_sd_over_mean():
    m = glucose_metrics([100, 120, 140])
    assert m["cv_pct"] == pytest.approx(100 * np.std([100, 120, 140], ddof=1) / 120)


def test_missing_values_are_ignored_but_counted_for_data_sufficiency():
    m = glucose_metrics([100, np.nan, 100, np.nan])
    assert m["n_expected"] == 4 and m["n_valid"] == 2
    assert m["pct_data_present"] == pytest.approx(50)
    assert m["in_range"] == pytest.approx(100)


def test_empty_and_all_missing_do_not_crash():
    for data in ([], [np.nan, np.nan]):
        m = glucose_metrics(data)
        assert math.isnan(m["mean"]) and math.isnan(m["in_range"])


def test_missing_data_never_counts_as_meeting_a_target():
    report = targets_report(glucose_metrics([np.nan, np.nan]))
    assert not any(row["met"] for row in report)


def test_targets_report_flags_a_bad_day():
    m = glucose_metrics([60] * 10 + [300] * 40 + [120] * 50)
    met = {row["name"]: row["met"] for row in targets_report(m)}
    assert met["Time in range 70-180"] is False
    assert met["Time below 54"] is False or met["Time below 70"] is False
    assert met["Data present"] is True


def test_daily_metrics_one_row_per_day():
    idx = pd.date_range("2026-10-01", periods=2 * 288, freq="5min")
    s = pd.Series(120.0, index=idx)
    d = daily_metrics(s)
    assert len(d) == 2 and (d["in_range"] == 100).all()


def test_agp_profile_median_matches_constant_signal():
    idx = pd.date_range("2026-10-01", periods=3 * 288, freq="5min")
    agp = agp_profile(pd.Series(130.0, index=idx))
    assert len(agp) == 24 and (agp["p50"] == 130).all()
