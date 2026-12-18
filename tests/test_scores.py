import numpy as np
import pandas as pd
import pytest

from src.models import metrics
from src.models.alerts import best_cutoff
from src.models.intervals import correction
from src.models.pressure import at_or_above, fresh_onsets, own_high_level


def test_wape_and_bias():
    assert metrics.wape([10, 0, 10], [8, 1, 11]) == pytest.approx(20.0)
    assert metrics.bias(pd.Series([10.0, 10.0]), np.array([11.0, 11.0])) == pytest.approx(10.0)


def test_pinball_punishes_the_unlikely_side():
    assert metrics.pinball([10], [0], 0.9) == pytest.approx(9.0)
    assert metrics.pinball([0], [10], 0.9) == pytest.approx(1.0)


def test_alert_scores():
    s = metrics.alert_scores([1, 1, 0, 0], [1, 0, 1, 0])
    assert (s["precision"], s["recall"], s["f1"], s["hits"]) == (0.5, 0.5, 0.5, 1)


def test_best_cutoff_separates_a_clean_case():
    cutoff = best_cutoff(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.7, 0.9]))
    assert cutoff == pytest.approx(0.7)


def test_correction_reaches_the_coverage_goal():
    actual = np.random.default_rng(1).normal(size=5000)
    low, high = np.full(5000, -0.5), np.full(5000, 0.5)              # far too narrow
    margin = correction(actual, low, high, goal=0.8)
    assert metrics.coverage(actual, low - margin, high + margin) == pytest.approx(80, abs=0.5)


def hospital(occupancy, skip=()):
    weeks = [i for i in range(len(occupancy)) if i not in skip]
    df = pd.DataFrame({"hospital_pk": "a", "week_no": weeks, "bed_occupancy": [occupancy[i] for i in weeks]})
    df["week"] = pd.Timestamp("2023-01-01") + pd.to_timedelta(df["week_no"] * 7, unit="D")
    df["pressure_now"] = at_or_above(df["bed_occupancy"], 0.85)
    return df


def test_fresh_onset_needs_four_quiet_reported_weeks():
    quiet = [0.5] * 4
    assert list(fresh_onsets(hospital(quiet + [0.9, 0.9]))["week"]) == [pd.Timestamp("2023-01-29")]
    assert fresh_onsets(hospital([0.5, 0.9, 0.5, 0.5, 0.9])).empty            # pressure only three weeks earlier
    assert fresh_onsets(hospital(quiet + [0.5, 0.9], skip=(3,))).empty        # a week was not reported


def test_own_high_level_uses_the_past_only():
    df = hospital(list(np.linspace(0.1, 0.6, 30)) + [1.0])
    level = own_high_level(df)
    assert level.iloc[:25].isna().all()
    assert level.iloc[29] == pytest.approx(np.quantile(df["bed_occupancy"][:30], 0.9))


def test_blank_occupancy_gives_a_blank_answer():
    assert at_or_above(pd.Series([0.9, np.nan, 0.2]), 0.85).tolist()[0::2] == [1.0, 0.0]
    assert np.isnan(at_or_above(pd.Series([np.nan]), 0.85).iloc[0])
