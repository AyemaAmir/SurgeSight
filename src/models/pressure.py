"""The pressure rules from the plan that go beyond "occupancy at or above 85% next week"."""

import numpy as np

from src.common.definitions import PRESSURE_THRESHOLD
from src.models.config import FRESH_QUIET_WEEKS, RELATIVE_MIN_WEEKS, RELATIVE_QUANTILE, THRESHOLD_CHECKS


def at_or_above(occupancy, level):
    """1 / 0, and blank where occupancy is blank."""
    return (occupancy >= level).astype(float).where(occupancy.notna() & np.isfinite(level))


def own_high_level(df):
    """Each hospital's 90th percentile of occupancy, from its history up to and including this week."""
    history = df.sort_values(["hospital_pk", "week"]).groupby("hospital_pk", sort=False)["bed_occupancy"]
    level = history.expanding(min_periods=RELATIVE_MIN_WEEKS).quantile(RELATIVE_QUANTILE)
    return level.reset_index(level=0, drop=True).reindex(df.index)


def pressure_answers(df):
    """name -> (answer for next week, weeks until that answer is known)."""
    future = df["y_occupancy_h1"]
    answers = {f"Beds at or above {PRESSURE_THRESHOLD:.0%} (main)": (at_or_above(future, PRESSURE_THRESHOLD), 1)}
    for level in THRESHOLD_CHECKS:
        answers[f"Beds at or above {level:.0%}"] = (at_or_above(future, level), 1)
    answers["Top 10% of own history"] = (at_or_above(future, own_high_level(df)), 1)
    answers["Pressure in both of the next 2 weeks"] = (df["y_sustained_h1"].astype(float), 2)
    answers["ICU at or above 85%"] = (at_or_above(df["y_icu_occupancy_h1"], PRESSURE_THRESHOLD), 1)
    return answers


def fresh_onsets(df):
    """Hospital-weeks where pressure starts after FRESH_QUIET_WEEKS weeks that were all reported and all quiet.
    These are the weeks an early warning exists for."""
    df = df.sort_values(["hospital_pk", "week"])
    by_hospital = df.groupby("hospital_pk", sort=False)
    quiet = np.ones(len(df), dtype=bool)
    for k in range(1, FRESH_QUIET_WEEKS + 1):
        consecutive = by_hospital["week_no"].shift(k) == df["week_no"] - k
        quiet &= (consecutive & (by_hospital["pressure_now"].shift(k) == 0)).to_numpy()
    return df.loc[quiet & (df["pressure_now"] == 1).to_numpy(), ["hospital_pk", "week"]]
