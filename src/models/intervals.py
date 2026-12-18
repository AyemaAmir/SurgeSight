"""Honest ranges. A model's own 10%-90% range is often too narrow or too wide on new weeks, so each range is
corrected by how far earlier rounds missed (conformalised quantile regression, Romano et al., 2019)."""

import numpy as np
import pandas as pd

from src.models.config import COVERAGE_GOAL


def correction(actual, low, high, goal=COVERAGE_GOAL):
    """How much to widen (or, if negative, narrow) both edges so that `goal` of past values fit inside."""
    miss = np.maximum(np.asarray(low) - np.asarray(actual), np.asarray(actual) - np.asarray(high))
    level = min(1.0, goal * (1 + 1 / len(miss)))
    return float(np.quantile(miss, level, method="higher"))


def calibrate(predictions, rounds, upper):
    """Correct every round from the rounds before it, separately per horizon and hospital size band.
    Only forecasts whose answer was already known at the round's origin are used."""
    out = predictions.copy()
    out["low_raw"], out["high_raw"] = out["low"], out["high"]
    out["calibrated"] = False
    for r in rounds:
        known = out[(out["target_week"] < r.origin) & (out["week"] < r.origin) & out["actual"].notna()]
        for (h, band), past in known.groupby(["h", "size_band"], observed=True):
            rows = (out["round"] == r.name) & (out["h"] == h) & (out["size_band"] == band)
            margin = correction(past["actual"], past["low_raw"], past["high_raw"])
            middle = out.loc[rows, "lightgbm"]
            out.loc[rows, "low"] = np.minimum((out.loc[rows, "low_raw"] - margin).clip(0, upper), middle)
            out.loc[rows, "high"] = np.maximum((out.loc[rows, "high_raw"] + margin).clip(0, upper), middle)
            out.loc[rows, "calibrated"] = True
    return out


def margins(past):
    """The corrections to use for a forecast made after every round in `past`."""
    rows = [(h, band, correction(g["actual"], g["low_raw"], g["high_raw"]))
            for (h, band), g in past[past["actual"].notna()].groupby(["h", "size_band"], observed=True)]
    return pd.DataFrame(rows, columns=["h", "size_band", "margin"])
