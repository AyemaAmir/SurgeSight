"""Run the rolling-origin rounds and keep every out-of-sample forecast in one long table."""

import pandas as pd

from src.common.definitions import HORIZONS, TEST_START
from src.models import gbm
from src.models.baselines import average_4_weeks, last_value
from src.models.config import QUANTILES, TRUST
from src.models.dataset import features_for
from src.models.metrics import bias, coverage, mae, pinball, wape
from src.models.splits import test_rounds, validation_rounds

KEEP = ["hospital_pk", "week", "state", "size_band", "hospital_subtype", "is_metro_micro", "coverage_mean"]
MODELS = {"last_value": "Same as this week", "average_4": "4-week average", "lightgbm": "LightGBM"}


def all_rounds(df):
    """Validation rounds stop before TEST_START, and their answers must too."""
    return ([(r, "validation", pd.Timestamp(TEST_START)) for r in validation_rounds()]
            + [(r, "test", None) for r in test_rounds(df["week"].max())])


def frame(df, target, h, rows, round_name, stage):
    """The identity columns and the real answer for a set of rows."""
    out = df.loc[rows, KEEP].copy()
    out["target_week"] = out["week"] + pd.Timedelta(weeks=h)
    out["round"], out["stage"], out["h"] = round_name, stage, h
    out["actual"] = df.loc[rows, f"y_{target}_h{h}"].astype(float)
    if target == "admissions":
        out["actual_hidden"] = df.loc[rows, f"y_admissions_hidden_h{h}"]
    return out


def rolling_forecasts(df, target, rounds, horizons=HORIZONS, quantiles=QUANTILES, features=None, trust=None,
                      views=None, log=print, **settings):
    """Every model sees the same training weeks and is scored on the same hospital-weeks."""
    parts = []
    for r, stage, limit in rounds:
        for h in horizons:
            train = r.train_mask(df["week"], h)
            rows = r.test_mask(df["week"], h, limit) & df[f"y_{target}_h{h}"].notna()
            inputs = features or features_for(target, h)
            out = frame(df, target, h, rows, r.name, stage)
            out["last_value"] = last_value(df, target, train)[rows]
            out["average_4"] = average_4_weeks(df, target, train)[rows]
            for q in quantiles:
                model = gbm.fit_forecaster(df, target, h, inputs, train, q, views if q == 0.5 else None, **settings)
                name = {0.1: "low", 0.5: "lightgbm", 0.9: "high"}[q]
                believe = (TRUST.get((target, h), 1.0) if trust is None else trust) if q == 0.5 else 1.0
                out[name] = gbm.forecast(model, df, target, inputs, train, rows, believe)
            if {"low", "high"} <= set(out):                      # separately trained quantiles can cross
                out["low"] = out[["low", "lightgbm"]].min(axis=1)
                out["high"] = out[["high", "lightgbm"]].max(axis=1)
            parts.append(out)
            log(f"{target}, {r.name}, {h} week(s) ahead: {rows.sum():,} forecasts")
    return pd.concat(parts, ignore_index=True)


def error_table(predictions, models=MODELS, by=("h",)):
    """One row per group and model, with the improvement over the simple guess."""
    rows = []
    for key, g in predictions.groupby(list(by), observed=True):
        simple = wape(g["actual"], g["last_value"])
        for column, name in models.items():
            score = wape(g["actual"], g[column])
            row = {**dict(zip(by, key)), "model": name, "forecasts": len(g), "mae": mae(g["actual"], g[column]),
                   "wape": score, "bias_pct": bias(g["actual"], g[column]),
                   "better_than_simple_guess_pct": 100 * (simple - score) / simple}
            if "actual_hidden" in g:
                seen = g[g["actual_hidden"] == 0]
                row["wape_not_hidden"] = wape(seen["actual"], seen[column])
            rows.append(row)
    return pd.DataFrame(rows)


def interval_table(predictions):
    """Does the 10%-90% range really hold 80% of the values, before and after the correction?"""
    rows = []
    for (stage, h), g in predictions[predictions["calibrated"]].groupby(["stage", "h"]):
        for name, low, high in (("model's own", "low_raw", "high_raw"), ("corrected", "low", "high")):
            rows.append({"stage": stage, "h": h, "range": name, "coverage_pct": coverage(g["actual"], g[low], g[high]),
                         "average_width": float((g[high] - g[low]).mean()),
                         "pinball_10": pinball(g["actual"], g[low], 0.1),
                         "pinball_90": pinball(g["actual"], g[high], 0.9)})
    return pd.DataFrame(rows)
