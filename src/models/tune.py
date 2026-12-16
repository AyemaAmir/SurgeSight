"""Choices made on the validation rounds only: loss function and tree settings."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.common.definitions import HORIZONS
from src.models.config import CALENDAR_CLUES, LEFT_OUT, LGBM, NATIONAL_CLUES, TARGETS, TRUST, TUNING_GRID
from src.models.dataset import CHANGES, COLUMN_FEATURES, RECOVERED_FEATURES, all_clues, features_for
from src.models.forecast import rolling_forecasts
from src.models.metrics import bias, wape

LOSSES = {                                # the plan suggests count-aware losses; test them instead of assuming
    "absolute error (chosen)": {},
    "squared error": {"objective": "regression"},
}


def score(df, target, rounds, settings):
    p = rolling_forecasts(df, target, rounds, horizons=[1], quantiles=[0.5], log=lambda message: None, **settings)
    return {"wape": wape(p["actual"], p["lightgbm"]), "bias_pct": bias(p["actual"], p["lightgbm"])}


def count_loss(df, target, rounds, objective):
    """Poisson and Tweedie need a target of 0 or more, so they predict the count itself, not the change."""
    features, answer, actual, forecast = features_for(target, 1), df[f"y_{target}_h1"], [], []
    for r, _, limit in rounds:
        train = r.train_mask(df["week"], 1) & answer.notna()
        block = r.test_mask(df["week"], 1, limit) & answer.notna()
        model = lgb.LGBMRegressor(**{**LGBM, "objective": objective}).fit(df.loc[train, features], answer[train])
        actual.append(answer[block])
        forecast.append(model.predict(df.loc[block, features]))
    actual, forecast = np.concatenate(actual), np.concatenate(forecast)
    return {"wape": wape(actual, forecast), "bias_pct": bias(actual, forecast)}


def design_table(df, rounds, log=print):
    """Which clues to leave out, and how much of the predicted change to believe, for each horizon."""
    rows = []
    for target in TARGETS:
        for h in HORIZONS:
            final, trust, one, new = LEFT_OUT.get((target, h), ()), TRUST.get((target, h), 1.0), ("change",), tuple(
                RECOVERED_FEATURES + [*COLUMN_FEATURES, *CHANGES])
            options = {"one view, every clue": ((), 1.0, one), "one view, no calendar": (CALENDAR_CLUES, 1.0, one),
                       "one view, no calendar, no national or state totals": (CALENDAR_CLUES + NATIONAL_CLUES, 1.0, one),
                       "final choice without the recovered and extra columns": (final + new, trust, None),
                       "final choice": (final, trust, None)}
            if trust < 1:
                options["final choice, but believing the full change"] = (final, 1.0, None)
            for name, (left_out, believe, views) in options.items():
                p = rolling_forecasts(df, target, rounds, [h], [0.5], [f for f in all_clues(h) if f not in left_out],
                                      believe, views, log=lambda message: None)
                rows.append({"target": target, "h": h, "option": name, "wape": wape(p["actual"], p["lightgbm"]),
                             "bias_pct": bias(p["actual"], p["lightgbm"]),
                             "simple_guess_wape": wape(p["actual"], p["last_value"])})
                log(f"{target}, {h} week(s), {name}: WAPE {rows[-1]['wape']:.2f}")
    return pd.DataFrame(rows)


def tuning_table(df, rounds, log=print):
    rows = []

    def add(target, kind, name, result):
        rows.append({"target": target, "choice": kind, "option": name, **result})
        log(f"{target}, {kind}, {name}: WAPE {result['wape']:.3f}")

    for target in TARGETS:
        for name, settings in LOSSES.items():
            add(target, "loss", name, score(df, target, rounds, settings))
        if target == "admissions":
            for objective in ("poisson", "tweedie"):
                add(target, "loss", objective, count_loss(df, target, rounds, objective))
        for name, settings in TUNING_GRID.items():
            if settings:
                add(target, "trees", name, score(df, target, rounds, settings))
    return pd.DataFrame(rows)
