"""The main model: LightGBM trained on all hospitals together.

It never predicts the value itself. It predicts how far the value moves away from a simple guess, so "nothing
changes" is its starting point and it only has to learn when that is wrong. There are three ways ("views") to
say how far something moved. For admissions, two views are averaged, because they make different mistakes.
Every view minimises absolute error, the same thing WAPE measures.
"""

import lightgbm as lgb
import numpy as np

from src.models.baselines import average_4_weeks, last_value
from src.models.config import LGBM, VIEWS


def limits(target):
    return (0.0, 1.0) if target == "occupancy" else (0.0, None)


def log_count(values):
    return np.log1p(values.clip(lower=0))


# view: (the starting point, the scale it works on, the way back)
VIEW_STEPS = {
    "change": (last_value, lambda v: v, lambda v: v),                   # this week + a number
    "change from average": (average_4_weeks, lambda v: v, lambda v: v),  # 4-week average + a number
    "growth": (last_value, log_count, np.expm1),                        # this week x a factor
}


def fit_forecaster(df, target, h, features, train, quantile=0.5, views=None, **settings):
    """Train for one target, one horizon and one quantile (0.5 = the forecast itself). Returns {view: model}."""
    views = views or (VIEWS[target] if quantile == 0.5 else ("change",))
    answer, models = df[f"y_{target}_h{h}"], {}
    rows = train & answer.notna()
    for view in views:
        start, scale, _ = VIEW_STEPS[view]
        move = (scale(answer) - scale(start(df, target, train)))[rows]
        model = lgb.LGBMRegressor(**{**LGBM, "objective": "quantile", "alpha": quantile, **settings})
        models[view] = model.fit(df.loc[rows, features], move)
    return models


def forecast(models, df, target, features, train, rows, trust=1.0):
    """The average over the views. `trust` below 1 keeps the forecast closer to the simple guess."""
    parts = []
    for view, model in models.items():
        start, scale, back = VIEW_STEPS[view]
        begin = scale(start(df, target, train)[rows]).to_numpy(dtype=float)
        parts.append(np.clip(back(begin + trust * model.predict(df.loc[rows, features])), *limits(target)))
    return np.mean(parts, axis=0)


def fit_classifier(df, answer, features, train, **settings):
    """Chance that `answer` is 1."""
    rows = train & answer.notna()
    model = lgb.LGBMClassifier(**{**LGBM, "objective": "binary", **settings})
    return model.fit(df.loc[rows, features], answer[rows].astype(int))


def probability(model, df, features, rows):
    return model.predict_proba(df.loc[rows, features])[:, 1]
