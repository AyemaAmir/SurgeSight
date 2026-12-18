"""Would XGBoost or CatBoost do better than LightGBM? Same clues, training rows and validation rounds for all three.

Every regressor predicts the change from "same as this week" and minimises absolute error. For admissions this is
simpler than the final model, which averages two views (see gbm.py), so these scores are only for comparing models.
"""

import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.common.definitions import PRESSURE_THRESHOLD
from src.models.baselines import last_value
from src.models.config import CORES, LGBM, SEED, TRUST
from src.models.dataset import CATEGORIES, features_for
from src.models.gbm import limits
from src.models.metrics import ranking_scores, wape
from src.models.pressure import at_or_above

TASKS = (("occupancy", 1), ("admissions", 1), ("occupancy", 4), ("admissions", 4))
SAME_SIZE = {"n_estimators": 250, "learning_rate": 0.05, "max_leaves": 63, "max_depth": 0, "grow_policy": "lossguide"}


def _xgboost(kind, **settings):
    import xgboost
    return getattr(xgboost, kind)(tree_method="hist", enable_categorical=True, n_jobs=CORES, random_state=SEED,
                                  subsample=0.8, colsample_bytree=0.7, **settings)


def _catboost(kind, **settings):
    import catboost
    return getattr(catboost, kind)(thread_count=CORES, random_seed=SEED, verbose=False, allow_writing_files=False,
                                   **settings)


REGRESSORS = {
    "LightGBM": lambda: lgb.LGBMRegressor(**{**LGBM, "objective": "l1"}),
    "XGBoost, same size": lambda: _xgboost("XGBRegressor", objective="reg:absoluteerror", min_child_weight=100, **SAME_SIZE),
    "XGBoost, deeper and longer": lambda: _xgboost("XGBRegressor", objective="reg:absoluteerror", n_estimators=500,
                                                   learning_rate=0.05, max_depth=8, min_child_weight=50),
    "CatBoost, depth 6": lambda: _catboost("CatBoostRegressor", loss_function="MAE", n_estimators=500, learning_rate=0.1, depth=6),
    "CatBoost, depth 8 and longer": lambda: _catboost("CatBoostRegressor", loss_function="MAE", n_estimators=1000,
                                                      learning_rate=0.1, depth=8),
}
CLASSIFIERS = {
    "LightGBM": lambda: lgb.LGBMClassifier(**{**LGBM, "objective": "binary"}),
    "XGBoost, same size": lambda: _xgboost("XGBClassifier", min_child_weight=20, **SAME_SIZE),
    "CatBoost, depth 8 and longer": lambda: _catboost("CatBoostClassifier", n_estimators=1000, learning_rate=0.08, depth=8),
}


def inputs_for(name, df, rows, features):
    """CatBoost wants its categories as text. The other two read pandas categories."""
    table = df.loc[rows, features]
    return table.astype({c: str for c in CATEGORIES if c in features}) if name.startswith("CatBoost") else table


def fit(name, model, df, rows, features, answer):
    """Train one model. Returns it with the seconds it took."""
    table = inputs_for(name, df, rows, features)
    extra = {"cat_features": [c for c in CATEGORIES if c in features]} if name.startswith("CatBoost") else {}
    start = time.time()
    model.fit(table, answer[rows], **extra)
    return model, time.time() - start


def add_averages(forecasts, score, lower_is_better):
    """Also try the average of LightGBM with the better version of each rival."""
    def best(family):
        names = [n for n in forecasts if n.startswith(family)]
        return forecasts[sorted(names, key=lambda n: score(forecasts[n]), reverse=not lower_is_better)[0]]
    ours, xgb, cat = forecasts["LightGBM"], best("XGBoost"), best("CatBoost")
    return {**forecasts, "Average of LightGBM and XGBoost": (ours + xgb) / 2,
            "Average of LightGBM and CatBoost": (ours + cat) / 2, "Average of all three": (ours + xgb + cat) / 3}


def compare(df, rounds, h, models, features, known, prepare, log=print):
    """Train every model on every round and score it on that round's block. `prepare(train)` gives a round its
    training answers and the step that turns a fitted model into forecasts."""
    scored, forecasts, seconds = [], {name: [] for name in models}, dict.fromkeys(models, 0.0)
    for r, _, limit in rounds:
        answer, finish = prepare(r.train_mask(df["week"], h))
        train = r.train_mask(df["week"], h) & known
        block = r.test_mask(df["week"], h, limit) & known
        scored.append(block[block].index)
        for name, make in models.items():
            model, took = fit(name, make(), df, train, features, answer)
            seconds[name] += took
            forecasts[name].append(finish(model, inputs_for(name, df, block, features), block))
        log(f"rivals, {r.name}, {h} week(s) ahead: {train.sum():,} training rows, {block.sum():,} scored")
    return np.concatenate(scored), {name: np.concatenate(parts) for name, parts in forecasts.items()}, seconds


def rows_for(task, h, measure, forecasts, seconds, score):
    return pd.DataFrame([{"task": task, "h": h, "model": name, "measure": measure, "score": score(values),
                          "train_seconds": seconds.get(name)} for name, values in forecasts.items()])


def forecast_rivals(df, rounds, target, h, models=REGRESSORS, log=print):
    features, real, trust = features_for(target, h), df[f"y_{target}_h{h}"], TRUST.get((target, h), 1.0)

    def prepare(train):
        start = last_value(df, target, train)
        return real - start, lambda model, table, block: np.clip(
            start[block].to_numpy(float) + trust * model.predict(table), *limits(target))

    scored, forecasts, seconds = compare(df, rounds, h, models, features, real.notna(), prepare, log)
    actual = real.loc[scored].to_numpy(float)

    def score(values):
        return wape(actual, values)
    return rows_for(target, h, "WAPE", add_averages(forecasts, score, lower_is_better=True), seconds, score)


def alert_rivals(df, rounds, models=CLASSIFIERS, log=print):
    """One week ahead, scored on the hospitals that are not under pressure yet."""
    full, not_yet = at_or_above(df["y_occupancy_h1"], PRESSURE_THRESHOLD), []

    def prepare(train):
        start = last_value(df, "occupancy", train)

        def finish(model, table, block):
            if model.__class__.__name__.startswith("LGBM"):              # once per round is enough
                not_yet.append((start[block] < PRESSURE_THRESHOLD).to_numpy())
            return model.predict_proba(table)[:, 1]
        return full.fillna(0).astype(int), finish

    scored, chances, seconds = compare(df, rounds, 1, models, features_for("occupancy", 1), full.notna(), prepare, log)
    keep = np.concatenate(not_yet)
    actual = full.loc[scored].to_numpy(int)[keep]

    def score(values):
        return ranking_scores(actual, values[keep])["pr_auc"]
    return rows_for("alerts, not under pressure now", 1, "PR-AUC", add_averages(chances, score, False), seconds, score)
