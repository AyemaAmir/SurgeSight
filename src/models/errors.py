"""Where do the forecasts work and where do they not? (Research question 3)"""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, export_text

from src.models.config import BOOTSTRAP_ROUNDS, SEED

REGIONS = {
    "Northeast": "CT ME MA NH RI VT NJ NY PA", "Midwest": "IL IN MI OH WI IA KS MN MO NE ND SD",
    "South": "DE FL GA MD NC SC VA DC WV AL KY MS TN AR LA OK TX",
    "West": "AZ CO ID MT NV NM UT WY AK CA HI OR WA", "Territories": "PR VI GU AS MP",
}
REGION_OF = {state: region for region, states in REGIONS.items() for state in states.split()}


def add_groups(predictions, national=None):
    """The factors named in the plan, as readable groups. `national` = admissions in the country per week."""
    p = predictions.copy()
    p["Region"] = p["state"].astype(str).map(REGION_OF).fillna("Territories")
    p["Size"] = p["size_band"].astype(str)
    p["Hospital type"] = p["hospital_subtype"].astype(str)
    p["Area"] = np.where(p["is_metro_micro"] == 1, "urban", "rural")
    p["Reporting"] = np.where(p["coverage_mean"] >= 6, "6-7 days a week", "under 6 days a week")
    typical = p.groupby("hospital_pk", observed=True)["actual"].transform("mean")
    p["Volume"] = pd.qcut(typical.rank(method="first"), 4, labels=["lowest", "low", "high", "highest"]).astype(str)
    if national is not None:             # busy = more admissions nationally than in the middle scored week
        level = p["target_week"].map(national)
        middle = national[national.index.isin(p["target_week"].unique())].median()
        p["Period"] = np.where(level > middle, "busy COVID weeks", "quiet COVID weeks")
    return p


FACTORS = ["Region", "Size", "Hospital type", "Area", "Reporting", "Volume", "Period"]


def bootstrap_wape(group, columns, rounds=BOOTSTRAP_ROUNDS):
    """95% range for WAPE. Whole hospitals are re-sampled, because one hospital's weeks are not independent."""
    sums = pd.DataFrame({"hospital": group["hospital_pk"].to_numpy(), "total": group["actual"].abs().to_numpy(),
                         **{c: (group["actual"] - group[c]).abs().to_numpy() for c in columns}})
    sums = sums.groupby("hospital").sum().to_numpy()
    pick = np.random.default_rng(SEED).integers(0, len(sums), (rounds, len(sums)))
    drawn = sums[pick].sum(axis=1)
    return 100 * drawn[:, 1:] / drawn[:, [0]]


def error_by_group(predictions, national, factors=FACTORS):
    """WAPE of LightGBM and of the simple guess per group, with 95% ranges."""
    p, rows = add_groups(predictions, national), []
    for factor in factors + ["state"]:
        for value, g in p.groupby(factor, observed=True):
            if g["actual"].abs().sum() == 0:
                continue
            draws = bootstrap_wape(g, ["lightgbm", "last_value"])
            gain = draws[:, 1] - draws[:, 0]
            total = g["actual"].sum()
            rows.append({"factor": "State" if factor == "state" else factor, "group": value,
                         "hospitals": g["hospital_pk"].nunique(), "forecasts": len(g),
                         "average_actual": g["actual"].mean(),
                         "wape": 100 * (g["actual"] - g["lightgbm"]).abs().sum() / total,
                         "wape_low": np.percentile(draws[:, 0], 2.5), "wape_high": np.percentile(draws[:, 0], 97.5),
                         "simple_guess_wape": 100 * (g["actual"] - g["last_value"]).abs().sum() / total,
                         "gain_points": gain.mean(), "gain_low": np.percentile(gain, 2.5),
                         "gain_high": np.percentile(gain, 97.5),
                         "beats_simple_guess": bool(np.percentile(gain, 2.5) > 0)})
    return pd.DataFrame(rows)


def chance_limit(predictions, rounds=20):
    """How much error pure chance would leave in weekly counts, even if every hospital's true rate were known.
    Counts are drawn around the forecast (Poisson), and 1 to 3 is turned into 2, exactly as in the data."""
    rate, rng, limits = predictions["lightgbm"].to_numpy(), np.random.default_rng(SEED), []
    for _ in range(rounds):
        drawn = rng.poisson(rate).astype(float)
        drawn[(drawn >= 1) & (drawn <= 3)] = 2
        limits.append(100 * np.abs(drawn - rate).sum() / drawn.sum())
    return float(np.mean(limits))


def chance_table(predictions):
    rows = []
    for h, g in predictions.groupby("h"):
        simple, ours = (100 * (g["actual"] - g[c]).abs().sum() / g["actual"].sum() for c in ("last_value", "lightgbm"))
        limit = chance_limit(g)
        rows.append({"h": h, "simple_guess_wape": simple, "lightgbm_wape": ours, "chance_alone_wape": limit,
                     "share_of_possible_gain_pct": 100 * (simple - ours) / (simple - limit)})
    return pd.DataFrame(rows)


def error_tree(predictions, depth=3):
    """A small decision tree on each hospital's average miss: which factors separate easy from hard hospitals?"""
    p = add_groups(predictions)
    p["miss"] = (p["actual"] - p["lightgbm"]).abs()
    h = p.groupby("hospital_pk", observed=True).agg(
        miss=("miss", "mean"), average_level=("actual", "mean"), days_reported=("coverage_mean", "mean"),
        urban=("is_metro_micro", "max"), weeks=("miss", "size"), size=("Size", "first"),
        kind=("Hospital type", "first"), region=("Region", "first"))
    inputs = pd.get_dummies(h.drop(columns=["miss", "weeks"]), columns=["size", "kind", "region"], dtype=float)
    tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=100, random_state=SEED)
    tree.fit(inputs, h["miss"], sample_weight=h["weeks"])
    importance = pd.DataFrame({"factor": inputs.columns, "importance": tree.feature_importances_})
    return (importance[importance["importance"] > 0].sort_values("importance", ascending=False, ignore_index=True),
            export_text(tree, feature_names=list(inputs.columns), decimals=3))
