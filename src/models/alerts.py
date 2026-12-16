"""Early warning: the chance that a hospital is under pressure 1, 2 or 4 weeks from now.

Most pressure weeks simply follow another pressure week, so a warning that says "still full" looks good but
helps nobody. Every score is therefore also given for hospitals that are NOT under pressure yet.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.common.definitions import HORIZONS, PRESSURE_THRESHOLD
from src.models import gbm
from src.models.baselines import last_value
from src.models.dataset import features_for
from src.models.forecast import KEEP
from src.models.metrics import alert_scores, ranking_scores
from src.models.pressure import at_or_above, fresh_onsets, pressure_answers

ALL, NOT_NOW, QUIET = "All hospitals", "Not under pressure now", "Quiet for 4 weeks or more"
GROUPS = {ALL: lambda p: np.ones(len(p), dtype=bool),
          NOT_NOW: lambda p: (p["under_pressure_now"] == 0).to_numpy(),
          QUIET: lambda p: ((p["under_pressure_now"] == 0) & (p["quiet"] == 1)).to_numpy()}


def quiet_lately(df):
    """1 if none of the last 4 weeks (this one included) was under pressure."""
    return (~(df["occ_known_max4"] >= PRESSURE_THRESHOLD)).astype(int)


def raise_alerts(predictions, cutoffs, score="probability"):
    """Each hospital is held to the cut-off of its own situation: full now, full lately, or quiet for a while.
    One shared cut-off would hardly ever warn about a quiet hospital, where new pressure is rare."""
    group = np.where(predictions["under_pressure_now"] == 1, ALL, np.where(predictions["quiet"] == 1, QUIET, NOT_NOW))
    level = np.array([cutoffs[(h, g)] for h, g in zip(predictions["h"], group)])
    return predictions[score].to_numpy() >= level


def rolling_probabilities(df, answer, rounds, h, known_after=None, features=None, log=print):
    """Out-of-sample chances for one yes/no answer. `known_after` = weeks until the answer is known."""
    known_after, features, parts = known_after or h, features or features_for("occupancy", h), []
    for r, stage, limit in rounds:
        train = r.train_mask(df["week"], known_after)
        rows = r.test_mask(df["week"], known_after, limit) & answer.notna()
        model = gbm.fit_classifier(df, answer, features, train)
        out = df.loc[rows, KEEP].copy()
        out["target_week"] = out["week"] + pd.Timedelta(weeks=h)
        out["round"], out["stage"], out["h"] = r.name, stage, h
        out["actual"] = answer[rows].astype(int)
        out["probability"] = gbm.probability(model, df, features, rows)
        out["occupancy_now"] = last_value(df, "occupancy", train)[rows]
        out["under_pressure_now"] = (out["occupancy_now"] >= PRESSURE_THRESHOLD).astype(int)
        out["quiet"] = quiet_lately(df)[rows]
        parts.append(out)
        log(f"alerts, {r.name}, {h} week(s) ahead: {rows.sum():,} chances")
    return pd.concat(parts, ignore_index=True)


def main_probabilities(df, rounds, log=print):
    return pd.concat([rolling_probabilities(df, at_or_above(df[f"y_occupancy_h{h}"], PRESSURE_THRESHOLD),
                                            rounds, h, log=log) for h in HORIZONS], ignore_index=True)


def best_cutoff(actual, probability):
    """The cut-off with the best balance of precision and recall (F1)."""
    precision, recall, cutoffs = precision_recall_curve(actual, probability)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(cutoffs[np.argmax(f1[:-1])])


def choose_cutoffs(predictions, score="probability"):
    """(horizon, group) -> cut-off, from the validation rounds only."""
    validation = predictions[predictions["stage"] == "validation"]
    return {(h, name): best_cutoff(g.loc[keep(g), "actual"], g.loc[keep(g), score])
            for h, g in validation.groupby("h") for name, keep in GROUPS.items()}


def scorecard(predictions, cutoffs, occupancy_forecasts):
    """Test-round scores for four ways to raise an alert. The second simple rule is the fair opponent: it is also
    allowed to warn about hospitals that are nearly full, with its own best cut-off from the validation rounds."""
    nearly_full = choose_cutoffs(predictions, "occupancy_now")
    test = predictions[predictions["stage"] == "test"].merge(
        occupancy_forecasts[["hospital_pk", "week", "h", "lightgbm"]], on=["hospital_pk", "week", "h"], how="left")
    rows = []
    for h, all_rows in test.groupby("h"):
        for name, keep in GROUPS.items():
            g = all_rows[keep(all_rows)]
            ways = {"Simple rule: under pressure now": g["under_pressure_now"] == 1,
                    "Simple rule: nearly full now": g["occupancy_now"] >= nearly_full[(h, name)],
                    "Forecast at or above 85%": g["lightgbm"] >= PRESSURE_THRESHOLD,
                    "Alert model": g["probability"] >= cutoffs[(h, name)]}
            for way, fired in ways.items():
                row = {"h": h, "hospitals": name, "alert": way, "hospital_weeks": len(g),
                       "pressure_rate": g["actual"].mean(), **alert_scores(g["actual"], fired)}
                if way == "Alert model":
                    row.update(cutoff=cutoffs[(h, name)], **ranking_scores(g["actual"], g["probability"]))
                if way == "Simple rule: nearly full now":
                    row.update(cutoff=nearly_full[(h, name)], pr_auc=ranking_scores(g["actual"], g["occupancy_now"])["pr_auc"])
                rows.append(row)
    return pd.DataFrame(rows)


def watch_list_scores(predictions, sizes=(25, 50, 100, 200)):
    """If staff can only call the top N hospitals each week that are not full yet, how many calls are right?"""
    test = predictions[(predictions["stage"] == "test") & (predictions["under_pressure_now"] == 0)]
    rows = []
    for h, g in test.groupby("h"):
        rank, fullest = (g.groupby("week")[c].rank(ascending=False, method="first") for c in ("probability", "occupancy_now"))
        for n in sizes:
            listed = g[rank <= n]
            rows.append({"h": h, "hospitals_listed_per_week": n, "share_right": listed["actual"].mean(),
                         "share_of_new_pressure_caught": listed["actual"].sum() / g["actual"].sum(),
                         "share_right_if_fullest_listed": g.loc[fullest <= n, "actual"].mean(),
                         "share_right_if_picked_at_random": g["actual"].mean()})
    return pd.DataFrame(rows)


def lead_time(df, predictions, cutoffs, score="probability"):
    """For every fresh onset in the test weeks: was an alert raised 1, 2 or 4 weeks before?
    `score` and `cutoffs` choose the alert: the model's chance, or the simple "nearly full now" rule. Only onsets that could have been warned about at all three horizons are counted."""
    test = predictions[predictions["stage"] == "test"].copy()
    test["fired"] = raise_alerts(test, cutoffs, score)
    fired = test.pivot(index=["hospital_pk", "target_week"], columns="h", values="fired").dropna()
    onsets = fresh_onsets(df).rename(columns={"week": "target_week"})
    warned = onsets.merge(fired.reset_index(), on=["hospital_pk", "target_week"])
    horizons = sorted(test["h"].unique())
    hit = warned[horizons].astype(bool).to_numpy()
    earliest = np.where(hit.any(axis=1), (hit * np.array(horizons)).max(axis=1), 0)
    watched = test[test["quiet"] == 1]
    rows = [{"measure": "Alerts raised per week for quiet hospitals, all horizons",
             "count": int(watched["fired"].sum()), "share": watched["fired"].sum() / watched["week"].nunique()},
            {"measure": "Fresh onsets in the test weeks", "count": len(warned), "share": 1.0}]
    rows += [{"measure": f"Alert raised {h} week(s) before", "count": int(hit[:, i].sum()), "share": hit[:, i].mean()}
             for i, h in enumerate(horizons)]
    rows.append({"measure": "Caught by at least one alert", "count": int((earliest > 0).sum()),
                 "share": (earliest > 0).mean()})
    rows.append({"measure": "Average weeks of warning when caught", "count": int((earliest > 0).sum()),
                 "share": earliest[earliest > 0].mean()})
    return pd.DataFrame(rows).rename(columns={"share": "value"})


def rule_checks(df, rounds, log=print):
    """The same model and the same scoring under every pressure rule in the plan, one week ahead."""
    rows = []
    for name, (answer, known_after) in pressure_answers(df).items():
        p = rolling_probabilities(df, answer, rounds, 1, known_after, log=lambda message: None)
        validation, test = p[p["stage"] == "validation"], p[p["stage"] == "test"]
        cutoff = best_cutoff(validation["actual"], validation["probability"])
        rows.append({"pressure_rule": name, "hospital_weeks": len(test), "pressure_rate": test["actual"].mean(),
                     "cutoff": cutoff, **alert_scores(test["actual"], test["probability"] >= cutoff),
                     **ranking_scores(test["actual"], test["probability"])})
        log(f"pressure rule scored: {name}")
    return pd.DataFrame(rows)
