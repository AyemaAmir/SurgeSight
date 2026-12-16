"""Classic statistics benchmark: one small ETS model per hospital, fitted side by side by Spark.

ETS (exponential smoothing with a damped trend) follows each hospital's own level and trend. The fits do not
depend on each other, so Spark can hand one hospital to each free worker ("embarrassingly parallel" work).
It runs on Module 1's 10% sample of hospitals, as the plan asks.
"""

import time

import numpy as np
import pandas as pd

from src.common.definitions import HORIZONS

MIN_WEEKS = 30                    # with less history the hospital keeps "same as this week"
OUTPUT_SCHEMA = "hospital_pk string, week_no int, h int, round string, ets double"


def ets_forecasts(values, train_weeks, horizons=HORIZONS):
    """Fit on the first `train_weeks` values, then move through the rest one week at a time.
    Row t, column i = the forecast made after seeing week t, horizons[i] weeks ahead. Blanks are allowed."""
    from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
    # "estimated" keeps the start level among the fitted settings, so it comes from training weeks only.
    # (The default, "concentrated", would work it out again from all weeks, which leaks the future.)
    options = {"trend": True, "damped_trend": True, "initialization_method": "estimated"}
    settings = ExponentialSmoothing(values[:train_weeks], **options).fit(disp=0, maxiter=60).params
    result = ExponentialSmoothing(values, **options).filter(settings)
    design, move = result.filter_results.design[:, :, 0], result.filter_results.transition[:, :, 0]
    state = result.filter_results.predicted_state[:, 1:]          # what is expected for week t+1, seen from week t
    return np.column_stack([(design @ np.linalg.matrix_power(move, h - 1) @ state)[0] for h in horizons])


def fit_one_hospital(rounds, column, upper):
    """Build the function Spark runs on each hospital's own small table. `rounds` = [(name, first, end week)]."""
    def fit(table):
        import warnings
        warnings.filterwarnings("ignore")
        table = table.sort_values("week_no")
        weeks = np.arange(table["week_no"].min(), table["week_no"].max() + 1)
        values = table.set_index("week_no")[column].reindex(weeks).to_numpy(dtype=float)
        parts = []
        for name, first, end in rounds:
            inside = (weeks >= first) & (weeks < end)
            train_weeks = int((weeks < first).sum())
            if not inside.any() or np.isfinite(values[:train_weeks]).sum() < MIN_WEEKS:
                continue
            try:
                forecasts = ets_forecasts(values, train_weeks)
            except (np.linalg.LinAlgError, ValueError):
                continue                                          # no fit: scored as "same as this week"
            for i, h in enumerate(HORIZONS):
                parts.append(pd.DataFrame({"hospital_pk": table["hospital_pk"].iloc[0], "week_no": weeks[inside],
                                           "h": h, "round": name, "ets": np.clip(forecasts[inside, i], 0, upper)}))
        return pd.concat(parts) if parts else pd.DataFrame(columns=["hospital_pk", "week_no", "h", "round", "ets"])
    return fit


def run_ets(spark, table, target, rounds, hospitals=None):
    """Forecasts for every hospital in `table` (pandas), and the seconds it took."""
    column, upper = ("bed_occupancy", 1.0) if target == "occupancy" else ("admissions", None)
    if hospitals is not None:
        table = table[table["hospital_pk"].isin(hospitals)]
    ready = spark.createDataFrame(table[["hospital_pk", "week_no", column]].astype({"hospital_pk": str, column: float}))
    cores = spark.sparkContext.defaultParallelism
    start = time.time()
    result = (ready.repartition(cores * 4, "hospital_pk").groupBy("hospital_pk")
              .applyInPandas(fit_one_hospital(rounds, column, upper), OUTPUT_SCHEMA).toPandas())
    return result, time.time() - start
