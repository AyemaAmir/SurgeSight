"""Does cleaning matter? (Research question 5)

Each run changes one cleaning decision, rebuilds the whole table in Spark, trains again, and is then scored on
the SAME clean answers for the SAME hospital-weeks. Only the training data and the inputs differ.
"""

import numpy as np
import pandas as pd
from pyspark.sql import functions as F

from src.common.definitions import HIDDEN_CODE, TEST_START
from src.models import gbm
from src.models.config import TARGETS
from src.models.dataset import build_forecast_table, features_for, load_forecast_table
from src.models.explain import FAMILIES
from src.models.metrics import bias, wape


def keep_over_100(cleaned):
    """Undo rules 5 and 6: let occupancy above 100% back in."""
    return (cleaned.withColumn("bed_occupancy", F.when(F.col("beds_available") > 0, F.col("beds_used") / F.col("beds_available")))
                   .withColumn("icu_occupancy", F.when(F.col("icu_beds") > 0, F.col("icu_used") / F.col("icu_beds"))))


def put_code_back(cleaned):
    """Undo rule 3 in the core columns: treat -999999 as if it were a real number."""
    for column in ("beds_available", "beds_used", "icu_beds", "icu_used"):
        cleaned = cleaned.withColumn(column, F.when(F.col(f"{column}_hidden") == 1, F.lit(float(HIDDEN_CODE)))
                                              .otherwise(F.col(column)))
    return keep_over_100(cleaned)


VARIANTS = {                       # name: (change to the cleaned layer, value for hidden counts)
    "Full cleaning (ours)": (None, 2.0),
    "Hidden counts left blank": (None, None),
    "Hidden counts set to 0": (None, 0.0),
    "Occupancy above 100% kept": (keep_over_100, 2.0),
    "No cleaning of -999999": (put_code_back, float(HIDDEN_CODE)),
}
NO_QUALITY_CLUES = "Without the reporting-quality clues"


def build_variant(spark, cleaned_path, name, scratch):
    """The table goes through a Parquet file: handing 900,000 wide rows straight to pandas can fail on a Mac."""
    change, hidden_value = VARIANTS[name]
    cleaned = spark.read.parquet(str(cleaned_path))
    table = build_forecast_table(change(cleaned) if change else cleaned, TEST_START, hidden_value)
    table.write.mode("overwrite").parquet(str(scratch))
    return load_forecast_table(scratch)


def score_variant(name, table, clean, rounds, leave_out=()):
    """Train on `table`, score against `clean`. Both hold the same rows in the same order."""
    assert (table["hospital_pk"].to_numpy() == clean["hospital_pk"].to_numpy()).all()
    assert (table["week"].to_numpy() == clean["week"].to_numpy()).all()
    rows = []
    for target in TARGETS:
        features = [f for f in features_for(target, 1) if f not in leave_out]
        answer, actual, forecast, hidden = clean[f"y_{target}_h1"], [], [], []
        for r in rounds:
            train, block = r.train_mask(table["week"], 1), r.test_mask(table["week"]) & answer.notna()
            model = gbm.fit_forecaster(table, target, 1, features, train)
            forecast.append(gbm.forecast(model, table, target, features, train, block))
            actual.append(answer[block])
            hidden.append(clean.loc[block, "y_admissions_hidden_h1"])
        actual, forecast, hidden = map(np.concatenate, (actual, forecast, hidden))
        row = {"variant": name, "target": target, "wape": wape(actual, forecast), "bias_pct": bias(actual, forecast)}
        if target == "admissions":
            row["wape_not_hidden"] = wape(actual[hidden == 0], forecast[hidden == 0])
            row["average_guess_when_really_1_to_3"] = float(forecast[hidden == 1].mean())
        rows.append(row)
    return rows


def ablation(spark, cleaned_path, scratch, rounds, log=print):
    rows, clean = [], None
    for name in VARIANTS:
        table = build_variant(spark, cleaned_path, name, scratch)
        clean = table if clean is None else clean
        rows += score_variant(name, table, clean, rounds)
        log(f"cleaning check done: {name}")
    rows += score_variant(NO_QUALITY_CLUES, clean, clean, rounds, FAMILIES["Reporting quality"])
    out = pd.DataFrame(rows).sort_values("target", kind="stable", ignore_index=True)
    out["error_added_points"] = out["wape"] - out.groupby("target")["wape"].transform("first")
    return out
