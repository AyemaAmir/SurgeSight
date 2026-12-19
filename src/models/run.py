"""Module 2 from the command line.

    python -m src.models.run all                 # everything, in order
    python -m src.models.run forecast alerts     # only these steps
    python -m src.models.run rivals              # XGBoost and CatBoost; over an hour, so not part of "all"

Every step reads files written by earlier steps, so any step can be repeated on its own.
"""

import argparse
import json
import shutil
import time
from datetime import datetime

import pandas as pd

from src.common import paths
from src.common.definitions import HORIZONS, TEST_START
from src.models.config import TARGETS
from src.models.dataset import build_forecast_table, load_forecast_table
from src.models.forecast import MODELS, all_rounds, error_table, interval_table, rolling_forecasts

TABLE = paths.MODEL_OUTPUTS / "forecast_table"


def log(message):
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def report(table, name):
    """Small result tables go to docs/reports, where Git keeps them."""
    paths.REPORTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(paths.REPORTS / f"m2_{name}.csv", index=False, float_format="%.4f")
    log(f"saved docs/reports/m2_{name}.csv")


def load_predictions(target):
    return pd.read_parquet(paths.MODEL_OUTPUTS / f"forecasts_{target}.parquet")


def load_cutoffs():
    table = pd.read_csv(paths.REPORTS / "m2_06_alert_cutoffs.csv")
    return {(row.h, row.hospitals): row.cutoff for row in table.itertuples()}


def step_features():
    """Spark: Module 1's builder + the extra clues -> one forecasting table."""
    from src.common.spark import get_spark
    spark = get_spark("SurgeSight M2 features")
    start = time.time()
    build_forecast_table(spark.read.parquet(str(paths.CLEANED)), TEST_START).write.mode("overwrite").parquet(str(TABLE))
    rows = spark.read.parquet(str(TABLE))
    log(f"forecasting table: {rows.count():,} rows, {len(rows.columns)} columns, {time.time() - start:.0f} s")


def step_tune():
    """Clues, loss function and tree settings, on validation rounds only."""
    from src.models.tune import design_table, tuning_table
    df = load_forecast_table(TABLE)
    rounds = [r for r in all_rounds(df) if r[1] == "validation"]
    report(design_table(df, rounds, log), "02_design_choices")
    report(tuning_table(df, rounds, log), "02_tuning")


def step_rivals():
    """XGBoost and CatBoost against LightGBM, on validation rounds only."""
    from src.models import rivals
    df = load_forecast_table(TABLE)
    rounds = [r for r in all_rounds(df) if r[1] == "validation"]
    tables = [rivals.forecast_rivals(df, rounds, target, h, log=log) for target, h in rivals.TASKS]
    report(pd.concat([*tables, rivals.alert_rivals(df, rounds, log=log)], ignore_index=True), "10_model_choice")


def step_forecast():
    """Rolling-origin forecasts with ranges, for both targets and all horizons."""
    from src.models.intervals import calibrate
    from src.models.splits import split_table
    df = load_forecast_table(TABLE)
    rounds = all_rounds(df)
    report(split_table(df, rounds, TARGETS, HORIZONS), "00_split")
    errors, by_round, ranges = [], [], []
    for target in TARGETS:
        p = rolling_forecasts(df, target, rounds, log=log)
        p = calibrate(p, [r for r, _, _ in rounds], 1.0 if target == "occupancy" else None)
        p.to_parquet(paths.MODEL_OUTPUTS / f"forecasts_{target}.parquet", index=False)
        errors.append(error_table(p, by=("stage", "h")).assign(target=target))
        by_round.append(error_table(p, by=("round", "h")).assign(target=target))
        ranges.append(interval_table(p).assign(target=target))
    for tables, name in ((errors, "01_model_errors"), (by_round, "03_errors_by_round"), (ranges, "04_ranges")):
        table = pd.concat(tables, ignore_index=True)
        report(table[["target"] + [c for c in table.columns if c != "target"]], name)


def step_benchmarks():
    """ETS per hospital and Spark MLlib, against LightGBM on exactly the same rows."""
    from src.common.spark import get_spark
    from src.models import ets, mllib
    from src.models import gbm
    from src.models.dataset import features_for
    df = load_forecast_table(TABLE)
    rounds = [r for r, stage, _ in all_rounds(df) if stage == "test"]
    sample = pd.read_parquet(paths.SAMPLE, columns=["hospital_pk"])["hospital_pk"].unique()
    week_no = df.groupby("week")["week_no"].first()
    spans = [(r.name, int(week_no[r.origin]), int(week_no[r.end - pd.Timedelta(weeks=1)]) + 1) for r in rounds]
    spark = get_spark("SurgeSight M2 benchmarks")
    spark_table = spark.read.parquet(str(TABLE))
    key, errors, times = ["hospital_pk", "week", "h", "round"], [], []
    for target in TARGETS:
        p = load_predictions(target).query("stage == 'test'")
        result, seconds = ets.run_ets(spark, df, target, spans, sample)
        result = result.merge(week_no.rename_axis("week").reset_index(), on="week_no").drop(columns="week_no")
        small = p[p["hospital_pk"].isin(sample)].merge(result, on=key, how="left")
        log(f"ETS {target}: {seconds:.0f} s, no fit for {100 * small['ets'].isna().mean():.1f}% of rows")
        small["ets"] = small["ets"].fillna(small["last_value"])
        errors.append(error_table(small, {**MODELS, "ets": "ETS per hospital"}).assign(
            target=target, compared_on="10% of hospitals"))
        times.append({"target": target, "model": "ETS per hospital", "what": f"{len(sample)} hospitals x 3 rounds, Spark",
                      "rows": len(small), "seconds": seconds})
        parts, train_seconds, gbm_seconds, rows = [], 0, 0, 0
        for r in rounds:
            part, seconds, n = mllib.fit_and_forecast(spark_table, target, 1, r)
            train = r.train_mask(df["week"], 1)
            start = time.time()
            gbm.fit_forecaster(df, target, 1, features_for(target, 1), train)
            gbm_seconds, train_seconds, rows = gbm_seconds + time.time() - start, train_seconds + seconds, rows + n
            parts.append(part.assign(week=lambda t: pd.to_datetime(t["week"])))
            log(f"MLlib {target}, {r.name}: {seconds:.0f} s for {n:,} rows")
        both = p.query("h == 1").merge(pd.concat(parts), on=key)
        errors.append(error_table(both, {**MODELS, "mllib": "Spark MLlib GBT"}).assign(
            target=target, compared_on="all hospitals"))
        times += [{"target": target, "model": "Spark MLlib GBT", "what": "training, 3 rounds", "rows": rows, "seconds": train_seconds},
                  {"target": target, "model": "LightGBM", "what": "training, 3 rounds", "rows": rows, "seconds": gbm_seconds}]
    report(pd.concat(errors, ignore_index=True), "05_benchmark_errors")
    report(pd.DataFrame(times), "05_benchmark_times")
    spark.stop()

    scaling, few = [], list(sample[:160])                   # the same small job on 1, 2, 4 and 8 cores
    for cores in (1, 2, 4, 8):
        spark = get_spark("SurgeSight M2 scaling", cores=cores)
        ets.run_ets(spark, df, "occupancy", spans[:1], few[:8])                        # warm up the Python workers
        _, seconds = ets.run_ets(spark, df, "occupancy", spans[:1], few)
        scaling.append({"cores": cores, "hospitals": len(few), "seconds": seconds})
        log(f"ETS on {cores} core(s): {seconds:.1f} s")
        spark.stop()
    table = pd.DataFrame(scaling)
    report(table.assign(times_faster=table["seconds"].iloc[0] / table["seconds"]), "05_parallel_scaling")


def step_alerts():
    """Train the pressure alerts: the main rule for 3 horizons, and every other pressure rule in the plan."""
    from src.models import alerts
    df = load_forecast_table(TABLE)
    rounds = all_rounds(df)
    alerts.main_probabilities(df, rounds, log).to_parquet(paths.MODEL_OUTPUTS / "alert_chances.parquet", index=False)
    report(alerts.rule_checks(df, rounds, log), "06_pressure_rules")


def step_scorecard():
    """Score the alerts against simple rules: precision, recall, weekly watch list and weeks of warning."""
    from src.models import alerts
    df = load_forecast_table(TABLE)
    p = pd.read_parquet(paths.MODEL_OUTPUTS / "alert_chances.parquet")
    cutoffs = alerts.choose_cutoffs(p)
    report(pd.DataFrame([{"h": h, "hospitals": g, "cutoff": c} for (h, g), c in cutoffs.items()]), "06_alert_cutoffs")
    report(alerts.scorecard(p, cutoffs, load_predictions("occupancy")), "06_alert_scorecard")
    report(alerts.watch_list_scores(p), "06_watch_list")
    simple = alerts.lead_time(df, p, alerts.choose_cutoffs(p, "occupancy_now"), "occupancy_now")
    report(alerts.lead_time(df, p, cutoffs).assign(simple_rule=simple["value"]), "06_lead_time")


def step_errors():
    """Error by state, size, type, area, reporting, volume and period (RQ3)."""
    from src.models.errors import chance_table, error_by_group, error_tree
    national = load_forecast_table(TABLE).groupby("week")["national_admissions"].first()
    groups, trees, text = [], [], ""
    for target in TARGETS:
        p = load_predictions(target).query("stage == 'test' and h == 1")
        groups.append(error_by_group(p, national).assign(target=target))
        importance, rules = error_tree(p)
        trees.append(importance.assign(target=target))
        text += f"{target}: average miss per hospital\n{rules}\n"
    report(pd.concat(groups, ignore_index=True), "07_errors_by_group")
    report(pd.concat(trees, ignore_index=True), "07_error_factors")
    report(chance_table(load_predictions("admissions").query("stage == 'test'")), "07_chance_limit")
    (paths.REPORTS / "m2_07_error_tree.txt").write_text(text)


def step_explain():
    """Which clues help (RQ1): SHAP on the test weeks, and leaving one family out on two validation rounds."""
    from src.models.explain import family_ablation, fit_for_shap, shap_table
    df = load_forecast_table(TABLE)
    rounds = all_rounds(df)
    first_test = next(r for r, stage, _ in rounds if stage == "test")
    shap, families = [], []
    for target in TARGETS:
        model, features = fit_for_shap(df, target, first_test)
        shap.append(shap_table(model, df, df["week"] >= first_test.origin, features).assign(target=target))
        families.append(family_ablation(df, target, [r for r in rounds if r[1] == "validation"][1:3], log=log))
    report(pd.concat(shap, ignore_index=True), "08_shap")
    report(pd.concat(families, ignore_index=True), "08_clue_families")


def step_quality():
    """Does cleaning matter (RQ5): rebuild and retrain with one cleaning decision changed at a time."""
    from src.common.spark import get_spark
    from src.models.quality import ablation
    rounds = [r for r, stage, _ in all_rounds(load_forecast_table(TABLE)) if stage == "test"]
    scratch = paths.MODEL_OUTPUTS / "cleaning_check"
    spark = get_spark("SurgeSight M2 cleaning check")
    report(ablation(spark, paths.CLEANED, scratch, rounds, log), "09_cleaning_check")
    spark.stop()
    shutil.rmtree(scratch)                       # only needed while this step runs


def step_serving():
    """Train on every known week, forecast from the last one, and write the small files the app reads."""
    from src.models import serving
    df = load_forecast_table(TABLE)
    predictions = {target: load_predictions(target) for target in TARGETS}
    names = serving.hospital_names(paths.PROCESSED, paths.CLEANED)
    latest = serving.latest_forecasts(df, predictions, load_cutoffs(), names, log)
    keep = ["hospital_pk", "week", "target_week", "h", "actual", "last_value", "lightgbm", "low", "high"]
    chances = pd.read_parquet(paths.MODEL_OUTPUTS / "alert_chances.parquet").query("stage == 'test'")
    serving.save({
        "latest_forecasts": latest,
        "early_warning_list": serving.early_warning_list(latest),
        "hospitals": names.merge(df.groupby("hospital_pk")[["state", "size_band", "hospital_subtype"]].last().reset_index()),
        "hospital_history": df[["hospital_pk", "week", "admissions", "admissions_hidden", "bed_occupancy", "icu_occupancy"]],
        "area_by_week": serving.area_by_week(df, predictions),
        **{f"past_forecasts_{t}": p.query("stage == 'test'")[keep] for t, p in predictions.items()},
        "past_alert_chances": chances[["hospital_pk", "week", "target_week", "h", "actual", "probability", "under_pressure_now"]],
    }, paths.SERVING, paths.REPORTS, log)


def step_figures():
    from src.models.figures import draw_all
    draw_all(paths, log)


STEPS = {"features": step_features, "tune": step_tune, "forecast": step_forecast, "benchmarks": step_benchmarks,
         "alerts": step_alerts, "scorecard": step_scorecard, "errors": step_errors, "explain": step_explain,
         "quality": step_quality, "serving": step_serving, "figures": step_figures, "rivals": step_rivals}
ONLY_BY_NAME = {"rivals"}                        # slow, and nothing else needs its result


def main():
    parser = argparse.ArgumentParser(description="SurgeSight Module 2: forecasting and early warning")
    parser.add_argument("steps", nargs="+", choices=[*STEPS, "all"])
    chosen = parser.parse_args().steps
    if not paths.CLEANED.exists():
        raise SystemExit(f"No data at {paths.DATA_ROOT}. Set SURGESIGHT_DATA to the SurgeSight_Data folder.")
    paths.MODEL_OUTPUTS.mkdir(parents=True, exist_ok=True)
    took = {}
    for name in ([s for s in STEPS if s not in ONLY_BY_NAME] if "all" in chosen else chosen):
        log(f"=== {name}: {(STEPS[name].__doc__ or 'draw the figures').strip()}")
        start = time.time()
        STEPS[name]()
        took[name] = round(time.time() - start)
        log(f"=== {name} finished in {took[name]} s")
    log(json.dumps(took))


if __name__ == "__main__":
    main()
