"""The serving layer: small, ready-made files for the app, so it never opens the full data or a model.

`latest_forecasts` is a real forecast: trained on every known week, made from the last week in the data.
"""

import json
from datetime import datetime

import pandas as pd

from src.common.definitions import HORIZONS, PRESSURE_THRESHOLD, TEST_START
from src.models import gbm
from src.models.alerts import quiet_lately, raise_alerts
from src.models.baselines import last_value
from src.models.config import QUANTILES, TRUST
from src.models.dataset import features_for
from src.models.intervals import margins
from src.models.pressure import at_or_above
from src.models.splits import Round


def latest_forecasts(df, predictions, cutoffs, hospitals, log=print):
    """One row per hospital and horizon: forecast, range, chance of pressure and alert, from the last week."""
    last_week = df["week"].max()
    now = Round("latest", last_week + pd.Timedelta(weeks=1), last_week + pd.Timedelta(weeks=1))
    rows, parts = df["week"] == last_week, []
    for h in HORIZONS:
        train = now.train_mask(df["week"], h)
        out = df.loc[rows, ["hospital_pk", "state", "size_band", "week", "admissions", "occ_last", "bed_over_100"]].copy()
        out = out.rename(columns={"admissions": "admissions_now", "occ_last": "occupancy_now"})
        out["h"], out["target_week"] = h, last_week + pd.Timedelta(weeks=h)
        for target in ("admissions", "occupancy"):
            features = features_for(target, h)
            low, middle, high = (gbm.forecast(gbm.fit_forecaster(df, target, h, features, train, q), df, target, features,
                                              train, rows, TRUST.get((target, h), 1.0) if q == 0.5 else 1.0)
                                 for q in QUANTILES)
            margin = margins(predictions[target]).query("h == @h").set_index("size_band")["margin"]
            margin = out["size_band"].astype(str).map(margin).fillna(margin.median()).to_numpy()
            upper = 1.0 if target == "occupancy" else None
            out[f"{target}_forecast"] = middle
            out[f"{target}_low"] = pd.Series(low - margin, out.index).clip(0, upper).clip(upper=out[f"{target}_forecast"])
            out[f"{target}_high"] = pd.Series(high + margin, out.index).clip(0, upper).clip(lower=out[f"{target}_forecast"])
        answer = at_or_above(df[f"y_occupancy_h{h}"], PRESSURE_THRESHOLD)
        out["pressure_chance"] = gbm.probability(gbm.fit_classifier(df, answer, features, train), df, features, rows)
        out["under_pressure_now"] = (last_value(df, "occupancy", train)[rows] >= PRESSURE_THRESHOLD).astype(int)
        out["quiet"] = quiet_lately(df)[rows]
        out["alert"] = raise_alerts(out, cutoffs, "pressure_chance").astype(int)
        parts.append(out)
        log(f"latest forecast, {h} week(s) ahead: {len(out):,} hospitals")
    return pd.concat(parts, ignore_index=True).merge(hospitals, on="hospital_pk", how="left")


def early_warning_list(latest):
    """Hospitals that are not full yet, most likely first."""
    quiet = latest[(latest["under_pressure_now"] == 0)].sort_values(["h", "pressure_chance"], ascending=[True, False])
    quiet = quiet.assign(rank=quiet.groupby("h").cumcount() + 1)
    return quiet[["h", "rank", "hospital_pk", "hospital_name", "city", "state", "latitude", "longitude", "size_band", "occupancy_now",
                  "occupancy_forecast", "occupancy_low", "occupancy_high", "pressure_chance", "alert", "target_week"]]


def hospital_names(processed_path, cleaned_path=None):
    """The latest published name, address and city of every hospital, plus its map location from the Cleaned layer
    (Module 1 turns the geocoded address into longitude and latitude)."""
    names = pd.read_parquet(processed_path, columns=["hospital_pk", "hospital_name", "address", "city", "zip", "collection_week"])
    names["hospital_pk"] = names["hospital_pk"].astype(str)
    names = (names.sort_values("collection_week").drop_duplicates("hospital_pk", keep="last")
                  .drop(columns="collection_week").reset_index(drop=True))
    if cleaned_path is None:
        return names
    place = pd.read_parquet(cleaned_path, columns=["hospital_pk", "week", "longitude", "latitude"])
    place["hospital_pk"] = place["hospital_pk"].astype(str)
    place = (place.dropna(subset=["latitude", "longitude"]).sort_values("week")
                  .drop_duplicates("hospital_pk", keep="last").drop(columns="week"))
    return names.merge(place, on="hospital_pk", how="left")


def area_by_week(df, predictions):
    """National and state totals: what happened, and the one-week-ahead forecasts added up."""
    history = df.assign(pressure=df["pressure_now"])
    state = history.groupby(["state", "week"], observed=True).agg(
        admissions=("admissions", "sum"), occupancy=("bed_occupancy", "mean"), pressure_share=("pressure", "mean"),
        hospitals=("hospital_pk", "size")).reset_index()
    national = history.groupby("week").agg(
        admissions=("admissions", "sum"), occupancy=("bed_occupancy", "mean"), pressure_share=("pressure", "mean"),
        hospitals=("hospital_pk", "size")).reset_index().assign(state="US")
    ahead = predictions["admissions"].query("h == 1")
    columns = {"lightgbm": "admissions_forecast", "last_value": "admissions_simple_guess", "actual": "admissions_scored"}
    by_state = ahead.groupby(["state", "target_week"], observed=True)[list(columns)].sum().reset_index()
    by_nation = ahead.groupby("target_week")[list(columns)].sum().reset_index().assign(state="US")
    sums = pd.concat([by_nation, by_state]).rename(columns={**columns, "target_week": "week"}).astype({"state": str})
    return pd.concat([national, state]).astype({"state": str}).merge(sums, on=["state", "week"], how="left")


def save(tables, folder, reports, log=print):
    """Parquet for the big tables, plus the small result tables and a manifest that says what everything is."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(folder / f"{name}.parquet", index=False)
    for report in sorted(reports.glob("m2_*.csv")):
        (folder / report.name).write_bytes(report.read_bytes())
    files = [{"file": f.name, "kb": round(f.stat().st_size / 1024, 1)} for f in sorted(folder.iterdir())
             if f.suffix in (".parquet", ".csv")]
    (folder / "manifest.json").write_text(json.dumps(
        {"made_on": f"{datetime.now():%Y-%m-%d %H:%M}", "test_start": TEST_START,
         "pressure_threshold": PRESSURE_THRESHOLD, "horizons": HORIZONS, "files": files}, indent=2))
    log(f"serving layer: {len(files)} files, {sum(f['kb'] for f in files) / 1024:.1f} MB")
