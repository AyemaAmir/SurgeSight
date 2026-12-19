"""Where the app's data comes from, and how it is loaded.

The app reads ONLY the small serving layer that Module 2 writes (08_Serving_Layer) plus the small result tables in
docs/reports. It never opens the million-row data, Spark or a model.

The serving layer is found in this order:
1. the folder in the environment variable SURGESIGHT_SERVING (for example on Colab or a laptop),
2. data/serving/ inside the repository (a local copy, ignored by Git),
3. the latest GitHub Release of the repository (serving_layer.zip), downloaded once and cached.
"""

import io
import json
import os
import zipfile
from pathlib import Path

import duckdb
import pandas as pd
import requests
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS = REPO_ROOT / "docs" / "reports"
LOCAL_SERVING = REPO_ROOT / "data" / "serving"
CACHE_SERVING = Path(os.environ.get("SURGESIGHT_CACHE", "/tmp/surgesight_serving"))
RELEASE_URL = os.environ.get(
    "SURGESIGHT_RELEASE_URL",
    "https://github.com/AyemaAmir/SurgeSight/releases/latest/download/serving_layer.zip")

NEEDED = ["area_by_week.parquet", "latest_forecasts.parquet", "early_warning_list.parquet", "hospitals.parquet",
          "hospital_history.parquet", "past_forecasts_admissions.parquet", "past_alert_chances.parquet",
          "manifest.json"]


def _has_all(folder):
    return folder.is_dir() and all((folder / name).exists() for name in NEEDED)


@st.cache_resource(show_spinner="Getting the latest forecasts…")
def serving_folder():
    """The folder that holds the serving layer (downloads it once if it is not on this machine)."""
    env = os.environ.get("SURGESIGHT_SERVING")
    if env and _has_all(Path(env)):
        return Path(env)
    if _has_all(LOCAL_SERVING):
        return LOCAL_SERVING
    if not _has_all(CACHE_SERVING):
        response = requests.get(RELEASE_URL, timeout=120)
        response.raise_for_status()
        CACHE_SERVING.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            for member in archive.namelist():
                name = Path(member).name                      # flatten: ignore any folder inside the zip
                if name and not member.endswith("/"):
                    (CACHE_SERVING / name).write_bytes(archive.read(member))
    if not _has_all(CACHE_SERVING):
        missing = [n for n in NEEDED if not (CACHE_SERVING / n).exists()]
        raise FileNotFoundError(f"The serving layer is incomplete, missing: {missing}")
    return CACHE_SERVING


def path(name):
    return serving_folder() / name


@st.cache_data(show_spinner=False)
def table(name, columns=None):
    """One serving-layer Parquet file as a DataFrame."""
    df = pd.read_parquet(path(f"{name}.parquet"), columns=columns)
    for column in df.columns:
        if isinstance(df[column].dtype, pd.CategoricalDtype):
            df[column] = df[column].astype(str)
    if "hospital_pk" in df.columns:
        df["hospital_pk"] = df["hospital_pk"].astype(str)
    return df


@st.cache_data(show_spinner=False)
def report(name):
    """A small result table: docs/reports first (Module 1 and Module 2), then the copy in the serving layer."""
    for folder in (REPORTS, serving_folder()):
        file = folder / f"{name}.csv"
        if file.exists():
            return pd.read_csv(file)
    return None


@st.cache_data(show_spinner=False)
def manifest():
    return json.loads(path("manifest.json").read_text())


def query(sql, **params):
    """Run SQL on the Parquet files with DuckDB: it reads only the columns and row groups the query needs.
    Write the files as {name} in the SQL, e.g. FROM {hospital_history}."""
    files = {name.removesuffix(".parquet"): f"read_parquet('{path(name).as_posix()}')"
             for name in NEEDED if name.endswith(".parquet")}
    with duckdb.connect() as con:
        return con.execute(sql.format(**files), params).df()


@st.cache_data(show_spinner=False)
def hospital_history(hospital_pk, weeks=26):
    """One hospital's last weeks, read with DuckDB (filter pushed down into the Parquet file)."""
    df = query("SELECT week, admissions, admissions_hidden, bed_occupancy, icu_occupancy "
               "FROM {hospital_history} WHERE CAST(hospital_pk AS VARCHAR) = $pk ORDER BY week", pk=str(hospital_pk))
    return df.tail(weeks).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def state_trend():
    """Admissions this week and last week per state (and US), for the rising / flat / falling arrow."""
    area = table("area_by_week")
    last_two = sorted(area["week"].unique())[-2:]
    pivot = area[area["week"].isin(last_two)].pivot_table(index="state", columns="week", values="admissions")
    pivot.columns = ["before", "now"]
    return pivot.reset_index()


def last_week():
    return pd.Timestamp(table("latest_forecasts", ["week"])["week"].max())
