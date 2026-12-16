import numpy as np
import pandas as pd
import pytest

from src.models.dataset import COLUMN_FEATURES, ED_VISITS, FLU
from src.models.recover import SOURCES

WEEKS = 80


def fake_cleaned(hospitals=6, weeks=WEEKS, seed=0):
    """A small made-up Cleaned layer with hidden counts, blanks and a missing week."""
    rng, rows = np.random.default_rng(seed), []
    for i in range(hospitals):
        for w in range(weeks):
            if i == 0 and w == 40:
                continue                                           # one hospital skips a week
            beds, used = 100.0 + i, float(rng.integers(50, 101))
            hidden = int(rng.random() < 0.2)
            rows.append({
                "hospital_pk": f"{i:06d}", "week": pd.Timestamp("2022-01-02") + pd.Timedelta(weeks=w),
                "state": "NY" if i % 2 else "CA", "year": 2022, "hospital_subtype": "Short Term", "is_metro_micro": True,
                "admissions": None if hidden else float(rng.integers(4, 60)), "admissions_hidden": hidden,
                "covid_inpatients": float(rng.integers(0, 30)), "covid_inpatients_hidden": 0,
                "beds_available": beds, "beds_used": used, "icu_beds": 20.0, "icu_used": float(rng.integers(0, 20)),
                "bed_occupancy": None if rng.random() < 0.05 else used / beds,
                "icu_occupancy": float(rng.random()), "was_reported": 1, "coverage_mean": 7.0, "bed_over_100": 0,
                FLU: float(rng.integers(0, 9)), ED_VISITS: float(rng.integers(100, 900)),
                **{column: float(rng.integers(4, 90)) for column in COLUMN_FEATURES.values()},
                **{total: float(rng.integers(4, 28)) for _, total, _ in SOURCES.values()},
                **{days: 7.0 for _, _, days in SOURCES.values()},
            })
    table = pd.DataFrame(rows)
    table["week"] = table["week"].dt.date
    return table


@pytest.fixture(scope="session")
def spark():
    from src.common.spark import get_spark
    session = get_spark("tests", cores=2, memory="2g", shuffle_partitions=2)
    yield session
    session.stop()


@pytest.fixture(scope="session")
def cleaned():
    return fake_cleaned()


@pytest.fixture(scope="session")
def table(spark, cleaned):
    from src.models.dataset import build_forecast_table, to_model_types
    return to_model_types(build_forecast_table(spark.createDataFrame(cleaned), "2023-04-02").toPandas())
