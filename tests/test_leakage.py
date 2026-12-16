"""The most important test: no clue may change when the future is deleted or rewritten."""

import datetime

import numpy as np
import pandas as pd

from src.common.definitions import HORIZONS
from src.models.dataset import all_clues, build_forecast_table, to_model_types
from src.models.splits import test_rounds as make_test_rounds
from src.models.splits import validation_rounds

CUT = datetime.date(2023, 4, 2)


def test_clues_do_not_use_the_future(spark, cleaned, table):
    past = cleaned[cleaned["week"] <= CUT]
    rebuilt = to_model_types(build_forecast_table(spark.createDataFrame(past), str(CUT)).toPandas())
    full = table[table["week"] <= pd.Timestamp(CUT)].reset_index(drop=True)
    assert len(full) == len(rebuilt)
    clues = sorted({f for h in HORIZONS for f in all_clues(h)})
    for clue in clues:
        a, b = full[clue], rebuilt[clue]
        same = (a.astype(str) == b.astype(str)) if a.dtype == "category" else np.isclose(
            a.astype(float), b.astype(float), equal_nan=True, rtol=1e-5)
        assert np.all(same), f"{clue} changed when the future was removed"
    # ... and the answers must change, which proves the test can see the future
    assert full["y_occupancy_h4"].notna().sum() > rebuilt["y_occupancy_h4"].notna().sum()


def test_last_year_clue_is_the_right_week(table):
    one = table[table["hospital_pk"] == "000001"].set_index("week")
    week = pd.Timestamp("2023-03-05")
    for h in HORIZONS:
        expected = one["bed_occupancy"].get(week + pd.Timedelta(weeks=h - 52))
        got = one.loc[week, f"occ_last_year_h{h}"]
        assert (pd.isna(expected) and pd.isna(got)) or np.isclose(expected, got)


def test_training_answers_are_known_before_each_round_starts():
    weeks = pd.Series(pd.date_range("2020-08-02", "2024-02-18", freq="7D"))
    for r in validation_rounds() + make_test_rounds(weeks.max()):
        for h in HORIZONS:
            answer_weeks = weeks[r.train_mask(weeks, h)] + pd.Timedelta(weeks=h)
            assert answer_weeks.max() < r.origin


def test_rounds_cover_the_test_weeks_once():
    weeks = pd.Series(pd.date_range("2023-07-02", "2024-02-18", freq="7D"))
    used = sum(r.test_mask(weeks).astype(int) for r in make_test_rounds(weeks.max()))
    assert (used == 1).all()
