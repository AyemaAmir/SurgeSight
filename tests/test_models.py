import numpy as np
import pandas as pd

from src.models import gbm
from src.models.dataset import all_clues, features_for
from src.models.ets import ets_forecasts
from src.models.explain import FAMILY_OF
from src.models.splits import Round


def test_hidden_counts_become_two(table, cleaned):
    hidden = table[table["admissions_hidden"] == 1]
    assert len(hidden) == cleaned["admissions_hidden"].sum() and (hidden["admissions"] == 2).all()


def test_one_row_per_hospital_week(table, cleaned):
    assert len(table) == len(cleaned) and not table.duplicated(["hospital_pk", "week"]).any()


def test_every_clue_belongs_to_a_family():
    assert all(f in FAMILY_OF for h in (1, 2, 4) for f in all_clues(h))


def test_forecasts_stay_possible(table):
    r = Round("t", pd.Timestamp("2023-03-05"), pd.Timestamp("2023-05-07"))
    train, rows = r.train_mask(table["week"], 1), r.test_mask(table["week"])
    for target, top in (("occupancy", 1.0), ("admissions", np.inf)):
        model = gbm.fit_forecaster(table, target, 1, features_for(target, 1), train, n_estimators=20, min_child_samples=5)
        f = gbm.forecast(model, table, target, features_for(target, 1), train, rows)
        assert len(f) == rows.sum() and np.isfinite(f).all() and f.min() >= 0 and f.max() <= top


def test_ets_follows_the_level_without_seeing_the_future():
    rng = np.random.default_rng(3)
    values = 0.6 + rng.normal(0, 0.01, 60)
    values[10] = np.nan
    changed = values.copy()
    changed[55:] = 0.95
    a, b = ets_forecasts(values, 40), ets_forecasts(changed, 40)
    assert np.allclose(a[:55], b[:55])                        # forecasts made before week 55 cannot know about it
    assert abs(a[50, 0] - 0.6) < 0.03 and b[59, 0] > 0.7


def test_hidden_averages_come_back_from_the_sum(spark):
    from src.models.recover import SOURCES, add_recovered
    row = {"covid_inpatients_hidden": 1, "beds_available": 10.0, "icu_beds": 5.0}
    for average, total, days in SOURCES.values():
        row.update({average: None, total: 14.0, days: 7.0})
    row["total_adult_patients_hospitalized_confirmed_covid_7_day_sum"] = None       # hidden as well
    schema = ", ".join(f"`{name}` {'int' if name.endswith('_hidden') else 'double'}" for name in row)
    got = add_recovered(spark.createDataFrame([tuple(row.values())], schema)).first()
    assert got["beds_used_filled"] == 2.0 and got["occ_filled"] == 0.2 and got["covid_filled"] == 0.3


def test_holiday_weeks():
    import datetime

    from src.models.holidays import holiday_weeks
    weeks = holiday_weeks()
    assert datetime.date(2023, 11, 19) in weeks and datetime.date(2023, 12, 24) in weeks     # Thanksgiving, Christmas
    assert datetime.date(2023, 8, 6) not in weeks and all(week.weekday() == 6 for week in weeks)


def test_ets_through_spark_skips_hospitals_with_little_history(spark):
    from src.models.ets import run_ets
    rng = np.random.default_rng(5)
    table = pd.concat([pd.DataFrame({"hospital_pk": name, "week_no": range(weeks), "bed_occupancy": rng.uniform(0.5, 0.7, weeks)})
                       for name, weeks in (("long", 60), ("short", 10))])
    result, _ = run_ets(spark, table, "occupancy", [("test 1", 50, 60)])
    assert set(result["hospital_pk"]) == {"long"} and len(result) == 10 * 3 and result["ets"].between(0, 1).all()


def test_an_overflowing_hospital_is_full_not_unknown(spark, cleaned):
    from src.models.alerts import quiet_lately
    from src.models.dataset import build_forecast_table, to_model_types
    changed = cleaned.copy()
    row = changed.index[(changed["hospital_pk"] == "000002")][30]
    changed.loc[row, ["beds_used", "bed_occupancy", "bed_over_100"]] = [130.0, None, 1]      # what Module 1 writes
    table = to_model_types(build_forecast_table(spark.createDataFrame(changed), "2023-04-02").toPandas())
    got = table[(table["hospital_pk"] == "000002") & (table["week"] == pd.Timestamp(changed.loc[row, "week"]))]
    assert got["bed_occupancy"].isna().all() and got["occ_last"].iloc[0] == 1.0
    assert quiet_lately(got).iloc[0] == 0


def test_rivals_are_scored_on_the_same_rows(table):
    from src.models import rivals
    r = Round("t", pd.Timestamp("2023-03-05"), pd.Timestamp("2023-05-07"))
    rounds, quiet = [(r, "validation", None)], lambda message: None
    small = {name: lambda make=make: make().set_params(n_estimators=5) for name, make in rivals.REGRESSORS.items()}
    result = rivals.forecast_rivals(table, rounds, "occupancy", 1, small, quiet).set_index("model")
    assert len(result) == len(rivals.REGRESSORS) + 3 and np.isfinite(result["score"]).all()
    small = {name: lambda make=make: make().set_params(n_estimators=5) for name, make in rivals.CLASSIFIERS.items()}
    assert rivals.alert_rivals(table, rounds, small, quiet)["score"].between(0, 1).all()


def test_split_table_counts_only_known_answers(table):
    from src.models.splits import split_table
    r = Round("t", pd.Timestamp("2023-03-05"), pd.Timestamp("2023-05-07"))
    got = split_table(table, [(r, "test", None)], ["occupancy"], [1]).iloc[0]
    known = table[table["y_occupancy_h1"].notna()]
    assert got["training_rows"] == (known["week"] < "2023-02-26").sum()
    assert got["scored_rows"] == ((known["week"] >= "2023-03-05") & (known["week"] < "2023-05-07")).sum()
