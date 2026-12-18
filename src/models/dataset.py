"""The forecasting table: Module 1's features, plus the extra clues and targets Module 2 needs.

Module 1's own builder (`build_model_ready`) is reused, not copied. Module 2 changes only what goes into it:
a hidden admissions count (a value of 1 to 3) becomes 2 instead of missing. Leaving it missing would drop
23% of the weeks, nearly all of them quiet, and teach the models to guess too high for small hospitals.
"""

from pyspark.sql import Window
from pyspark.sql import functions as F

from src.common.definitions import HORIZONS, PRESSURE_THRESHOLD
from src.features.build import FEATURES, build_model_ready, value_at, weeks_around
from src.models.config import LEFT_OUT
from src.models.holidays import holiday_in
from src.models.recover import add_recovered

HIDDEN_FILL = 2.0                # the middle of 1 to 3, so the true value is never more than 1 away
WEEKS_PER_YEAR = 52

FLU = "total_patients_hospitalized_confirmed_influenza_7_day_avg"
ED_VISITS = "previous_day_total_ed_visits_7_day_sum"

EXTRA_FEATURES = [
    "occ_last", "adm_last",                                      # last known value, see known_occupancy
    "occ_lag3", "adm_lag3", "occ_roll12", "occ_std8", "occ_max8", "occ_min8", "adm_roll2",
    "pressure_weeks_12", "occ_known_max4",                       # how often, and how close to, full lately
    "covid_inpatients", "covid_inpatients_change",               # people already in a bed with COVID
    "flu_inpatients", "ed_visits",
    "beds_available", "beds_change",                             # occupancy also moves when beds do
    "state_occupancy", "state_occ_change", "state_adm_growth", "national_adm_growth",
]
RECOVERED_FEATURES = [                                           # see recover.py
    "occ_filled", "occ_filled_lag1", "occ_filled_lag2", "occ_filled_lag3", "occ_filled_lag4", "occ_filled_roll4",
    "icu_occ_filled", "covid_filled", "covid_filled_lag2", "covid_filled_change", "flu_filled", "flu_filled_change",
]
_ADMITTED = "previous_day_admission_"
COLUMN_FEATURES = {                                              # columns of the file nobody used yet
    "suspected_admissions": f"{_ADMITTED}adult_covid_suspected_7_day_sum",
    "child_admissions": f"{_ADMITTED}pediatric_covid_confirmed_7_day_sum",
    "flu_admissions": f"{_ADMITTED}influenza_confirmed_7_day_sum",
    "admissions_70s": f"{_ADMITTED}adult_covid_confirmed_70_79_7_day_sum",
    "admissions_80plus": f"{_ADMITTED}adult_covid_confirmed_80plus_7_day_sum",
    "covid_ed_visits": "previous_day_covid_ed_visits_7_day_sum",
    "covid_icu_patients": "staffed_icu_adult_patients_confirmed_covid_7_day_sum",
    "adult_bed_days": "all_adult_hospital_inpatient_bed_occupied_7_day_sum",
}
CHANGES = {"suspected_change": "suspected_admissions", "flu_admissions_change": "flu_admissions",
           "covid_ed_change": "covid_ed_visits", "ed_visits_change": "ed_visits"}
CATEGORIES = ["state", "size_band", "hospital_subtype"]
BASE_FEATURES = FEATURES + ["state"]


def seasonal_feature(h):
    """Occupancy in the same calendar week one year before the week being forecast."""
    return f"occ_last_year_h{h}"


def all_clues(h):
    return (BASE_FEATURES + EXTRA_FEATURES + RECOVERED_FEATURES + [*COLUMN_FEATURES, *CHANGES]
            + [seasonal_feature(h), "holiday_now", f"holiday_h{h}"])


def features_for(target, h):
    """The model inputs for one target and horizon."""
    return [f for f in all_clues(h) if f not in LEFT_OUT.get((target, h), ())]


def fill_hidden(cleaned, value=HIDDEN_FILL):
    """Give hidden counts a number. `value=None` leaves them missing (Module 1's table as it is)."""
    for column in ("admissions", "covid_inpatients"):
        cleaned = cleaned.withColumn(column, F.when(F.col(f"{column}_hidden") == 1, F.lit(value).cast("double"))
                                              .otherwise(F.col(column)))
    return cleaned


def growth(now, before):
    """Change as a share of last week, safe when last week was near zero."""
    return (F.col(now) - F.col(before)) / (F.col(before) + F.lit(1.0))


def known_occupancy():
    """What we really know about this week when Module 1's occupancy is blank:
    under 4 patients a day (recovered from the 7-day sum), or more patients than beds (blanked as impossible).
    A hospital reporting over 100% is full, not "unknown", so here it counts as 100%."""
    return F.coalesce("bed_occupancy", "occ_filled", F.when(F.col("bed_over_100") == 1, F.lit(1.0)))


def add_extra_features(df):
    """Every column here uses the current week and earlier weeks only (tests/test_leakage.py checks it)."""
    df = (df.withColumn("_known", known_occupancy())
            .withColumn("_full", (F.col("_known") >= PRESSURE_THRESHOLD).cast("int"))
            .withColumn("occ_last", F.last("_known", ignorenulls=True).over(weeks_around(-WEEKS_PER_YEAR, 0)))
            .withColumn("adm_last", F.last("admissions", ignorenulls=True).over(weeks_around(-WEEKS_PER_YEAR, 0)))
            .withColumn("occ_known_max4", F.max("_known").over(weeks_around(-3, 0)))
            .withColumn("occ_lag3", value_at("bed_occupancy", -3))
            .withColumn("adm_lag3", value_at("admissions", -3))
            .withColumn("adm_roll2", F.avg("admissions").over(weeks_around(-1, 0)))
            .withColumn("occ_roll12", F.avg("bed_occupancy").over(weeks_around(-11, 0)))
            .withColumn("occ_std8", F.stddev("bed_occupancy").over(weeks_around(-7, 0)))
            .withColumn("occ_max8", F.max("bed_occupancy").over(weeks_around(-7, 0)))
            .withColumn("occ_min8", F.min("bed_occupancy").over(weeks_around(-7, 0)))
            .withColumn("pressure_weeks_12", F.sum("_full").over(weeks_around(-11, 0)))
            .withColumn("covid_inpatients_change", F.col("covid_inpatients") - value_at("covid_inpatients", -1))
            .withColumn("beds_change", F.col("beds_available") - value_at("beds_available", -1)))
    for k in (1, 2, 3, 4):
        df = df.withColumn(f"occ_filled_lag{k}", value_at("occ_filled", -k))
    df = (df.withColumn("occ_filled_roll4", F.avg("occ_filled").over(weeks_around(-3, 0)))
            .withColumn("covid_filled_lag2", value_at("covid_filled", -2))
            .withColumn("covid_filled_change", F.col("covid_filled") - value_at("covid_filled", -1))
            .withColumn("flu_filled_change", F.col("flu_filled") - value_at("flu_filled", -1))
            .withColumn("holiday_now", holiday_in(F.col("week"))))
    for name, column in CHANGES.items():
        df = df.withColumn(name, F.col(column) - value_at(column, -1))
    for h in HORIZONS:
        df = (df.withColumn(seasonal_feature(h), value_at("bed_occupancy", h - WEEKS_PER_YEAR))
                .withColumn(f"holiday_h{h}", holiday_in(F.date_add("week", 7 * h))))
    df = df.drop("_known", "_full")

    by_state = Window.partitionBy("state").orderBy("week_no").rangeBetween(-1, -1)
    state = (df.groupBy("state", "week_no").agg(F.avg("bed_occupancy").alias("state_occupancy"))
               .withColumn("state_occ_change", F.col("state_occupancy") - F.max("state_occupancy").over(by_state)))
    df = df.join(F.broadcast(state), ["state", "week_no"], "left")
    for area in ("state", "national"):
        df = (df.withColumn("_before", F.col(f"{area}_admissions") - F.col(f"{area}_adm_change"))
                .withColumn(f"{area}_adm_growth", growth(f"{area}_admissions", "_before")).drop("_before"))
    return df


def add_extra_targets(df):
    """Extra answers: was the future count hidden, and pressure in both of the next two weeks."""
    for h in HORIZONS:
        df = df.withColumn(f"y_admissions_hidden_h{h}", value_at("admissions_hidden", h))
    both = F.col("y_occupancy_h1").isNotNull() & F.col("y_occupancy_h2").isNotNull()
    return df.withColumn("y_sustained_h1", F.when(both, (F.least("y_occupancy_h1", "y_occupancy_h2")
                                                         >= PRESSURE_THRESHOLD).cast("int")))


def build_forecast_table(cleaned, test_start, hidden_value=HIDDEN_FILL):
    """Cleaned layer in, forecasting table out: one row per hospital and week."""
    cleaned = fill_hidden(add_recovered(cleaned), hidden_value)
    ready = build_model_ready(cleaned, test_start)
    extra = cleaned.select("hospital_pk", "week", "beds_available", "covid_inpatients",
                           F.col(FLU).alias("flu_inpatients"), F.col(ED_VISITS).alias("ed_visits"),
                           "bed_over_100", "occ_filled", "icu_occ_filled", "covid_filled", "flu_filled",
                           *[F.col(column).alias(name) for name, column in COLUMN_FEATURES.items()])
    return add_extra_targets(add_extra_features(ready.join(extra, ["hospital_pk", "week"], "left")))


def to_model_types(df):
    """pandas types LightGBM understands: categories, plain numbers and real dates."""
    import pandas as pd
    df = df.copy()
    df["week"] = pd.to_datetime(df["week"])
    for column in CATEGORIES:
        df[column] = pd.Categorical(df[column], categories=sorted(df[column].dropna().unique()))
    df["is_metro_micro"] = df["is_metro_micro"].astype("int8")
    floats = df.select_dtypes("float64").columns
    df[floats] = df[floats].astype("float32")
    return df.sort_values(["hospital_pk", "week"], ignore_index=True)


def load_forecast_table(path):
    import pandas as pd
    return to_model_types(pd.read_parquet(path))
