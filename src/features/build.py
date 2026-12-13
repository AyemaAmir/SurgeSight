"""Targets and features for the Model-Ready layer.

The one rule: a feature for week t may only use weeks t, t-1, t-2, ... never t+1 or later.
Targets are the only columns that look forward, and that is their job.
"""

from pyspark.sql import Window
from pyspark.sql import functions as F

from src.common.definitions import HORIZONS, PRESSURE_THRESHOLD, ZONES

FIRST_SUNDAY = "2020-01-05"          # week numbers count from here; any fixed date works


def weeks_around(first, last):
    """Window over one hospital's own rows, from `first` to `last` weeks away from the current week.
    Week numbers, not row positions, so a missing week is never mistaken for the previous one."""
    return Window.partitionBy("hospital_pk").orderBy("week_no").rangeBetween(first, last)


def value_at(column, offset):
    """The value exactly `offset` weeks away (negative = past, positive = future), else missing."""
    return F.max(column).over(weeks_around(offset, offset))


def zone_of(column):
    rule = None
    for upper, name in ZONES:
        rule = (F.when(F.col(column) < upper, name) if rule is None else rule.when(F.col(column) < upper, name))
    return F.when(F.col(column).isNotNull(), rule)


def add_week_number(df):
    return df.withColumn("week_no", F.floor(F.datediff("week", F.lit(FIRST_SUNDAY)) / 7).cast("int"))


def add_targets(df):
    """What the models must predict, for each horizon h."""
    for h in HORIZONS:
        df = (df.withColumn(f"y_admissions_h{h}", value_at("admissions", h))
                .withColumn(f"y_occupancy_h{h}", value_at("bed_occupancy", h))
                .withColumn(f"y_pressure_h{h}", F.when(F.col(f"y_occupancy_h{h}") >= PRESSURE_THRESHOLD, 1)
                                                 .when(F.col(f"y_occupancy_h{h}").isNotNull(), 0)))
    return (df.withColumn("y_icu_occupancy_h1", value_at("icu_occupancy", 1))
              .withColumn("pressure_now", F.when(F.col("bed_occupancy") >= PRESSURE_THRESHOLD, 1)
                                           .when(F.col("bed_occupancy").isNotNull(), 0))
              .withColumn("zone_now", zone_of("bed_occupancy")))


def add_features(df, test_start):
    """Six feature families: history, ratios, relative level, context, hospital profile, data quality."""
    # 1. History: past values, rolling averages, change and acceleration
    for k in (1, 2, 4):
        df = (df.withColumn(f"adm_lag{k}", value_at("admissions", -k))
                .withColumn(f"occ_lag{k}", value_at("bed_occupancy", -k)))
    df = (df.withColumn("adm_roll4", F.avg("admissions").over(weeks_around(-3, 0)))
            .withColumn("occ_roll4", F.avg("bed_occupancy").over(weeks_around(-3, 0)))
            .withColumn("adm_change", F.col("admissions") - F.col("adm_lag1"))
            .withColumn("adm_accel", F.col("adm_change") - (F.col("adm_lag1") - F.col("adm_lag2"))))

    # 2. Ratios (bed and ICU occupancy already exist): COVID patients as a share of beds in use
    df = df.withColumn("covid_share", F.when(F.col("beds_used") > 0, F.col("covid_inpatients") / F.col("beds_used")))

    # 3. Relative level: this week's occupancy minus the hospital's own average over the previous 12 weeks
    df = df.withColumn("occ_vs_normal", F.col("bed_occupancy") - F.avg("bed_occupancy").over(weeks_around(-12, -1)))

    # 4. Context: state and national admissions in the same week, and their change from last week
    by_state = Window.partitionBy("state").orderBy("week_no").rangeBetween(-1, -1)
    state = (df.groupBy("state", "week_no").agg(F.sum("admissions").alias("state_admissions"))
               .withColumn("state_adm_change", F.col("state_admissions") - F.max("state_admissions").over(by_state)))
    nation_window = Window.orderBy("week_no").rangeBetween(-1, -1)
    nation = (df.groupBy("week_no").agg(F.sum("admissions").alias("national_admissions"))
                .withColumn("national_adm_change",
                            F.col("national_admissions") - F.max("national_admissions").over(nation_window)))
    df = (df.join(state, ["state", "week_no"], "left").join(nation, ["week_no"], "left")
            .withColumn("week_of_year", F.weekofyear("week"))
            .withColumn("month", F.month("week")))

    # 5. Hospital profile: size band from the hospital's typical bed count BEFORE the test period
    typical = (df.where(F.col("week") < F.lit(test_start)).groupBy("hospital_pk")
                 .agg(F.percentile_approx("beds_available", 0.5).alias("typical_beds")))
    q1, q2, q3 = typical.approxQuantile("typical_beds", [0.25, 0.5, 0.75], 0.01) or [None, None, None]
    size = (F.when(F.col("typical_beds").isNull(), "unknown")
             .when(F.col("typical_beds") <= q1, "small").when(F.col("typical_beds") <= q2, "medium")
             .when(F.col("typical_beds") <= q3, "large").otherwise("very large"))
    df = df.join(typical, ["hospital_pk"], "left").withColumn("size_band", size).drop("typical_beds")

    # 6. Data quality: how many of the last 4 weeks the hospital reported
    return df.withColumn("reported_last4", F.sum("was_reported").over(weeks_around(-3, 0)))


def add_period(df, test_start):
    """train / gap / test. The gap stops a training row's 4-week-ahead target from reaching into the test weeks."""
    horizon_days = 7 * max(HORIZONS)
    return df.withColumn("period", F.when(F.col("week") >= F.lit(test_start), "test")
                                    .when(F.date_add("week", horizon_days) < F.lit(test_start), "train")
                                    .otherwise("gap"))


FEATURES = (["admissions", "bed_occupancy", "icu_occupancy"]
            + [f"{p}_lag{k}" for p in ("adm", "occ") for k in (1, 2, 4)]
            + ["adm_roll4", "occ_roll4", "adm_change", "adm_accel", "covid_share", "occ_vs_normal",
               "state_admissions", "state_adm_change", "national_admissions", "national_adm_change",
               "week_of_year", "month", "size_band", "hospital_subtype", "is_metro_micro",
               "coverage_mean", "was_reported", "reported_last4", "admissions_hidden"])
TARGETS = ([f"y_{name}_h{h}" for h in HORIZONS for name in ("admissions", "occupancy", "pressure")]
           + ["y_icu_occupancy_h1", "pressure_now", "zone_now"])


def build_model_ready(cleaned_df, test_start):
    """Cleaned layer in, Model-Ready layer out."""
    df = add_week_number(cleaned_df)
    df = add_features(add_targets(df), test_start)
    df = add_period(df, test_start)
    columns = ["hospital_pk", "week", "state", "year", "week_no", "period"] + FEATURES + TARGETS
    return df.select(*[c for c in columns if c in df.columns])
