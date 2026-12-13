"""Cleaning rules for the Processed layer. Each function does one rule, so each rule can be counted."""

from pyspark.sql import Window
from pyspark.sql import functions as F

from src.common.definitions import CALENDAR_DAY, HIDDEN_CODE


def keep_one_calendar(df, week_col, day=CALENDAR_DAY):
    """Rule 1: keep only the rows whose week date falls on the chosen weekday."""
    return df.where(F.date_format(F.col(week_col), "EEEE") == day)


def remove_repeats(df, hospital_col, week_col):
    """Rule 2: one row per hospital and week. If there are repeats, keep the most recently published."""
    if "publication_date" not in df.columns:
        return df.dropDuplicates([hospital_col, week_col])
    newest_first = Window.partitionBy(hospital_col, week_col).orderBy(F.col("publication_date").desc_nulls_last())
    return df.withColumn("_n", F.row_number().over(newest_first)).where(F.col("_n") == 1).drop("_n")


def clean_values(df, core, keep_columns, hospital_col, week_col, state_col):
    """Rules 3 to 7. `core` maps a short name (admissions, beds_used, ...) to the column in the file."""
    numbers = [c for c, kind in df.dtypes if kind == "double" and c in keep_columns]

    # Flags that must be read from the values BEFORE they are changed
    flags = [
        (F.col(core["admissions"]).isNotNull() | F.col(core["beds_used"]).isNotNull()).cast("int").alias("was_reported"),
        *[F.coalesce((F.col(column) == HIDDEN_CODE).cast("int"), F.lit(0)).alias(f"{concept}_hidden")
          for concept, column in core.items()],
    ]

    # Rule 3: hidden code -> missing, in every number column
    def unhide(c):
        return F.when(F.col(c) == HIDDEN_CODE, F.lit(None).cast("double")).otherwise(F.col(c)).alias(c)

    out = df.select(*[unhide(c) if c in numbers else F.col(c) for c in keep_columns], "year", *flags)

    # Rule 4: other negative values in core columns are impossible -> missing, and flagged
    core_cols = list(core.values())
    out = out.withColumn("had_negative", F.greatest(*[F.coalesce((F.col(c) < 0).cast("int"), F.lit(0)) for c in core_cols]))
    for c in core_cols:
        out = out.withColumn(c, F.when(F.col(c) < 0, F.lit(None).cast("double")).otherwise(F.col(c)))

    # Short, fixed names that every module uses (the data contract)
    rename = {column: concept for concept, column in core.items()}
    rename.update({hospital_col: "hospital_pk", week_col: "week", state_col: "state"})
    out = out.select(*[F.col(c).alias(rename.get(c, c)) for c in out.columns])

    # Rules 5 and 6: occupancy above 100% is impossible -> missing, and flagged
    def share(used, total):
        return F.when(F.col(total) > 0, F.col(used) / F.col(total))

    out = (out
           .withColumn("bed_occupancy", share("beds_used", "beds_available"))
           .withColumn("icu_occupancy", share("icu_used", "icu_beds"))
           .withColumn("bed_over_100", F.coalesce((F.col("bed_occupancy") > 1).cast("int"), F.lit(0)))
           .withColumn("icu_over_100", F.coalesce((F.col("icu_occupancy") > 1).cast("int"), F.lit(0)))
           .withColumn("bed_occupancy", F.when(F.col("bed_over_100") == 0, F.col("bed_occupancy")))
           .withColumn("icu_occupancy", F.when(F.col("icu_over_100") == 0, F.col("icu_occupancy"))))

    # Rule 7: reporting quality = average number of days reported across the coverage columns (0 to 7)
    coverage = [rename.get(c, c) for c in numbers if c.endswith("coverage")]
    if coverage:
        filled = sum(F.col(c).isNotNull().cast("int") for c in coverage)
        total = sum(F.coalesce(F.col(c), F.lit(0)) for c in coverage)
        out = out.withColumn("coverage_mean", F.when(filled > 0, total / filled))
    else:
        out = out.withColumn("coverage_mean", F.lit(None).cast("double"))
    return out
