"""Cleaning rules for the Processed layer. Each function does one rule, so each rule can be counted."""

from pyspark.sql import Window
from pyspark.sql import functions as F

from src.common.definitions import CALENDAR_DAY, FIRST_SUNDAY, HIDDEN_CODE

LOCATION_COL = "geocoded_hospital_address"


def remove_exact_copies(df):
    """Rule 1: a row that is identical to another row in every column is the same report twice."""
    return df.dropDuplicates()


def add_week_label(df, week_col):
    """Every row gets the Sunday nearest to its date as its week label (a Friday moves 2 days on, a Sunday stays)."""
    days = F.datediff(F.col(week_col), F.lit(FIRST_SUNDAY))
    return df.withColumn("week_label", F.date_add(F.lit(FIRST_SUNDAY), (F.floor((days + 3) / 7) * 7).cast("int")))


def one_row_per_week(df, hospital_col, week_col, day=CALENDAR_DAY):
    """Rule 2: one row per hospital and week label. When there are two, keep in this order:
    the row dated on `day`, then a row HHS marked as corrected, then the most recently published, then the latest date."""
    order = [(F.date_format(F.col(week_col), "EEEE") == day).desc()]
    if "is_corrected" in df.columns:
        order.append(F.coalesce(F.col("is_corrected"), F.lit(False)).desc())
    if "publication_date" in df.columns:
        order.append(F.col("publication_date").desc_nulls_last())
    order.append(F.col(week_col).desc())
    newest_first = Window.partitionBy(hospital_col, "week_label").orderBy(*order)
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

    out = df.select(*[unhide(c) if c in numbers else F.col(c) for c in keep_columns], "week_label", *flags)

    # Rule 4: other negative values in core columns are impossible -> missing, and flagged
    core_cols = list(core.values())
    out = out.withColumn("had_negative", F.greatest(*[F.coalesce((F.col(c) < 0).cast("int"), F.lit(0)) for c in core_cols]))
    for c in core_cols:
        out = out.withColumn(c, F.when(F.col(c) < 0, F.lit(None).cast("double")).otherwise(F.col(c)))

    # Short, fixed names that every module uses (the data contract).
    # `week` is the Sunday label; the date written in the file is kept as `collection_date`.
    rename = {column: concept for concept, column in core.items()}
    rename.update({hospital_col: "hospital_pk", week_col: "collection_date", "week_label": "week", state_col: "state"})
    out = out.select(*[F.col(c).alias(rename.get(c, c)) for c in out.columns])
    out = out.withColumn("year", F.year("week"))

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

    # Location: "POINT (-86.27 32.36)" -> longitude and latitude numbers, for the map in Module 3
    if LOCATION_COL in out.columns:
        point = r"POINT \(\s*(-?[0-9.]+)\s+(-?[0-9.]+)\s*\)"
        out = (out.withColumn("longitude", F.regexp_extract(LOCATION_COL, point, 1).cast("double"))
                  .withColumn("latitude", F.regexp_extract(LOCATION_COL, point, 2).cast("double"))
                  .drop(LOCATION_COL))
    return out
