"""Bring back small averages that the file hides, using the 7-day sums it does publish.

A 7-day average below 4 is replaced by the hidden code, but the matching 7-day sum is usually 4 or more and stays
visible. Sum / days reported gives the average back. Where both are visible they agree in every row (within 0.1).
Module 1's columns are not changed: the recovered versions are extra clues, named *_filled.
"""

from pyspark.sql import functions as F

# new column: (average, its 7-day sum, days reported)
SOURCES = {
    "beds_used_filled": ("beds_used", "inpatient_beds_used_7_day_sum", "inpatient_beds_used_7_day_coverage"),
    "covid_filled": ("covid_inpatients", "total_adult_patients_hospitalized_confirmed_covid_7_day_sum",
                     "total_adult_patients_hospitalized_confirmed_covid_7_day_coverage"),
    "icu_used_filled": ("icu_used", "icu_beds_used_7_day_sum", "icu_beds_used_7_day_coverage"),
    "flu_filled": ("total_patients_hospitalized_confirmed_influenza_7_day_avg",
                   "total_patients_hospitalized_confirmed_influenza_7_day_sum",
                   "total_patients_hospitalized_confirmed_influenza_7_day_coverage"),
}
BOTH_HIDDEN = 0.3                 # sum hidden too, so it was 1 to 3 in the week: about 2 / 7 per day


def add_recovered(cleaned):
    for name, (average, total, days) in SOURCES.items():
        back = F.when(F.col(days) > 0, F.col(total) / F.col(days))
        cleaned = cleaned.withColumn(name, F.coalesce(F.col(average), back))
    cleaned = cleaned.withColumn("covid_filled", F.when(F.col("covid_filled").isNull() & (F.col("covid_inpatients_hidden") == 1),
                                                        F.lit(BOTH_HIDDEN)).otherwise(F.col("covid_filled")))
    for name, used, beds in (("occ_filled", "beds_used_filled", "beds_available"), ("icu_occ_filled", "icu_used_filled", "icu_beds")):
        share = F.when(F.col(beds) > 0, F.col(used) / F.col(beds))
        cleaned = cleaned.withColumn(name, F.when(share <= 1, share))
    return cleaned
