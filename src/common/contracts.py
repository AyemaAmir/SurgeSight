"""Data contracts: the columns (and types) each shared layer must have.
Modules 2 and 3 read these layers, so a file that breaks its contract must fail loudly."""

from src.features.build import FEATURES, TARGETS

KEYS = {"hospital_pk": "string", "week": "date", "state": "string"}

CLEANED_CONTRACT = {**KEYS, "admissions": "double", "beds_available": "double", "beds_used": "double",
                    "bed_occupancy": "double", "icu_occupancy": "double", "was_reported": "int",
                    "admissions_hidden": "int", "coverage_mean": "double"}

MODEL_READY_CONTRACT = {**KEYS, "period": "string", **{c: None for c in FEATURES + TARGETS}}   # None = any type


def check_contract(df, contract, name):
    """Return a list of problems (empty list = the contract is met)."""
    types = dict(df.dtypes)
    problems = [f"{name}: missing column '{c}'" for c in contract if c not in types]
    problems += [f"{name}: '{c}' is {types[c]}, expected {t}"
                 for c, t in contract.items() if c in types and t and types[c] != t]
    return problems


DESCRIPTIONS = {
    "hospital_pk": "Hospital ID (text: keeps leading zeros and letters)",
    "week": "Week label: the Sunday nearest to the collection date (one row per hospital per week)",
    "state": "Two-letter state or territory code",
    "period": "train / gap / test, from TEST_START in src/common/definitions.py",
    "admissions": "New confirmed adult COVID admissions in the week (weekly total); missing if hidden",
    "bed_occupancy": "Inpatient beds used / inpatient beds available (0 to 1)",
    "icu_occupancy": "ICU beds used / ICU beds (0 to 1)",
    "covid_share": "Adult confirmed COVID inpatients / inpatient beds used",
    "occ_vs_normal": "Occupancy minus the hospital's own average of the previous 12 weeks",
    "state_admissions": "All admissions in the hospital's state in the same week",
    "national_admissions": "All admissions in the file in the same week",
    "size_band": "small / medium / large / very large: typical bed count before the test period (quartiles)",
    "coverage_mean": "Average days reported (0-7) across the coverage columns: a reliability signal",
    "was_reported": "1 if the hospital sent admissions or beds-used for this week",
    "reported_last4": "How many of the last 4 weeks the hospital reported",
    "admissions_hidden": "1 if admissions were hidden (-999999, a value of 1 to 3)",
    "pressure_now": "1 if this week's bed occupancy is at or above the pressure threshold",
    "zone_now": "Normal / Watch / Pressure / Severe, from this week's bed occupancy",
    "year": "Year of the week (one Parquet folder per year)",
    "week_no": "Week number counted from 5 Jan 2020 (used by the window functions)",
    "adm_change": "Admissions this week minus last week",
    "adm_accel": "This week's change minus last week's change (is the rise speeding up?)",
    "state_adm_change": "State admissions this week minus last week",
    "national_adm_change": "National admissions this week minus last week",
    "week_of_year": "Week of the year (1-53), for season",
    "month": "Month (1-12), for season",
    "hospital_subtype": "Hospital type (for example Short Term, Critical Access)",
    "is_metro_micro": "True = metropolitan or micropolitan (urban) area; False = rural",
}


def describe(column):
    if column in DESCRIPTIONS:
        return DESCRIPTIONS[column]
    if "_lag" in column:
        what, k = column.split("_lag")
        return f"{'Admissions' if what == 'adm' else 'Bed occupancy'} {k} week(s) earlier"
    if column.endswith("_roll4"):
        return f"Average {'admissions' if column.startswith('adm') else 'bed occupancy'} over the last 4 weeks (incl. this one)"
    if column.startswith("y_"):
        name, h = column[2:].rsplit("_h", 1)
        return f"TARGET: {name.replace('_', ' ')} {h} week(s) ahead"
    return column.replace("_", " ")
