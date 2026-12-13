# SurgeSight data contracts (Module 1)

Data lives on Google Drive in `SurgeSight_Data/`. Read the layers with `spark.read.parquet(...)` or `pd.read_parquet(...)`.

| Layer | Drive folder | One row = |
|---|---|---|
| Cleaned | `03_Cleaned_Hospital_Data/hospital_capacity_cleaned` | one hospital in one week |
| Model-Ready | `04_Model_Ready_Hospital_Data/hospital_model_ready` | one hospital in one week |
| 10% sample | `04_Model_Ready_Hospital_Data/sample_10pct` | same as Model-Ready, 10% of hospitals |

Definitions (threshold, horizons, calendar, test start) are in `src/common/definitions.py`. Check a layer with `src.common.contracts.check_contract(df, contract, name)`.

## Model-Ready columns

| Column | Type | Meaning |
|---|---|---|
| `hospital_pk` | string | Hospital ID (text: keeps leading zeros and letters) |
| `week` | date | First day (Sunday) of the 7-day collection week |
| `state` | string | Two-letter state or territory code |
| `year` | int | year |
| `week_no` | int | week no |
| `period` | string | train / gap / test, from TEST_START in src/common/definitions.py |
| `admissions` | double | New confirmed adult COVID admissions in the week (weekly total); missing if hidden |
| `bed_occupancy` | double | Inpatient beds used / inpatient beds available (0 to 1) |
| `icu_occupancy` | double | ICU beds used / ICU beds (0 to 1) |
| `adm_lag1` | double | Admissions 1 week(s) earlier |
| `adm_lag2` | double | Admissions 2 week(s) earlier |
| `adm_lag4` | double | Admissions 4 week(s) earlier |
| `occ_lag1` | double | Bed occupancy 1 week(s) earlier |
| `occ_lag2` | double | Bed occupancy 2 week(s) earlier |
| `occ_lag4` | double | Bed occupancy 4 week(s) earlier |
| `adm_roll4` | double | Average admissions over the last 4 weeks (incl. this one) |
| `occ_roll4` | double | Average bed occupancy over the last 4 weeks (incl. this one) |
| `adm_change` | double | adm change |
| `adm_accel` | double | adm accel |
| `covid_share` | double | Adult confirmed COVID inpatients / inpatient beds used |
| `occ_vs_normal` | double | Occupancy minus the hospital's own average of the previous 12 weeks |
| `state_admissions` | double | All admissions in the hospital's state in the same week |
| `state_adm_change` | double | state adm change |
| `national_admissions` | double | All admissions in the file in the same week |
| `national_adm_change` | double | national adm change |
| `week_of_year` | int | week of year |
| `month` | int | month |
| `size_band` | string | small / medium / large / very large: typical bed count before the test period (quartiles) |
| `hospital_subtype` | string | hospital subtype |
| `is_metro_micro` | boolean | is metro micro |
| `coverage_mean` | double | Average days reported (0-7) across the coverage columns: a reliability signal |
| `was_reported` | int | 1 if the hospital sent admissions or beds-used for this week |
| `reported_last4` | bigint | How many of the last 4 weeks the hospital reported |
| `admissions_hidden` | int | 1 if admissions were hidden (-999999, a value of 1 to 3) |
| `y_admissions_h1` | double | TARGET: admissions 1 week(s) ahead |
| `y_occupancy_h1` | double | TARGET: occupancy 1 week(s) ahead |
| `y_pressure_h1` | int | TARGET: pressure 1 week(s) ahead |
| `y_admissions_h2` | double | TARGET: admissions 2 week(s) ahead |
| `y_occupancy_h2` | double | TARGET: occupancy 2 week(s) ahead |
| `y_pressure_h2` | int | TARGET: pressure 2 week(s) ahead |
| `y_admissions_h4` | double | TARGET: admissions 4 week(s) ahead |
| `y_occupancy_h4` | double | TARGET: occupancy 4 week(s) ahead |
| `y_pressure_h4` | int | TARGET: pressure 4 week(s) ahead |
| `y_icu_occupancy_h1` | double | TARGET: icu occupancy 1 week(s) ahead |
| `pressure_now` | int | 1 if this week's bed occupancy is at or above the pressure threshold |
| `zone_now` | string | Normal / Watch / Pressure / Severe, from this week's bed occupancy |
