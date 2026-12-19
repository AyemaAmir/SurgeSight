# Files for the app (serving layer)

`python -m src.models.run serving` (notebook step 08) writes these to `SurgeSight_Data/08_Serving_Layer/`. The app should
read only this folder. It needs no Spark, no model and no raw data. `manifest.json` lists every file and its size.

| File | One row = | Use it for |
|---|---|---|
| `area_by_week.parquet` | one state (or `US`) in one week | Overview: admissions, average occupancy, share of hospitals under pressure, and the forecast made one week before |
| `latest_forecasts.parquet` | one hospital, 1, 2 or 4 weeks ahead (`h`) | Forecast explorer: forecast with low and high, chance of pressure, alert, map location |
| `early_warning_list.parquet` | one hospital not under pressure yet, per `h` | Early-warning list, already ranked (`rank` 1 = most likely), with map location |
| `hospital_history.parquet` | one hospital in one week | The history line in the forecast explorer |
| `hospitals.parquet` | one hospital | Names, address, city, zip, type and `latitude` / `longitude` for the search box and the map |
| `past_forecasts_admissions.parquet`, `past_forecasts_occupancy.parquet` | one past forecast with the real answer | Forecast vs actual |
| `past_alert_chances.parquet` | one past alert chance with the real answer | Hits vs misses |
| `m2_*.csv` | result tables, the same as in `docs/reports` | Model comparison and data-quality pages |

## Columns that are easy to misread

| Column | Meaning |
|---|---|
| `week` | The last week the forecast could see |
| `target_week` | The week being forecast |
| `h` | Weeks between the two: 1, 2 or 4 |
| `*_low`, `*_high` | The range that should hold the real value 80% of the time |
| `occupancy_now` | Last known occupancy, from 0 to 1. A hospital reporting more patients than beds is shown as 1 |
| `bed_over_100` | 1 if the hospital reported more patients than beds this week |
| `admissions` with `admissions_hidden = 1` | The file hides the count because it is 1 to 3. We show 2 |
| `pressure_chance` | Chance that occupancy is 85% or more in `target_week` |
| `alert` | 1 if that chance is above the cut-off for a hospital in this situation. Use this, not a fixed 50% |
| `latitude`, `longitude` | Map position from the file's geocoded address (Module 1). Empty for the few hospitals without one |

Two things the app should say out loud: the last week in the data is 21 April 2024, so the "latest" forecasts are
for the weeks right after it; and forecasts support planning, they are not medical advice.
