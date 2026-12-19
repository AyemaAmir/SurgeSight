# SurgeSight Module 2: Forecasting and Early Warning

Big Data Analytics (DS 320), Air University Islamabad, Fall 2026

**Credits:** Module 2 forecasting code (`src/models`) by Talha (GitHub: TBO22). Colab notebook and re-run
on the full Module 1 data by Ayema Amir.

## 1. What it does
Module 2 forecasts COVID-19 admissions and bed occupancy for about 5,200 US hospitals, 1, 2 and 4 weeks ahead. It also
warns when a hospital is likely to reach 85% of its beds (called **pressure** here).

Main results, one week ahead, on weeks the models never trained on:

| | Simple guess | Module 2 |
|---|---|---|
| Admissions error (lower is better) | 47.9% | **41.1%** |
| Occupancy error (lower is better) | 7.54% | **6.55%** |
| Warnings that were right, hospitals not full yet | 31% | **44%** |

The simple guess is "same as this week" for the forecasts, and "nearly full now" for the warnings.

**Error** means WAPE: the total miss as a percentage of the total.

## 2. The data
Weekly reports from the US Department of Health and Human Services, cleaned in Module 1. One row is one hospital in one
week: **1,045,406 rows, 5,172 hospitals, December 2019 to April 2024**.

Module 2 adds two fixes:

- **Hidden counts become 2.** The file hides counts of 1 to 3 patients as `-999999`. The middle value, 2, is used.
- **Overfull hospitals count as 100% full.** Module 1 leaves them blank, which made them look unknown.

## 3. Steps
1. Spark builds the table of input columns (features).
2. The models train on past weeks and forecast later weeks.
3. Forecasts and warnings are scored against simple guesses and other models.
4. The results are saved as small files for the Module 3 app.

The code is in `src/models`, one job per file. `notebooks/02_M2_Forecasting_AY.ipynb` runs every step on Colab and
shows the results.

## 4. Features and encoding
There are **77 features**: this week's values, the last weeks, patients and beds, state and national trends, season,
hospital type and size, and reporting quality. Admissions use fewer, because some features made those forecasts worse:
73 without the calendar, and 68 for 4 weeks ahead, where state and national totals are left out as well.

- **Text columns** (state, size group, hospital type) use LightGBM's built-in category handling, not one-hot encoding.
- **No scaling**, because tree models do not need it.

## 5. Training, validation and test
The data is split **by time, not at random**, so the model never learns from the future. Rows with a known answer, one
week ahead:

| | Training | Validation | Test |
|---|---|---|---|
| Weeks | Dec 2019 to Jun 2022 | Jul 2022 to Jun 2023 | Jul 2023 to Apr 2024 |
| Admissions | 510,316 | 251,043 | 204,236 |
| Occupancy | 503,062 | 227,221 | 184,389 |
| Share | 53% | 26% | 21% |

There are 4 validation rounds and 3 test rounds. Each round trains on everything known before it starts, so the training
data grows, up to 883,314 rows for admissions. Validation was used to choose settings. Test gives the final results.

## 6. The model
The main model is **LightGBM**: 250 small decision trees, each correcting the ones before it. It predicts how much a
value will *change*, not the value itself. It also gives a low-to-high range, and a second model gives the chance of
pressure.

**Other models were tried too** (validation error, better of two sizes each):

| | LightGBM | XGBoost | CatBoost |
|---|---|---|---|
| Occupancy, 1 week | 6.58% | 6.56% | 6.58% |
| Occupancy, 4 weeks | 8.60% | 8.64% | 8.61% |
| Admissions, 1 week | 35.56% | 36.44% | 35.55% |
| Admissions, 4 weeks | 52.12% | 53.33% | 51.68% |

The scores are almost equal, and LightGBM trains the fastest, so it was kept. XGBoost and CatBoost were not tuned in
depth. This comparison uses a simpler admissions model on validation weeks, so do not compare it with the test results
below.

*This comparison is from Talha's earlier run of the rivals step and was not repeated on the full data; the other results
on this page are from the full data.*

On the test weeks, LightGBM also beat Spark MLlib (44.7% for admissions, 7.62% for occupancy) and, on a 10% sample of
hospitals, the classic ETS method.

## 7. Forecast results
| Error on test weeks | Same as this week | LightGBM | Better by |
|---|---|---|---|
| Admissions, 1 week ahead | 47.9% | **41.1%** | 14% |
| Admissions, 2 weeks | 53.3% | **45.4%** | 15% |
| Admissions, 4 weeks | 63.2% | **55.3%** | 13% |
| Occupancy, 1 week ahead | 7.54% | **6.55%** | 13% |
| Occupancy, 2 weeks | 9.29% | **7.65%** | 18% |
| Occupancy, 4 weeks | 10.22% | **8.35%** | 18% |

- **Average miss, 1 week ahead:** 1.4 patients for admissions, 4.3 percentage points for occupancy.
- **Ranges:** they should hold the real value 80% of the time, and they hold it 81% to 83% of the time.
- **Why 41% is not as bad as it looks:** admissions are small numbers that jump by chance. Even a perfect model would
  miss by about 29% (an estimate).

![Error of each model, 1, 2 and 4 weeks ahead](figures/m2_01_model_errors.png)

## 8. Early-warning results
Over all hospitals, the warnings are 89% right and catch 89% of pressure weeks. That sounds great, but many hospitals are
simply full every week. The real test is hospitals that are **not full yet**:

| 1 week ahead | Simple rule "nearly full" | Module 2 |
|---|---|---|
| Warnings that were right (precision) | 31% | **44%** |
| New pressure caught (recall) | 54% | **54%** |
| 50 hospitals to call each week: share that reach 85% | 43% | **58%** |

![Alerts against simple rules](figures/m2_03_alerts.png)

## 9. Answers to the research questions
| Question | Answer |
|---|---|
| RQ1. Which features help? | Admissions: state and national trends, then recent weeks. Occupancy: recent weeks and season |
| RQ2. How accurate is it? | 13% to 18% better than the simple guess |
| RQ3. Where does it work? | Very large hospitals: 33% admissions error. Small hospitals: 91%. Size matters most |
| RQ4. Can it warn early? | Yes, as a list of hospitals to call first. Not as an automatic alarm |
| RQ5. Does cleaning matter? | Yes. With `-999999` left in, the admissions error jumps from 41% to 1,738% |

## 10. Limits
- Admissions totals come out about 9% too low, so use the forecasts per hospital, not for national totals.
- More than half of the warnings for hospitals that are not full yet are false alarms.
- The data is the final version of each week. A live system would see late and corrected reports.
- Two things were changed after the first test results: quiet hospitals got their own warning cut-off, and overfull
  hospitals were counted as full. The test scores may therefore be slightly too good.
- The forecasts support planning. They are not medical advice.

## 11. How to run it
On Colab: open `notebooks/02_M2_Forecasting_AY.ipynb` and run it from the top. On a laptop: set up as in the
[README](https://github.com/AyemaAmir/SurgeSight#readme), then:

```bash
pytest                              # 23 tests, under a minute
python -m src.models.run all        # every step
python -m src.models.run rivals     # XGBoost and CatBoost, over an hour
```

Result tables are in `docs/reports`, charts in `docs/figures`, and the app files are explained in `docs/app_data.md`.

## References
- Bagust, A., Place, M., and Posnett, J. W. (1999). Dynamics of bed use in accommodating emergency admissions. *BMJ*, 319.
  Source for the 85% level.
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*.
- U.S. Department of Health and Human Services. COVID-19 Reported Patient Impact and Hospital Capacity by Facility
  (dataset anag-cw7u, HealthData.gov).
