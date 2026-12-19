# SurgeSight
Hospital demand forecasting and early-warning system using Apache Spark, machine learning and scalable data analytics.

**Question:** can weekly hospital reports forecast next week's COVID-19 admissions and bed occupancy for each US
hospital, and warn us before a hospital runs short of beds?

| Module | What it does | Where |
|---|---|---|
| 1. Data engineering | Raw CSV to cleaned and model-ready Parquet layers, with Spark | `notebooks/01_M1_Data_Pipeline_AY.ipynb`, `src/clean`, `src/features` |
| 2. Forecasting and early warning | Forecasts with ranges, pressure alerts, error analysis, files for the app | `notebooks/02_M2_Forecasting_AY.ipynb`, `src/models`, results in [docs/module2.md](docs/module2.md) |
| 3. App and presentation | Streamlit app on the serving layer | to do |

## Set up
The data is not in Git. Put the shared `SurgeSight_Data` folder next to this repository, or point to it:
`export SURGESIGHT_DATA=/path/to/SurgeSight_Data`.

```bash
conda env create -f environment.yml      # Python 3.12, Java 17 and the packages
conda activate surgesight
pytest                                   # under a minute, uses made-up data only
```

On Google Colab, Java is already there: `pip install -r requirements.txt` is enough, and the Drive folder is found
by itself once Drive is mounted.

## Run Module 2
On Colab, open `notebooks/02_M2_Forecasting_AY.ipynb` and run it from the top. From a terminal:

```bash
python -m src.models.run all                  # every step, in order
python -m src.models.run scorecard figures    # or only the steps you name
```

| Step | What it does |
|---|---|
| `features` | Spark: Module 1's builder plus extra clues, one forecasting table |
| `tune` | Compares clues, loss functions and tree settings on the validation weeks |
| `forecast` | Rolling-origin forecasts with ranges, 1, 2 and 4 weeks ahead |
| `benchmarks` | ETS per hospital (Spark), Spark MLlib trees, and a 1 to 8 core scaling test |
| `alerts`, `scorecard` | Trains the pressure alerts, then scores them against simple rules |
| `errors` | Error by state, size, type, area, reporting, volume and period |
| `explain` | SHAP shares, and the error added when one family of clues is removed |
| `quality` | Re-trains with one cleaning decision changed at a time |
| `serving` | Forecasts from the last week in the data, and small files for the app |
| `figures` | Charts in `docs/figures` |
| `rivals` | XGBoost and CatBoost against LightGBM. Over an hour, so it is not part of `all` |

Small result tables are written to `docs/reports/m2_*.csv`. Large files go to the data folder
(`07_Model_Outputs`, `08_Serving_Layer`), never to Git.

## How the code is laid out
```
src/common     shared definitions, data contracts, paths, the Spark session
src/clean      cleaning rules (Module 1)
src/features   features and targets (Module 1)
src/models     Module 2, one job per file; run.py ties them together
tests          leakage, scoring, model and Spark tests
docs           contracts, results, charts
```
