# SurgeSight Module 3: the app

A Streamlit dashboard that a hospital system or state health team could use every week. It reads only the
**serving layer** that Module 2 writes (`08_Serving_Layer`, a few MB) and the small result tables in `docs/reports`.
It never opens the million-row data, Spark or a model. The design follows the project's HTML prototype.

| Page | What it shows |
|---|---|
| Overview | Headline numbers, the KDD pipeline (6 steps), a real example hospital, where big data helps |
| Data journey | Pick a step: problem, big data idea with measured proof, two evidence panels, output; the 5 V's |
| Results & evidence | Did it work? One visual per research question (RQ1 to RQ5) and the benchmark evidence |
| Hospital overview | Where pressure is rising: KPI cards, US tile map, admissions forecast, states to watch |
| Hospital forecasts | One hospital: banner, gauge, forecasts with range, 6-month chart, nearby hospitals |
| Early warnings | Hospitals not full yet, ranked by chance of reaching 85%; tick off; download |

## Where the data comes from

The app looks for the serving layer in this order:

1. the folder in `SURGESIGHT_SERVING` (for example `/content/drive/MyDrive/SurgeSight_Data/08_Serving_Layer` on Colab),
2. `data/serving/` in the repository (a local copy; `data/` is ignored by Git),
3. the latest **GitHub Release** of this repository (`serving_layer.zip`), downloaded once and cached.

The Module 3 notebook (cell 11.2) makes that release after every Module 2 run, so the online app always shows the newest forecasts.

## Run it

On a laptop (from the repository folder):

    pip install -r app/requirements.txt
    streamlit run app/streamlit_app.py

On Colab: open `notebooks/03_M3_App_AY.ipynb`, run 00.1, then 11.1 (preview).

## Put it online (free)

1. Go to share.streamlit.io and sign in with GitHub.
2. **Create app** → repository `AyemaAmir/SurgeSight`, branch `main`, main file `app/streamlit_app.py`.
3. **Deploy.** Streamlit Cloud installs `app/requirements.txt` and reads the colours from `.streamlit/config.toml`.

## Code

| File | Job |
|---|---|
| `streamlit_app.py` | Starts the app and the top menu with the six pages |
| `surgesight_app/data.py` | Finds or downloads the serving layer; loads tables (cached); DuckDB queries on Parquet |
| `surgesight_app/ui.py` | Prototype look: colours, KPI cards, banners, flow boxes, tile map, gauge |
| `surgesight_app/charts.py` | Plotly charts: history + forecast with range, forecast vs real, grouped bars, hospital map |
| `views/overview.py`, `journey.py`, `results.py` | Overview, Data journey, Results & evidence |
| `views/national.py`, `forecast.py`, `warn.py` | Hospital overview, Hospital forecasts, Early warnings |

**Big data ideas in the app:** a serving layer (the app reads answers, not raw data), DuckDB reading only the columns
and rows a page needs from Parquet (one hospital's history is a filter pushed into the file), and caching
(`st.cache_data`) so each file is read once per server, not once per visitor.
