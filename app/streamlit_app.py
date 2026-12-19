"""SurgeSight: hospital analytics and forecasting (Module 3).

Run from the repository root:   streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from surgesight_app import data, ui  # noqa: E402

st.set_page_config(page_title="SurgeSight | Hospital Analytics & Forecasting", page_icon="🏥", layout="wide")
ui.setup()

st.logo(str(Path(__file__).parent / "logo.svg"), size="large")

page = st.navigation([
    st.Page("views/overview.py", title="Overview", default=True),
    st.Page("views/journey.py", title="Data journey"),
    st.Page("views/results.py", title="Results & evidence"),
    st.Page("views/national.py", title="Hospital overview"),
    st.Page("views/forecast.py", title="Hospital forecasts"),
    st.Page("views/warn.py", title="Early warnings"),
], position="top")

try:
    data.serving_folder()
except Exception as error:                                  # no data yet: say so clearly instead of crashing
    st.error("The forecasts could not be loaded. Run Module 2 first, then publish the serving layer "
             "(see app/README.md).")
    st.caption(f"Details: {error}")
    st.stop()

page.run()
ui.footer()
