"""Page 1 · Overview: what SurgeSight is, how the KDD pipeline works, and one real example."""

import streamlit as st

from surgesight_app import charts, data, ui

card = data.report("01_dataset_card")
card = dict(zip(card["Item"], card["Value"])) if card is not None else {}
manifest = data.manifest()
files = manifest.get("files", [])
serving_mb = sum(f.get("kb", 0) for f in files) / 1024

ui.header(None, "Predict hospital pressure before it happens",
          "Weekly US hospital reports → forecasts of COVID admissions and bed occupancy.")
st.write("")

k1, k2, k3, k4 = st.columns(4)
with k1:
    ui.kpi("Hospital-week records", card.get("Data rows (all parts)", "1,045,406"), "Weekly reports")
with k2:
    ui.kpi("Raw data", "13 files", f"{card.get('Total size', '484 MB')} of CSVs")
with k3:
    ui.kpi("Data columns", card.get("Columns", "128"), "Original columns")
with k4:
    ui.kpi("Forecast ahead", "1–4 wks", "1, 2 or 4 weeks")
st.write("")

# ---------- How it works: the 6 KDD steps ----------
STEPS = [("01 · Selection", "Collect & store"), ("02 · Preprocess", "Clean data"), ("03 · Transform", "Build features"),
         ("04 · Mining", "Train models"), ("05 · Evaluate", "Check results"), ("06 · Deploy", "Deliver forecasts")]
with st.container(border=True):
    left, right = st.columns([4, 1], vertical_alignment="center")
    left.markdown("#### How it works")
    right.markdown('<span class="ss-tag">KDD pipeline</span>', unsafe_allow_html=True)
    for i, (col, (number, title)) in enumerate(zip(st.columns(6), STEPS)):
        if col.button(f"{number}\n\n{title}", key=f"ov_step_{i}", width="stretch"):
            st.session_state["journey_step"] = i
            st.switch_page("views/journey.py")
    st.markdown('<div class="ss-small">Select any step to see the Big Data technology used and its output.</div>',
                unsafe_allow_html=True)
st.write("")

# ---------- Two cards ----------
warning = data.table("early_warning_list")
top = warning[warning["h"] == 1].sort_values("rank")
left, right = st.columns(2)
with left, st.container(border=True):
    st.markdown("#### What the system tells a hospital")
    if len(top):
        row = top.iloc[0]
        history = data.hospital_history(row["hospital_pk"], weeks=6).dropna(subset=["bed_occupancy"])
        a, arrow, b, c = st.columns([2, 0.6, 2, 2], vertical_alignment="center")
        a.markdown(f'<div class="ss-small">Occupied beds now</div><div class="ss-mono" style="font-size: 30px">'
                   f'{row["occupancy_now"]:.0%}</div>', unsafe_allow_html=True)
        arrow.markdown('<span style="font-size: 24px; color: #64748B">→</span>', unsafe_allow_html=True)
        hot = row["occupancy_forecast"] >= ui.PRESSURE
        b.markdown(f'<div class="ss-small">Predicted next week</div><div class="ss-mono" style="font-size: 30px; '
                   f'color: {ui.ORANGE_DARK if hot else ui.INK}">{row["occupancy_forecast"]:.0%}</div>',
                   unsafe_allow_html=True)
        if hot:
            c.markdown('<span class="ss-tag w">Above 85%</span>', unsafe_allow_html=True)
        if len(history):
            base = [history["bed_occupancy"].iloc[-1]]
            st.plotly_chart(charts.history_and_forecast(
                history["week"], history["bed_occupancy"], [history["week"].iloc[-1], row["target_week"]],
                base + [row["occupancy_forecast"]], base + [row["occupancy_low"]], base + [row["occupancy_high"]],
                percent=True, pressure_line=True, height=210), width="stretch", config=charts.CONFIG)
        st.markdown(f'<div class="ss-small">Real example from the latest forecast: {ui.esc(str(row["hospital_name"]).title())}, '
                    f'{ui.esc(row["state"])} · 85% is the project\'s pressure threshold.</div>', unsafe_allow_html=True)
    if st.button("Explore hospital forecasts", key="ov_to_forecast"):
        st.switch_page("views/forecast.py")
with right, st.container(border=True):
    st.markdown("#### Where Big Data helps")
    ui.flow(["Many files", "Spark processing", "Small ready answers"])
    raw_mb = float(str(card.get("Total size", "484 MB")).split()[0].replace(",", "") or 484)
    st.plotly_chart(charts.hbars(["Raw data (CSV)", "Saved for the app"], [raw_mb, serving_mb], height=150,
                                 colors=["#94A3B8", ui.TEAL], text_fmt="{:,.1f} MB"),
                    width="stretch", config=charts.CONFIG)
    st.markdown('<div class="ss-small">Heavy processing happens before the dashboard opens. '
                'The dashboard reads saved predictions.</div>', unsafe_allow_html=True)
    if st.button("Explore the data journey", key="ov_to_journey"):
        st.switch_page("views/journey.py")
