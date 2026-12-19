"""Page 5 · Hospital forecasts: one hospital, its forecast and range, and nearby hospitals to review."""

import numpy as np
import pandas as pd
import streamlit as st

from surgesight_app import charts, data, ui

latest = data.table("latest_forecasts")
hospitals = data.table("hospitals")
warning = data.table("early_warning_list")

# Labels must always be text and unique (a missing name or city would otherwise break the dropdown)
hospitals = hospitals.drop_duplicates("hospital_pk")
options = hospitals.assign(label=hospitals["hospital_name"].fillna("Unnamed hospital").astype(str).str.title() + " · "
                           + hospitals["city"].fillna("").astype(str).str.title() + ", "
                           + hospitals["state"].fillna("").astype(str)).sort_values("label")
labels = {str(k): str(v) for k, v in zip(options["hospital_pk"], options["label"])}
first = warning[warning["h"] == 1].sort_values("rank")["hospital_pk"]
default_pk = str(st.session_state.get("hospital_pk") or (first.iloc[0] if len(first) else next(iter(labels))))

head, pick = st.columns([1.3, 1], vertical_alignment="bottom")
with head:
    ui.header(None, "Hospital forecast", "Forecast of bed occupancy and COVID admissions for one hospital.")
with pick:
    keys = list(labels)
    pk = st.selectbox("Hospital", keys, index=keys.index(default_pk) if default_pk in labels else 0,
                      format_func=lambda k: labels[k])
st.session_state["hospital_pk"] = pk

horizon = st.segmented_control("Forecast horizon", [1, 2, 4], default=1, key="fc_h",
                               format_func=lambda n: "Next week" if n == 1 else f"{n} weeks") or 1

info = hospitals[hospitals["hospital_pk"] == pk].iloc[0]
mine = latest[latest["hospital_pk"] == pk].set_index("h").sort_index()
history = data.hospital_history(pk, weeks=26)
reported = int(history["bed_occupancy"].tail(4).notna().sum())
ui.tags(["Bed occupancy", f'{str(info["city"]).title()}, {info["state"]}', info.get("hospital_subtype"),
         f"{str(info.get('size_band', '')).capitalize()} hospital" if info.get("size_band") else None,
         f"Reported {reported} of last 4 weeks"])

if mine.empty or horizon not in mine.index:
    st.info("This hospital has no forecast for the latest week (it did not report recently).")
    st.stop()

row = mine.loc[horizon]
hot = row["occupancy_forecast"] >= ui.PRESSURE
when = {1: "next week", 2: "in 2 weeks", 4: "in 4 weeks"}[horizon]
ui.banner("Potential bed pressure" if hot else "Below pressure threshold",
          f'{ui.esc(str(info["hospital_name"]).title())} is predicted to be {row["occupancy_forecast"]:.0%} occupied {when}.',
          ok=not hot)
st.write("")

k1, k2, k3, k4 = st.columns(4)
with k1:
    ui.kpi("Occupied now", ui.pct(row["occupancy_now"]), "Observed")
with k2:
    ui.kpi("Forecast occupancy", ui.pct(row["occupancy_forecast"]), f"{horizon}-week forecast",
           value_color=ui.ORANGE_DARK if hot else None)
with k3:
    ui.kpi("Estimated range", f'{row["occupancy_low"]:.0%}–{row["occupancy_high"]:.0%}', "Model uncertainty")
with k4:
    ui.kpi("Chance ≥ 85%", ui.pct(row["pressure_chance"]), "Predicted probability")
st.write("")

g, occ, adm = st.columns(3)
with g, st.container(border=True):
    st.markdown('<div class="ss-small">Occupied now</div>', unsafe_allow_html=True)
    ui.gauge(row["occupancy_now"])


def line(label, value, rng=""):
    return (f'<div style="display: flex; justify-content: space-between; margin-top: 10px; font-size: 15px">'
            f'<span>{label}</span><span>{value} <span class="ss-small">{rng}</span></span></div>')


with occ, st.container(border=True):
    st.markdown('<div class="ss-small">Bed occupancy forecast</div>', unsafe_allow_html=True)
    for h, r in mine.iterrows():
        colour = ui.ORANGE_DARK if r["occupancy_forecast"] >= ui.PRESSURE else ui.INK
        st.markdown(line("Next week" if h == 1 else f"In {h} weeks",
                         f'<b class="ss-mono" style="color: {colour}">{r["occupancy_forecast"]:.0%}</b>',
                         f'{r["occupancy_low"]:.0%}–{r["occupancy_high"]:.0%}'), unsafe_allow_html=True)
with adm, st.container(border=True):
    st.markdown('<div class="ss-small">New COVID admissions forecast</div>', unsafe_allow_html=True)
    st.markdown(line("This week (real)", f'<b class="ss-mono">{ui.num(row["admissions_now"])}</b>'), unsafe_allow_html=True)
    for h, r in mine.iterrows():
        st.markdown(line("Next week" if h == 1 else f"In {h} weeks", f'<b class="ss-mono">{r["admissions_forecast"]:.0f}</b>',
                         f'{r["admissions_low"]:.0f}–{r["admissions_high"]:.0f}'), unsafe_allow_html=True)

with st.container(border=True):
    st.markdown("#### Is bed pressure rising?")
    st.markdown('<div class="ss-small">Last 6 months and the next 4 weeks · shaded = estimated range</div>',
                unsafe_allow_html=True)
    last = history.dropna(subset=["bed_occupancy"])
    start = [last["week"].iloc[-1]] if len(last) else []
    base = [last["bed_occupancy"].iloc[-1]] if len(last) else []
    st.plotly_chart(charts.history_and_forecast(
        history["week"], history["bed_occupancy"], start + list(mine["target_week"]),
        base + list(mine["occupancy_forecast"]), base + list(mine["occupancy_low"]), base + list(mine["occupancy_high"]),
        percent=True, pressure_line=True, height=320, past_name="actual history"),
        width="stretch", config=charts.CONFIG)

    reasons = []
    occ_hist = last["bed_occupancy"].tail(4).tolist()
    if len(occ_hist) == 4 and occ_hist[1] < occ_hist[2] < occ_hist[3]:
        reasons.append("Occupancy rising 3 weeks in a row")
    elif len(occ_hist) == 4 and occ_hist[1] > occ_hist[2] > occ_hist[3]:
        reasons.append("Occupancy falling 3 weeks in a row")
    trend = data.state_trend().set_index("state")
    if info["state"] in trend.index and trend.loc[info["state"], "before"]:
        t = trend.loc[info["state"]]
        change = t["now"] / t["before"] - 1
        reasons.append(f'{ui.STATE_NAMES.get(info["state"], info["state"])} admissions '
                       f'{"up" if change > 0 else "down"} {abs(change):.0%} this week')
    full_weeks = int((data.hospital_history(pk, weeks=12)["bed_occupancy"] >= ui.PRESSURE).sum())
    reasons.append(f"Was ≥ 85% in {full_weeks} of the last 12 weeks")
    st.markdown('<span style="font-size: 13px; font-weight: 600; margin-right: 8px">What the model sees:</span>',
                unsafe_allow_html=True)
    ui.tags(reasons)

# ---------- Nearby hospitals ----------
with st.container(border=True):
    head2, radius_col = st.columns([4, 1], vertical_alignment="bottom")
    head2.markdown("#### Nearby hospitals to review")
    head2.markdown('<div class="ss-small">Distance from each hospital\'s map location · sorted by expected occupancy</div>',
                   unsafe_allow_html=True)
    radius = radius_col.selectbox("Within", [50, 100, 200], format_func=lambda km: f"{km} km")
    if pd.isna(info.get("latitude")) or pd.isna(info.get("longitude")):
        st.info("This hospital has no map location, so distances cannot be worked out.")
    else:
        others = latest[(latest["h"] == horizon) & (latest["hospital_pk"] != pk)].dropna(subset=["latitude", "longitude"])
        lat1, lon1 = np.radians(info["latitude"]), np.radians(info["longitude"])
        lat2, lon2 = np.radians(others["latitude"]), np.radians(others["longitude"])
        a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
        others = others.assign(km=6371 * 2 * np.arcsin(np.sqrt(a)))          # haversine distance
        near = others[others["km"] <= radius].sort_values(["occupancy_forecast", "km"]).head(10)
        if near.empty:
            st.info(f"No other hospital with a forecast within {radius} km. Try a larger distance.")
        else:
            near = near.assign(Hospital=near["hospital_name"].fillna("Unnamed hospital").astype(str).str.title() + " · "
                               + near["city"].fillna("").astype(str).str.title(),
                               now_pct=100 * near["occupancy_now"], fc_pct=100 * near["occupancy_forecast"],
                               chance_pct=100 * near["pressure_chance"])
            st.dataframe(near[["Hospital", "km", "now_pct", "fc_pct", "chance_pct"]], hide_index=True, width="stretch",
                         column_config={
                             "km": st.column_config.NumberColumn("Distance", format="%.0f km"),
                             "now_pct": st.column_config.NumberColumn("Full now", format="%.0f%%"),
                             "fc_pct": st.column_config.NumberColumn("Expected occupancy", format="%.0f%%"),
                             "chance_pct": st.column_config.ProgressColumn("Chance ≥ 85%", format="%.0f%%",
                                                                           min_value=0, max_value=100)})
    st.markdown('<div class="ss-small">A forecast is not proof that a bed is available. Confirm capacity directly.</div>',
                unsafe_allow_html=True)
