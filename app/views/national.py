"""Page 4 · Hospital overview: where is hospital pressure rising (the US, or one state), now and 1, 2 or 4 weeks ahead."""

import streamlit as st

from surgesight_app import charts, data, ui

latest = data.table("latest_forecasts")
area = data.table("area_by_week")
week = data.last_week()

left, right = st.columns([1.2, 1], vertical_alignment="bottom")
with left:
    ui.header(None, "Where is hospital pressure rising?",
              f"Weekly summary · week ending {week:%-d %b %Y} · forecasts for the next 1, 2 and 4 weeks")
with right:
    c1, c2 = st.columns([1, 1.4], vertical_alignment="bottom")
    states = sorted(s for s in latest["state"].unique() if s in ui.STATE_NAMES)
    state = c1.selectbox("Area", ["United States"] + states,
                         format_func=lambda s: ui.STATE_NAMES.get(s, s) if s != "United States" else s)
    h = c2.segmented_control("Forecast horizon", [1, 2, 4], default=1, key="nat_h",
                             format_func=lambda n: "1 week" if n == 1 else f"{n} weeks") or 1
st.write("")

whole = state == "United States"
place = area[area["state"] == ("US" if whole else state)].sort_values("week")
now_row, before_row = place.iloc[-1], place.iloc[-2]
all_rows = latest[latest["h"] == h]
rows = all_rows if whole else all_rows[all_rows["state"] == state]
when = "next week" if h == 1 else f"in {h} weeks"

k1, k2, k3, k4 = st.columns(4)
with k1:
    ui.kpi("Hospitals reporting", ui.num(now_row["hospitals"]), "Observed")
with k2:
    under = int(round(now_row["pressure_share"] * now_row["hospitals"]))
    ui.kpi("Under pressure now", f"{under:,}", "85% or more beds occupied", value_color=ui.ORANGE_DARK)
with k3:
    new_pressure = int(((rows["under_pressure_now"] == 0) & (rows["alert"] == 1)).sum())
    ui.kpi("Forecast alerts", f"{new_pressure:,}", f"Not under pressure now, likely ≥ 85% {when}",
           highlight=True, value_color=ui.ORANGE_DARK)
with k4:
    change = now_row["admissions"] / before_row["admissions"] - 1 if before_row["admissions"] else float("nan")
    ui.kpi("COVID admissions", ui.num(now_row["admissions"]),
           f'This week · {"▲" if change > 0 else "▼"} {abs(change):.1%} vs last week')
st.write("")

map_col, trend_col = st.columns(2)
with map_col, st.container(border=True):
    st.markdown("#### Compare areas at a glance")
    st.markdown(f'<div class="ss-small">Expected share of hospitals under pressure, {when}</div>', unsafe_allow_html=True)
    tiles_tab, dots_tab = st.tabs(["State tiles", "Every hospital"])
    with tiles_tab:
        ui.tile_map(all_rows.groupby("state")["pressure_chance"].mean().to_dict(),
                    f"Expected share of hospitals under pressure {when}, by state")
    with dots_tab:
        located = rows.dropna(subset=["latitude", "longitude"])
        st.plotly_chart(charts.hospital_map(located.assign(label=located["hospital_name"] + " · " + located["state"]),
                                            "pressure_chance", "label", height=330),
                        width="stretch", config=charts.CONFIG)
with trend_col, st.container(border=True):
    st.markdown("#### COVID admissions: observed vs expected")
    st.markdown('<div class="ss-small">Last 12 weeks, then the forecast with its estimated range</div>',
                unsafe_allow_html=True)
    past = place.tail(12)
    source = latest if whole else latest[latest["state"] == state]
    future = source.groupby(["h", "target_week"])[["admissions_forecast", "admissions_low", "admissions_high"]] \
        .sum().reset_index()
    future = future[future["h"] <= h]
    last_y = past["admissions"].iloc[-1]
    st.plotly_chart(charts.history_and_forecast(
        past["week"], past["admissions"], [past["week"].iloc[-1]] + list(future["target_week"]),
        [last_y] + list(future["admissions_forecast"]), [last_y] + list(future["admissions_low"]),
        [last_y] + list(future["admissions_high"]), height=330, past_name="observed"),
        width="stretch", config=charts.CONFIG)

with st.container(border=True):
    head, link = st.columns([4, 1], vertical_alignment="bottom")
    head.markdown("#### States to watch")
    head.markdown(f'<div class="ss-small">Expected share of hospitals at ≥ 85% of beds {when}</div>', unsafe_allow_html=True)
    link.page_link("views/warn.py", label="View hospitals needing attention →")
    by_state = all_rows.groupby("state").agg(share=("pressure_chance", "mean")).reset_index()
    top = by_state.sort_values("share", ascending=False).head(6)
    st.plotly_chart(charts.hbars([ui.STATE_NAMES.get(s, s) for s in top["state"]], 100 * top["share"], height=250,
                                 text_fmt="{:.0f}%", colors=[ui.ORANGE if v > 0.27 else ui.TEAL for v in top["share"]]),
                    width="stretch", config=charts.CONFIG)

with st.container(border=True):
    st.markdown("#### Big Data in action")
    ui.flow(["Hospital-level forecasts", "Group by state & week", "Regional summary"])
    st.markdown('<div class="ss-small">Precomputed aggregates and filtered DuckDB queries make national summaries '
                'easy to explore.</div>', unsafe_allow_html=True)
