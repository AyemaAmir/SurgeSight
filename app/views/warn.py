"""Page 6 · Early warnings: hospitals NOT full yet, ranked by their chance of reaching 85% of beds."""

import streamlit as st

from surgesight_app import data, ui

warning = data.table("early_warning_list")
watch = data.report("m2_06_watch_list")

head, pick = st.columns([2, 1], vertical_alignment="bottom")
with head:
    ui.header(None, "Which hospitals need attention first?", "Ranked list · hospitals below 85% today.")
with pick:
    h = st.selectbox("Forecast horizon", [1, 2, 4], key="wl_h",
                     format_func=lambda n: "Next week" if n == 1 else f"{n} weeks")
st.write("")
ui.banner("Review hospitals most likely to cross 85% bed occupancy.")
st.write("")

rows = warning[warning["h"] == h].sort_values("rank")

f1, f2, f3 = st.columns(3)
state = f1.selectbox("State", ["All states"] + sorted(rows["state"].unique()),
                     format_func=lambda s: ui.STATE_NAMES.get(s, s) if s != "All states" else s)
size = f2.selectbox("Hospital size", ["All sizes"] + sorted(rows["size_band"].dropna().unique()),
                    format_func=lambda s: s.capitalize())
show = f3.selectbox("Show", ["Top 50", "Top 100", "Alerts only"])
if state != "All states":
    rows = rows[rows["state"] == state]
if size != "All sizes":
    rows = rows[rows["size_band"] == size]
rows = rows[rows["alert"] == 1] if show == "Alerts only" else rows.head(100 if show == "Top 100" else 50)

# "Reviewed" ticks, kept for this session
called = st.session_state.setdefault("called", set())
table = rows.assign(
    Reviewed=rows["hospital_pk"].isin(called),
    Hospital=rows["hospital_name"].str.title() + " · " + rows["city"].str.title() + ", " + rows["state"],
    now_pct=100 * rows["occupancy_now"], fc_pct=100 * rows["occupancy_forecast"], chance_pct=100 * rows["pressure_chance"])

with st.container(border=True):
    top, tag = st.columns([4, 1], vertical_alignment="center")
    top.markdown("#### Priority list")
    reviewed_now = int(table["Reviewed"].sum())
    tag.markdown(f'<span class="ss-tag">{reviewed_now} of {len(table)} reviewed</span>', unsafe_allow_html=True)

    edited = st.data_editor(
        table[["rank", "Hospital", "now_pct", "fc_pct", "chance_pct", "Reviewed"]],
        hide_index=True, width="stretch", disabled=["rank", "Hospital", "now_pct", "fc_pct", "chance_pct"],
        column_config={
            "rank": st.column_config.NumberColumn("#", format="%d", width="small"),
            "now_pct": st.column_config.NumberColumn("Now", format="%.0f%%"),
            "fc_pct": st.column_config.NumberColumn("Forecast", format="%.0f%%"),
            "chance_pct": st.column_config.ProgressColumn("Chance ≥ 85%", format="%.0f%%", min_value=0, max_value=100),
            "Reviewed": st.column_config.CheckboxColumn("Reviewed", help="Tick when the hospital has been contacted"),
        }, key=f"wl_table_{h}_{state}_{size}_{show}", height=min(38 * (len(table) + 1) + 4, 720))

    ticked = set(table.loc[edited["Reviewed"].values, "hospital_pk"])
    st.session_state["called"] = (called - set(table["hospital_pk"])) | ticked

    out = table.assign(Reviewed=edited["Reviewed"].values)[
        ["rank", "hospital_pk", "Hospital", "occupancy_now", "occupancy_forecast", "occupancy_low", "occupancy_high",
         "pressure_chance", "alert", "Reviewed", "target_week"]]
    c1, c2 = st.columns([1, 3], vertical_alignment="center")
    c1.download_button("Download list (CSV)", out.to_csv(index=False).encode(),
                       file_name=f"surgesight_priority_list_h{h}.csv", mime="text/csv")
    past = watch.query("h == @h and hospitals_listed_per_week == 50") if watch is not None else None
    note = "Review marks are kept for this session only."
    if past is not None and len(past):
        r = past.iloc[0]
        note += (f" In the past, {r['share_right']:.0%} of a 50-hospital list really reached 85% "
                 f"(listing the fullest hospitals instead: {r['share_right_if_fullest_listed']:.0%}).")
    c2.markdown(f'<div class="ss-small">{note}</div>', unsafe_allow_html=True)

st.write("")
with st.container(border=True):
    st.markdown("#### How this list is created")
    ui.flow(["Saved forecasts", "Filter below 85% today", "Rank by predicted risk", "Priority list"])
    st.markdown('<div class="ss-small">DuckDB queries the serving layer; no model retraining or million-row load is '
                'required for a page view.</div>', unsafe_allow_html=True)
    if st.button("See deployment architecture"):
        st.session_state["journey_step"] = 5
        st.switch_page("views/journey.py")
