"""Page 3 · Results & evidence: did it work? One visual for each of the five research questions."""

import pandas as pd
import streamlit as st

from surgesight_app import charts, data, ui

errors = data.report("m2_01_model_errors")
ranges = data.report("m2_04_ranges")
chance = data.report("m2_07_chance_limit")
groups = data.report("m2_07_errors_by_group")
families = data.report("m2_08_clue_families")
shap = data.report("m2_08_shap")
cards = data.report("m2_06_alert_scorecard")
watch = data.report("m2_06_watch_list")
lead = data.report("m2_06_lead_time")
check = data.report("m2_09_cleaning_check")
evidence = data.report("08_architecture_evidence")
manifest = data.manifest()

ui.header(None, "Did the system actually work?",
          "Compare predictions with real historical outcomes from unseen weeks "
          f"(test weeks from {manifest.get('test_start', 'July 2023')}).")
st.write("")

if errors is None:
    ui.missing("m2_01_model_errors.csv", "forecast")
    st.stop()

test = errors[errors["stage"] == "test"].pivot_table(index=["target", "h"], columns="model", values="wape")
gain = 100 * (1 - test["LightGBM"] / test["Same as this week"])

# ---------- Headline cards ----------
k1, k2, k3, k4 = st.columns(4)
with k1:
    ui.kpi("Occupancy error, 1 week", f'{test.loc[("occupancy", 1), "LightGBM"]:.1f}%',
           f'simple guess {test.loc[("occupancy", 1), "Same as this week"]:.1f}%', value_color=ui.TEAL)
with k2:
    ui.kpi("Admissions error, 1 week", f'{test.loc[("admissions", 1), "LightGBM"]:.0f}%',
           f'simple guess {test.loc[("admissions", 1), "Same as this week"]:.0f}%', value_color=ui.TEAL)
with k3:
    ui.kpi("Better than the simple guess", f"{gain.min():.0f}–{gain.max():.0f}%", "across targets and horizons")
with k4:
    cov = ranges.query("stage == 'test' and range == 'corrected'")["coverage_pct"] if ranges is not None else []
    ui.kpi("Ranges hold the real value", f"{min(cov):.0f}–{max(cov):.0f}%" if len(cov) else "–", "goal: 80% of the time")
st.write("")

left, right = st.columns(2)
with left, st.container(border=True):
    st.markdown("#### Which model makes fewer mistakes?")
    st.markdown('<div class="ss-small">One-week admissions forecast · WAPE, lower is better</div>', unsafe_allow_html=True)
    e = errors[(errors["stage"] == "test") & (errors["h"] == 1) & (errors["target"] == "admissions")]
    st.plotly_chart(charts.hbars(e["model"], e["wape"], height=170, text_fmt="{:.1f}%",
                                 colors=["#94A3B8" if m != "LightGBM" else ui.TEAL for m in e["model"]]),
                    width="stretch", config=charts.CONFIG)
with right, st.container(border=True):
    st.markdown("#### Test fairly: never peek ahead")
    ui.flow(["Past weeks · <b>Train</b>", "Later weeks · <b>Validate</b>", "Unseen weeks · <b>Final test</b>"])
    st.markdown('<div class="ss-small">Rolling-origin validation repeats the forecast at later dates using only '
                'information available at each date. Settings were chosen on validation weeks only; the test weeks '
                'were opened once, at the end.</div>', unsafe_allow_html=True)

st.write("")
st.markdown("### The five research questions")

PLAIN = {"State and country": "state and national trends", "Recent history": "recent weeks", "Season": "season",
         "Patients and beds": "patients and beds", "This week's level": "this week's level",
         "Hospital profile": "hospital type and size", "Reporting quality": "reporting quality",
         "Recovered hidden values": "recovered hidden values"}

tab1, tab2, tab3, tab4, tab5 = st.tabs(["RQ1 · Features", "RQ2 · Accuracy", "RQ3 · Where it works",
                                         "RQ4 · Early warning", "RQ5 · Cleaning"])

# ======================================================================================= RQ1
with tab1:
    target = st.segmented_control("Target", ["admissions", "occupancy"], default="admissions", key="rq1_t",
                                  format_func=str.capitalize) or "admissions"
    if families is not None and shap is not None:
        fam = families[(families["left_out"] != "nothing (all clues)") & (families["target"] == target)] \
            .sort_values("error_added_points", ascending=False)
        top2 = [PLAIN.get(f, f) for f in fam["left_out"].head(2)]
        ui.rq("RQ1 · Which features help prediction?", f"Most useful for {target}: {' and '.join(top2)}.",
              "Leave-one-family-out: each clue family is removed in turn, the model retrained, and the error added "
              "is measured (validation weeks). SHAP shows how much each family moved the forecasts (test weeks).")
        st.write("")
        a, b = st.columns(2)
        with a, st.container(border=True):
            st.markdown("#### Error added when a clue family is left out")
            st.plotly_chart(charts.hbars(fam["left_out"], fam["error_added_points"], height=330, color=ui.NAVY,
                                         text_fmt="{:+.2f} pts",
                                         x_title="error points added (higher = more useful)"),
                            width="stretch", config=charts.CONFIG)
            st.markdown('<div class="ss-small">A value near 0 or below means the model does not need that family.</div>',
                        unsafe_allow_html=True)
        with b, st.container(border=True):
            st.markdown("#### SHAP: share of the model's decisions")
            s = shap[shap["target"] == target].groupby("family")["share_pct"].sum().sort_values(ascending=False)
            st.plotly_chart(charts.hbars(s.index, s.values, height=330, color=ui.TEAL, text_fmt="{:.1f}%",
                                         x_title="share of decisions, %"), width="stretch", config=charts.CONFIG)
            st.markdown('<div class="ss-small">Top single clues: ' + ", ".join(
                f"<b>{ui.esc(f)}</b>" for f in shap[shap["target"] == target].nlargest(3, "share_pct")["feature"])
                + ".</div>", unsafe_allow_html=True)
    else:
        ui.missing("m2_08_clue_families.csv / m2_08_shap.csv", "explain")

# ======================================================================================= RQ2
with tab2:
    ui.rq("RQ2 · How accurate are the forecasts?",
          f"{gain.min():.0f}% to {gain.max():.0f}% better than the simple guess.",
          "WAPE (total miss as a share of the total, lower is better) for LightGBM vs \"same as this week\", "
          "for each target and forecast horizon, on weeks the models never saw."
          + (f" Even a perfect model would miss 1-week admissions by about {chance['chance_alone_wape'].iloc[0]:.0f}% "
             "(small counts jump by chance)." if chance is not None else ""))
    st.write("")
    a, b = st.columns(2)
    with a, st.container(border=True):
        st.markdown("#### Error at 1, 2 and 4 weeks")
        st.markdown('<div class="ss-small">WAPE, lower is better · baseline vs LightGBM</div>', unsafe_allow_html=True)
        t = test.reset_index()
        t["label"] = t["target"].str.capitalize() + ", " + t["h"].astype(str) + " wk"
        st.plotly_chart(charts.grouped_bars(t["label"], {"Same as this week": (t["Same as this week"], "#94A3B8"),
                                                         "LightGBM": (t["LightGBM"], ui.TEAL)}, height=320),
                        width="stretch", config=charts.CONFIG)
    with b, st.container(border=True):
        st.markdown("#### Forecast vs what really happened")
        st.markdown('<div class="ss-small">National admissions, forecast made 1 week before (test weeks)</div>',
                    unsafe_allow_html=True)
        past = data.query("SELECT target_week, SUM(actual) AS actual, SUM(lightgbm) AS forecast "
                          "FROM {past_forecasts_admissions} WHERE h = 1 GROUP BY target_week ORDER BY target_week")
        st.plotly_chart(charts.two_lines(past["target_week"], past["actual"], past["forecast"], height=320),
                        width="stretch", config=charts.CONFIG)
        bias = errors.query("stage == 'test' and model == 'LightGBM' and h == 1 and target == 'admissions'")["bias_pct"]
        if len(bias):
            st.markdown(f'<div class="ss-small">Limit: added up, admissions come out about {abs(bias.iloc[0]):.0f}% too '
                        f'{"low" if bias.iloc[0] < 0 else "high"}, so use forecasts per hospital.</div>',
                        unsafe_allow_html=True)

# ======================================================================================= RQ3
with tab3:
    if groups is None:
        ui.missing("m2_07_errors_by_group.csv", "errors")
    else:
        c1, c2 = st.columns([1, 2], vertical_alignment="bottom")
        target = c1.segmented_control("Target", ["admissions", "occupancy"], default="admissions", key="rq3_t",
                                      format_func=str.capitalize) or "admissions"
        factors = [f for f in ["Region", "Size", "Hospital type", "Area", "Reporting", "Period", "State"]
                   if f in set(groups["factor"])]
        factor = c2.segmented_control("Compare errors across", factors, default="Size", key="rq3_f") or "Size"
        g = groups[(groups["target"] == target) & (groups["factor"] == factor)].sort_values("wape")
        best, worst = g.iloc[0], g.iloc[-1]
        ui.rq("RQ3 · Where does it work well or poorly?",
              f"Best: {ui.esc(best['group'])} ({best['wape']:.0f}%). Hardest: {ui.esc(worst['group'])} ({worst['wape']:.0f}%).",
              f"{target.capitalize()} error (WAPE) by {factor.lower()}, 1 week ahead, test weeks. Whiskers are 95% ranges "
              "from 500 re-samples of whole hospitals; grey bars are the simple guess.")
        st.write("")
        with st.container(border=True):
            st.markdown(f"#### {target.capitalize()} error by {factor.lower()}")
            st.plotly_chart(charts.grouped_bars(
                g["group"], {"Same as this week": (g["simple_guess_wape"], "#94A3B8"), "LightGBM": (g["wape"], ui.ORANGE)},
                height=360, y_title="error, WAPE %", error={"LightGBM": (g["wape_low"], g["wape_high"])},
                text_fmt="{:.0f}%" if target == "admissions" else "{:.1f}%"),
                width="stretch", config=charts.CONFIG)
            beaten = int((~g["beats_simple_guess"].astype(bool)).sum())
            st.markdown(f'<div class="ss-small">LightGBM beats the simple guess in {len(g) - beaten} of {len(g)} groups'
                        f'{"" if not beaten else "; the exceptions are small groups with wide ranges"}.</div>',
                        unsafe_allow_html=True)

# ======================================================================================= RQ4
with tab4:
    h = st.segmented_control("Forecast horizon", [1, 2, 4], default=1, key="rq4_h",
                             format_func=lambda n: "Next week" if n == 1 else f"{n} weeks") or 1
    w = watch[watch["h"] == h].sort_values("hospitals_listed_per_week") if watch is not None else None
    if w is None or w.empty:
        ui.missing("m2_06_watch_list.csv", "scorecard")
    else:
        w50 = w[w["hospitals_listed_per_week"] == 50]
        w50 = w50.iloc[0] if len(w50) else w.iloc[0]
        ui.rq("RQ4 · Can we warn hospitals early?",
              f"Yes: of {int(w50['hospitals_listed_per_week'])} hospitals listed each week, {w50['share_right']:.0%} "
              f"really crossed 85% (fullest-first: {w50['share_right_if_fullest_listed']:.0%}; "
              f"random: {w50['share_right_if_picked_at_random']:.0%}).",
              "Only hospitals that are not full yet are listed, ranked by the alert model's chance of reaching 85%. "
              "The longer the list, the more pressure weeks it catches but the lower the hit rate.")
        st.write("")
        a, b = st.columns(2)
        with a, st.container(border=True):
            st.markdown("#### Can we warn hospitals early?")
            st.markdown('<div class="ss-small">Of the hospitals on each weekly list, how many really crossed 85%</div>',
                        unsafe_allow_html=True)
            labels = [f"Top {int(n)}" for n in w["hospitals_listed_per_week"]]
            st.plotly_chart(charts.grouped_bars(labels, {
                "SurgeSight list": (100 * w["share_right"], ui.TEAL),
                "Fullest hospitals first": (100 * w["share_right_if_fullest_listed"], "#94A3B8"),
                "Random": (100 * w["share_right_if_picked_at_random"], "#CBD5E1")}, height=330),
                width="stretch", config=charts.CONFIG)
        with b, st.container(border=True):
            st.markdown("#### Scorecard: hospitals not full yet")
            if cards is not None:
                q = cards[(cards["h"] == h) & (cards["hospitals"] == "Not under pressure now")]
                st.dataframe(q[["alert", "alerts", "hits", "precision", "recall"]].rename(columns={
                    "alert": "Warning rule", "alerts": "Alerts", "hits": "Right", "precision": "Right when raised",
                    "recall": "Pressure caught"}), hide_index=True, width="stretch", column_config={
                    "Right when raised": st.column_config.NumberColumn(format="percent"),
                    "Pressure caught": st.column_config.NumberColumn(format="percent")})
            if lead is not None:
                st.markdown('<div class="ss-small">How early does the warning come? Share of new pressure weeks '
                            'warned in advance:</div>', unsafe_allow_html=True)
                lt = lead[lead["measure"].str.startswith("Alert raised")]
                st.dataframe(lt[["measure", "count", "value", "simple_rule"]].rename(columns={
                    "measure": "Warning", "count": "New pressure weeks", "value": "SurgeSight", "simple_rule": "Simple rule"}),
                    hide_index=True, width="stretch", column_config={
                        "SurgeSight": st.column_config.NumberColumn(format="percent"),
                        "Simple rule": st.column_config.NumberColumn(format="percent")})

# ======================================================================================= RQ5
with tab5:
    if check is None:
        ui.missing("m2_09_cleaning_check.csv", "quality")
    else:
        target = st.segmented_control("Target", ["admissions", "occupancy"], default="admissions", key="rq5_t",
                                      format_func=str.capitalize) or "admissions"
        c = check[check["target"] == target].set_index("variant")
        full = c.loc["Full cleaning (ours)", "wape"]
        raw_key = "No cleaning of -999999"
        raw = c.loc[raw_key, "wape"] if raw_key in c.index else None
        ui.rq("RQ5 · Does cleaning matter?",
              (f"Yes. With −999,999 left in, the {target} error jumps from {full:.1f}% to {raw:,.1f}%." if raw is not None
               else "Compare the variants below."),
              "The Spark pipeline was re-run with one cleaning decision changed at a time; each version was retrained "
              "and scored on the same clean answers (test weeks, 1 week ahead).")
        st.write("")
        a, b = st.columns(2)
        with a, st.container(border=True):
            st.markdown("#### Error with each cleaning variant")
            st.markdown('<div class="ss-small">WAPE, lower is better · the −999,999 bar is cut off so the others stay readable</div>',
                        unsafe_allow_html=True)
            shown = c["wape"].clip(upper=full * 2.5)
            st.plotly_chart(charts.hbars(shown.index, shown.values, height=300, text_fmt="{:.1f}%",
                                         colors=[ui.TEAL if v == "Full cleaning (ours)" else ui.ORANGE for v in shown.index]),
                            width="stretch", config=charts.CONFIG)
        with b, st.container(border=True):
            st.markdown("#### Error added by skipping a rule (points)")
            added = c["error_added_points"].drop("Full cleaning (ours)", errors="ignore").sort_values(ascending=False)
            st.dataframe(added.reset_index().rename(columns={"variant": "Cleaning variant",
                                                              "error_added_points": "Error added (points)"}),
                         hide_index=True, width="stretch", column_config={
                             "Error added (points)": st.column_config.NumberColumn(format="%.2f")})
            st.markdown('<div class="ss-small">Negative or near 0 = that rule did not change the result.</div>',
                        unsafe_allow_html=True)

# ---------- Big Data benchmark evidence ----------
st.write("")
with st.container(border=True):
    st.markdown("#### Big Data benchmark evidence")
    st.markdown('<div class="ss-small">Measured on this project\'s own data: no claim that Spark is always faster.</div>',
                unsafe_allow_html=True)
    if evidence is not None:
        st.dataframe(evidence[["Decision", "What was compared", "Measured result"]], hide_index=True, width="stretch")
        st.markdown('<div class="ss-small">A result below 1× (pandas vs Spark on Colab\'s 2 cores) is reported as measured: '
                    'Spark\'s start-up costs more than it saves at this size; it pays off when data outgrows one machine.</div>',
                    unsafe_allow_html=True)
