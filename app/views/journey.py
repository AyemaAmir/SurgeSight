"""Page 2 · Data journey: the six KDD steps on one page, with the big data idea and measured evidence for each."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from surgesight_app import charts, data, ui

# ---------- Module 1 and 2 result tables (all small CSVs) ----------
card = data.report("01_dataset_card")
card = dict(zip(card["Item"], card["Value"])) if card is not None else {}
parts, layer = data.report("01_raw_parts"), data.report("03_processed_layer")
formats, load = data.report("03_format_comparisons"), data.report("03_load_check")
rules, cache = data.report("05_cleaning_report"), data.report("04_cache_timing")
audit = data.report("04_column_audit")
features, leakage = data.report("06_feature_list"), data.report("06_leakage_test")
build, joins = data.report("06_feature_build_timing"), data.report("08_join_timing")
mapreduce, scaling = data.report("08_mapreduce_timing"), data.report("08_scaling")
errors, split = data.report("m2_01_model_errors"), data.report("m2_00_split")
ets_scaling = data.report("m2_05_parallel_scaling")
stream = data.report("08_simulated_stream")
manifest = data.manifest()
files = pd.DataFrame(manifest.get("files", []))

rows = card.get("Data rows (all parts)", "1,045,406")
size = card.get("Total size", "484 MB")
parquet_mb = layer["Size (MB)"].sum() if layer is not None else None
total_mb = files["kb"].sum() / 1024 if "kb" in files else 0


def speedup(text):
    if formats is None:
        return None
    row = formats[formats["What changes"].str.contains(text, case=False, regex=False)]
    return f'{row["Times faster"].iloc[0]:.1f}× faster' if len(row) else None


def rule_count(prefix):
    if rules is None:
        return None
    row = rules[rules["Rule"].str.startswith(prefix)]
    return int(row["Count"].iloc[0]) if len(row) else None


STEPS = [("01 · Selection", "Collect & store"), ("02 · Preprocess", "Clean data"), ("03 · Transform", "Build features"),
         ("04 · Mining", "Train models"), ("05 · Evaluate", "Check results"), ("06 · Deploy", "Deliver forecasts")]

ui.header(None, "From raw files to usable predictions",
          "Select a step to see the problem, the technology and the evidence.")
st.write("")
chosen = st.segmented_control("Step", list(range(6)), default=st.session_state.get("journey_step", 0),
                              format_func=lambda i: f"{STEPS[i][0]}  {STEPS[i][1]}", key="journey_widget",
                              label_visibility="collapsed")
step = 0 if chosen is None else chosen
st.session_state["journey_step"] = step
st.write("")


def header_card(title, text, flow_items, cards):
    with st.container(border=True):
        st.markdown(f"#### {title}")
        st.markdown(f'<div class="ss-sub">{text}</div>', unsafe_allow_html=True)
        ui.flow(flow_items)
        ui.tools(cards)


def proof_card(evidence, output):
    with st.container(border=True):
        st.markdown("#### Proof from your project")
        st.markdown(f'<div class="ss-small">{evidence}</div>', unsafe_allow_html=True)
        st.write("")
        ui.handoff("Output:", output)


left, right = None, None

# =====================================================================================================
if step == 0:
    header_card("Collect and store the data",
                "Read all hospital records together and store them in a format that is efficient to query.",
                [f"13 CSV files · {size}", "Spark read", "Parquet by year"],
                [("DISTRIBUTED", "Distributed processing", "Spark divides the input into partitions so tasks run in parallel.",
                  f"{rows} rows read, none lost"),
                 ("DATA LAKE", "Data lake + Parquet", "Keep raw data unchanged; store processed data in columnar files.",
                  f"{size} → {parquet_mb:.0f} MB · {speedup('CSV → Parquet') or ''}" if parquet_mb else None),
                 ("PRUNING", "Partition & column pruning", "Read only the relevant years and columns instead of scanning everything.",
                  f"year: {speedup('Partition') or '–'} · columns: {speedup('column') or '–'}")])
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("#### 13 parts, read together")
        if parts is not None:
            fig = go.Figure(go.Bar(x=parts["Part"].str.extract(r"(\d+)")[0].astype(int), y=parts["Data rows"],
                                   marker_color=ui.TEAL, hovertemplate="part %{x}: %{y:,} rows<extra></extra>"))
            fig = charts._style(fig, 260)
            fig.update_layout(showlegend=False)
            fig.update_xaxes(title="CSV part", dtick=1)
            st.plotly_chart(fig, width="stretch", config=charts.CONFIG)
    with right, st.container(border=True):
        st.markdown("#### One folder per year (partitions)")
        if layer is not None:
            fig = go.Figure(go.Bar(x=layer["Partition folder"], y=layer["Size (MB)"], marker_color=ui.NAVY,
                                   hovertemplate="%{x}: %{y:.1f} MB<extra></extra>"))
            fig = charts._style(fig, 260)
            fig.update_layout(showlegend=False)
            fig.update_yaxes(title="MB")
            st.plotly_chart(fig, width="stretch", config=charts.CONFIG)
    proof_card("Input and output row counts · CSV vs Parquet size · query times · speed comparison with pandas",
               "Processed Parquet folders, one per year")

# =====================================================================================================
elif step == 1:
    decisions = audit["decision"].value_counts().to_dict() if audit is not None else {}
    hidden = rule_count("3.")
    header_card("Clean the data",
                "Make hospital reports consistent and remove values that would mislead the model.",
                ["Messy reports", "9 Spark rules", "Clean hospital-week rows"],
                [("VERACITY", "Veracity", "Find missing, hidden, duplicate and impossible values.",
                  f"{ui.num(hidden)} hidden values found" if hidden else None),
                 ("SPARK", "Lazy evaluation", "Spark plans all transformations first, then runs them once, in parallel.",
                  "one pass over the data"),
                 ("SPARK", "Caching", "Reuse an intermediate table during repeated audit queries.",
                  f"{cache['from_disk_s'].iloc[0]:.1f} s → {cache['from_memory_s'].iloc[0]:.1f} s per query"
                  if cache is not None else None)])
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("#### Rows touched by each cleaning rule")
        if rules is not None:
            r = rules.dropna(subset=["Count"]).copy()
            r = r[r["Count"] > 0].sort_values("Count", ascending=False)
            st.plotly_chart(charts.hbars(r["Rule"].str.slice(0, 48), r["Count"], height=max(200, 34 * len(r)),
                                         color=ui.ORANGE, text_fmt="{:,.0f}"), width="stretch", config=charts.CONFIG)
    with right, st.container(border=True):
        st.markdown("#### Before vs after")
        st.dataframe(pd.DataFrame([("Hidden count", "−999,999", "blank + flag"), ("Duplicate report", "2 rows", "1 row"),
                                   ("Occupancy over 100%", "e.g. 115%", "blank")],
                                  columns=["Problem", "Raw", "After cleaning"]), hide_index=True, width="stretch")
        if decisions:
            st.markdown(f'<div class="ss-small">Column audit: {decisions.get("Keep", 0)} keep · '
                        f'{decisions.get("Maybe", 0)} maybe · {decisions.get("Drop", 0)} drop (of 128).</div>',
                        unsafe_allow_html=True)
    proof_card("Cleaning-rule counts · data contract checks · disk vs cache timings",
               "Cleaned data: one row per hospital per week")
    with st.container(border=True):
        st.markdown("#### The 9 cleaning rules in full")
        if rules is not None:
            st.dataframe(rules, hide_index=True, width="stretch")

# =====================================================================================================
elif step == 2:
    n_feat = int((~features["family"].str.contains("target", case=False)).sum()) if features is not None else 28
    mr = (lambda w: mapreduce[mapreduce["Method"].str.contains(w, regex=False)].iloc[0, 1]
          if mapreduce is not None and mapreduce["Method"].str.contains(w, regex=False).any() else None)
    header_card("Build useful features",
                "Convert raw reports into signals that help predict future demand.",
                ["Cleaned data", f"{n_feat} features (M1)", "77 clues (M2)"],
                [("SPARK", "Window functions", "Calculate recent history, averages and changes per hospital.",
                  f"{n_feat} clues for 1M rows in {build['seconds'].iloc[0]:.0f} s" if build is not None else None),
                 ("MAPREDUCE", "MapReduce idea", "Group records by state and week; reduce by summing admissions.",
                  f"RDD {mr('reduceByKey'):.1f} s · DataFrame {mr('DataFrame'):.1f} s" if mr("reduceByKey") and mr("DataFrame") else None),
                 ("SPARK", "Broadcast join", "Attach small lookup tables without shuffling the large fact table.",
                  f"{joins.iloc[0, 2]:.1f} s → {joins.iloc[1, 2]:.1f} s" if joins is not None else None)])
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("#### Features per hospital-week")
        st.plotly_chart(charts.hbars(["Module 1 features", "Module 2 clues"], [n_feat, 77], height=140,
                                     colors=[ui.TEAL, ui.TEAL], text_fmt="{:.0f}"),
                        width="stretch", config=charts.CONFIG)
        if features is not None:
            fam = features[~features["family"].str.contains("target", case=False)].groupby("family").size()
            st.dataframe(fam.reset_index(name="clues").rename(columns={"family": "Family"}),
                         hide_index=True, width="stretch")
    with right, st.container(border=True):
        st.markdown("#### Leakage test: no clue may look into the future")
        if leakage is not None:
            st.dataframe(leakage, hide_index=True, width="stretch")
        if scaling is not None:
            st.markdown('<div class="ss-small">Scalability: the same feature build on more and more of the data.</div>',
                        unsafe_allow_html=True)
            st.dataframe(scaling, hide_index=True, width="stretch")
    proof_card("Feature inventory · runtime · leakage test · scalability experiment", "Model-ready forecast table")

# =====================================================================================================
elif step == 3:
    header_card("Train the forecasting models",
                "Learn from past patterns to estimate admissions and occupancy at future dates.",
                ["Historical features", "Baseline · ETS · LightGBM · MLlib", "Forecasts at 1, 2, 4 weeks"],
                [("MINING", "Data mining", "Find predictive patterns in historical hospital-week records.",
                  "LightGBM, 250 trees per model"),
                 ("SPARK", "Parallel models", "Run independent hospital ETS tasks with Spark where applicable.",
                  f'{ets_scaling["times_faster"].iloc[-1]:.1f}× faster on {int(ets_scaling["cores"].iloc[-1])} cores'
                  if ets_scaling is not None else None),
                 ("TIME SERIES", "Rolling-origin validation", "Train on earlier weeks and evaluate on later weeks, repeatedly.",
                  f"{int((split['stage'] == 'validation').sum() // 12)} validation + "
                  f"{int((split['stage'] == 'test').sum() // 12)} test rounds per target" if split is not None else None)])
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("#### Model error, 1-week admissions (WAPE, lower is better)")
        if errors is not None:
            e = errors[(errors["stage"] == "test") & (errors["h"] == 1) & (errors["target"] == "admissions")]
            st.plotly_chart(charts.hbars(e["model"], e["wape"], height=170, text_fmt="{:.1f}%",
                                         colors=["#94A3B8" if m != "LightGBM" else ui.TEAL for m in e["model"]]),
                            width="stretch", config=charts.CONFIG)
    with right, st.container(border=True):
        st.markdown("#### Time-based learning")
        st.markdown('<svg viewBox="0 0 520 110" width="100%"><rect x="0" y="26" width="300" height="34" rx="6" fill="#0E6E78"/>'
                    '<text x="150" y="48" fill="#fff" text-anchor="middle" font-weight="600" font-size="14">Learn from the past</text>'
                    '<rect x="304" y="26" width="110" height="34" rx="6" fill="#5ED3DC"/>'
                    '<text x="359" y="48" text-anchor="middle" font-weight="600" fill="#0B1F3A" font-size="14">Tune</text>'
                    '<rect x="418" y="26" width="100" height="34" rx="6" fill="#D9480F"/>'
                    '<text x="468" y="48" fill="#fff" text-anchor="middle" font-weight="600" font-size="14">Final test</text>'
                    '<text x="0" y="92" font-size="12" fill="#64748B">older weeks →  newer weeks</text></svg>'
                    '<div class="ss-small">The future is never mixed into the learning.</div>', unsafe_allow_html=True)
        if split is not None:
            s = split[(split["h"] == 1) & (split["target"] == "admissions")]
            st.dataframe(s[["stage", "round", "first_week", "training_rows", "scored_rows"]], hide_index=True,
                         width="stretch", height=220)
    proof_card("Runtime and model comparison · chronological train/validation/test logs",
               "Saved predictions and model outputs")

# =====================================================================================================
elif step == 4:
    header_card("Check the results",
                "Measure how well predictions and warnings work on historical periods the models never saw.",
                ["Predicted values", "Actual values", "Error & alert scorecards"],
                [("ACCURACY", "Accuracy", "Compare WAPE against a simple baseline; lower is better.", None),
                 ("EXPLAINABILITY", "Explainability", "Check feature importance (SHAP) and the effect of removing feature families.", None),
                 ("QUALITY", "Quality experiment", "Compare performance after changing the cleaning rules.", None)])
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("#### Error: baseline vs LightGBM")
        if errors is not None:
            t = errors[errors["stage"] == "test"].pivot_table(index=["target", "h"], columns="model", values="wape").reset_index()
            t["label"] = t["target"].str.capitalize() + ", " + t["h"].astype(str) + " wk"
            st.plotly_chart(charts.grouped_bars(t["label"], {"Same as this week": (t["Same as this week"], "#94A3B8"),
                                                             "LightGBM": (t["LightGBM"], ui.TEAL)}, height=290),
                            width="stretch", config=charts.CONFIG)
    with right, st.container(border=True):
        st.markdown("#### Questions the experiments answer")
        st.markdown('<div class="ss-small" style="line-height: 2">• Which features help prediction?<br>'
                    '• How accurate are the forecasts?<br>• Where does it work well or poorly?<br>'
                    '• Can we warn hospitals early?<br>• Does cleaning matter?</div>', unsafe_allow_html=True)
        st.page_link("views/results.py", label="View results & evidence", icon=":material/arrow_forward:")
    proof_card("Actual model errors · alert scorecard · prediction interval coverage · SHAP + ablation reports",
               "Validated performance report and research answers")

# =====================================================================================================
else:
    header_card("Deliver useful predictions",
                "Publish small precomputed answers so the app can respond without processing the raw dataset again.",
                ["Weekly batch job", "Serving layer · Parquet", "DuckDB + Streamlit"],
                [("BATCH", "Batch vs stream", "Weekly batch fits the reporting cadence; streaming is a simulated extension.",
                  f"{len(stream)} simulated micro-batches" if stream is not None else None),
                 ("SERVING", "Serving layer", "Store ready forecasts, history and the priority list.",
                  f"{rows} rows → {total_mb:.1f} MB"),
                 ("QUERY", "Query + caching", "DuckDB reads the needed data; Streamlit reuses cached results.",
                  "no full-table load per click")])
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("#### Heavy work stays offline")
        raw = float(str(size).split()[0].replace(",", "") or 484)
        st.plotly_chart(charts.hbars(["Raw data processed offline", "What the dashboard reads"], [raw, total_mb],
                                     height=150, colors=["#94A3B8", ui.TEAL], text_fmt="{:,.1f} MB"),
                        width="stretch", config=charts.CONFIG)
        if len(files):
            st.dataframe(files, hide_index=True, width="stretch", height=220)
    with right, st.container(border=True):
        st.markdown("#### Weekly flow")
        ui.flow(["Weekly update", "Train & forecast", "Answer files", "Dashboard"])
        if stream is not None:
            st.markdown('<div class="ss-small">Structured Streaming replayed the last weeks, one file per micro-batch:</div>',
                        unsafe_allow_html=True)
            st.dataframe(stream, hide_index=True, width="stretch", height=220)
    proof_card("Serving manifest · file sizes · measured batch runtime · simulated micro-batch report",
               "Fast dashboard and early-warning list")
    st.page_link("views/warn.py", label="Open the early-warning list", icon=":material/arrow_forward:")

# ---------- The 5 V's ----------
st.write("")
with st.container(border=True):
    st.markdown("#### The 5 V's in this project")
    st.markdown('<div class="ss-small">Why this is a Big Data problem</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame([
        ("Volume · Size", f"{rows} records · {size}"),
        ("Velocity · Arrival", "Weekly hospital reports"),
        ("Variety · Types", f"{card.get('Columns', '128')} columns: dates, text, numbers"),
        ("Veracity · Quality", "Missing values, duplicates, hidden counts (−999,999)"),
        ("Value · Outcome", "Advance warning of bed pressure")], columns=["V", "In this project"]),
        hide_index=True, width="stretch")
