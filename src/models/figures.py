"""Charts for the report, drawn only from the saved result tables in docs/reports and the serving layer."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b4b4b4"      # our model, second series, the simple guess
INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
NAMES = {"admissions": "COVID admissions", "occupancy": "Bed occupancy"}

# Each state as one equal square, roughly where it sits on the map: (row, column)
TILES = {"AK": (0, 0), "ME": (0, 10), "VT": (1, 9), "NH": (1, 10), "WA": (2, 0), "ID": (2, 1), "MT": (2, 2), "ND": (2, 3),
         "MN": (2, 4), "IL": (2, 5), "WI": (2, 6), "MI": (2, 7), "NY": (2, 8), "RI": (2, 9), "MA": (2, 10), "OR": (3, 0),
         "NV": (3, 1), "WY": (3, 2), "SD": (3, 3), "IA": (3, 4), "IN": (3, 5), "OH": (3, 6), "PA": (3, 7), "NJ": (3, 8),
         "CT": (3, 9), "CA": (4, 0), "UT": (4, 1), "CO": (4, 2), "NE": (4, 3), "MO": (4, 4), "KY": (4, 5), "WV": (4, 6),
         "VA": (4, 7), "MD": (4, 8), "DE": (4, 9), "AZ": (5, 1), "NM": (5, 2), "KS": (5, 3), "AR": (5, 4), "TN": (5, 5),
         "NC": (5, 6), "SC": (5, 7), "DC": (5, 8), "OK": (6, 3), "LA": (6, 4), "MS": (6, 5), "AL": (6, 6), "GA": (6, 7),
         "HI": (7, 0), "TX": (7, 3), "FL": (7, 8)}

plt.rcParams.update({
    "figure.dpi": 160, "savefig.bbox": "tight", "figure.facecolor": "white", "font.size": 9.5, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": SOFT, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": SOFT, "ytick.color": INK,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
})


def heading(fig, text, y=1.04):
    fig.suptitle(text, x=0.01, y=y, ha="left", fontsize=12.5, fontweight="bold")


def grouped_bars(ax, table, rows, series, value, colors, label="{:.1f}"):
    """Horizontal bars: one block per row, one bar per series, the value written at the end."""
    height = 0.8 / len(series)
    for i, (key, name) in enumerate(series.items()):
        widths = [table.get((row, key), np.nan) for row in rows]
        where = np.arange(len(rows)) + (i - (len(series) - 1) / 2) * height
        ax.barh(where, widths, height * 0.88, color=colors[i], label=name)
        for y, width in zip(where, widths):
            if np.isfinite(width):
                ax.text(width, y, " " + label.format(width), va="center", fontsize=8.5, color=SOFT)
    ax.set_yticks(range(len(rows)), rows)
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.set_xlabel(value)


def model_errors(reports):
    errors = pd.read_csv(reports / "m2_01_model_errors.csv").query("stage == 'test'")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), constrained_layout=True)
    series = {"Same as this week": "Same as this week", "4-week average": "4-week average", "LightGBM": "LightGBM"}
    for ax, (target, g) in zip(axes, errors.groupby("target", sort=False)):
        rows = {f"{h} week{'s' if h > 1 else ''} ahead": h for h in sorted(g["h"].unique())}
        values = {(name, r.model): r.wape for name, h in rows.items() for r in g[g["h"] == h].itertuples()}
        grouped_bars(ax, values, list(rows), series, "Error (WAPE, %): lower is better", [GREY, "#8a8a8a", BLUE])
        ax.set_title(NAMES[target])
    axes[0].legend(*axes[0].get_legend_handles_labels(), ncols=3, loc="lower left", bbox_to_anchor=(-0.02, 1.08))
    heading(fig, "Forecast error on weeks the models never saw (July 2023 to February 2024)", 1.12)
    return fig


def national_forecast(serving):
    us = pd.read_parquet(serving / "area_by_week.parquet").query("state == 'US' and admissions_forecast.notna()").sort_values("week")
    us = us[us["week"] >= "2022-07-01"]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(us["week"], us["admissions_scored"], color=INK, lw=2, label="What happened")
    ax.plot(us["week"], us["admissions_forecast"], color=BLUE, lw=2, label="Forecast made one week before")
    ax.axvline(pd.Timestamp("2023-07-09"), color="#c2c2c2", lw=1)
    ax.text(pd.Timestamp("2023-07-16"), ax.get_ylim()[1] * 0.97, "test weeks", color=SOFT, va="top")
    ax.set_ylim(0)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.grid(axis="y")
    ax.set_ylabel("Adult COVID admissions per week")
    ax.legend(ncols=2, loc="lower left", bbox_to_anchor=(0, 1))
    heading(fig, "All hospital forecasts added up, against the national total")
    return fig


def alert_scores(reports):
    card = pd.read_csv(reports / "m2_06_alert_scorecard.csv").query("hospitals == 'Not under pressure now' and alert == 'Alert model'")
    listed = pd.read_csv(reports / "m2_06_watch_list.csv").query("hospitals_listed_per_week == 50")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3), constrained_layout=True)
    rows = {f"{h} week{'s' if h > 1 else ''} ahead": h for h in (1, 2, 4)}
    values = {(n, k): 100 * card.loc[card["h"] == h, k].iloc[0] for n, h in rows.items() for k in ("precision", "recall")}
    grouped_bars(axes[0], values, list(rows), {"precision": "Alerts that were right", "recall": "New pressure caught"},
                 "% (hospitals not under pressure yet)", [BLUE, ORANGE], "{:.0f}%")
    axes[0].set_title("Alerts")
    axes[0].legend(ncols=2, loc="lower left", bbox_to_anchor=(-0.02, 1.09))
    values = {(n, k): 100 * listed.loc[listed["h"] == h, k].iloc[0] for n, h in rows.items()
              for k in ("share_right_if_picked_at_random", "share_right_if_fullest_listed", "share_right")}
    grouped_bars(axes[1], values, list(rows), {"share_right_if_picked_at_random": "Random 50", "share_right_if_fullest_listed": "Fullest 50",
                                               "share_right": "Our model's 50"},
                 "% of listed hospitals that reached 85%", [GREY, "#8a8a8a", BLUE], "{:.0f}%")
    axes[1].set_title("Weekly list of 50 hospitals to call")
    axes[1].legend(ncols=3, columnspacing=1.2, loc="lower left", bbox_to_anchor=(-0.02, 1.09))
    heading(fig, "Warning about hospitals that are not full yet", 1.14)
    return fig


def group_errors(reports, target):
    table = pd.read_csv(reports / "m2_07_errors_by_group.csv").query("target == @target and factor != 'State' and group != 'unknown'")
    table = table.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    ax.hlines(table.index, table["wape_low"], table["wape_high"], color=BLUE, lw=2)
    ax.scatter(table["simple_guess_wape"], table.index, s=36, color=GREY, label="Same as this week", zorder=2)
    ax.scatter(table["wape"], table.index, s=44, color=BLUE, label="LightGBM, with 95% range", zorder=3, edgecolor="white")
    ax.set_yticks(table.index, [f"{r.factor}: {r.group}" for r in table.itertuples()])
    for i in np.flatnonzero(table["factor"].ne(table["factor"].shift()))[1:]:
        ax.axhline(i - 0.5, color=GRID, lw=0.8)
    ax.grid(axis="x")
    ax.set_xlim(0)
    ax.set_xlabel("Error one week ahead (WAPE, %): lower is better")
    ax.legend(ncols=2, loc="lower left", bbox_to_anchor=(0, 1))
    heading(fig, f"{NAMES[target]}: where forecasts are easy and hard", 0.97)
    return fig


def state_map(reports):
    table = pd.read_csv(reports / "m2_07_errors_by_group.csv").query("factor == 'State'")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for ax, target in zip(axes, ("admissions", "occupancy")):
        wape = table[table["target"] == target].set_index("group")["wape"]
        shown = wape[wape.index.isin(TILES)]
        low, high = shown.quantile([0.03, 0.97])
        for state, (row, column) in TILES.items():
            if state not in shown:
                continue
            shade = float(np.clip((shown[state] - low) / (high - low), 0, 1))
            ax.add_patch(plt.Rectangle((column, -row), 0.94, 0.94, color=BLUES(shade)))
            ink = "white" if shade > 0.5 else INK
            ax.text(column + 0.47, -row + 0.6, state, ha="center", va="center", fontsize=8.5, fontweight="bold", color=ink)
            ax.text(column + 0.47, -row + 0.27, f"{shown[state]:.0f}" if target == "admissions" else f"{shown[state]:.1f}",
                    ha="center", va="center", fontsize=8, color=ink)
        ax.set(xlim=(-0.1, 11.1), ylim=(-7.2, 1.1), aspect="equal", title=NAMES[target])
        ax.axis("off")
    heading(fig, "Error one week ahead by state (WAPE, %): darker means harder to forecast", 1.06)
    return fig


def clue_ranking(reports):
    table = pd.read_csv(reports / "m2_08_shap.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, target in zip(axes, ("admissions", "occupancy")):
        top = table[table["target"] == target].head(12)
        ax.barh(top["feature"], top["share_pct"], 0.7, color=BLUE)
        for y, v in enumerate(top["share_pct"]):
            ax.text(v, y, f" {v:.0f}%", va="center", fontsize=8.5, color=SOFT)
        ax.invert_yaxis()
        ax.grid(axis="x")
        ax.set(title=NAMES[target], xlabel="Share of all pushes on the forecast (SHAP, %)")
    heading(fig, "The 12 clues that move next week's forecast most", 1.08)
    return fig


def cleaning_check(reports):
    table = pd.read_csv(reports / "m2_09_cleaning_check.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3), constrained_layout=True, sharey=True)
    for ax, target in zip(axes, ("admissions", "occupancy")):
        g = table[table["target"] == target]
        edge = 1.5 * g["wape"].iloc[0]                    # one bar is so long that it would hide all the others
        ax.barh(g["variant"], g["wape"].clip(upper=edge), 0.7, color=[BLUE] + [GREY] * (len(g) - 1))
        for y, v in enumerate(g["wape"]):
            ax.text(min(v, edge), y, f" {v:.2f}" if v <= edge else f" {v:,.0f} (bar cut off)", va="center", fontsize=8.5, color=SOFT)
        ax.grid(axis="x")
        ax.set(title=NAMES[target], xlabel="Error one week ahead (WAPE, %)")
    axes[0].invert_yaxis()
    heading(fig, "What each cleaning decision is worth", 1.1)
    return fig


def parallel_scaling(reports):
    table = pd.read_csv(reports / "m2_05_parallel_scaling.csv")
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.plot(table["cores"], table["cores"], color=GREY, lw=2)
    ax.plot(table["cores"], table["times_faster"], color=BLUE, lw=2, marker="o", ms=7, markeredgecolor="white")
    ax.text(table["cores"].iloc[-1], table["cores"].iloc[-1], " perfect", color=SOFT, va="center")
    ax.text(table["cores"].iloc[-1], table["times_faster"].iloc[-1], f" measured: {table['times_faster'].iloc[-1]:.1f}x", color=SOFT, va="center")
    ax.set_xticks(table["cores"])
    ax.set(xlabel="CPU cores given to Spark", ylabel="Times faster than 1 core", ylim=(0, None))
    ax.grid(axis="y")
    heading(fig, "One small model per hospital, side by side", 1.0)
    return fig


def draw_all(paths, log=print):
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    reports = paths.REPORTS
    charts = {"01_model_errors": lambda: model_errors(reports), "02_national_forecast": lambda: national_forecast(paths.SERVING),
              "03_alerts": lambda: alert_scores(reports), "04_errors_admissions": lambda: group_errors(reports, "admissions"),
              "04_errors_occupancy": lambda: group_errors(reports, "occupancy"), "05_error_map": lambda: state_map(reports),
              "06_clues": lambda: clue_ranking(reports), "07_cleaning": lambda: cleaning_check(reports),
              "08_parallel": lambda: parallel_scaling(reports)}
    for name, draw in charts.items():
        fig = draw()
        fig.savefig(paths.FIGURES / f"m2_{name}.png")
        plt.close(fig)
        log(f"saved docs/figures/m2_{name}.png")
