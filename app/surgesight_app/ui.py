"""Look and feel of the prototype: colours, cards, banners, flow boxes, tile map, gauge."""

import html
import math

import streamlit as st

NAVY, NAVY_2, TEAL, TEAL_LIGHT = "#0B1F3A", "#13305A", "#0E6E78", "#E6F4F5"
ORANGE, ORANGE_DARK, ORANGE_LIGHT = "#D9480F", "#B23A00", "#FFF1E6"
INK, MUTED, LINE, GROUND = "#0F172A", "#475569", "#E3E8EF", "#F4F6F9"
PRESSURE = 0.85

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');
:root{--navy:#0B1F3A;--navy2:#13305A;--teal:#0E6E78;--tealL:#E6F4F5;--or:#D9480F;--orD:#B23A00;--orL:#FFF1E6;
      --ink:#0F172A;--mut:#475569;--line:#E3E8EF;--bg:#F4F6F9}
html, body, [class*="css"], .stMarkdown, .stText, button, input, select, textarea
  { font-family: 'IBM Plex Sans', system-ui, sans-serif; }
[data-testid="stAppViewContainer"] { background: var(--bg); }
[data-testid="stHeader"] { background: var(--navy); }
[data-testid="stHeader"] a, [data-testid="stHeader"] span, [data-testid="stHeader"] button { color: #C9D4E3; }
[data-testid="stHeader"] a[aria-current="page"], [data-testid="stHeader"] a[aria-current="page"] span
  { color: #FFFFFF; font-weight: 600; }
.block-container { padding-top: 6rem !important; padding-bottom: 3rem; max-width: 1200px; }
[data-testid="stSegmentedControl"] { margin-bottom: 0.8rem; }
[data-testid="stVerticalBlockBorderWrapper"] { background: #FFFFFF; border-radius: 12px; border-color: var(--line); }
h1, h2, h3, h4 { color: var(--ink); letter-spacing: -0.01em; }
.ss-eyebrow { font-size: 12px; font-weight: 600; color: var(--teal); text-transform: uppercase; letter-spacing: .07em; }
.ss-title { font-size: 30px; line-height: 1.25; font-weight: 700; color: var(--ink); margin: 2px 0 4px; letter-spacing: -.02em; }
.ss-sub { font-size: 15px; color: var(--mut); }
.ss-small { font-size: 13px; color: var(--mut); }
.ss-mono { font-family: 'IBM Plex Mono', monospace; }
.ss-kpi { background: #fff; border: 1px solid var(--line); border-radius: 12px; padding: 16px 18px; min-height: 130px; box-sizing: border-box; }
.ss-kpi.hl { background: var(--tealL); border-color: #9BD3D8; }
.ss-kpi .label { font-size: 13px; color: var(--mut); }
.ss-kpi .value { font-family: 'IBM Plex Mono', monospace; font-size: 28px; font-weight: 600; color: var(--ink); margin-top: 4px; }
.ss-kpi .note { font-size: 13px; color: var(--mut); margin-top: 2px; }
.ss-tag { display: inline-block; font-size: 12px; font-weight: 600; padding: 3px 10px; border-radius: 99px; background: var(--tealL); color: #0A4F57; margin: 0 6px 6px 0; }
.ss-tag.w { background: var(--orL); color: var(--orD); }
.ss-banner { background: var(--orL); border: 1px solid #F99A5B; border-radius: 12px; padding: 14px 18px; color: #8A2E00; font-size: 15px; }
.ss-banner b { font-size: 17px; }
.ss-banner.ok { background: var(--tealL); border-color: #9BD3D8; color: #0A4F57; }
.ss-flow { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin: 10px 0; }
.ss-flow span { border: 1px solid var(--line); border-radius: 7px; padding: 7px 11px; font-size: 13px; background: #fff; }
.ss-flow span.o { background: var(--tealL); border-color: #9BD3D8; color: #0A4F57; font-weight: 600; }
.ss-flow em { font-style: normal; color: var(--mut); }
.ss-tool { background: #fff; border: 1px solid var(--line); border-radius: 12px; padding: 14px 16px; height: 100%; box-sizing: border-box; }
.ss-tool .k { display: inline-block; font-size: 11px; font-weight: 700; letter-spacing: .06em; color: #0A4F57; background: var(--tealL); border-radius: 99px; padding: 2px 10px; margin-bottom: 6px; }
.ss-tool b { display: block; color: #0A4F57; }
.ss-tool p { margin: 4px 0 0; font-size: 14px; color: #334155; line-height: 21px; }
.ss-tool .proof { margin-top: 8px; padding-top: 8px; border-top: 1px solid var(--line); font-family: 'IBM Plex Mono', monospace; font-size: 13px; font-weight: 600; color: var(--teal); }
.ss-hand { background: var(--navy); color: #fff; border-radius: 12px; padding: 14px 18px; }
.ss-hand b { color: #5ED3DC; }
.ss-plain { background: #fff; border: 1px solid var(--line); border-radius: 12px; padding: 14px 18px; font-size: 16px; }
.ss-plain b.lead { display: block; font-size: 11px; letter-spacing: .08em; color: var(--mut); margin-bottom: 3px; }
.ss-rq { background: #fff; border: 1px solid var(--line); border-radius: 12px; padding: 14px 18px; }
.ss-rq .q { font-size: 12px; font-weight: 700; color: var(--teal); letter-spacing: .05em; }
.ss-rq .a { font-size: 18px; font-weight: 700; color: var(--ink); margin: 4px 0 4px; line-height: 26px; }
.ss-rq .how { font-size: 14px; color: #334155; line-height: 21px; }
.ss-tiles { display: grid; grid-template-columns: repeat(12, minmax(0, 1fr)); gap: 3px; max-width: 560px; }
.ss-tiles div { aspect-ratio: 1; display: flex; align-items: center; justify-content: center; border-radius: 5px; font-size: 10px; font-weight: 600; }
.ss-legend { display: flex; align-items: center; gap: 4px; margin-top: 10px; font-size: 12px; color: var(--mut); }
.ss-legend span.box { width: 24px; height: 9px; border-radius: 2px; display: inline-block; }
.ss-foot { text-align: center; font-size: 12px; color: var(--mut); padding: 18px 0 4px; }
</style>
"""

# Five-step orange scale (light to dark) with readable text on each
SCALE = [("#FFF1E6", INK), ("#FDD0A8", INK), ("#F99A5B", INK), ("#D9480F", "#FFFFFF"), ("#7A2600", "#FFFFFF")]

# Tile-grid map of the US: state -> (row, column)
TILES = {"AK": (0, 0), "ME": (0, 11), "WI": (1, 6), "VT": (1, 10), "NH": (1, 11),
         "WA": (2, 1), "ID": (2, 2), "MT": (2, 3), "ND": (2, 4), "MN": (2, 5), "IL": (2, 6), "MI": (2, 7), "NY": (2, 9), "MA": (2, 10),
         "OR": (3, 1), "NV": (3, 2), "WY": (3, 3), "SD": (3, 4), "IA": (3, 5), "IN": (3, 6), "OH": (3, 7), "PA": (3, 8), "NJ": (3, 9), "CT": (3, 10), "RI": (3, 11),
         "CA": (4, 1), "UT": (4, 2), "CO": (4, 3), "NE": (4, 4), "MO": (4, 5), "KY": (4, 6), "WV": (4, 7), "VA": (4, 8), "MD": (4, 9), "DE": (4, 10),
         "AZ": (5, 2), "NM": (5, 3), "KS": (5, 4), "AR": (5, 5), "TN": (5, 6), "NC": (5, 7), "SC": (5, 8), "DC": (5, 9),
         "OK": (6, 4), "LA": (6, 5), "MS": (6, 6), "AL": (6, 7), "GA": (6, 8), "HI": (7, 0), "TX": (7, 4), "FL": (7, 9),
         "PR": (7, 11)}

STATE_NAMES = {"AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
               "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia",
               "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
               "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts",
               "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
               "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico",
               "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
               "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
               "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
               "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming", "PR": "Puerto Rico", "GU": "Guam",
               "VI": "U.S. Virgin Islands", "AS": "American Samoa", "MP": "Northern Mariana Islands"}


def setup():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(text):
    return html.escape(str(text))


def pct(x, digits=0):
    return "–" if x is None or x != x else f"{100 * x:.{digits}f}%"


def num(x):
    return "–" if x is None or x != x else f"{x:,.0f}"


def header(eyebrow, title, subtitle=None):
    sub = f'<div class="ss-sub">{subtitle}</div>' if subtitle else ""
    eye = f'<div class="ss-eyebrow">{esc(eyebrow)}</div>' if eyebrow else ""
    st.markdown(f'{eye}<div class="ss-title">{esc(title)}</div>{sub}', unsafe_allow_html=True)


def kpi(label, value, note="", highlight=False, value_color=None):
    color = f' style="color: {value_color}"' if value_color else ""
    st.markdown(f'<div class="ss-kpi{" hl" if highlight else ""}"><div class="label">{esc(label)}</div>'
                f'<div class="value"{color}>{esc(value)}</div><div class="note">{note}</div></div>',
                unsafe_allow_html=True)


def tags(items, warn=False):
    st.markdown("".join(f'<span class="ss-tag{" w" if warn else ""}">{esc(i)}</span>' for i in items if i),
                unsafe_allow_html=True)


def banner(title, text="", ok=False):
    st.markdown(f'<div class="ss-banner{" ok" if ok else ""}"><b>{esc(title)}</b>'
                f'{" · " + text if text else ""}</div>', unsafe_allow_html=True)


def flow(items):
    """A row of boxes joined by arrows; the last box is highlighted."""
    parts = []
    for i, item in enumerate(items):
        if i:
            parts.append("<em>→</em>")
        parts.append(f'<span class="{"o" if i == len(items) - 1 else ""}">{item}</span>')
    st.markdown(f'<div class="ss-flow">{"".join(parts)}</div>', unsafe_allow_html=True)


def plain(text):
    st.markdown(f'<div class="ss-plain"><b class="lead">IN PLAIN WORDS</b>{text}</div>', unsafe_allow_html=True)


def tool(tag, name, what, proof=None):
    proof_html = f'<div class="proof">{esc(proof)}</div>' if proof else ""
    st.markdown(f'<div class="ss-tool"><span class="k">{esc(tag)}</span><b>{esc(name)}</b><p>{what}</p>{proof_html}</div>',
                unsafe_allow_html=True)


def tools(items, per_row=3):
    """items: (tag, name, text, proof). Cards in rows of three."""
    for start in range(0, len(items), per_row):
        for col, item in zip(st.columns(per_row), items[start:start + per_row]):
            with col:
                tool(*item)
        st.write("")


def handoff(label, text):
    st.markdown(f'<div class="ss-hand"><b>{esc(label)}</b> {text}</div>', unsafe_allow_html=True)


def rq(question, answer, how):
    st.markdown(f'<div class="ss-rq"><div class="q">{esc(question)}</div><div class="a">{answer}</div>'
                f'<div class="how">{how}</div></div>', unsafe_allow_html=True)


def footer():
    st.markdown('<div class="ss-foot">SurgeSight · forecasts come from the Module 2 serving layer · '
                'a planning aid, not medical advice</div>', unsafe_allow_html=True)


def tile_map(values, caption):
    """values: state -> share (0..1). Draws the US as a grid of tiles, darker = more pressure."""
    cells = []
    for code, (r, c) in TILES.items():
        v = values.get(code)
        if v is None or v != v:
            bg, fg, title = "#F1F5F9", "#64748B", f"{code}: no data"
        else:
            bg, fg = SCALE[min(4, int(v * 100 // 9))]
            title = f"{STATE_NAMES.get(code, code)}: {v:.0%}"
        cells.append(f'<div title="{esc(title)}" style="grid-row: {r + 1}; grid-column: {c + 1}; '
                     f'background: {bg}; color: {fg}">{code}</div>')
    legend = "".join(f'<span class="box" style="background: {bg}"></span>' for bg, _ in SCALE)
    st.markdown(f'<div class="ss-tiles" role="img" aria-label="{esc(caption)}">{"".join(cells)}</div>'
                f'<div class="ss-legend"><span>0%</span>{legend}<span>36%+</span></div>', unsafe_allow_html=True)


def gauge(share):
    """Half-circle gauge of beds full now, with the 85% pressure tick."""
    share = max(0.0, min(1.0, float(share)))
    angle = math.pi * (1 - share)
    x, y = 100 + 80 * math.cos(angle), 100 - 80 * math.sin(angle)
    t = math.pi * (1 - PRESSURE)
    ix, iy, ox, oy = 100 + 70 * math.cos(t), 100 - 70 * math.sin(t), 100 + 92 * math.cos(t), 100 - 92 * math.sin(t)
    color = ORANGE_DARK if share >= PRESSURE else TEAL
    st.markdown(f'''<div style="text-align: center"><svg role="img" aria-label="{share:.0%} of beds full; the pressure line is 85%" viewBox="0 0 200 112" style="width: 200px; height: 112px">
<path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="#E2E8F0" stroke-width="16" stroke-linecap="round"/>
<path d="M20 100 A80 80 0 0 1 {x:.1f} {y:.1f}" fill="none" stroke="{color}" stroke-width="16" stroke-linecap="round"/>
<line x1="{ix:.1f}" y1="{iy:.1f}" x2="{ox:.1f}" y2="{oy:.1f}" stroke="{ORANGE_DARK}" stroke-width="3"/>
<text x="100" y="96" text-anchor="middle" font-family="IBM Plex Mono" font-size="30" font-weight="600" fill="{INK}">{share:.0%}</text>
</svg><div class="ss-small">red tick = 85% (full)</div></div>''', unsafe_allow_html=True)


def missing(table, step):
    st.info(f"`{table}` is not there yet: run Module 2's `{step}` step, then reload the app.")
