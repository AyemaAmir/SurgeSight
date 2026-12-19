"""Plotly charts in the SurgeSight (prototype) style."""

import plotly.graph_objects as go

from .ui import INK, LINE, MUTED, NAVY, ORANGE, PRESSURE, TEAL

BAND = "rgba(249, 154, 91, 0.35)"
GREY = "#94A3B8"
CONFIG = {"displayModeBar": False}


def _style(fig, height=280, y_title=None, percent=False):
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="IBM Plex Sans, sans-serif", size=12, color=MUTED), showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(color=INK)),
        hovermode="x unified")
    fig.update_xaxes(showgrid=False, linecolor=LINE, ticks="outside", tickcolor=LINE)
    fig.update_yaxes(gridcolor=LINE, zeroline=False, title=y_title, tickformat=".0%" if percent else ",")
    return fig


def history_and_forecast(past_x, past_y, fc_x, fc_y, low, high, percent=False, pressure_line=False,
                         y_title=None, height=280, past_name="real", fc_name="forecast"):
    """Solid line for the past, dashed line for the forecast, shaded 80% range, optional 85% line."""
    fig = go.Figure()
    if len(fc_x):
        fig.add_trace(go.Scatter(x=list(fc_x) + list(fc_x)[::-1], y=list(high) + list(low)[::-1], fill="toself",
                                 fillcolor=BAND, line=dict(width=0), mode="lines", hoverinfo="skip", name="80% range"))
    fig.add_trace(go.Scatter(x=past_x, y=past_y, mode="lines+markers", name=past_name,
                             line=dict(color=NAVY, width=2.5), marker=dict(size=4)))
    if len(fc_x):
        fig.add_trace(go.Scatter(x=fc_x, y=fc_y, mode="lines+markers", name=fc_name,
                                 line=dict(color=ORANGE, width=2.5, dash="dash"), marker=dict(size=6)))
    if pressure_line:
        fig.add_hline(y=PRESSURE, line=dict(color="#B23A00", dash="dot", width=1.5),
                      annotation_text="85% = full", annotation_position="top left",
                      annotation_font=dict(color="#B23A00", size=11))
    return _style(fig, height, y_title, percent)


def two_lines(x, real, forecast, height=260, y_title=None):
    """Forecast made a week before vs what really happened."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=real, name="real", line=dict(color=NAVY, width=2.5)))
    fig.add_trace(go.Scatter(x=x, y=forecast, name="forecast made a week before",
                             line=dict(color=ORANGE, width=2.5, dash="dash")))
    return _style(fig, height, y_title)


def grouped_bars(categories, series, height=290, y_title=None, error=None, text_fmt="{:.0f}%"):
    """series: {name: (values, colour)}.  error: {name: (low_values, high_values)} draws 95% range whiskers."""
    fig = go.Figure()
    for name, (values, colour) in series.items():
        err = None
        if error and name in error:
            low, high = error[name]
            err = dict(type="data", symmetric=False, array=[h - v for h, v in zip(high, values)],
                       arrayminus=[v - l for l, v in zip(low, values)], color="#475569", thickness=1.2)
        fig.add_trace(go.Bar(name=name, x=list(categories), y=list(values), marker_color=colour, error_y=err,
                             text=[text_fmt.format(v) for v in values], textposition="outside",
                             cliponaxis=False))
    fig = _style(fig, height, y_title)
    fig.update_layout(barmode="group", hovermode=False, margin=dict(l=8, r=8, t=28, b=8))
    return fig


def hbars(labels, values, height=240, color=TEAL, text_fmt="{:,.1f}", x_title=None, colors=None):
    """Horizontal bars, first label on top."""
    fig = go.Figure(go.Bar(x=list(values), y=list(labels), orientation="h", marker_color=colors or color,
                           text=[text_fmt.format(v) for v in values], textposition="outside", cliponaxis=False))
    fig = _style(fig, height, None)
    fig.update_layout(showlegend=False, hovermode=False, margin=dict(l=8, r=40, t=8, b=8))
    fig.update_xaxes(showgrid=True, gridcolor=LINE, title=x_title, tickformat=",")
    fig.update_yaxes(autorange="reversed", gridcolor="white")
    return fig


def hospital_map(df, color_col, hover_name, height=420):
    """Every hospital as a dot on a map of the US, coloured by its chance of pressure."""
    fig = go.Figure(go.Scattergeo(
        lon=df["longitude"], lat=df["latitude"], text=df[hover_name], mode="markers",
        marker=dict(size=6, color=df[color_col], cmin=0, cmax=1, opacity=0.85, line=dict(width=0),
                    colorscale=[[0, "#FFF1E6"], [0.25, "#FDD0A8"], [0.5, "#F99A5B"], [0.75, "#D9480F"], [1, "#7A2600"]],
                    colorbar=dict(title="chance", tickformat=".0%", thickness=12, len=0.7)),
        hovertemplate="%{text}<br>chance ≥ 85%: %{marker.color:.0%}<extra></extra>"))
    fig.update_geos(scope="usa", showland=True, landcolor="#F1F5F9", subunitcolor="#CBD5E1", countrycolor="#CBD5E1",
                    lakecolor="white", bgcolor="white")
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="white",
                      font=dict(family="IBM Plex Sans, sans-serif"))
    return fig
