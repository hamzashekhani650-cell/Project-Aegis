"""Minimalist Altair 6 chart builders following the Clinical Editorial Light palette."""
from __future__ import annotations

import altair as alt
import pandas as pd

from .theme import PALETTE

SERIES_PALETTE = [
    PALETTE["coral"],
    PALETTE["teal"],
    PALETTE["indigo"],
    PALETTE["amber"],
    PALETTE["blue"],
    PALETTE["slate_bar"],
]


def apply_editorial_style(chart: alt.TopLevelMixin, height: int = 320, legend_cols: int = 3, y_grid: bool = True) -> alt.TopLevelMixin:
    """Apply clean gridlines, typography, and frameless view styling to a top-level chart."""
    return (
        chart.properties(height=height, padding={"top": 14, "left": 8, "right": 12, "bottom": 6})
        .configure(background="transparent", font="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif")
        .configure_view(strokeWidth=0, fill="transparent")
        .configure_axis(
            grid=y_grid,
            gridColor="#E2E8F0",
            gridDash=[3, 3],
            domainColor="#CBD5E1",
            tickColor="#CBD5E1",
            labelColor=PALETTE["muted"],
            titleColor=PALETTE["text"],
            labelFontSize=11,
            titleFontSize=12,
            titleFontWeight=600,
            titlePadding=8,
        )
        .configure_axisX(grid=False)
        .configure_legend(
            orient="bottom",
            direction="horizontal",
            columns=legend_cols,
            labelColor=PALETTE["muted"],
            titleColor=PALETTE["text"],
            labelFontSize=11,
            labelLimit=340,
            symbolType="circle",
            padding=8,
        )
    )


def line_comparison_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    color: str,
    x_title: str,
    y_title: str,
    tooltip: list | None = None,
    y_format: str = ".1f",
    height: int = 330,
    legend_cols: int = 3,
) -> alt.TopLevelMixin:
    base = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.4, point=alt.OverlayMarkDef(size=55, filled=True, stroke="#FFFFFF", strokeWidth=1.2))
        .encode(
            x=alt.X(x, title=x_title),
            y=alt.Y(y, title=y_title, axis=alt.Axis(format=y_format)),
            color=alt.Color(color, title=None, scale=alt.Scale(range=SERIES_PALETTE)),
            tooltip=tooltip or [color, x, y],
        )
    )
    return apply_editorial_style(base, height=height, legend_cols=legend_cols)


def damage_vs_detection_chart(df: pd.DataFrame, height: int = 350) -> alt.TopLevelMixin:
    """Trade-off curve with a subtle shaded 'stealth danger zone' in the upper-left corner."""
    zone = pd.DataFrame([{"x0": 0, "x1": 22, "y0": 15, "y1": 48}])
    zone_rect = (
        alt.Chart(zone)
        .mark_rect(color=PALETTE["coral_bg"], opacity=0.85, cornerRadius=6)
        .encode(x="x0:Q", x2="x1:Q", y="y0:Q", y2="y1:Q")
    )
    zone_label = (
        alt.Chart(pd.DataFrame([{"x": 1.6, "y": 44, "txt": "Stealth zone (high harm, low catch)"}]))
        .mark_text(align="left", color=PALETTE["coral"], fontSize=11, fontWeight=600)
        .encode(x="x:Q", y="y:Q", text="txt:N")
    )
    lines = (
        alt.Chart(df.sort_values("level"))
        .mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=65, filled=True, stroke="#FFFFFF", strokeWidth=1.4))
        .encode(
            x=alt.X("Rows flagged by checks (%):Q", title="Tampered rows flagged by sanity checks (%)", scale=alt.Scale(domain=[0, 102])),
            y=alt.Y("Alerts lost (%):Q", title="True sepsis alerts lost (%)", scale=alt.Scale(domain=[0, 48])),
            color=alt.Color("Attacker:N", title=None, scale=alt.Scale(range=[PALETTE["slate_bar"], PALETTE["amber"], PALETTE["coral"]])),
            order="level:Q",
            tooltip=["Attacker:N", alt.Tooltip("Budget (%):Q", format=".0f"), alt.Tooltip("Alerts lost (%):Q", format=".1f"), alt.Tooltip("Rows flagged by checks (%):Q", format=".1f")],
        )
    )
    return apply_editorial_style(zone_rect + zone_label + lines, height=height, legend_cols=3)


def horizontal_bar_chart(
    df: pd.DataFrame,
    label_col: str,
    value_col: str,
    x_title: str,
    bar_color: str = PALETTE["teal"],
    height: int = 270,
) -> alt.TopLevelMixin:
    bars = (
        alt.Chart(df)
        .mark_bar(color=bar_color, cornerRadiusEnd=5, height=22)
        .encode(
            y=alt.Y(f"{label_col}:N", sort="-x", title=None),
            x=alt.X(f"{value_col}:Q", title=x_title, scale=alt.Scale(domain=[0, 105])),
            tooltip=[f"{label_col}:N", alt.Tooltip(f"{value_col}:Q", format=".1f")],
        )
    )
    labels = (
        alt.Chart(df)
        .mark_text(align="left", dx=6, fontSize=11, fontWeight=600, color=PALETTE["text"])
        .encode(
            y=alt.Y(f"{label_col}:N", sort="-x"),
            x=alt.X(f"{value_col}:Q"),
            text=alt.Text(f"{value_col}:Q", format=".1f"),
        )
    )
    return apply_editorial_style(bars + labels, height=height)


def grouped_provenance_chart(df: pd.DataFrame, height: int = 340) -> alt.TopLevelMixin:
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Scenario:N", title=None, sort=None, axis=alt.Axis(labelAngle=-12, labelLimit=180)),
            y=alt.Y("Detection (%):Q", title="Tampered / faulty rows caught (%)", scale=alt.Scale(domain=[0, 108])),
            color=alt.Color(
                "Detector:N",
                title=None,
                scale=alt.Scale(
                    domain=["Statistical checks only", "Signed records only", "Combined defense"],
                    range=[PALETTE["amber"], PALETTE["indigo"], PALETTE["teal"]],
                ),
            ),
            xOffset="Detector:N",
            tooltip=["Scenario:N", "Detector:N", alt.Tooltip("Detection (%):Q", format=".1f")],
        )
    )
    return apply_editorial_style(bars, height=height, legend_cols=3)


def hospital_transfer_chart(df: pd.DataFrame, y_col: str, y_title: str, height: int = 290) -> alt.TopLevelMixin:
    base = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=60, filled=True, stroke="#FFFFFF", strokeWidth=1.2))
        .encode(
            x=alt.X("Budget (%):Q", title="Attack size (% of value)"),
            y=alt.Y(f"{y_col}:Q", title=y_title),
            color=alt.Color("Hospital:N", title=None, scale=alt.Scale(range=[PALETTE["teal"], PALETTE["blue"]])),
            tooltip=["Hospital:N", alt.Tooltip("Budget (%):Q", format=".0f"), alt.Tooltip(f"{y_col}:Q", format=".1f")],
        )
    )
    return apply_editorial_style(base, height=height, legend_cols=2)


def demo_vital_chart(
    true_df: pd.DataFrame,
    disp_df: pd.DataFrame,
    vital: str,
    start_hour: int,
    tampered: bool,
    height: int = 285,
) -> alt.TopLevelMixin:
    long_df = pd.DataFrame(
        {
            "Hour": list(true_df.index) + list(disp_df.index),
            "Value": list(true_df[vital]) + list(disp_df[vital]),
            "Series": ["True patient reading"] * len(true_df) + ["Displayed to clinician"] * len(disp_df),
        }
    )
    disp_color = PALETTE["coral"] if tampered else PALETTE["teal"]
    lines = (
        alt.Chart(long_df)
        .mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=45, filled=True))
        .encode(
            x=alt.X("Hour:Q", title="Hour in ICU (0–23)", scale=alt.Scale(domain=[0, 23])),
            y=alt.Y("Value:Q", title=vital, scale=alt.Scale(zero=False, padding=14)),
            color=alt.Color(
                "Series:N",
                title=None,
                scale=alt.Scale(domain=["True patient reading", "Displayed to clinician"], range=[PALETTE["subtle"], disp_color]),
            ),
            strokeDash=alt.StrokeDash(
                "Series:N",
                title=None,
                scale=alt.Scale(domain=["True patient reading", "Displayed to clinician"], range=[[5, 4], [1, 0]]),
            ),
            tooltip=["Series:N", "Hour:Q", alt.Tooltip("Value:Q", format=".1f")],
        )
    )
    if tampered:
        band = (
            alt.Chart(pd.DataFrame([{"x0": start_hour, "x1": 23}]))
            .mark_rect(color=PALETTE["coral_bg"], opacity=0.75)
            .encode(x="x0:Q", x2="x1:Q")
        )
        rule = (
            alt.Chart(pd.DataFrame([{"x": start_hour}]))
            .mark_rule(color=PALETTE["coral"], strokeDash=[4, 4], strokeWidth=1.2)
            .encode(x="x:Q")
        )
        chart = band + rule + lines
    else:
        chart = lines
    return apply_editorial_style(chart, height=height, legend_cols=2)


def demo_risk_chart(
    risk_true: pd.Series,
    risk_disp: pd.Series,
    start_hour: int,
    tampered: bool,
    height: int = 285,
) -> alt.TopLevelMixin:
    long_df = pd.DataFrame(
        {
            "Hour": list(risk_true.index) + list(risk_disp.index),
            "Score": list(risk_true.values) + list(risk_disp.values),
            "Series": ["Score on true vitals"] * len(risk_true) + ["Score on displayed vitals"] * len(risk_disp),
        }
    )
    disp_color = PALETTE["coral"] if tampered else PALETTE["teal"]
    thr_band = (
        alt.Chart(pd.DataFrame([{"y0": 4, "y1": 9.2}]))
        .mark_rect(color=PALETTE["amber_bg"], opacity=0.55)
        .encode(y="y0:Q", y2="y1:Q")
    )
    thr_line = (
        alt.Chart(pd.DataFrame([{"y": 4}]))
        .mark_rule(color=PALETTE["coral"], strokeDash=[5, 4], strokeWidth=1.4)
        .encode(y="y:Q")
    )
    thr_txt = (
        alt.Chart(pd.DataFrame([{"x": 0.4, "y": 4.3, "t": "Alert fires at score ≥ 4"}]))
        .mark_text(align="left", fontSize=10.5, fontWeight=600, color=PALETTE["coral"])
        .encode(x="x:Q", y="y:Q", text="t:N")
    )
    lines = (
        alt.Chart(long_df)
        .mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=45, filled=True))
        .encode(
            x=alt.X("Hour:Q", title="Hour in ICU (0–23)", scale=alt.Scale(domain=[0, 23])),
            y=alt.Y("Score:Q", title="Warning score (0–9)", scale=alt.Scale(domain=[0, 9.5])),
            color=alt.Color(
                "Series:N",
                title=None,
                scale=alt.Scale(domain=["Score on true vitals", "Score on displayed vitals"], range=[PALETTE["subtle"], disp_color]),
            ),
            strokeDash=alt.StrokeDash(
                "Series:N",
                title=None,
                scale=alt.Scale(domain=["Score on true vitals", "Score on displayed vitals"], range=[[5, 4], [1, 0]]),
            ),
            tooltip=["Series:N", "Hour:Q", "Score:Q"],
        )
    )
    layers = thr_band + thr_line + thr_txt + lines
    if tampered:
        start_rule = (
            alt.Chart(pd.DataFrame([{"x": start_hour}]))
            .mark_rule(color="#94A3B8", strokeDash=[3, 3], strokeWidth=1)
            .encode(x="x:Q")
        )
        layers = start_rule + layers
    return apply_editorial_style(layers, height=height, legend_cols=2)


def demo_checks_heatmap(flags_df: pd.DataFrame, tamper_hours: list[int], height: int = 225) -> alt.TopLevelMixin:
    """Crisp 24h x 6-check matrix replacing the stock emoji table."""
    rename = {
        "range": "Human limits (Range)",
        "velocity": "Speed of change",
        "consistency": "Vitals agree (Consistency)",
        "flatline": "Stuck sensor (Flatline)",
        "bp_order": "BP order",
    }
    rows = []
    tamper_set = set(tamper_hours)
    for hour in flags_df.index:
        for col, label in rename.items():
            fired = bool(flags_df.loc[hour, col])
            rows.append({"Hour": int(hour), "Check": label, "Status": "Check flagged" if fired else "Normal"})
        rows.append({
            "Hour": int(hour),
            "Check": "Digital signature",
            "Status": "Signature broken" if int(hour) in tamper_set else "Normal",
        })
    order = list(rename.values()) + ["Digital signature"]
    hdf = pd.DataFrame(rows)
    chart = (
        alt.Chart(hdf)
        .mark_rect(cornerRadius=4, stroke="#FFFFFF", strokeWidth=2)
        .encode(
            x=alt.X("Hour:O", title="Hour in ICU", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Check:N", title=None, sort=order),
            color=alt.Color(
                "Status:N",
                title=None,
                scale=alt.Scale(
                    domain=["Normal", "Check flagged", "Signature broken"],
                    range=["#F1F5F9", PALETTE["amber"], PALETTE["coral"]],
                ),
            ),
            tooltip=["Hour:O", "Check:N", "Status:N"],
        )
    )
    return apply_editorial_style(chart, height=height, legend_cols=3, y_grid=False)
