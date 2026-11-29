"""Clinical Editorial Light design system and reusable HTML/CSS components."""
from __future__ import annotations

import html
import streamlit as st

PALETTE = {
    "canvas": "#F8FAFC",
    "surface": "#FFFFFF",
    "border": "#E2E8F0",
    "border_strong": "#CBD5E1",
    "text": "#0F172A",
    "muted": "#475569",
    "subtle": "#64748B",
    "teal": "#0F766E",
    "teal_bg": "#F0FDFA",
    "teal_border": "#99F6E4",
    "coral": "#E11D48",
    "coral_bg": "#FFF1F2",
    "coral_border": "#FECDD3",
    "amber": "#D97706",
    "amber_bg": "#FFFBEB",
    "amber_border": "#FDE68A",
    "indigo": "#4F46E5",
    "blue": "#2563EB",
    "slate_bar": "#64748B",
}

TONE_STYLES = {
    "neutral": (PALETTE["surface"], PALETTE["border"], PALETTE["text"]),
    "teal": (PALETTE["teal_bg"], PALETTE["teal_border"], PALETTE["teal"]),
    "coral": (PALETTE["coral_bg"], PALETTE["coral_border"], PALETTE["coral"]),
    "amber": (PALETTE["amber_bg"], PALETTE["amber_border"], PALETTE["amber"]),
}


def inject_styles() -> None:
    """Apply restrained, airy Clinical Editorial Light styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: #0F172A;
            font-variant-numeric: tabular-nums;
        }
        code, pre, .aegis-mono {
            font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
        }

        /* Hide stock sidebar & header clutter for a calm canvas */
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        [data-testid="stHeader"],
        #MainMenu,
        footer {
            display: none !important;
        }

        .block-container {
            max-width: 1180px;
            padding-top: 2rem;
            padding-bottom: 3.5rem;
        }

        /* Hero header */
        .aegis-eyebrow {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #0F766E;
            margin-bottom: 0.25rem;
        }
        .aegis-title {
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: #0F172A;
            line-height: 1.15;
            margin: 0;
        }
        .aegis-subtitle {
            font-size: 0.98rem;
            color: #475569;
            margin-top: 0.35rem;
            line-height: 1.5;
            max-width: 720px;
        }
        .aegis-badge {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            color: #0F766E;
            background: #F0FDFA;
            border: 1px solid #99F6E4;
            border-radius: 999px;
            padding: 0.16rem 0.65rem;
            vertical-align: middle;
            margin-left: 0.5rem;
        }

        /* Section intro */
        .aegis-sec-intro {
            margin: 0.5rem 0 1.25rem 0;
        }
        .aegis-sec-title {
            font-size: 1.35rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #0F172A;
            margin: 0 0 0.25rem 0;
        }
        .aegis-sec-sub {
            font-size: 0.94rem;
            color: #475569;
            margin: 0;
            line-height: 1.55;
            max-width: 780px;
        }

        /* KPI cards */
        .aegis-kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
            gap: 0.85rem;
            margin: 0.75rem 0 1.25rem 0;
        }
        .aegis-kpi {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .aegis-kpi-label {
            font-size: 0.78rem;
            font-weight: 500;
            color: #64748B;
            margin-bottom: 0.35rem;
        }
        .aegis-kpi-val {
            font-size: 1.6rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            line-height: 1.15;
            margin-bottom: 0.3rem;
        }
        .aegis-kpi-note {
            font-size: 0.78rem;
            color: #475569;
            line-height: 1.4;
        }

        /* Finding cards */
        .aegis-finding-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 1rem;
            margin: 0.75rem 0 1.35rem 0;
        }
        .aegis-finding {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.2rem 1.25rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .aegis-finding-tag {
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-bottom: 0.45rem;
        }
        .aegis-finding-stat {
            font-size: 1.45rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #0F172A;
            margin-bottom: 0.25rem;
        }
        .aegis-finding-title {
            font-size: 0.98rem;
            font-weight: 600;
            color: #0F172A;
            margin-bottom: 0.4rem;
        }
        .aegis-finding-body {
            font-size: 0.86rem;
            color: #475569;
            line-height: 1.5;
        }

        /* 3-Layer defense strip */
        .aegis-layer-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 0.9rem;
            margin: 0.75rem 0 1.25rem 0;
        }
        .aegis-layer {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #0F766E;
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
        }
        .aegis-layer-title {
            font-size: 0.9rem;
            font-weight: 600;
            color: #0F172A;
            margin-bottom: 0.25rem;
        }
        .aegis-layer-body {
            font-size: 0.83rem;
            color: #475569;
            line-height: 1.45;
        }

        /* Verdict & editorial callout */
        .aegis-callout {
            border-radius: 10px;
            padding: 0.95rem 1.15rem;
            margin: 0.75rem 0 1rem 0;
            border: 1px solid #E2E8F0;
            border-left-width: 4px;
        }
        .aegis-callout-title {
            font-size: 0.92rem;
            font-weight: 600;
            margin-bottom: 0.2rem;
        }
        .aegis-callout-body {
            font-size: 0.86rem;
            color: #334155;
            line-height: 1.5;
        }

        /* Glossary card */
        .aegis-glossary {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.75rem;
        }
        .aegis-glossary-head {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.5rem;
            margin-bottom: 0.3rem;
        }
        .aegis-glossary-term {
            font-size: 0.95rem;
            font-weight: 600;
            color: #0F172A;
        }
        .aegis-glossary-cat {
            font-size: 0.7rem;
            font-weight: 600;
            color: #0F766E;
            background: #F0FDFA;
            border: 1px solid #99F6E4;
            padding: 0.1rem 0.5rem;
            border-radius: 999px;
        }
        .aegis-glossary-plain {
            font-size: 0.86rem;
            color: #334155;
            line-height: 1.48;
        }
        .aegis-glossary-tech {
            font-size: 0.79rem;
            color: #64748B;
            margin-top: 0.35rem;
            padding-top: 0.35rem;
            border-top: 1px dashed #E2E8F0;
            line-height: 1.42;
        }

        /* Status pill */
        .aegis-pill-ok {
            display: inline-block;
            font-size: 0.76rem;
            color: #0F766E;
            background: #F0FDFA;
            border: 1px solid #99F6E4;
            border-radius: 8px;
            padding: 0.22rem 0.6rem;
            margin: 0.15rem 0.25rem 0.15rem 0;
        }
        .aegis-pill-miss {
            display: inline-block;
            font-size: 0.76rem;
            color: #64748B;
            background: #F1F5F9;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.22rem 0.6rem;
            margin: 0.15rem 0.25rem 0.15rem 0;
        }

        /* Footer */
        .aegis-footer {
            margin-top: 2.5rem;
            padding-top: 1rem;
            border-top: 1px solid #E2E8F0;
            font-size: 0.8rem;
            color: #64748B;
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
        }

        /* Polish native Streamlit containers */
        div[data-testid="stExpander"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            border-radius: 12px;
            border-color: #E2E8F0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_section_intro(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="aegis-sec-intro">
            <div class="aegis-eyebrow">{html.escape(eyebrow)}</div>
            <h2 class="aegis-sec-title">{html.escape(title)}</h2>
            <p class="aegis-sec-sub">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(items: list[dict]) -> None:
    cards = []
    for item in items:
        tone = item.get("tone", "neutral")
        bg, border, accent = TONE_STYLES.get(tone, TONE_STYLES["neutral"])
        val_color = accent if tone != "neutral" else PALETTE["text"]
        note = item.get("note", "")
        cards.append(
            f'<div class="aegis-kpi" style="background:{bg};border-color:{border};">'
            f'<div class="aegis-kpi-label">{html.escape(str(item["label"]))}</div>'
            f'<div class="aegis-kpi-val" style="color:{val_color};">{html.escape(str(item["value"]))}</div>'
            f'<div class="aegis-kpi-note">{html.escape(str(note))}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="aegis-kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_finding_cards(cards: list[dict]) -> None:
    html_cards = []
    for card in cards:
        tone = card.get("tone", "teal")
        _, _, accent = TONE_STYLES.get(tone, TONE_STYLES["teal"])
        html_cards.append(
            f'<div class="aegis-finding">'
            f'<div class="aegis-finding-tag" style="color:{accent};">{html.escape(str(card["tag"]))}</div>'
            f'<div class="aegis-finding-stat">{html.escape(str(card["stat"]))}</div>'
            f'<div class="aegis-finding-title">{html.escape(str(card["title"]))}</div>'
            f'<div class="aegis-finding-body">{html.escape(str(card["body"]))}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="aegis-finding-grid">{"".join(html_cards)}</div>', unsafe_allow_html=True)


def render_callout(title: str, body: str, tone: str = "teal") -> None:
    bg, border, accent = TONE_STYLES.get(tone, TONE_STYLES["teal"])
    if tone == "neutral":
        bg = "#F8FAFC"
        accent = PALETTE["text"]
        border = PALETTE["border_strong"]
    st.markdown(
        f"""
        <div class="aegis-callout" style="background:{bg};border-color:{border};border-left-color:{accent};">
            <div class="aegis-callout-title" style="color:{accent};">{html.escape(title)}</div>
            <div class="aegis-callout-body">{html.escape(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
