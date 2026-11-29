"""Project Aegis | Attack Lab — Minimalist Clinical Editorial Dashboard."""
from __future__ import annotations

from pathlib import Path
import streamlit as st

from ui.data import load_all_results
from ui.sections import (
    render_attacks_vs_mistakes,
    render_guide_and_data,
    render_interactive_lab,
    render_outsider_threat,
    render_overview,
    render_signed_records,
)
from ui.theme import inject_styles

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

SECTIONS = [
    "Overview",
    "Interactive Lab",
    "Attacks vs. Mistakes",
    "Outsider Threat",
    "Signed Records",
    "Guide & Data",
]

st.set_page_config(
    page_title="Project Aegis · Attack Lab",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_styles()
data = load_all_results(str(RESULTS))

# Top Hero + Reader Mode Toggle
if "reader_mode" not in st.session_state:
    st.session_state["reader_mode"] = "Plain English"
if "active_section" not in st.session_state:
    st.session_state["active_section"] = "Overview"

hero_col, mode_col = st.columns([3.2, 1.3], vertical_alignment="center")
with hero_col:
    st.markdown(
        """
        <div class="aegis-eyebrow">Project Aegis · Attack Lab</div>
        <h1 class="aegis-title">Hospital AI Data Integrity<span class="aegis-badge">Research Prototype</span></h1>
        <p class="aegis-subtitle">
            Testing how sepsis early-warning AI reacts when bedside vitals are altered—and how sanity checks and signed records respond.
        </p>
        """,
        unsafe_allow_html=True,
    )
with mode_col:
    st.caption("Reading view")
    mode_choice = st.segmented_control(
        "Reading view",
        ["Plain English", "Technical"],
        default=st.session_state["reader_mode"],
        label_visibility="collapsed",
        key="reader_mode_ctrl",
    )
    if mode_choice:
        st.session_state["reader_mode"] = mode_choice

tech_mode = st.session_state["reader_mode"] == "Technical"

# Clean horizontal top navigation
nav_choice = st.segmented_control(
    "Section",
    SECTIONS,
    default=st.session_state["active_section"],
    label_visibility="collapsed",
    key="nav_section_ctrl",
)
if nav_choice:
    st.session_state["active_section"] = nav_choice

active = st.session_state["active_section"]
st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

if active == "Overview":
    render_overview(data, tech_mode)
elif active == "Interactive Lab":
    render_interactive_lab(tech_mode)
elif active == "Attacks vs. Mistakes":
    render_attacks_vs_mistakes(data, tech_mode)
elif active == "Outsider Threat":
    render_outsider_threat(data, tech_mode)
elif active == "Signed Records":
    render_signed_records(data, tech_mode)
else:
    render_guide_and_data(data, tech_mode)

st.markdown(
    """
    <div class="aegis-footer">
        <span>Project Aegis · Aggregate evidence from PhysioNet/CinC 2019 (zero patient records stored)</span>
        <span>Research prototype only · Not a medical device</span>
    </div>
    """,
    unsafe_allow_html=True,
)
