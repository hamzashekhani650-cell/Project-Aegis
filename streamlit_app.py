from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

st.set_page_config(page_title="Project Aegis", page_icon="🛡️", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: #f4f7f8;
        color: #172b3a;
    }

    [data-testid="stSidebar"] {
        background: #102b3a;
    }

    [data-testid="stSidebar"] * {
        color: #f4f7f8;
    }

    h1, h2, h3 {
        color: #16394a;
    }

    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #dce6e9;
        border-radius: 10px;
        padding: 16px;
    }

    [data-testid="stAlert"] {
        border-radius: 8px;
    }

    div[data-baseweb="tab-list"] {
        gap: 8px;
    }

    button[data-baseweb="tab"] {
        color: #355568;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_data
def load_result(filename: str) -> pd.DataFrame:
    path = RESULTS / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


st.title("Project Aegis")
st.caption("Can clinical AI trust its inputs?")

st.warning(
    "Research use only. This dashboard presents experimental results; "
    "it is not a medical device and does not provide clinical advice."
)

overview, degradation, detection, provenance = st.tabs(
    ["Overview", "Model impact", "Integrity checks", "Data provenance"]
)

with overview:
    st.subheader("Baseline model results")
    baseline = load_result("baseline_metrics.csv")

    if baseline.empty:
        st.info("No baseline results found. Run the research pipeline first.")
    else:
        row = baseline.iloc[0]
        col1, col2, col3 = st.columns(3)
        col1.metric("Model", str(row.get("model", "—")))
        col2.metric("AUROC", f"{row['AUROC']:.3f}" if pd.notna(row.get("AUROC")) else "—")
        col3.metric("AUPRC", f"{row['AUPRC']:.3f}" if pd.notna(row.get("AUPRC")) else "—")
        st.dataframe(baseline, use_container_width=True)

    st.markdown(
        "The experiments study simulated changes to input data and whether "
        "integrity checks detect them. Results should be read with the "
        "limitations described in the README."
    )

with degradation:
    st.subheader("Impact of simulated input changes")
    data = load_result("degradation.csv")

    if data.empty:
        st.info("No degradation results found.")
    else:
        if "kind" in data.columns:
            kinds = sorted(data["kind"].dropna().astype(str).unique())
            selected = st.multiselect("Experiment type", kinds, default=kinds)
            data = data[data["kind"].astype(str).isin(selected)]

        if {"level", "sens_change"}.issubset(data.columns):
            chart_data = data[["level", "sens_change"]].dropna()
            st.line_chart(chart_data, x="level", y="sens_change")
            st.caption("Sensitivity change by perturbation level. Negative values mean sensitivity decreased.")

        st.dataframe(data, use_container_width=True)

with detection:
    st.subheader("Can integrity checks detect the changes?")
    data = load_result("detection.csv")

    if data.empty:
        st.info("No detection results found.")
    else:
        columns = [
            col for col in [
                "experiment",
                "kind",
                "level",
                "alerts_lost",
                "row_detection_any",
                "patient_detection_any",
            ]
            if col in data.columns
        ]
        display = data[columns].copy()

        for column in ["alerts_lost", "row_detection_any", "patient_detection_any"]:
            if column in display.columns:
                display[column] = (display[column] * 100).round(2)

        st.dataframe(display, use_container_width=True)
        st.caption("Detection values are shown as percentages where available.")

with provenance:
    st.subheader("Provenance experiment results")
    breach = load_result("provenance_breach_eval.csv")
    latency = load_result("provenance_latency.csv")

    if not breach.empty:
        st.markdown("**Simulated breach evaluation**")
        st.dataframe(breach, use_container_width=True)
    else:
        st.info("No provenance breach results found.")

    if not latency.empty:
        st.markdown("**Verification latency**")
        st.dataframe(latency, use_container_width=True)
    else:
        st.info("No provenance latency results found.")

st.divider()
st.caption("Project Aegis · Experimental research dashboard")
