from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

st.set_page_config(
    page_title="Aegis | Input Integrity Research",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_data
def load_result(filename: str) -> pd.DataFrame:
    path = RESULTS / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def metric_value(row: pd.Series, column: str, digits: int = 3) -> str:
    value = row.get(column)
    if pd.isna(value):
        return "—"
    return f"{float(value):.{digits}f}"


def show_table(data: pd.DataFrame) -> None:
    if data.empty:
        st.info("No results are available for this section yet.")
    else:
        st.dataframe(data, use_container_width=True, hide_index=True)


st.markdown(
    """
    <style>
    .stApp {
        background: #f4f7f8;
        color: #173042;
    }

    h1, h2, h3, p, label {
        color: #173042;
    }

    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #d5e1e5;
        border-radius: 10px;
        padding: 16px;
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] *,
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] * {
        color: #173042 !important;
        opacity: 1 !important;
    }

    button[role="tab"],
    button[role="tab"] * {
        color: #355568 !important;
        opacity: 1 !important;
    }

    button[role="tab"][aria-selected="true"],
    button[role="tab"][aria-selected="true"] * {
        color: #116a66 !important;
        font-weight: 700;
    }

    [data-testid="stAlert"] {
        background-color: yellow !important;
        border-left: 4px solid #b7791f;
        border-radius: 8px;
    }

    [data-testid="stAlert"] * {
        color: yellow !important;
        opacity: 1 !important;
    }

    .section-note {
        color: #496273;
        font-size: 0.95rem;
        margin-top: -0.5rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header
st.title("Aegis")
st.caption("Input Integrity Research · Sepsis model robustness and provenance")

st.warning(
    "Research use only. This dashboard presents experimental results. "
    "It is not a medical device and does not provide clinical advice."
)

overview, impact, integrity, provenance, methods = st.tabs(
    ["Overview", "Model impact", "Integrity checks", "Data provenance", "Methods & limits"]
)

with overview:
    st.subheader("Baseline model performance")
    st.markdown(
        '<p class="section-note">Reference metrics from the project’s baseline evaluation.</p>',
        unsafe_allow_html=True,
    )

    baseline = load_result("baseline_metrics.csv")

    if baseline.empty:
        st.info("No baseline results found. Check that results/baseline_metrics.csv exists.")
    else:
        row = baseline.iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Model", str(row.get("model", "—")))
        c2.metric("AUROC · test set", metric_value(row, "AUROC"))
        c3.metric("AUPRC · test set", metric_value(row, "AUPRC"))

        with st.expander("View baseline details"):
            show_table(baseline.round(4))

    st.subheader("What this dashboard shows")
    st.write(
        "Aegis studies how simulated changes to clinical input data affect model "
        "performance, whether integrity checks detect those changes, and how "
        "data provenance checks perform."
    )

with impact:
    st.subheader("Impact of simulated input changes")
    st.markdown(
        '<p class="section-note">Sensitivity change is shown in percentage points. '
        'Negative values indicate a decrease from the clean result.</p>',
        unsafe_allow_html=True,
    )

    data = load_result("degradation.csv")

    if data.empty:
        st.info("No degradation results found.")
    elif {"level", "sens_change"}.issubset(data.columns):
        plot_data = data.copy()
        plot_data["Perturbation level (%)"] = pd.to_numeric(
            plot_data["level"], errors="coerce"
        ) * 100
        plot_data["Sensitivity change (pp)"] = pd.to_numeric(
            plot_data["sens_change"], errors="coerce"
        ) * 100

        if "kind" in plot_data.columns:
            chart_data = (
                plot_data.groupby(
                    ["Perturbation level (%)", "kind"],
                    as_index=False,
                )["Sensitivity change (pp)"]
                .mean()
                .pivot(
                    index="Perturbation level (%)",
                    columns="kind",
                    values="Sensitivity change (pp)",
                )
                .sort_index()
            )
        else:
            chart_data = plot_data.set_index("Perturbation level (%)")[
                ["Sensitivity change (pp)"]
            ]

        st.line_chart(chart_data, height=360)
        st.caption("Horizontal axis: perturbation level · Vertical axis: sensitivity change (percentage points)")

        with st.expander("View experiment data"):
            show_table(data.round(4))
    else:
        st.info("The degradation results file is missing the expected columns.")

with integrity:
    st.subheader("Integrity check results")
    st.markdown(
        '<p class="section-note">Detection rates summarize how often checks flagged '
        'simulated changes in the recorded experiments.</p>',
        unsafe_allow_html=True,
    )

    data = load_result("detection.csv")

    if data.empty:
        st.info("No detection results found.")
    else:
        preferred = [
            "experiment",
            "kind",
            "level",
            "alerts_lost",
            "row_detection_any",
            "patient_detection_any",
        ]
        columns = [column for column in preferred if column in data.columns]
        display = data[columns].copy()

        if "level" in display.columns:
            display["level"] = pd.to_numeric(display["level"], errors="coerce") * 100
            display = display.rename(columns={"level": "Perturbation (%)"})

        for column in ["alerts_lost", "row_detection_any", "patient_detection_any"]:
            if column in display.columns:
                display[column] = (
                    pd.to_numeric(display[column], errors="coerce") * 100
                ).round(2)

        display = display.rename(
            columns={
                "experiment": "Experiment",
                "kind": "Change type",
                "alerts_lost": "Alerts lost (%)",
                "row_detection_any": "Rows detected (%)",
                "patient_detection_any": "Patients detected (%)",
            }
        )
        show_table(display)

        st.caption(
            "Percentages describe these experiments; they are not estimates of "
            "real-world clinical risk."
        )

with provenance:
    st.subheader("Data provenance")
    st.markdown(
        '<p class="section-note">Results from the project’s provenance breach and '
        'verification latency evaluations.</p>',
        unsafe_allow_html=True,
    )

    breach = load_result("provenance_breach_eval.csv")
    latency = load_result("provenance_latency.csv")

    if not latency.empty:
        row = latency.iloc[0]
        c1, c2 = st.columns(2)
        c1.metric(
            "Verification time · ms/record",
            metric_value(row, "verify_ms_per_record", 4),
        )
        c2.metric(
            "Total overhead · ms/record",
            metric_value(row, "total_overhead_ms_per_record", 4),
        )

    st.markdown("**Breach evaluation**")
    show_table(breach.round(4))

    if not latency.empty:
        st.markdown("**Latency details**")
        show_table(latency.round(4))

with methods:
    st.subheader("How to read these results")

    with st.expander("Study scope", expanded=True):
        st.write(
            "The project evaluates a sepsis prediction model using de-identified "
            "ICU data. The input changes are simulated; the experiments were not "
            "conducted in a live hospital."
        )

    with st.expander("Important limitations", expanded=True):
        st.markdown(
            """
            - The findings are preliminary and may not transfer to other hospitals.
            - Some simulated attackers have access to information a real outsider would not have.
            - The clinical rules are a draft and have not been clinician-reviewed.
            - These results do not show that real attacks are occurring.
            - The dashboard is for research communication, not patient care.
            """
        )

    st.caption("See the project README for the complete methods and limitations.")

st.divider()
st.caption("Project Aegis · Experimental research dashboard")