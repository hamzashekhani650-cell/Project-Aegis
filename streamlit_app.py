from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

st.set_page_config(
    page_title="Aegis | Attack Lab",
    page_icon="🛡️",
    layout="wide",
)

ATTACK_FILES = {
    "Model impact": "degradation.csv",
    "Evasive attacks": "tier2.csv",
    "Realistic attacker": "realistic.csv",
}

REQUIRED_UPLOAD_COLUMNS = {"kind", "level", "sens_change"}


@st.cache_data
def load_result(filename: str) -> pd.DataFrame:
    path = RESULTS / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def pct(value, digits=1):
    if pd.isna(value):
        return "—"
    return f"{float(value) * 100:.{digits}f}%"


def number(value, digits=3):
    if pd.isna(value):
        return "—"
    return f"{float(value):.{digits}f}"


st.markdown(
    """
    <style>
    .stApp { background: #f4f7f8; color: #173042; }
    h1, h2, h3, p, label { color: #173042; }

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

    button[role="tab"], button[role="tab"] * {
        color: #355568 !important;
        opacity: 1 !important;
    }

    button[role="tab"][aria-selected="true"],
    button[role="tab"][aria-selected="true"] * {
        color: #116a66 !important;
        font-weight: 700;
    }

    [data-testid="stAlert"] {
        background-color: #fff4cc !important;
        border-left: 4px solid #b7791f;
        border-radius: 8px;
    }

    [data-testid="stAlert"] * {
        color: yellow !important;
        opacity: 1 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Aegis | Attack Lab")
st.caption("Input integrity research · Explore recorded model robustness experiments")

st.warning(
    "Research use only. This dashboard displays aggregate experimental results. "
    "It is not a medical device and does not provide clinical advice."
)

baseline = load_result("baseline_metrics.csv")
if not baseline.empty:
    row = baseline.iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Baseline model", str(row.get("model", "—")))
    c2.metric("Baseline AUROC", number(row.get("AUROC")))
    c3.metric("Baseline AUPRC", number(row.get("AUPRC")))

attack_tab, defense_tab, explain_tab, upload_tab = st.tabs(
    ["Attack simulator", "Defense evidence", "Interpretation", "CSV preview"]
)

# Select an existing experiment and an attack size represented in its results.
with attack_tab:
    st.subheader("Explore a recorded experiment")
    st.caption(
        "The slider selects an attack size from the results already in the repository. "
        "It does not generate a new patient prediction."
    )

    source_name = st.selectbox("Experiment", list(ATTACK_FILES))
    attack_data = load_result(ATTACK_FILES[source_name])

    if attack_data.empty or "level" not in attack_data.columns:
        st.info(f"No results found for {source_name}.")
        selected_row = pd.Series(dtype="object")
        selected_data = pd.DataFrame()
    else:
        if "kind" in attack_data.columns:
            kinds = sorted(attack_data["kind"].dropna().astype(str).unique())
            selected_kind = st.selectbox("Attack scenario", kinds)
            selected_data = attack_data[
                attack_data["kind"].astype(str) == selected_kind
            ].copy()
        else:
            selected_data = attack_data.copy()

        selected_data["level"] = pd.to_numeric(
            selected_data["level"], errors="coerce"
        )
        levels = sorted(selected_data["level"].dropna().unique())

        if not levels:
            st.info("This experiment has no usable attack-size values.")
            selected_row = pd.Series(dtype="object")
        else:
            level_labels = {level: f"{level * 100:g}%" for level in levels}

            if len(levels) == 1:
                chosen_level = levels[0]
                st.write(f"Attack size: **{level_labels[chosen_level]}**")
            else:
                chosen_level = st.select_slider(
                    "Attack size",
                    options=levels,
                    value=levels[0],
                    format_func=lambda value: level_labels[value],
                )

            matching = selected_data[selected_data["level"] == chosen_level]
            selected_row = matching.mean(numeric_only=True)

            if "sens_change" in selected_data.columns:
                trend = (
                    selected_data.groupby("level", as_index=False)["sens_change"]
                    .mean()
                    .sort_values("level")
                )
                trend["Attack size (%)"] = trend["level"] * 100
                trend["Sensitivity change (percentage points)"] = (
                    trend["sens_change"] * 100
                )
                chart = trend.set_index("Attack size (%)")[
                    ["Sensitivity change (percentage points)"]
                ]
                st.line_chart(chart, height=320)
                st.caption(
                    "Negative sensitivity change means fewer positive cases were "
                    "detected in that recorded experiment."
                )

            m1, m2, m3 = st.columns(3)
            m1.metric(
                "Recorded sensitivity change",
                f"{float(selected_row['sens_change']) * 100:.1f} pp"
                if "sens_change" in selected_row
                else "—",
            )
            m2.metric(
                "Recorded alerts lost",
                pct(selected_row.get("alerts_lost", float("nan"))),
            )
            m3.metric(
                "Rows flagged by checks",
                pct(selected_row.get("row_detection_any", float("nan"))),
            )

            with st.expander("View selected experiment data"):
                st.dataframe(matching.round(4), use_container_width=True, hide_index=True)

with defense_tab:
    st.subheader("Defense evidence")
    st.caption(
        "This section reports stored experiment evidence. It does not run a live "
        "signature verification against the selected attack."
    )

    if st.button("Show defense evidence", type="primary"):
        st.markdown("### Layer 2 · Statistical integrity checks")

        detection_values = {
            "Any statistical check · rows": selected_row.get(
                "row_detection_any", float("nan")
            ),
            "Range check · rows": selected_row.get(
                "row_detection_range", float("nan")
            ),
            "Velocity check · rows": selected_row.get(
                "row_detection_velocity", float("nan")
            ),
        }
        available = {
            name: value
            for name, value in detection_values.items()
            if pd.notna(value)
        }

        if available:
            cols = st.columns(len(available))
            for col, (name, value) in zip(cols, available.items()):
                col.metric(name, pct(value))
        else:
            st.info(
                "This selected result does not include statistical detection "
                "measurements. Check the detection or tier2 experiment results."
            )

        st.markdown("### Layer 3 · Provenance breach evaluation")
        provenance = load_result("provenance_breach_eval.csv")

        if provenance.empty:
            st.info("No provenance breach evaluation is available.")
        else:
            st.caption(
                "This is a separate recorded breach scenario, not the attack "
                "selected above."
            )
            st.dataframe(
                provenance.round(4),
                use_container_width=True,
                hide_index=True,
            )

            if "provenance_detection" in provenance.columns:
                detected = pd.to_numeric(
                    provenance["provenance_detection"], errors="coerce"
                ).max()
                if pd.notna(detected) and detected >= 1:
                    st.success(
                        "Provenance was detected in the recorded breach evaluation."
                    )
                else:
                    st.warning(
                        "The recorded evaluation did not show complete provenance detection."
                    )

with explain_tab:
    st.subheader("What does this result mean?")
    st.caption(
        "A research interpretation of aggregate results—not an explanation "
        "of an individual patient's prediction."
    )

    if selected_row.empty or "sens_change" not in selected_row:
        st.info("Choose an experiment with sensitivity results to see an interpretation.")
    else:
        change = float(selected_row["sens_change"])
        attack_size = float(selected_row.get("level", float("nan")))

        if change < 0:
            st.write(
                f"At the selected attack size ({attack_size * 100:.1f}%), the "
                f"recorded experiment showed a sensitivity change of "
                f"{change * 100:.1f} percentage points. This means the model "
                "detected fewer positive cases in that experiment."
            )
        elif change > 0:
            st.write(
                f"At the selected attack size ({attack_size * 100:.1f}%), the "
                f"recorded experiment showed sensitivity increasing by "
                f"{change * 100:.1f} percentage points."
            )
        else:
            st.write(
                "At the selected attack size, the recorded experiment showed "
                "no sensitivity change."
            )

        st.info(
            "These aggregate results do not identify which individual vital sign "
            "caused a prediction to change. A patient-level explanation would "
            "require the exact trained model, its preprocessing, and a specific "
            "validated input."
        )

with upload_tab:
    st.subheader("Preview aggregate experiment CSV")
    st.caption(
        "Upload an aggregate results file only. Do not upload patient-level or "
        "identifiable health data. This preview does not train or update a model."
    )

    uploaded = st.file_uploader("Choose an aggregate CSV file", type=["csv"])

    if uploaded is not None:
        try:
            uploaded_data = pd.read_csv(uploaded)

            if not REQUIRED_UPLOAD_COLUMNS.issubset(uploaded_data.columns):
                missing = sorted(REQUIRED_UPLOAD_COLUMNS - set(uploaded_data.columns))
                st.error(
                    "This file does not look like an aggregate experiment result. "
                    f"Missing columns: {', '.join(missing)}"
                )
            else:
                st.success("Aggregate results file loaded for this session.")
                st.dataframe(
                    uploaded_data.head(100).round(4),
                    use_container_width=True,
                    hide_index=True,
                )
                st.info(
                    "No retraining was performed. AUROC should only be reported "
                    "after a real, documented evaluation on suitable data."
                )
        except Exception as error:
            st.error(f"Could not read this CSV: {error}")

st.divider()
st.caption("Project Aegis · Experimental research dashboard")