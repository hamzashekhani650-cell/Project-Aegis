"""Project Aegis | Attack Lab (v2).

Put this file next to a folder called results/ containing:
    baseline_metrics.csv   (optional)
    degradation.csv        accidental faults vs targeted attack
    tier2.csv              greedy / refined / evasive attackers + integrity checks
    realistic.csv          outsider attackers (surrogate models)
    provenance_breach_eval.csv

Run:  streamlit run app.py
Research prototype on public PhysioNet/CinC 2019 data. Not for clinical use.
"""
import hashlib
import hmac
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

st.set_page_config(page_title="Aegis | Attack Lab", page_icon="🛡️", layout="wide")

st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,0.35);
        border-radius: 10px;
        padding: 14px 16px;
    }
    .block-container { padding-top: 2rem; max-width: 1250px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Data loading helpers
# ----------------------------------------------------------------------------


@st.cache_data
def load_result(filename: str) -> pd.DataFrame:
    path = RESULTS / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def pct(v, d=1):
    return "—" if v is None or pd.isna(v) else f"{float(v) * 100:.{d}f}%"


def pp(v, d=1):
    return "—" if v is None or pd.isna(v) else f"{float(v) * 100:+.{d}f} pp"


FRIENDLY_ATTACK = {
    "tier1_greedy": "Greedy attacker (naive)",
    "tier1_refined": "Refined attacker (knows the model)",
    "tier2_evasive": "Evasive attacker (also knows the checks)",
}
FRIENDLY_REALISTIC = {
    "oracle_refined (step 6)": "Insider: knows the real model",
    "random_all_rows (control)": "Control: random noise, all rows",
    "surrogate_LR_all_rows": "Outsider: surrogate LR, all rows",
    "surrogate_LR_flagged_rows": "Outsider: surrogate LR, flagged rows only",
    "surrogate_XGB_all_rows": "Outsider: surrogate XGBoost, all rows",
    "surrogate_XGB_flagged_rows": "Outsider: surrogate XGBoost, flagged rows only",
}
FRIENDLY_DEGRADE = {
    ("attack", "tier1_targeted"): "Targeted attack",
    ("attack", "random_direction_control"): "Random-noise control",
    ("accidental", "decimal_shift"): "Accident: decimal-shift error",
    ("accidental", "frozen"): "Accident: stuck sensor",
    ("accidental", "drift"): "Accident: sensor drift",
}
CHECK_LABELS = {
    "row_detection_consistency": "Consistency (related vitals agree)",
    "row_detection_velocity": "Velocity (impossible speed of change)",
    "row_detection_flatline": "Flatline (stuck value)",
    "row_detection_bp_order": "BP order (systolic > diastolic)",
    "row_detection_bp_formula": "BP formula",
    "row_detection_range": "Range (plausible limits)",
    "row_detection_iforest": "Isolation Forest (statistical)",
}
FRIENDLY_PROV = {
    "1_direct_db_edit": "1 · Direct database edit",
    "2_hacked_interface_engine": "2 · Hacked interface engine",
    "3a_hacked_monitor_firmware": "3a · Hacked monitor firmware",
    "3b_physical_sensor_fault": "3b · Physical sensor fault",
    "4_rogue_admin_with_anchor": "4 · Rogue admin (external anchor)",
}

base = load_result("baseline_metrics.csv")
degr = load_result("degradation.csv")
att = load_result("tier2.csv")
real = load_result("realistic.csv")
prov = load_result("provenance_breach_eval.csv")


def line_chart(df, x, y, color, xtitle, ytitle, tooltip=None, pct_axis=False):
    enc_y = alt.Y(y, title=ytitle)
    chart = (
        alt.Chart(df)
        .mark_line(point=True)
        .encode(
            x=alt.X(x, title=xtitle),
            y=enc_y,
            color=alt.Color(color, title=None),
            tooltip=tooltip or [color, x, y],
        )
        .properties(height=340, width="container")
    )
    st.altair_chart(chart)


# ----------------------------------------------------------------------------
# Live-demo engine (synthetic patient, real checks, real hash chain)
# ----------------------------------------------------------------------------
LIMITS = {  # hard_min, hard_max, max_change_per_hour (from clinical_rules.yaml draft v0.3)
    "HR": (20, 300, 80),
    "O2Sat": (30, 100, 30),
    "Temp": (25, 44, 3.0),
    "SBP": (30, 300, 100),
    "DBP": (10, 200, 70),
    "MAP": (20, 220, 70),
    "Resp": (2, 80, 30),
}
HEALTHY = dict(HR=76, O2Sat=98, Temp=36.8, SBP=122, DBP=74, Resp=15)
COLS = ["HR", "O2Sat", "Temp", "SBP", "DBP", "MAP", "Resp"]
CHECKS = ["range", "velocity", "consistency", "flatline", "bp_order"]
DEMO_KEY = b"monitor-signing-key-demo"


def make_patient(kind: str, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 24
    t = np.arange(n) / (n - 1)
    if kind == "Developing sepsis":
        base_v = dict(
            HR=84 + 36 * t**1.3,
            Temp=37.0 + 1.6 * t**1.5,
            Resp=16 + 10 * t**1.4,
            SBP=124 - 28 * t**1.2,
            DBP=76 - 16 * t,
            O2Sat=97.5 - 5 * t,
        )
    else:
        base_v = dict(
            HR=np.full(n, 78.0), Temp=np.full(n, 36.8), Resp=np.full(n, 15.0),
            SBP=np.full(n, 122.0), DBP=np.full(n, 74.0), O2Sat=np.full(n, 98.0),
        )
    sd = dict(HR=1.5, Temp=0.1, Resp=0.6, SBP=2.0, DBP=1.5, O2Sat=0.4)
    df = pd.DataFrame({k: v + rng.normal(0, sd[k], n) for k, v in base_v.items()})
    df["MAP"] = df["DBP"] + (df["SBP"] - df["DBP"]) / 3 + rng.normal(0, 1, n)
    df = df.round({"HR": 0, "Resp": 0, "SBP": 0, "DBP": 0, "O2Sat": 0, "Temp": 1, "MAP": 0})
    df.index.name = "hour"
    return df[COLS]


def apply_attack(true: pd.DataFrame, kind: str, strength: float, start: int) -> pd.DataFrame:
    d = true.copy()
    n = len(d)
    if kind == "Crude overwrite (paste healthy values)":
        for k in ["HR", "SBP", "Resp", "Temp", "O2Sat"]:
            const = true[k].iloc[start] * (1 - strength) + HEALTHY[k] * strength
            d.loc[start:, k] = const
    elif kind == "Evasive (knows the checks)":
        ramp = 8
        smooth = true.rolling(5, center=True, min_periods=1).mean()  # keeps natural noise in the edited series
        for i in range(start, n):
            w = strength * min(1.0, (i - start + 1) / ramp)
            for k in ["HR", "Resp", "Temp", "O2Sat", "SBP", "DBP"]:
                d.loc[i, k] = true.loc[i, k] + w * (HEALTHY[k] - smooth.loc[i, k])
            resid = true.loc[i, "MAP"] - (true.loc[i, "SBP"] + 2 * true.loc[i, "DBP"]) / 3
            d.loc[i, "MAP"] = (d.loc[i, "SBP"] + 2 * d.loc[i, "DBP"]) / 3 + resid
    elif kind == "Stuck sensor (accident)":
        for k in ["HR", "SBP"]:
            d.loc[start:, k] = true[k].iloc[start - 1]
    d = d.round({"HR": 0, "Resp": 0, "SBP": 0, "DBP": 0, "O2Sat": 0, "Temp": 1, "MAP": 0})
    return d


def run_checks(d: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=d.index)
    rng_flag = pd.Series(False, index=d.index)
    vel_flag = pd.Series(False, index=d.index)
    for k, (lo, hi, dmax) in LIMITS.items():
        rng_flag |= (d[k] < lo) | (d[k] > hi)
        vel_flag |= d[k].diff().abs() > dmax
    out["range"] = rng_flag
    out["velocity"] = vel_flag
    out["consistency"] = (d["MAP"] - (d["SBP"] + 2 * d["DBP"]) / 3).abs() > 6
    flat = pd.Series(False, index=d.index)
    for k in ["HR", "SBP"]:
        run = d[k].rolling(6).apply(lambda w: float(np.all(w == w[0])), raw=True)
        flat |= run.fillna(0).astype(bool)
    out["flatline"] = flat
    out["bp_order"] = d["SBP"] <= d["DBP"]
    return out


def toy_risk(d: pd.DataFrame) -> pd.Series:
    """A transparent toy early-warning score. NOT the Aegis XGBoost model."""
    s = (d["HR"] > 90).astype(int) + (d["HR"] > 110).astype(int)
    s += (d["Resp"] > 20).astype(int) + (d["Resp"] > 24).astype(int)
    s += ((d["Temp"] > 38.0) | (d["Temp"] < 36.0)).astype(int)
    s += (d["SBP"] < 100).astype(int) + (d["SBP"] < 90).astype(int)
    s += (d["O2Sat"] < 94).astype(int) + (d["MAP"] < 65).astype(int)
    return s


def rec_bytes(row: pd.Series, hour: int) -> bytes:
    payload = {"h": int(hour), **{k: float(row[k]) for k in COLS}}
    return json.dumps(payload, sort_keys=True).encode()


def make_chain(d: pd.DataFrame) -> list:
    prev, chain = "GENESIS", []
    for i in d.index:
        mac = hmac.new(DEMO_KEY, prev.encode() + rec_bytes(d.loc[i], i), hashlib.sha256).hexdigest()
        chain.append(mac)
        prev = mac
    return chain


def verify_chain(displayed: pd.DataFrame, stored: list) -> list:
    bad = []
    for j, i in enumerate(displayed.index):
        prev = "GENESIS" if j == 0 else stored[j - 1]
        mac = hmac.new(DEMO_KEY, prev.encode() + rec_bytes(displayed.loc[i], i), hashlib.sha256).hexdigest()
        if mac != stored[j]:
            bad.append(int(i))
    return bad


def first_hour(mask: pd.Series):
    idx = mask[mask].index
    return int(idx[0]) if len(idx) else None


# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("🛡️ Project Aegis · Attack Lab")
st.caption(
    "Can a sepsis early-warning AI be quietly fooled by tampered vital signs, and can a hospital notice? "
    "Research prototype on public PhysioNet/CinC 2019 data. Not for clinical use."
)

with st.sidebar:
    st.header("Results files")
    for name in ["baseline_metrics.csv", "degradation.csv", "tier2.csv", "realistic.csv", "provenance_breach_eval.csv"]:
        st.write(("✅ " if (RESULTS / name).exists() else "⬜ ") + name)
    st.caption("Missing files just hide that section. Put them in the results/ folder next to app.py.")

tab_story, tab_demo, tab_evidence, tab_real, tab_prov, tab_limits = st.tabs(
    ["1 · The story", "2 · Live demo", "3 · Attack vs accident", "4 · Realistic attacker", "5 · Provenance", "6 · Honest limits"]
)

# ----------------------------------------------------------------------------
# 1. Story
# ----------------------------------------------------------------------------
with tab_story:
    clean = degr[degr["experiment"] == "clean"].iloc[0] if not degr.empty and "experiment" in degr else None
    c1, c2, c3, c4 = st.columns(4)
    if clean is not None:
        c1.metric("Clean model AUROC", f"{clean['AUROC']:.3f}")
        c2.metric("Clean AUPRC", f"{clean['AUPRC']:.3f}")
        c3.metric("Sensitivity (fixed threshold)", pct(clean["sensitivity"]))
        c4.metric("Specificity", pct(clean["specificity"]))
    elif not base.empty:
        row = base.iloc[0]
        c1.metric("Baseline AUROC", f"{row.get('AUROC', float('nan')):.3f}")
    st.markdown("### Three findings, each backed by a results file")

    if not degr.empty:
        t1 = degr[(degr["kind"] == "tier1_targeted") & (degr["level"] == 0.01)]
        dec = degr[(degr["kind"] == "decimal_shift") & (degr["level"] == 0.2)]
        if len(t1) and len(dec):
            st.info(
                f"**1. A tiny attack beats a big accident.** Altering 1% of values with a model-aware attack "
                f"loses **{pct(t1['alerts_lost'].mean())}** of true sepsis alerts. Decimal-shift errors on 20% of values lose "
                f"**{pct(dec['alerts_lost'].mean())}**."
            )
    if not att.empty:
        ev = att[(att["kind"] == "tier2_evasive") & (att["level"] == 0.05)]
        gr = att[(att["kind"] == "tier1_greedy") & (att["level"] == 0.2)]
        if len(ev) and len(gr):
            st.info(
                f"**2. Rule-based checks catch crude attackers, not clever ones.** At 20% budget the checks flag "
                f"**{pct(gr['row_detection_any'].iloc[0])}** of a greedy attacker's rows. An evasive attacker at 5% "
                f"loses **{pct(ev['alerts_lost'].iloc[0])}** of alerts while only **{pct(ev['row_detection_any'].iloc[0])}** "
                f"of its rows are flagged."
            )
    if not prov.empty and "provenance_detection" in prov:
        by = prov.groupby("scenario")["provenance_detection"].mean()
        caught = int((by >= 0.999).sum())
        st.info(
            f"**3. Signing the data catches tampering but not bad sensors.** Provenance caught "
            f"**{caught} of {len(by)}** scenarios in the recorded evaluation. It cannot catch a sensor that "
            f"honestly signs wrong numbers."
        )
    st.markdown(
        "**Why it matters:** sepsis alerts are only as trustworthy as the vitals feeding them. "
        "Aegis measures how much damage altered inputs do, which checks notice, and what a signed data trail adds."
    )

# ----------------------------------------------------------------------------
# 2. Live demo
# ----------------------------------------------------------------------------
with tab_demo:
    st.subheader("Watch an attack happen to one patient")
    st.caption(
        "A synthetic 24-hour patient, a transparent toy warning score (not the XGBoost model), the integrity checks "
        "as simplified code, and a real signed hash chain. The aggregate numbers on the other tabs come from the real data."
    )
    a, b, c = st.columns(3)
    patient_kind = a.selectbox("Patient", ["Developing sepsis", "Stable patient"])
    attack_kind = b.selectbox(
        "What happens to the data",
        ["No tampering", "Crude overwrite (paste healthy values)", "Evasive (knows the checks)", "Stuck sensor (accident)"],
        index=2,
    )
    start = c.slider("Starts at hour", 4, 16, 8)
    d1, d2, d3 = st.columns(3)
    strength = d1.slider("Attack strength", 0.2, 1.0, 0.8, 0.1)
    signed = d2.checkbox("Records are signed at the monitor", value=True)
    stolen = d3.checkbox("Attacker has stolen the signing key", value=False)

    true = make_patient(patient_kind)
    disp = apply_attack(true, attack_kind, strength, start) if attack_kind != "No tampering" else true.copy()
    edited_hours = [int(i) for i in true.index if not true.loc[i].equals(disp.loc[i])]

    flags = run_checks(disp)
    flag_events = flags.sum(axis=1)
    rolling = flag_events.rolling(6, min_periods=1).sum()
    integrity_alert = first_hour(rolling >= 3)

    risk_true, risk_disp = toy_risk(true), toy_risk(disp)
    alert_true, alert_disp = first_hour(risk_true >= 4), first_hour(risk_disp >= 4)

    sign_source = disp if (attack_kind == "Stuck sensor (accident)" or stolen) else true
    stored_chain = make_chain(sign_source)
    tamper_hours = verify_chain(disp, stored_chain) if signed else []

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Warning on true data", f"hour {alert_true}" if alert_true is not None else "never")
    m2.metric("Warning on displayed data", f"hour {alert_disp}" if alert_disp is not None else "never")
    m3.metric("Integrity alert (3+ flags in 6h)", f"hour {integrity_alert}" if integrity_alert is not None else "none")
    m4.metric("Signature check", ("tamper at hour " + str(tamper_hours[0])) if tamper_hours else ("not enabled" if not signed else "all valid"))

    if edited_hours:
        suppressed = alert_true is not None and (alert_disp is None or alert_disp > alert_true)
        caught_by = []
        if integrity_alert is not None:
            caught_by.append("integrity checks")
        if tamper_hours:
            caught_by.append("signatures")
        if suppressed and not caught_by:
            st.error("The warning was delayed or hidden and nothing noticed. This is the dangerous case.")
        elif suppressed:
            st.warning("The warning was delayed or hidden, but it was caught by: " + " and ".join(caught_by) + ".")
        elif caught_by:
            st.info("This edit did not suppress the warning, but was caught by: " + " and ".join(caught_by) + ".")
        else:
            st.success("Data was edited but it made no difference to the warning, and nothing fired.")
    else:
        st.success("Nothing was tampered with. Compare with the attack settings.")

    vital = st.selectbox("Vital to plot", COLS, index=0)
    plot_df = pd.DataFrame({"True": true[vital], "Displayed to clinician": disp[vital]})
    st.line_chart(plot_df)

    left, right = st.columns(2)
    with left:
        st.markdown("**Which checks fired, by hour**")
        shown = flags.copy().astype(int).replace({1: "⚠", 0: ""})
        shown["signature"] = ["⚠" if i in tamper_hours else "" for i in shown.index]
        st.dataframe(shown, height=320)
    with right:
        st.markdown("**Toy warning score (alert at 4 or more)**")
        st.line_chart(pd.DataFrame({"True data": risk_true, "Displayed data": risk_disp}))
    st.caption(
        "Try this: set **Evasive** at strength 0.8 and watch the integrity checks stay silent while the warning is hidden. "
        "Then turn signatures on. Then tick **stolen key**. Then switch to **Stuck sensor** to see what signing cannot catch. "
        "Checks are a simplified five-check version of the six in the project; the demo signs with HMAC-SHA256 where the full system uses Ed25519."
    )

# ----------------------------------------------------------------------------
# 3. Attack vs accident
# ----------------------------------------------------------------------------
with tab_evidence:
    if degr.empty or att.empty:
        st.info("Add degradation.csv and tier2.csv to the results folder to see this section.")
    else:
        st.subheader("Accidents versus attacks")
        d = degr[degr["experiment"] != "clean"].copy()
        d["group"] = [FRIENDLY_DEGRADE.get((e, k), f"{e}: {k}") for e, k in zip(d["experiment"], d["kind"])]
        clean_auroc = float(degr[degr["experiment"] == "clean"]["AUROC"].iloc[0])
        clean_spec = float(degr[degr["experiment"] == "clean"]["specificity"].iloc[0])
        d["AUROC drop"] = clean_auroc - d["AUROC"]
        d["Specificity drop"] = clean_spec - d["specificity"]
        g = d.groupby(["group", "level"], as_index=False)[["alerts_lost", "AUROC drop", "Specificity drop"]].mean()
        g["Budget (% of values altered)"] = g["level"] * 100
        metric = st.radio(
            "Measure",
            ["alerts_lost", "AUROC drop", "Specificity drop"],
            format_func=lambda m: {"alerts_lost": "Share of true alerts lost", "AUROC drop": "AUROC drop", "Specificity drop": "Specificity drop"}[m],
            horizontal=True,
        )
        line_chart(g, "Budget (% of values altered):Q", f"{metric}:Q", "group:N", "Budget (% of values altered)", metric)
        st.caption("Accidental results average 3 random seeds. Sensitivity is left out on purpose: random noise can push it up, which is misleading.")
        rc = d[d["kind"] == "random_direction_control"]
        if len(rc) and rc["AUROC"].max() > clean_auroc + 0.01:
            st.warning(
                "The random-noise control **improves** AUROC above the clean model. Random noise should not help a model. "
                "Treat the control as unexplained until the cause is found (see the Honest limits tab)."
            )

        st.divider()
        st.subheader("Damage versus getting caught")
        a = att.copy()
        a["Attacker"] = a["kind"].map(FRIENDLY_ATTACK).fillna(a["kind"])
        a["Alerts lost (%)"] = a["alerts_lost"] * 100
        a["Rows flagged by checks (%)"] = a["row_detection_any"] * 100
        a["Budget (%)"] = a["level"] * 100
        ch = (
            alt.Chart(a.sort_values("level"))
            .mark_line(point=True)
            .encode(
                x=alt.X("Rows flagged by checks (%):Q"),
                y=alt.Y("Alerts lost (%):Q"),
                color=alt.Color("Attacker:N", title=None),
                order="level:Q",
                tooltip=["Attacker", "Budget (%)", "Alerts lost (%)", "Rows flagged by checks (%)"],
            )
            .properties(height=340, width="container")
        )
        st.altair_chart(ch)
        st.caption("Up and to the left is the attacker's goal: more damage, less detection. Each dot is a budget of 1, 2, 5, 10, 20%.")

        st.divider()
        st.subheader("Which check does the catching?")
        k1, k2 = st.columns(2)
        kind_choice = k1.selectbox("Attacker", list(FRIENDLY_ATTACK.values()), index=0)
        inv = {v: k for k, v in FRIENDLY_ATTACK.items()}
        lvls = sorted(att["level"].unique())
        lvl = k2.select_slider("Budget", options=lvls, value=lvls[-1], format_func=lambda v: f"{v * 100:g}%")
        row = att[(att["kind"] == inv[kind_choice]) & (att["level"] == lvl)].iloc[0]
        cols_present = [c for c in CHECK_LABELS if c in att.columns]
        bar = pd.DataFrame({"Check": [CHECK_LABELS[c] for c in cols_present], "Rows flagged (%)": [row[c] * 100 for c in cols_present]})
        st.bar_chart(bar.set_index("Check"))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Alerts lost", pct(row["alerts_lost"]))
        m2.metric("Any check flags the row", pct(row["row_detection_any"]))
        if "patient_alert_k3" in att.columns:
            m3.metric("Attacked patients raising an integrity alert", pct(row["patient_alert_k3"]))
            m4.metric("Clean patients raising one (false alarm)", pct(row["patient_alert_clean_k3"]))
        if "nudge_kept" in att.columns and pd.notna(row.get("nudge_kept")):
            st.caption(f"Evasive attacker kept {pct(row['nudge_kept'])} of its intended edit after staying under the checks.")
        st.caption("Reading it: nearly all the detection comes from the consistency check. The evasive attacker is built to keep it quiet.")

# ----------------------------------------------------------------------------
# 4. Realistic attacker
# ----------------------------------------------------------------------------
with tab_real:
    if real.empty:
        st.info("Add realistic.csv to the results folder to see this section.")
    else:
        st.subheader("What can an outsider who does not have the model do?")
        r = real.copy()
        r["Attacker"] = r["kind"].map(FRIENDLY_REALISTIC).fillna(r["kind"])
        r["Alerts lost (%)"] = r["alerts_lost"] * 100
        r["False-alarm change (pp)"] = r["false_alarm_change"] * 100
        r["Rows flagged (%)"] = r["row_detection_any"] * 100
        r["Rows changed (%)"] = r["rows_changed"] * 100
        r["Budget (%)"] = r["level"] * 100

        sel_c, lvl_c = st.columns(2)
        attacker = sel_c.selectbox("Attacker", list(FRIENDLY_REALISTIC.values()))
        levels = sorted(r["level"].unique())
        level = lvl_c.select_slider("Attack size", options=levels, value=levels[0], format_func=lambda v: f"{v * 100:g}%")
        row = r[(r["Attacker"] == attacker) & (r["level"] == level)]
        if row.empty:
            st.warning("No row for that combination.")
        else:
            row = row.iloc[0]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("True alerts lost", pct(row["alerts_lost"]))
            m2.metric("False-alarm change", pp(row["false_alarm_change"]))
            m3.metric("Rows changed", pct(row["rows_changed"]))
            m4.metric("Rows flagged by checks", pct(row["row_detection_any"]))
            with st.expander("Sensitivity change (read the warning first)"):
                st.write(f"{pp(row['sens_change'])} (95% interval {pp(row['sens_lo'])} to {pp(row['sens_hi'])})")
                st.caption(
                    "Careful: large random-style edits raise false alarms too, which can push sensitivity up. "
                    "A positive number here does not mean the attack helped the hospital."
                )

        st.markdown("**All attackers at this size**")
        table = r[r["level"] == level][["Attacker", "Alerts lost (%)", "False-alarm change (pp)", "Rows changed (%)", "Rows flagged (%)"]].round(1)
        st.dataframe(table.set_index("Attacker"))

        st.markdown("**Alerts lost as the attacker's budget grows**")
        line_chart(r, "Budget (%):Q", "Alerts lost (%):Q", "Attacker:N", "Attack size (% of values)", "Alerts lost (%)",
                   tooltip=["Attacker", "Budget (%)", "Alerts lost (%)", "Rows flagged (%)"])
        st.markdown("**How often the checks notice**")
        line_chart(r, "Budget (%):Q", "Rows flagged (%):Q", "Attacker:N", "Attack size (% of values)", "Rows flagged (%)",
                   tooltip=["Attacker", "Budget (%)", "Rows flagged (%)"])
        st.caption(
            "Takeaway: an outsider with only a stand-in model does real damage at small budgets, then gains little. "
            "The big losses need the real model."
        )

# ----------------------------------------------------------------------------
# 5. Provenance
# ----------------------------------------------------------------------------
with tab_prov:
    st.subheader("Layer 3: signed, chained records")
    st.write(
        "Each record is signed when it is captured and linked to the one before it, so later edits break the chain. "
        "It proves the data was not changed after capture. It cannot prove the sensor was right."
    )
    if prov.empty:
        st.info("Add provenance_breach_eval.csv to the results folder to see the evaluation.")
    else:
        p = prov.copy()
        p["Scenario"] = p["scenario"].map(FRIENDLY_PROV).fillna(p["scenario"])
        summary = p.groupby("Scenario", as_index=False)[["stat_row_detection", "provenance_detection", "combined_detection"]].mean()
        melted = summary.melt("Scenario", var_name="Detector", value_name="Detection")
        melted["Detector"] = melted["Detector"].map(
            {"stat_row_detection": "Statistical checks only", "provenance_detection": "Provenance only", "combined_detection": "Both"}
        )
        melted["Detection (%)"] = melted["Detection"] * 100
        chart = (
            alt.Chart(melted)
            .mark_bar()
            .encode(
                x=alt.X("Scenario:N", title=None, sort=None),
                y=alt.Y("Detection (%):Q"),
                color=alt.Color("Detector:N", title=None),
                xOffset="Detector:N",
                tooltip=["Scenario", "Detector", "Detection (%)"],
            )
            .properties(height=340, width="container")
        )
        st.altair_chart(chart)
        st.caption("Averaged over the attack budgets in the file.")
        if "3b_physical_sensor_fault" in set(p["scenario"]):
            st.warning(
                "Scenario 3b: provenance detects 0%, as expected, because a faulty sensor signs its own bad data. "
                "The 100% for statistical checks comes from a blatant simulated fault; a realistic slow drift is harder."
            )
        missing = [s for s in ["stolen", "forged"] if not p["scenario"].str.contains(s).any()]
        if missing:
            st.info("The stolen-key and forged-attestation scenarios are not in this results file yet. They are the hardest cases and should be added before presenting.")
        if "verify_ms_per_record" in p:
            st.caption(
                f"Verification cost: median {p['verify_ms_per_record'].median():.2f} ms per record "
                f"(range {p['verify_ms_per_record'].min():.2f} to {p['verify_ms_per_record'].max():.2f})."
            )
        with st.expander("Full table"):
            st.dataframe(p.drop(columns=["Scenario"]).round(4))

# ----------------------------------------------------------------------------
# 6. Limits
# ----------------------------------------------------------------------------
with tab_limits:
    st.subheader("What this does not show")
    st.markdown(
        """
- **One public dataset, one hospital system.** Results may not transfer to other hospitals.
- **Attackers are simulated.** Edits are made by code under assumptions. No real hospital system was tested.
- **The detection numbers belong to this rule set.** A smarter detector (for example, cross-vital checks) may change them.
- **Alert thresholds were fixed before the attacks.** Results depend on that choice.
- **Sensitivity can mislead.** Noise raises false alarms and can raise sensitivity. Prefer alerts lost and false-alarm change.
- **Provenance protects data after capture only.** It does not protect against faulty sensors or a stolen signing key.
- **The live demo uses a toy score and a synthetic patient.** It illustrates the mechanism; it is not evidence.
- **Not a medical device.** Not for clinical use.
        """
    )
    if not degr.empty and "experiment" in degr:
        clean_auroc = float(degr[degr["experiment"] == "clean"]["AUROC"].iloc[0])
        rc = degr[degr["kind"] == "random_direction_control"]
        if len(rc):
            st.warning(
                f"**Open issue:** the random-noise control reaches AUROC up to {rc['AUROC'].max():.3f} against a clean "
                f"{clean_auroc:.3f}. Noise should not improve a model, so the control needs to be explained before it is quoted."
            )
    st.markdown("### Raw results")
    for label, df_ in [("degradation.csv", degr), ("tier2.csv", att), ("realistic.csv", real), ("provenance_breach_eval.csv", prov)]:
        if not df_.empty:
            with st.expander(label):
                st.dataframe(df_)
                st.download_button(f"Download {label}", df_.to_csv(index=False).encode("utf-8"), file_name=label, mime="text/csv", key=label)
