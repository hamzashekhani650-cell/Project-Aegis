"""Section renderers for all six pages of Project Aegis."""
from __future__ import annotations

import html
from typing import Dict

import altair as alt
import pandas as pd
import streamlit as st

from .charts import (
    damage_vs_detection_chart,
    demo_checks_heatmap,
    demo_risk_chart,
    demo_vital_chart,
    grouped_provenance_chart,
    horizontal_bar_chart,
    hospital_transfer_chart,
    line_comparison_chart,
)
from .data import (
    CSV_FILES,
    GLOSSARY_ITEMS,
    PLAIN_ATTACK,
    PLAIN_CHECKS,
    PLAIN_DEGRADE,
    PLAIN_PROV,
    PLAIN_REALISTIC,
    TECH_ATTACK,
    TECH_CHECKS,
    TECH_DEGRADE,
    TECH_PROV,
    TECH_REALISTIC,
    build_summary_report_html,
    build_summary_report_md,
    num,
    pct,
    pp,
)
from .demo_engine import (
    ATTACK_OPTIONS,
    COLS,
    GUIDED_PRESETS,
    apply_attack,
    first_hour,
    make_chain,
    make_patient,
    run_checks,
    toy_risk,
    verify_chain,
)
from .theme import PALETTE, render_callout, render_finding_cards, render_kpi_row, render_section_intro


# ---------------------------------------------------------------------------
# 1. Overview
# ---------------------------------------------------------------------------
def render_overview(data: Dict[str, pd.DataFrame], tech_mode: bool) -> None:
    render_section_intro(
        "Executive Summary",
        "Can hospital sepsis AI be trusted when its data can be changed?",
        "Hospitals use AI to warn clinicians early about sepsis, a life-threatening reaction to infection. "
        "That AI only knows what bedside numbers tell it. Project Aegis measures what happens when those numbers "
        "are altered—by everyday accidents or deliberate attackers—and what actually protects patients.",
    )

    degr = data["degradation"]
    base = data["baseline"]
    att = data["tier2"]
    prov = data["provenance"]
    lat = data["provenance_latency"]

    clean = degr[degr["experiment"] == "clean"].iloc[0] if not degr.empty and "experiment" in degr else None
    xgb = base[base["model"] == "XGBoost"].iloc[0] if not base.empty and (base["model"] == "XGBoost").any() else None

    if clean is not None:
        if tech_mode:
            kpis = [
                {"label": "Clean AUROC (Set A)", "value": num(clean["AUROC"]), "note": f"Base positive rate {pct(xgb['test_positive_rate'], 2) if xgb is not None else '1.6%'}", "tone": "neutral"},
                {"label": "Clean AUPRC (Set A)", "value": num(clean["AUPRC"]), "note": f"95% CI {xgb['AUPRC_95%']}" if xgb is not None else "Precision-recall score", "tone": "neutral"},
                {"label": "Sensitivity @ fixed thr", "value": pct(clean["sensitivity"]), "note": "True sepsis hours alerted", "tone": "teal"},
                {"label": "Specificity", "value": pct(clean["specificity"]), "note": f"Set B AUROC {num(xgb['setB_AUROC'])}" if xgb is not None and "setB_AUROC" in xgb else "Clean validation target 90%", "tone": "neutral"},
            ]
        else:
            kpis = [
                {"label": "Sepsis ranking accuracy", "value": f"{clean['AUROC'] * 100:.1f}%", "note": "Clean ICU data (50% = coin flip, 100% = perfect)", "tone": "neutral"},
                {"label": "True warnings caught", "value": pct(clean["sensitivity"]), "note": "Early sepsis hours that trigger an alert", "tone": "teal"},
                {"label": "Quiet on healthy hours", "value": pct(clean["specificity"]), "note": "Non-sepsis hours left without false alarms", "tone": "neutral"},
                {"label": "Second hospital check", "value": f"{xgb['setB_AUROC'] * 100:.1f}%" if xgb is not None and "setB_AUROC" in xgb else "—", "note": "Accuracy when tested at an unseen hospital (Set B)", "tone": "amber"},
            ]
        render_kpi_row(kpis)

    # Three headline finding cards
    cards = []
    if not degr.empty:
        t1 = degr[(degr["kind"] == "tier1_targeted") & (degr["level"] == 0.01)]
        dec = degr[(degr["kind"] == "decimal_shift") & (degr["level"] == 0.2)]
        if len(t1) and len(dec):
            cards.append({
                "tag": "Finding 1 · Mistakes vs. Attacks",
                "stat": f"{pct(t1['alerts_lost'].mean())} vs {pct(dec['alerts_lost'].mean())}",
                "title": "A tiny attack beats a huge mistake",
                "body": f"Nudging just 1% of readings with a targeted attack erases {pct(t1['alerts_lost'].mean())} of true sepsis warnings. "
                        f"Even severe decimal-shift errors on 20% of readings lose {pct(dec['alerts_lost'].mean())}.",
                "tone": "coral",
            })
    if not att.empty:
        ev = att[(att["kind"] == "tier2_evasive") & (att["level"] == 0.05)]
        gr = att[(att["kind"] == "tier1_greedy") & (att["level"] == 0.2)]
        if len(ev) and len(gr):
            cards.append({
                "tag": "Finding 2 · Sanity Checks",
                "stat": f"{pct(ev['alerts_lost'].iloc[0])} hidden · {pct(ev['row_detection_any'].iloc[0])} caught",
                "title": "Rules catch clumsy edits, not stealth",
                "body": f"Sanity checks flag {pct(gr['row_detection_any'].iloc[0])} of crude greedy rows at 20% budget. "
                        f"At 5%, a stealth attacker hides {pct(ev['alerts_lost'].iloc[0])} of alerts with only {pct(ev['row_detection_any'].iloc[0])} flagged.",
                "tone": "amber",
            })
    if not prov.empty and "provenance_detection" in prov:
        by = prov.groupby("scenario")["provenance_detection"].mean()
        caught = int((by >= 0.999).sum())
        ms_note = f"{float(lat['total_overhead_ms_per_record'].iloc[0]):.2f} ms/record" if not lat.empty else "<1 ms/record"
        cards.append({
            "tag": "Finding 3 · Signed Records",
            "stat": f"{caught} of {len(by)} · {ms_note}",
            "title": "Signatures stop tampering, not broken sensors",
            "body": f"Monitor-level signing catches {caught} of {len(by)} breach scenarios (100% of post-capture edits). "
                    "Statistical checks cover the remaining blind spot: a faulty sensor signing wrong numbers.",
            "tone": "teal",
        })
    if cards:
        render_finding_cards(cards)

    st.markdown("#### How the three layers of protection work together")
    st.markdown(
        """
        <div class="aegis-layer-grid">
            <div class="aegis-layer" style="border-top-color:#2563EB;">
                <div class="aegis-layer-title">Layer 1 · Early-Warning AI</div>
                <div class="aegis-layer-body">Watches 7 vitals, labs, and trends every hour to alert clinicians early—but trusts whatever numbers arrive.</div>
            </div>
            <div class="aegis-layer" style="border-top-color:#D97706;">
                <div class="aegis-layer-title">Layer 2 · Data Sanity Checks</div>
                <div class="aegis-layer-body">Six physiological checks flag impossible values, sudden jumps, stuck monitors, and broken blood-pressure math.</div>
            </div>
            <div class="aegis-layer" style="border-top-color:#0F766E;">
                <div class="aegis-layer-title">Layer 3 · Signed Audit Trail</div>
                <div class="aegis-layer-body">Digitally signs and hash-chains each reading at capture so later tampering breaks verification in under 0.5 ms.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_dl1, c_dl2, c_hint = st.columns([1.3, 1.2, 2.5])
    c_dl1.download_button(
        "Download Report (.html)",
        data=build_summary_report_html(data).encode("utf-8"),
        file_name="project_aegis_summary.html",
        mime="text/html",
        key="overview_dl_html",
        width="stretch",
    )
    c_dl2.download_button(
        "Download Text (.md)",
        data=build_summary_report_md(data).encode("utf-8"),
        file_name="project_aegis_summary.md",
        mime="text/markdown",
        key="overview_dl_md",
        width="stretch",
    )
    c_hint.caption("Tip: Switch to **Interactive Lab** above to watch an attack happen hour by hour, or toggle **Technical** in the top right for full ML & security metrics.")

    if not base.empty:
        with st.expander("Baseline model & cross-hospital details (Set A vs. Set B)", expanded=tech_mode):
            show_cols = [c for c in ["model", "AUROC", "AUROC_95%", "AUPRC", "sens@spec90", "actual_spec90", "setB_AUROC", "setB_AUPRC", "setB_sens@spec90"] if c in base.columns]
            st.dataframe(base[show_cols], hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# 2. Interactive Lab
# ---------------------------------------------------------------------------
def _apply_preset() -> None:
    choice = st.session_state.get("demo_preset_pills")
    if not choice or choice not in GUIDED_PRESETS:
        return
    p = GUIDED_PRESETS[choice]
    st.session_state["demo_patient"] = p["patient"]
    st.session_state["demo_attack"] = p["attack"]
    st.session_state["demo_start"] = p["start"]
    st.session_state["demo_strength"] = p["strength"]
    st.session_state["demo_signed"] = p["signed"]
    st.session_state["demo_stolen"] = p["stolen"]


def render_interactive_lab(tech_mode: bool) -> None:
    render_section_intro(
        "Interactive Lab",
        "Watch an attack happen to one patient",
        "A synthetic 24-hour ICU stay with a transparent rule-of-thumb warning score, five sanity checks, and a real HMAC-SHA256 hash chain. "
        "Pick a guided scenario below or adjust any control.",
    )

    defaults = {
        "demo_preset_pills": "Stealth attack (invisible)",
        "demo_patient": "Developing sepsis",
        "demo_attack": "Evasive (knows the checks)",
        "demo_start": 8,
        "demo_strength": 0.8,
        "demo_signed": False,
        "demo_stolen": False,
        "demo_vital": "HR",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    preset = st.pills(
        "Guided story presets",
        options=list(GUIDED_PRESETS.keys()),
        key="demo_preset_pills",
        on_change=_apply_preset,
    )
    active_preset = preset or "Stealth attack (invisible)"
    if active_preset in GUIDED_PRESETS:
        st.caption(GUIDED_PRESETS[active_preset]["caption"])

    with st.container(border=True):
        r1a, r1b, r1c = st.columns([1.2, 1.6, 1.2])
        patient_kind = r1a.selectbox("Patient", ["Developing sepsis", "Stable patient"], key="demo_patient")
        attack_kind = r1b.selectbox("What happens to the data", ATTACK_OPTIONS, key="demo_attack")
        start = r1c.slider("Starts at hour", 4, 16, key="demo_start")

        r2a, r2b, r2c = st.columns([1.4, 1.3, 1.3])
        strength = r2a.slider("Edit strength", 0.2, 1.0, step=0.1, key="demo_strength", disabled=(attack_kind == "No tampering"))
        signed = r2b.checkbox("Sign records at the monitor", key="demo_signed")
        stolen = r2c.checkbox("Attacker stole signing key", key="demo_stolen", disabled=not signed)

    true = make_patient(patient_kind)
    disp = apply_attack(true, attack_kind, strength, start) if attack_kind != "No tampering" else true.copy()
    edited_hours = [int(i) for i in true.index if not true.loc[i].equals(disp.loc[i])]

    flags = run_checks(disp)
    rolling = flags.sum(axis=1).rolling(6, min_periods=1).sum()
    integrity_alert = first_hour(rolling >= 3)

    risk_true, risk_disp = toy_risk(true), toy_risk(disp)
    alert_true, alert_disp = first_hour(risk_true >= 4), first_hour(risk_disp >= 4)

    sign_source = disp if (attack_kind == "Stuck sensor (accident)" or stolen) else true
    stored_chain = make_chain(sign_source)
    tamper_hours = verify_chain(disp, stored_chain) if signed else []

    # Outcome verdict banner
    if edited_hours:
        suppressed = alert_true is not None and (alert_disp is None or alert_disp > alert_true)
        caught_by = []
        if integrity_alert is not None:
            caught_by.append("sanity checks")
        if tamper_hours:
            caught_by.append("digital signatures")
        if suppressed and not caught_by:
            render_callout(
                "Silent warning failure — this is the dangerous case",
                "The sepsis warning was delayed or erased, and neither the sanity checks nor signatures noticed.",
                tone="coral",
            )
        elif suppressed:
            render_callout(
                "Warning hidden, but tampering was caught",
                f"The sepsis alert disappeared from the screen, but {' and '.join(caught_by)} flagged the altered data.",
                tone="amber",
            )
        elif caught_by:
            render_callout(
                "Tampering detected before warning loss",
                f"This edit did not erase the sepsis warning, and {' and '.join(caught_by)} raised an alarm.",
                tone="teal",
            )
        else:
            render_callout(
                "Data edited with no alert impact",
                "The vitals changed slightly, but the patient warning stayed unchanged and no detector fired.",
                tone="neutral",
            )
    else:
        render_callout(
            "Clean untouched stream",
            "No values were altered. Compare this clean baseline against any attack preset above.",
            tone="teal",
        )

    render_kpi_row([
        {
            "label": "Warning on true data",
            "value": f"Hour {alert_true}" if alert_true is not None else "Never",
            "note": "When sepsis actually warrants an alert",
            "tone": "neutral",
        },
        {
            "label": "Clinician sees warning",
            "value": f"Hour {alert_disp}" if alert_disp is not None else "Never",
            "note": "Delayed or hidden" if (alert_true is not None and (alert_disp is None or alert_disp > alert_true)) else "Matches true timeline",
            "tone": "coral" if (alert_true is not None and (alert_disp is None or alert_disp > alert_true)) else "teal",
        },
        {
            "label": "Sanity check alert (3+ in 6h)",
            "value": f"Hour {integrity_alert}" if integrity_alert is not None else "Silent",
            "note": "Statistical & clinical rules combined",
            "tone": "amber" if integrity_alert is not None else "neutral",
        },
        {
            "label": "Signature check",
            "value": f"Broken @ hr {tamper_hours[0]}" if tamper_hours else ("Off" if not signed else "All valid"),
            "note": f"{len(tamper_hours)} tampered hours detected" if tamper_hours else ("Signing disabled" if not signed else "Chain intact"),
            "tone": "teal" if tamper_hours else ("amber" if (edited_hours and signed and not tamper_hours) else "neutral"),
        },
    ])

    left, right = st.columns(2)
    with left:
        st.markdown("**Vital sign trajectory**")
        vital_choice = st.pills("Vital sign", options=COLS, key="demo_vital", label_visibility="collapsed")
        vital = vital_choice or "HR"
        st.altair_chart(
            demo_vital_chart(true, disp, vital, start, bool(edited_hours)),
            width="stretch",
            theme=None,
        )
    with right:
        st.markdown("**Early-warning score (alert at 4+)**")
        st.caption("Dashed red line marks the hospital alert threshold.")
        st.altair_chart(
            demo_risk_chart(risk_true, risk_disp, start, bool(edited_hours)),
            width="stretch",
            theme=None,
        )

    st.markdown("**24-hour defense timeline (sanity checks + digital signature)**")
    st.altair_chart(demo_checks_heatmap(flags, tamper_hours), width="stretch", theme=None)

    with st.expander("How this simulation compares to the full research system", expanded=tech_mode):
        st.write(
            "This interactive lab uses a synthetic 24-hour patient, a transparent 9-point toy warning score (instead of the "
            "XGBoost model), 5 simplified sanity checks (out of 6 in `scripts/common.py`), and an `HMAC-SHA256` hash chain "
            "(whereas `aegis_provenance/provenance.py` uses `Ed25519` asymmetric keys plus hardware firmware attestation)."
        )


# ---------------------------------------------------------------------------
# 3. Attacks vs. Mistakes
# ---------------------------------------------------------------------------
def render_attacks_vs_mistakes(data: Dict[str, pd.DataFrame], tech_mode: bool) -> None:
    render_section_intro(
        "Layer 1 & 2 Evidence",
        "Everyday mistakes versus deliberate attacks",
        "How much damage accidental sensor errors cause compared with an intelligent attacker—and where automated sanity checks stop working.",
    )

    degr = data["degradation"]
    att = data["tier2"]
    det = data["detection"]
    det_clean = data["detection_clean"]
    ext = data["external"]
    ext_clean = data["external_clean"]

    if degr.empty or att.empty:
        render_callout("Results files missing", "Add degradation.csv and tier2.csv to the results/ folder to view this section.", tone="amber")
        return

    st.markdown("#### 1 · Accidental errors vs. targeted attack")
    d = degr[degr["experiment"] != "clean"].copy()
    degr_map = TECH_DEGRADE if tech_mode else PLAIN_DEGRADE
    d["Group"] = [degr_map.get((e, k), f"{e}: {k}") for e, k in zip(d["experiment"], d["kind"])]
    clean_auroc = float(degr[degr["experiment"] == "clean"]["AUROC"].iloc[0])
    clean_spec = float(degr[degr["experiment"] == "clean"]["specificity"].iloc[0])
    d["Alerts lost (%)"] = d["alerts_lost"] * 100
    d["AUROC drop (pts)"] = (clean_auroc - d["AUROC"]) * 100
    d["False-alarm rise (pp)"] = (clean_spec - d["specificity"]) * 100
    d["Budget (%)"] = d["level"] * 100

    g = d.groupby(["Group", "Budget (%)"], as_index=False)[["Alerts lost (%)", "AUROC drop (pts)", "False-alarm rise (pp)"]].mean()
    metric_choice = st.segmented_control(
        "Metric",
        ["Alerts lost (%)", "AUROC drop (pts)", "False-alarm rise (pp)"],
        default="Alerts lost (%)",
        label_visibility="collapsed",
        key="degr_metric",
    )
    metric = metric_choice or "Alerts lost (%)"
    st.altair_chart(
        line_comparison_chart(
            g,
            x="Budget (%):Q",
            y=f"{metric}:Q",
            color="Group:N",
            x_title="Corruption size (% of values altered)",
            y_title=metric,
            tooltip=["Group:N", alt.Tooltip("Budget (%):Q", format=".0f"), alt.Tooltip(f"{metric}:Q", format=".1f")],
        ),
        width="stretch",
        theme=None,
    )
    st.caption("Accidental faults average 3 random seeds. Sensitivity is omitted here because random noise can artificially push raw sensitivity up.")

    rc = d[d["kind"] == "random_direction_control"]
    if len(rc) and rc["AUROC"].max() > clean_auroc + 0.01:
        render_callout(
            "Note on the random-noise control anomaly",
            f"The random-noise control pushes AUROC up to {rc['AUROC'].max():.3f} (vs. {clean_auroc:.3f} clean). "
            "Random noise should not genuinely improve a medical AI; treat that control as unexplained until verified (see Guide & Data).",
            tone="amber",
        )

    st.divider()
    st.markdown("#### 2 · Damage versus getting caught")
    a = att.copy()
    att_map = TECH_ATTACK if tech_mode else PLAIN_ATTACK
    a["Attacker"] = a["kind"].map(att_map).fillna(a["kind"])
    a["Alerts lost (%)"] = a["alerts_lost"] * 100
    a["Rows flagged by checks (%)"] = a["row_detection_any"] * 100
    a["Budget (%)"] = a["level"] * 100
    st.altair_chart(damage_vs_detection_chart(a), width="stretch", theme=None)
    st.caption("Each dot marks an attack budget of 1%, 2%, 5%, 10%, and 20%. Up and to the left means maximum patient harm with minimal detection.")

    st.divider()
    st.markdown("#### 3 · Which sanity check does the catching?")
    k1, k2 = st.columns(2)
    kind_choice = k1.selectbox("Attacker type", list(att_map.values()), index=0, key="check_att_kind")
    inv = {v: k for k, v in att_map.items()}
    lvls = sorted(att["level"].unique())
    lvl = k2.select_slider("Attack budget", options=lvls, value=lvls[-1], format_func=lambda v: f"{v * 100:g}%", key="check_att_lvl")
    row = att[(att["kind"] == inv[kind_choice]) & (att["level"] == lvl)].iloc[0]

    chk_map = TECH_CHECKS if tech_mode else PLAIN_CHECKS
    cols_present = [c for c in chk_map if c in att.columns]
    bar = pd.DataFrame({
        "Check": [chk_map[c] for c in cols_present],
        "Rows flagged (%)": [float(row[c]) * 100 if pd.notna(row[c]) else 0.0 for c in cols_present],
    })
    st.altair_chart(
        horizontal_bar_chart(bar, "Check", "Rows flagged (%)", "Tampered rows flagged (%)"),
        width="stretch",
        theme=None,
    )

    kpis = [
        {"label": "True alerts lost", "value": pct(row["alerts_lost"]), "note": "Sepsis warnings erased", "tone": "coral"},
        {"label": "Any check flags row", "value": pct(row["row_detection_any"]), "note": "Combined rule detection", "tone": "teal"},
    ]
    if "patient_alert_k3" in att.columns:
        kpis.append({"label": "Attacked patients alerted (k=3)", "value": pct(row["patient_alert_k3"]), "note": "3+ flags in 6h window", "tone": "neutral"})
        kpis.append({"label": "Clean false-alarm baseline", "value": pct(row["patient_alert_clean_k3"]), "note": "Same patients untouched", "tone": "neutral"})
    render_kpi_row(kpis)
    if "nudge_kept" in att.columns and pd.notna(row.get("nudge_kept")):
        st.caption(f"The stealth attacker kept **{pct(row['nudge_kept'])}** of its intended edit after shrinking changes to stay under the rules.")

    # Extra drawers integrating unused detection.csv & external.csv
    if not det.empty or not det_clean.empty:
        with st.expander("Accidental mistake detection & tuning the patient alert window (k = 1–6)", expanded=tech_mode):
            if not det_clean.empty:
                c_any = det_clean[det_clean["check"] == "any"]
                c_k3 = det_clean[det_clean["check"] == "alert_rule_k3"]
                if len(c_any) and len(c_k3):
                    st.write(
                        f"On **clean untouched data**, single-row flags fire on **{c_any['rows_flagged_pct'].iloc[0]:.2f}%** of rows "
                        f"(**{c_any['patients_flagged_pct'].iloc[0]:.1f}%** of patients). Requiring **3+ flags within 6 hours (k=3)** "
                        f"lowers clean patient false alarms to **{c_k3['patients_flagged_pct'].iloc[0]:.2f}%**."
                    )
            if not det.empty:
                acc = det[det["experiment"] == "accidental"].groupby(["kind", "level"], as_index=False)[["alerts_lost", "row_detection_any", "patient_alert_k3"]].mean()
                acc["Kind"] = acc["kind"].replace({"decimal_shift": "Decimal shift (10x/0.1x)", "frozen": "Stuck sensor", "drift": "Slow drift"})
                acc["Rate (%)"] = (acc["level"] * 100).round(0)
                acc["Alerts lost (%)"] = (acc["alerts_lost"] * 100).round(1)
                acc["Rows flagged (%)"] = (acc["row_detection_any"] * 100).round(1)
                acc["Patient alert k=3 (%)"] = (acc["patient_alert_k3"] * 100).round(1)
                st.dataframe(acc[["Kind", "Rate (%)", "Alerts lost (%)", "Rows flagged (%)", "Patient alert k=3 (%)"]], hide_index=True, width="stretch")

    if not ext.empty:
        with st.expander("Does this still hold at a completely different hospital? (Hospital Set B check)", expanded=tech_mode):
            eb = ext[ext["kind"] == "tier1_targeted"].copy()
            ea = att[att["kind"] == "tier1_refined"].copy()
            comp_rows = []
            for _, rb in eb.iterrows():
                comp_rows.append({"Hospital": "Hospital B (unseen)", "Budget (%)": rb["level"] * 100, "Alerts lost (%)": rb["alerts_lost"] * 100, "Rows flagged (%)": rb["row_detection_any"] * 100})
            for _, ra in ea.iterrows():
                comp_rows.append({"Hospital": "Hospital A (test)", "Budget (%)": ra["level"] * 100, "Alerts lost (%)": ra["alerts_lost"] * 100, "Rows flagged (%)": ra["row_detection_any"] * 100})
            cdf = pd.DataFrame(comp_rows)
            c1, c2 = st.columns(2)
            with c1:
                st.altair_chart(hospital_transfer_chart(cdf, "Alerts lost (%)", "True alerts lost (%)"), width="stretch", theme=None)
            with c2:
                st.altair_chart(hospital_transfer_chart(cdf, "Rows flagged (%)", "Tampered rows flagged (%)"), width="stretch", theme=None)
            if not ext_clean.empty:
                st.caption("Both vulnerability and low rule-based detection transfer directly to Hospital Set B without any re-tuning.")


# ---------------------------------------------------------------------------
# 4. Outsider Threat
# ---------------------------------------------------------------------------
def render_outsider_threat(data: Dict[str, pd.DataFrame], tech_mode: bool) -> None:
    render_section_intro(
        "Realistic Threat Model",
        "What can an outsider without the hospital's AI do?",
        "Earlier tests assumed an insider who can query the real hospital AI. Here, an outsider trains their own stand-in ('surrogate') "
        "model on public data from another hospital—with zero access to the target AI, labels, or thresholds.",
    )

    real = data["realistic"]
    mvar = data["model_variants"]
    tuned = data["tuned_vs_current"]

    if real.empty:
        render_callout("Results file missing", "Add realistic.csv to the results/ folder to view this section.", tone="amber")
        return

    r = real.copy()
    real_map = TECH_REALISTIC if tech_mode else PLAIN_REALISTIC
    r["Attacker"] = r["kind"].map(real_map).fillna(r["kind"])
    r["Alerts lost (%)"] = r["alerts_lost"] * 100
    r["False-alarm shift (pp)"] = r["false_alarm_change"] * 100
    r["Rows flagged (%)"] = r["row_detection_any"] * 100
    r["Rows changed (%)"] = r["rows_changed"] * 100
    r["Budget (%)"] = r["level"] * 100

    sel_c, lvl_c = st.columns([1.5, 1.0])
    options = [v for v in real_map.values() if v in set(r["Attacker"])] or sorted(r["Attacker"].unique())
    default_idx = min(4, len(options) - 1)
    attacker = sel_c.selectbox("Attacker profile", options, index=default_idx, key="real_att")
    levels = sorted(r["level"].unique())
    level = lvl_c.select_slider("Attack budget", options=levels, value=levels[0], format_func=lambda v: f"{v * 100:g}%", key="real_lvl")

    row_df = r[(r["Attacker"] == attacker) & (r["level"] == level)]
    if not row_df.empty:
        row = row_df.iloc[0]
        render_kpi_row([
            {"label": "True alerts lost", "value": pct(row["alerts_lost"]), "note": "Real hospital alerts erased", "tone": "coral"},
            {"label": "False-alarm change", "value": pp(row["false_alarm_change"]), "note": "Negative = quieter on healthy hours too", "tone": "neutral"},
            {"label": "Rows altered", "value": pct(row["rows_changed"]), "note": "Share of all ICU rows touched", "tone": "neutral"},
            {"label": "Rows flagged by checks", "value": pct(row["row_detection_any"]), "note": "Sanity check detection rate", "tone": "teal"},
        ])

    st.markdown("**All attackers at this budget**")
    table = r[r["level"] == level][["Attacker", "Alerts lost (%)", "False-alarm shift (pp)", "Rows changed (%)", "Rows flagged (%)"]].round(1)
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Alerts lost (%)": st.column_config.ProgressColumn("Alerts lost (%)", format="%.1f%%", min_value=0, max_value=50),
            "Rows flagged (%)": st.column_config.ProgressColumn("Rows flagged (%)", format="%.1f%%", min_value=0, max_value=100),
        },
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Alerts lost as budget grows**")
        st.altair_chart(
            line_comparison_chart(
                r, "Budget (%):Q", "Alerts lost (%):Q", "Attacker:N",
                "Attack size (% of value)", "True alerts lost (%)",
                tooltip=["Attacker:N", alt.Tooltip("Budget (%):Q", format=".0f"), alt.Tooltip("Alerts lost (%):Q", format=".1f")],
                legend_cols=1,
            ),
            width="stretch",
            theme=None,
        )
    with c2:
        st.markdown("**How often sanity checks notice**")
        st.altair_chart(
            line_comparison_chart(
                r, "Budget (%):Q", "Rows flagged (%):Q", "Attacker:N",
                "Attack size (% of value)", "Rows flagged (%)",
                tooltip=["Attacker:N", alt.Tooltip("Budget (%):Q", format=".0f"), alt.Tooltip("Rows flagged (%):Q", format=".1f")],
                legend_cols=1,
            ),
            width="stretch",
            theme=None,
        )
    st.caption("Takeaway: an outsider with a stand-in model causes real damage at small budgets (1%–2%), then hits a ceiling—the largest losses still require insider model access.")

    if not row_df.empty:
        with st.expander("Sensitivity change & 95% confidence interval (read caveat first)", expanded=tech_mode):
            row = row_df.iloc[0]
            st.write(f"Sensitivity change: **{pp(row['sens_change'])}** (95% patient-bootstrap interval: {pp(row['sens_lo'])} to {pp(row['sens_hi'])})")
            st.caption("Careful: broad random-style edits also spike false alarms, which can push raw sensitivity upward. A positive sensitivity shift does not mean the attack helped patients.")

    if not mvar.empty or not tuned.empty:
        with st.expander("Can better AI features, tuning, or adversarial training eliminate fragility?", expanded=tech_mode):
            st.write(
                "Experiments in `scripts/07_improve_model.py` and `scripts/09_tune_model.py` tested richer features, hyperparameter tuning, "
                "noise augmentation, and adversarial training. **None removed the vulnerability:** adversarial training reduced clean AUROC "
                "and made the model jumpier under random noise, while tuning shifted Set A vs. Set B balance without curing 5% attack sensitivity drops."
            )
            if not mvar.empty:
                mv = mvar.copy()
                mv["AUROC"] = mv["AUROC"].round(3)
                mv["AUPRC"] = mv["AUPRC"].round(3)
                mv["Greedy 5% sens Δ (pp)"] = (mv["greedy5_sens_change"] * 100).round(1)
                mv["Noise 5% FA Δ (pp)"] = (mv["noise5_false_alarm_change"] * 100).round(1)
                st.dataframe(mv[["variant", "note", "AUROC", "AUPRC", "Greedy 5% sens Δ (pp)", "Noise 5% FA Δ (pp)"]], hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# 5. Signed Records (Provenance)
# ---------------------------------------------------------------------------
def render_signed_records(data: Dict[str, pd.DataFrame], tech_mode: bool) -> None:
    render_section_intro(
        "Layer 3 Defense",
        "Signed, hash-chained medical records",
        "Each reading is digitally signed at the bedside monitor and linked cryptographically to the previous reading. "
        "It proves data was never altered after capture—though it cannot prove a broken sensor was right.",
    )

    prov = data["provenance"]
    lat = data["provenance_latency"]

    if not lat.empty:
        lr = lat.iloc[0]
        render_kpi_row([
            {"label": "Events benchmarked", "value": f"{int(lr['events_evaluated']):,}", "note": "Real test vital-sign records", "tone": "neutral"},
            {"label": "Signing speed", "value": f"{float(lr['sign_ms_per_record']):.3f} ms", "note": "Ed25519 signature per reading", "tone": "teal"},
            {"label": "Verification speed", "value": f"{float(lr['verify_ms_per_record']):.3f} ms", "note": "Chain + firmware attestation", "tone": "teal"},
            {"label": "Total overhead", "value": f"{float(lr['total_overhead_ms_per_record']):.3f} ms", "note": "Sub-millisecond real-time cost", "tone": "teal"},
        ])

    if prov.empty:
        render_callout("Results file missing", "Add provenance_breach_eval.csv to the results/ folder to view breach scenarios.", tone="amber")
        return

    p = prov.copy()
    prov_map = TECH_PROV if tech_mode else PLAIN_PROV
    p["Scenario"] = p["scenario"].map(prov_map).fillna(p["scenario"])
    summary = p.groupby("Scenario", as_index=False, sort=False)[["stat_row_detection", "provenance_detection", "combined_detection"]].mean()
    melted = summary.melt("Scenario", var_name="Detector", value_name="Detection")
    melted["Detector"] = melted["Detector"].map({
        "stat_row_detection": "Statistical checks only",
        "provenance_detection": "Signed records only",
        "combined_detection": "Combined defense",
    })
    melted["Detection (%)"] = melted["Detection"] * 100
    st.altair_chart(grouped_provenance_chart(melted), width="stretch", theme=None)
    st.caption("Detection rates averaged across attack budgets (0.1% to 20%) in provenance_breach_eval.csv.")

    c1, c2 = st.columns(2)
    with c1:
        render_callout(
            "What signatures stop (4 of 5 scenarios at 100%)",
            "Direct database edits, hacked hospital interface engines, compromised monitor firmware (caught via hardware attestation), "
            "and rogue IT admins rewriting local logs (caught via isolated keys & external anchors).",
            tone="teal",
        )
    with c2:
        render_callout(
            "The physical sensor blind spot (Scenario 3b)",
            "Provenance detects 0% of physical sensor faults because a broken sensor honestly signs its own wrong readings. "
            "Statistical + cross-sensor checks catch 100% of the blatant simulated faults here—though subtle real-world drift is harder.",
            tone="amber",
        )

    missing = [s for s in ["stolen", "forged"] if not p["scenario"].str.contains(s).any()]
    if missing:
        st.info("Note: stolen-key and forged-attestation scenarios are not yet included in provenance_breach_eval.csv.")

    with st.expander("Full per-budget provenance evaluation table", expanded=tech_mode):
        show = p.drop(columns=["Scenario"]).copy()
        for col in ("stat_row_detection", "provenance_detection", "combined_detection"):
            show[col] = (show[col] * 100).round(1)
        st.dataframe(show, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# 6. Guide & Data
# ---------------------------------------------------------------------------
def render_guide_and_data(data: Dict[str, pd.DataFrame], tech_mode: bool) -> None:
    render_section_intro(
        "Transparency & Reference",
        "Honest limits, plain-English glossary, and raw data",
        "Every research boundary, unexplained anomaly, terminology definition, and downloadable table in one quiet place.",
    )

    st.markdown("#### Honest limits & open issues")
    limits = [
        ("One public dataset", "Results come from PhysioNet/CinC 2019 ICU stays (Set A and Set B) and may not generalize to every hospital."),
        ("Simulated attackers", "Edits and sensor faults are generated by code under explicit assumptions; no live hospital system was tested."),
        ("Rules are Draft v0.3", "config/clinical_rules.yaml has not yet been formally reviewed by a clinician (e.g., Magnesium limits await unit checks)."),
        ("Fixed alert threshold", "Alert lines were locked at 90% validation specificity beforehand; different operating points change exact percentages."),
        ("Sensitivity caveat", "Broad noise raises false alarms too, which can artificially lift sensitivity. Prefer 'alerts lost' and 'false-alarm shift'."),
        ("Post-capture protection only", "Digital signatures cannot verify physical sensor accuracy and do not protect against a stolen signing key."),
        ("Synthetic live demo", "The Interactive Lab uses a transparent toy score and synthetic patient to teach the mechanism—it is not clinical evidence."),
        ("Not a medical device", "Project Aegis is a research prototype for studying AI data integrity and is not intended for clinical care."),
    ]
    c1, c2 = st.columns(2)
    for i, (title, body) in enumerate(limits):
        target = c1 if i % 2 == 0 else c2
        with target:
            render_callout(title, body, tone="neutral")

    degr = data["degradation"]
    if not degr.empty and "experiment" in degr:
        clean_auroc = float(degr[degr["experiment"] == "clean"]["AUROC"].iloc[0])
        rc = degr[degr["kind"] == "random_direction_control"]
        if len(rc):
            render_callout(
                f"Open issue: random-noise control raises AUROC (up to {rc['AUROC'].max():.3f} vs. {clean_auroc:.3f} clean)",
                "Random jitter should not improve a clinical model. Because the control perturbs only patients who go on to develop sepsis, "
                "random swings likely create an artificial volatility cue that XGBoost associates with risk. Investigate before quoting this control.",
                tone="amber",
            )

    st.divider()
    st.markdown("#### Plain-English glossary")
    g_col1, g_col2 = st.columns([1.4, 1.6])
    query = g_col1.text_input("Search terms", placeholder="e.g., AUROC, sepsis, signature...", key="glossary_search", label_visibility="collapsed")
    cat_choice = g_col2.pills("Category", ["All", "Medical", "AI & Metrics", "Security & Provenance"], default="All", key="glossary_cat", label_visibility="collapsed")
    cat = cat_choice or "All"

    q = query.strip().lower()
    filtered = [
        item for item in GLOSSARY_ITEMS
        if (cat == "All" or item["category"] == cat)
        and (not q or q in item["term"].lower() or q in item["plain"].lower() or q in item["technical"].lower())
    ]
    gc1, gc2 = st.columns(2)
    for idx, item in enumerate(filtered):
        col = gc1 if idx % 2 == 0 else gc2
        tech_html = f'<div class="aegis-glossary-tech"><strong>Technical:</strong> {html.escape(item["technical"])}</div>' if (tech_mode or q) else ""
        col.markdown(
            f'<div class="aegis-glossary">'
            f'<div class="aegis-glossary-head"><span class="aegis-glossary-term">{html.escape(item["term"])}</span>'
            f'<span class="aegis-glossary-cat">{html.escape(item["category"])}</span></div>'
            f'<div class="aegis-glossary-plain">{html.escape(item["plain"])}</div>'
            f'{tech_html}</div>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("#### Summary report & raw result tables")
    dl1, dl2, _ = st.columns([1.3, 1.2, 2.5])
    dl1.download_button(
        "Download Report (.html)",
        data=build_summary_report_html(data).encode("utf-8"),
        file_name="project_aegis_summary.html",
        mime="text/html",
        key="guide_dl_html",
        width="stretch",
    )
    dl2.download_button(
        "Download Text (.md)",
        data=build_summary_report_md(data).encode("utf-8"),
        file_name="project_aegis_summary.md",
        mime="text/markdown",
        key="guide_dl_md",
        width="stretch",
    )

    pills_html = []
    for key, fname in CSV_FILES.items():
        present = not data[key].empty
        cls = "aegis-pill-ok" if present else "aegis-pill-miss"
        mark = "✓" if present else "○"
        pills_html.append(f'<span class="{cls}">{mark} {html.escape(fname)}</span>')
    st.markdown(f'<div style="margin:0.5rem 0 1rem 0;">{"".join(pills_html)}</div>', unsafe_allow_html=True)

    for key, fname in CSV_FILES.items():
        df_ = data[key]
        if not df_.empty:
            with st.expander(f"{fname} ({len(df_):,} rows)"):
                st.dataframe(df_, hide_index=True, width="stretch")
                st.download_button(
                    f"Download {fname}",
                    df_.to_csv(index=False).encode("utf-8"),
                    file_name=fname,
                    mime="text/csv",
                    key=f"raw_dl_{key}",
                )
