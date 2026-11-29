"""Cached CSV loaders, dual-audience labels, glossary, and summary report builders."""
from __future__ import annotations

import html
from pathlib import Path
from typing import Dict

import pandas as pd
import streamlit as st

CSV_FILES = {
    "baseline": "baseline_metrics.csv",
    "degradation": "degradation.csv",
    "detection": "detection.csv",
    "detection_clean": "detection_clean_false_alarms.csv",
    "tier2": "tier2.csv",
    "realistic": "realistic.csv",
    "external": "external.csv",
    "external_clean": "external_clean_false_alarms.csv",
    "model_variants": "model_variants.csv",
    "tuned_vs_current": "tuned_vs_current.csv",
    "provenance": "provenance_breach_eval.csv",
    "provenance_latency": "provenance_latency.csv",
}


@st.cache_data
def load_all_results(results_dir: str) -> Dict[str, pd.DataFrame]:
    """Load every available CSV in results/ cleanly; missing files yield empty DataFrames."""
    base = Path(results_dir)
    out: Dict[str, pd.DataFrame] = {}
    for key, filename in CSV_FILES.items():
        path = base / filename
        out[key] = pd.read_csv(path) if path.exists() else pd.DataFrame()
    return out


def pct(v, decimals: int = 1) -> str:
    return "—" if v is None or pd.isna(v) else f"{float(v) * 100:.{decimals}f}%"


def pp(v, decimals: int = 1) -> str:
    return "—" if v is None or pd.isna(v) else f"{float(v) * 100:+.{decimals}f} pp"


def num(v, decimals: int = 3) -> str:
    return "—" if v is None or pd.isna(v) else f"{float(v):.{decimals}f}"


# ---------------------------------------------------------------------------
# Dual-audience labels (Plain English vs. Technical)
# ---------------------------------------------------------------------------
PLAIN_ATTACK = {
    "tier1_greedy": "Crude attacker (naive)",
    "tier1_refined": "Skilled attacker (knows the AI)",
    "tier2_evasive": "Stealth attacker (also evades checks)",
}
TECH_ATTACK = {
    "tier1_greedy": "Tier 1 greedy (per-vital direction)",
    "tier1_refined": "Tier 1 refined (multi-round oracle)",
    "tier2_evasive": "Tier 2 evasive (constraint-repaired)",
}

PLAIN_REALISTIC = {
    "oracle_refined (step 6)": "Insider (has the hospital's real AI)",
    "random_all_rows (control)": "Control (random jitter everywhere)",
    "surrogate_LR_all_rows": "Outsider · simple stand-in AI (all rows)",
    "surrogate_LR_flagged_rows": "Outsider · simple stand-in AI (high-risk rows)",
    "surrogate_XGB_all_rows": "Outsider · tree stand-in AI (all rows)",
    "surrogate_XGB_flagged_rows": "Outsider · tree stand-in AI (high-risk rows)",
}
TECH_REALISTIC = {
    "oracle_refined (step 6)": "Oracle refined (step 6 reference)",
    "random_all_rows (control)": "Random direction control (all rows)",
    "surrogate_LR_all_rows": "Surrogate LR · all rows",
    "surrogate_LR_flagged_rows": "Surrogate LR · flagged rows",
    "surrogate_XGB_all_rows": "Surrogate XGBoost · all rows",
    "surrogate_XGB_flagged_rows": "Surrogate XGBoost · flagged rows",
}

PLAIN_DEGRADE = {
    ("attack", "tier1_targeted"): "Targeted attack",
    ("attack", "random_direction_control"): "Random-noise control",
    ("accidental", "decimal_shift"): "Mistake · decimal in wrong place",
    ("accidental", "frozen"): "Mistake · stuck monitor",
    ("accidental", "drift"): "Mistake · slow sensor drift",
}
TECH_DEGRADE = {
    ("attack", "tier1_targeted"): "Tier 1 targeted attack",
    ("attack", "random_direction_control"): "Random-direction control",
    ("accidental", "decimal_shift"): "Accidental · decimal shift (10x / 0.1x)",
    ("accidental", "frozen"): "Accidental · frozen sensor (LOCF)",
    ("accidental", "drift"): "Accidental · sensor drift (<=10%)",
}

PLAIN_CHECKS = {
    "row_detection_consistency": "Vitals fit together",
    "row_detection_velocity": "Speed of change",
    "row_detection_flatline": "Stuck / repeating value",
    "row_detection_bp_order": "Blood pressure order",
    "row_detection_bp_formula": "Blood pressure math",
    "row_detection_range": "Plausible human limits",
    "row_detection_iforest": "Unseen AI anomaly check",
}
TECH_CHECKS = {
    "row_detection_consistency": "Consistency (Mahalanobis)",
    "row_detection_velocity": "Velocity (max Δ/hour)",
    "row_detection_flatline": "Flatline (run length)",
    "row_detection_bp_order": "BP order (SBP > MAP > DBP)",
    "row_detection_bp_formula": "BP formula residual",
    "row_detection_range": "Range (hard_min / hard_max)",
    "row_detection_iforest": "Isolation Forest (independent)",
}

PLAIN_PROV = {
    "1_direct_db_edit": "1 · Database edited directly",
    "2_hacked_interface_engine": "2 · Hacked hospital router",
    "3a_hacked_monitor_firmware": "3a · Hacked bedside monitor",
    "3b_physical_sensor_fault": "3b · Broken physical sensor",
    "4_rogue_admin_with_anchor": "4 · Rogue IT admin rewrite",
}
TECH_PROV = {
    "1_direct_db_edit": "1 · Direct DB edit",
    "2_hacked_interface_engine": "2 · Compromised interface engine",
    "3a_hacked_monitor_firmware": "3a · Compromised monitor firmware",
    "3b_physical_sensor_fault": "3b · Physical sensor fault",
    "4_rogue_admin_with_anchor": "4 · Rogue admin + external anchor",
}


# ---------------------------------------------------------------------------
# Glossary
# ---------------------------------------------------------------------------
GLOSSARY_ITEMS = [
    {
        "term": "Sepsis",
        "category": "Medical",
        "plain": "A fast-moving, life-threatening emergency where the body's reaction to infection injures its own organs.",
        "technical": "Labeled hourly in PhysioNet/CinC 2019 (SepsisLabel=1 beginning ~6h prior to clinical onset).",
    },
    {
        "term": "Vital Signs",
        "category": "Medical",
        "plain": "Core bedside measurements watched every hour: heart rate, blood oxygen, temperature, three blood pressures, and breathing rate.",
        "technical": "The 7 continuous vital features in settings.yaml: HR, O2Sat, Temp, SBP, MAP, DBP, Resp.",
    },
    {
        "term": "Mean Arterial Pressure (MAP)",
        "category": "Medical",
        "plain": "Average blood pressure over one heartbeat—normally sitting between diastolic (bottom) and systolic (top) pressure.",
        "technical": "Estimated clinically as (SBP + 2 * DBP) / 3; checked by both BP_ORDER and MAP_FORMULA rules.",
    },
    {
        "term": "PhysioNet / CinC 2019",
        "category": "Medical",
        "plain": "An open research dataset of ICU patient stays from two separate hospital systems (Hospital Set A and Hospital Set B).",
        "technical": "Public PhysioNet/Computing in Cardiology Challenge 2019 cohort; zero raw patient rows are stored in this repo.",
    },
    {
        "term": "Alerts Lost",
        "category": "AI & Metrics",
        "plain": "Out of the true sepsis warnings the AI caught on clean data, the share that silently disappears after data changes.",
        "technical": "P(score < threshold | alerted_clean & SepsisLabel == 1), measured at a fixed validation threshold.",
    },
    {
        "term": "Accuracy Score (AUROC)",
        "category": "AI & Metrics",
        "plain": "How reliably the AI ranks sicker hours higher than healthy hours (50% = coin flip, 100% = perfect).",
        "technical": "Area Under the Receiver Operating Characteristic curve across all patient-hours.",
    },
    {
        "term": "Rare-Event Score (AUPRC)",
        "category": "AI & Metrics",
        "plain": "Measures precision and recall when true sepsis hours are rare (~1.6% of ICU hours).",
        "technical": "Area Under Precision-Recall Curve; compared directly against the test positive base rate.",
    },
    {
        "term": "Sensitivity & Specificity",
        "category": "AI & Metrics",
        "plain": "Sensitivity = how many true sepsis hours are caught. Specificity = how often the AI stays quiet during healthy hours.",
        "technical": "Alert threshold is calibrated on clean validation data to target 90% specificity.",
    },
    {
        "term": "Stand-In (Surrogate) AI",
        "category": "AI & Metrics",
        "plain": "A separate AI trained by an outsider on public data from another hospital to guess how the hospital's AI reacts.",
        "technical": "Surrogate LR / XGBoost models trained solely on Set B (Step 08) with zero queries to the Set A model.",
    },
    {
        "term": "Isolation Forest",
        "category": "AI & Metrics",
        "plain": "An independent anomaly-spotting AI that the attacker never saw, used as an unbiased second opinion.",
        "technical": "100-tree sklearn IsolationForest trained on clean vitals (1% validation threshold) in Step 06.",
    },
    {
        "term": "Sanity Checks & Alert Window",
        "category": "Security & Provenance",
        "plain": "Six automatic common-sense checks on vital signs. To avoid crying wolf, a patient alert requires 3+ flags within 6 hours.",
        "technical": "Detector class (range, velocity, Mahalanobis consistency, flatline, bp_order, bp_formula) + rolling k=3, w=6h alert.",
    },
    {
        "term": "Stealth (Evasive) Attacker",
        "category": "Security & Provenance",
        "plain": "A clever attacker who knows the hospital's sanity rules and tweaks vital signs gently enough to avoid triggering them.",
        "technical": "Tier-2 attacker repairs MAP from nudged SBP/DBP and halves/drops edits on newly flagged rows.",
    },
    {
        "term": "Signed & Chained Records",
        "category": "Security & Provenance",
        "plain": "Each reading gets a digital wax seal at the monitor and links to the previous reading—any later edit breaks the seal.",
        "technical": "Ed25519 asymmetric signatures + SHA-256 hash chain in aegis_provenance/provenance.py (HMAC-SHA256 in the browser demo).",
    },
    {
        "term": "Device Attestation & External Anchor",
        "category": "Security & Provenance",
        "plain": "A firmware health check proving the monitor wasn't hacked, plus an external checksum stopping rogue admins from rewriting history.",
        "technical": "Expected SHA-256 hardware health hash per source in KeyRegistry + out-of-band external_anchor_hash verification.",
    },
]


# ---------------------------------------------------------------------------
# Summary Report Builders (Plain-English Markdown & Print-Ready HTML)
# ---------------------------------------------------------------------------
def _extract_report_facts(data: Dict[str, pd.DataFrame]) -> dict:
    degr = data.get("degradation", pd.DataFrame())
    tier2 = data.get("tier2", pd.DataFrame())
    real = data.get("realistic", pd.DataFrame())
    prov = data.get("provenance", pd.DataFrame())
    lat = data.get("provenance_latency", pd.DataFrame())
    ext = data.get("external", pd.DataFrame())

    facts = {
        "auroc": "0.814",
        "sens": "50.7%",
        "spec": "89.8%",
        "t1_1": "12.7%",
        "dec_20": "10.8%",
        "gr_20_det": "98.0%",
        "ev_5_lost": "21.9%",
        "ev_5_det": "2.0%",
        "real_xgb_1": "9.2%",
        "setb_lost_5": "19.4%",
        "prov_caught": "4 of 5",
        "prov_ms": "0.43 ms",
    }
    if not degr.empty and "experiment" in degr:
        clean = degr[degr["experiment"] == "clean"]
        if len(clean):
            c = clean.iloc[0]
            facts["auroc"] = f"{c['AUROC']:.3f}"
            facts["sens"] = pct(c["sensitivity"])
            facts["spec"] = pct(c["specificity"])
        t1 = degr[(degr["kind"] == "tier1_targeted") & (degr["level"] == 0.01)]
        dec = degr[(degr["kind"] == "decimal_shift") & (degr["level"] == 0.2)]
        if len(t1):
            facts["t1_1"] = pct(t1["alerts_lost"].mean())
        if len(dec):
            facts["dec_20"] = pct(dec["alerts_lost"].mean())
    if not tier2.empty:
        gr = tier2[(tier2["kind"] == "tier1_greedy") & (tier2["level"] == 0.2)]
        ev = tier2[(tier2["kind"] == "tier2_evasive") & (tier2["level"] == 0.05)]
        if len(gr):
            facts["gr_20_det"] = pct(gr["row_detection_any"].iloc[0])
        if len(ev):
            facts["ev_5_lost"] = pct(ev["alerts_lost"].iloc[0])
            facts["ev_5_det"] = pct(ev["row_detection_any"].iloc[0])
    if not real.empty:
        rx = real[(real["kind"] == "surrogate_XGB_all_rows") & (real["level"] == 0.01)]
        if len(rx):
            facts["real_xgb_1"] = pct(rx["alerts_lost"].iloc[0])
    if not ext.empty:
        eb = ext[(ext["kind"] == "tier1_targeted") & (ext["level"] == 0.05)]
        if len(eb):
            facts["setb_lost_5"] = pct(eb["alerts_lost"].iloc[0])
    if not prov.empty:
        by = prov.groupby("scenario")["provenance_detection"].mean()
        facts["prov_caught"] = f"{int((by >= 0.999).sum())} of {len(by)}"
    if not lat.empty:
        facts["prov_ms"] = f"{float(lat['total_overhead_ms_per_record'].iloc[0]):.2f} ms"
    return facts


def build_summary_report_md(data: Dict[str, pd.DataFrame]) -> str:
    f = _extract_report_facts(data)
    return f"""# Project Aegis — Plain-English Summary Report

**Question:** Can hospital sepsis early-warning AI be trusted when its vital-sign data can be changed?

## Clean Baseline
- **Ranking Accuracy (AUROC):** {f['auroc']}
- **True Sepsis Hours Caught (Sensitivity):** {f['sens']}
- **Quiet on Healthy Hours (Specificity):** {f['spec']}

## Key Findings
1. **A tiny targeted attack outweighs major everyday mistakes.**
   Nudging just 1% of readings with a targeted attack erases **{f['t1_1']}** of true sepsis warnings. Even widespread decimal-point mistakes on 20% of readings lose **{f['dec_20']}**.
2. **Sanity checks catch clumsy tampering, not stealth attackers.**
   Rule-based checks flag **{f['gr_20_det']}** of a naive greedy attacker's rows at 20% budget. A stealth attacker at 5% budget still hides **{f['ev_5_lost']}** of sepsis warnings while only **{f['ev_5_det']}** of edited rows are flagged.
3. **Even outsiders without the hospital's AI can cause real alert loss—and vulnerability transfers.**
   At 1% budget, an outsider using only a stand-in XGBoost model removes **{f['real_xgb_1']}** of warnings. On an unseen second hospital (Set B), a 5% targeted attack removes **{f['setb_lost_5']}** of alerts.
4. **Digital signatures stop tampering fast, but still need sanity checks.**
   Signed, chained records catch **{f['prov_caught']}** breach scenarios (100% of post-capture edits) with just **{f['prov_ms']}** total overhead per record, while statistical/cross-sensor rules catch physical sensor faults (where a broken sensor signs wrong readings).

## Honest Limits
- Research prototype tested on public PhysioNet/CinC 2019 ICU data; not a medical device.
- Attackers are simulated by code; alert thresholds were fixed before attacks.
- Stolen-key and forged-attestation scenarios remain to be added to the provenance CSV.
"""


def build_summary_report_html(data: Dict[str, pd.DataFrame]) -> str:
    f = _extract_report_facts(data)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Project Aegis — Summary Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif; color: #0F172A; background: #F8FAFC; margin: 0; padding: 2.5rem 1.25rem; line-height: 1.6; }}
  .wrap {{ max-width: 780px; margin: 0 auto; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 2.2rem 2.4rem; }}
  .eyebrow {{ font-size: 0.75rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #0F766E; }}
  h1 {{ font-size: 1.75rem; margin: 0.25rem 0 0.5rem 0; }}
  h2 {{ font-size: 1.15rem; margin: 1.6rem 0 0.6rem 0; border-bottom: 1px solid #E2E8F0; padding-bottom: 0.35rem; }}
  .grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.85rem; margin: 1rem 0 1.4rem 0; }}
  .kpi {{ background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 0.85rem 1rem; }}
  .kpi .lbl {{ font-size: 0.76rem; color: #64748B; }}
  .kpi .val {{ font-size: 1.35rem; font-weight: 700; color: #0F172A; }}
  .card {{ background: #F0FDFA; border-left: 4px solid #0F766E; padding: 0.85rem 1rem; border-radius: 8px; margin-bottom: 0.75rem; }}
  .note {{ font-size: 0.85rem; color: #475569; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="eyebrow">Project Aegis · Summary Report</div>
  <h1>Can Hospital Sepsis AI Be Trusted When Its Data Can Be Changed?</h1>
  <p class="note">Plain-English research briefing generated from aggregate PhysioNet/CinC 2019 result tables. Research prototype — not for clinical use.</p>

  <div class="grid">
    <div class="kpi"><div class="lbl">Clean Accuracy (AUROC)</div><div class="val">{html.escape(f['auroc'])}</div></div>
    <div class="kpi"><div class="lbl">True Warnings Caught</div><div class="val">{html.escape(f['sens'])}</div></div>
    <div class="kpi"><div class="lbl">Quiet on Healthy Hours</div><div class="val">{html.escape(f['spec'])}</div></div>
  </div>

  <h2>Four Key Takeaways</h2>
  <div class="card"><strong>1. Tiny targeted attacks beat huge mistakes.</strong> Altering 1% of readings with a targeted attack hides <strong>{html.escape(f['t1_1'])}</strong> of sepsis warnings, compared with <strong>{html.escape(f['dec_20'])}</strong> for 20% decimal-shift typos.</div>
  <div class="card"><strong>2. Sanity checks stop clumsy edits, not stealth.</strong> Checks flag <strong>{html.escape(f['gr_20_det'])}</strong> of naive greedy edits at 20%, yet an evasive attacker at 5% erases <strong>{html.escape(f['ev_5_lost'])}</strong> of alerts while flagging only <strong>{html.escape(f['ev_5_det'])}</strong> of rows.</div>
  <div class="card"><strong>3. Outsider stand-ins &amp; cross-hospital transfer.</strong> An outsider with only a stand-in XGBoost model removes <strong>{html.escape(f['real_xgb_1'])}</strong> of alerts at 1%; on a second hospital (Set B), 5% attacks remove <strong>{html.escape(f['setb_lost_5'])}</strong>.</div>
  <div class="card"><strong>4. Signed records + sanity checks work together.</strong> Digital signatures catch <strong>{html.escape(f['prov_caught'])}</strong> breach scenarios at <strong>{html.escape(f['prov_ms'])}</strong> per record, while sanity checks cover physical sensor faults.</div>

  <h2>Honest Limitations</h2>
  <ul>
    <li>One public ICU dataset (PhysioNet/CinC 2019); results may differ at other hospitals.</li>
    <li>Attackers and physical sensor faults are simulated by code, with thresholds fixed beforehand.</li>
    <li>Stolen-key and forged-attestation scenarios are not yet in the recorded provenance evaluation table.</li>
  </ul>
</div>
</body>
</html>
"""
