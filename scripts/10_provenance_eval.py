"""
Step 10 (Stage 3 â€” Security & Provenance Evaluation):
Simulates realistic upstream hospital writers and evaluates cryptographic provenance
(Ed25519 signed events + SHA-256 hash chain) alongside statistical plausibility checks
(common.Detector) across four hospital breach scenarios, plus real-time latency benchmarks.

Run:
    python scripts/10_provenance_eval.py
"""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import common as C  # noqa: E402
from aegis_provenance import KeyRegistry, ProvenanceLedger, load_clinical_config  # noqa: E402


# Map vital signs to realistic upstream hospital data producers
SOURCE_MAP: Dict[str, str] = {
    "HR": "bedside_monitor",
    "O2Sat": "bedside_monitor",
    "SBP": "bedside_monitor",
    "MAP": "bedside_monitor",
    "DBP": "bedside_monitor",
    "Resp": "bedside_monitor",
    "Temp": "nurse_workstation",
}


def build_signed_ledger(
    df: pd.DataFrame,
    vitals: List[str],
    allowed_vars: List[str],
    registry: KeyRegistry,
    time_col: str,
) -> Tuple[ProvenanceLedger, float]:
    """
    Ingest a patient dataframe into a signed, hash-chained ProvenanceLedger.
    Returns (ledger, signing_ms_per_record).
    """
    ledger = ProvenanceLedger(registry, allowed_variables=allowed_vars)
    t0 = time.perf_counter()

    for row in df.itertuples(index=False):
        pid = str(getattr(row, "patient_id"))
        ts = str(getattr(row, time_col))
        for v in vitals:
            val = getattr(row, v, np.nan)
            if pd.notna(val):
                src = SOURCE_MAP.get(v, "interface_engine")
                ledger.record_event(pid, v, float(val), ts, src)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_rec = elapsed_ms / len(ledger.events) if ledger.events else 0.0
    return ledger, ms_per_rec


def df_to_lookup(df: pd.DataFrame, vitals: List[str], time_col: str) -> Dict[Tuple[str, str, str], float]:
    """Build (patient_id, timestamp, vital_name) -> value mapping representing live staging DB state."""
    lookup: Dict[Tuple[str, str, str], float] = {}
    for row in df.itertuples(index=False):
        pid = str(getattr(row, "patient_id"))
        ts = str(getattr(row, time_col))
        for v in vitals:
            val = getattr(row, v, np.nan)
            if pd.notna(val):
                lookup[(pid, ts, v)] = float(val)
    return lookup


def eval_combined(
    clean_df: pd.DataFrame,
    attacked_df: pd.DataFrame,
    vitals: List[str],
    det: C.Detector,
    clean_flags: Dict[str, np.ndarray],
    ledger: ProvenanceLedger,
    time_col: str,
    external_anchor: str | None = None,
) -> Dict[str, float]:
    """Compute Statistical-only, Provenance-only, and Combined detection rates on modified cells."""
    # 1. Statistical detection (row-level from common.Detector)
    stat_rep = det.report(attacked_df, clean_df, clean_flags)
    stat_row_det = float(stat_rep["row_detection_any"])

    # Identify rows where at least one vital actually changed
    changed_row_mask = np.zeros(len(clean_df), dtype=bool)
    for v in vitals:
        c_vals = clean_df[v].to_numpy()
        a_vals = attacked_df[v].to_numpy()
        diff = (~np.isnan(c_vals)) & (~np.isnan(a_vals)) & (np.round(c_vals, 6) != np.round(a_vals, 6))
        changed_row_mask |= diff

    n_changed_rows = int(changed_row_mask.sum())

    # 2. Cryptographic provenance verification against current DB values
    db_lookup = df_to_lookup(attacked_df, vitals, time_col)
    ver = ledger.verify_chain(external_anchor_hash=external_anchor, external_values=db_lookup)

    # Map tampered event indices back to (patient_id, timestamp) rows
    tampered_keys = {
        (ledger.events[idx].patient_id, ledger.events[idx].timestamp)
        for idx in ver.tampered_indices
    }
    prov_flagged_rows = np.array([
        (str(pid), str(ts)) in tampered_keys
        for pid, ts in zip(attacked_df["patient_id"], attacked_df[time_col])
    ], dtype=bool)

    # If external anchor failed (Scenario 4 rogue admin), the entire ledger is flagged compromised
    anchor_failed = any(r.get("type") == "EXTERNAL_ANCHOR_MISMATCH" for r in ver.reasons)
    if anchor_failed:
        prov_flagged_rows[:] = True

    stat_flagged_rows = det.detect(attacked_df)["any"]
    combined_flagged_rows = stat_flagged_rows | prov_flagged_rows

    if n_changed_rows > 0:
        prov_det = float(prov_flagged_rows[changed_row_mask].mean())
        comb_det = float(combined_flagged_rows[changed_row_mask].mean())
    else:
        prov_det = 0.0
        comb_det = 0.0

    return {
        "changed_rows": n_changed_rows,
        "stat_row_detection": round(stat_row_det, 4),
        "provenance_detection": round(prov_det, 4),
        "combined_detection": round(comb_det, 4),
        "verify_ms_per_record": round(ver.ms_per_record, 4),
    }


def main() -> None:
    rules_cfg, settings_cfg = load_clinical_config(
        ROOT / "config" / "clinical_rules.yaml",
        ROOT / "config" / "settings.yaml",
    )
    vitals: List[str] = settings_cfg["features"]["vitals"]
    allowed_vars: List[str] = list(rules_cfg["variables"].keys())

    print("Loading cohort and existing ML/statistical baselines from common.py ...")
    exp = C.get_main_model(C.prepare_data())
    train, val, test_raw = exp.parts["train"], exp.parts["val"], exp.parts["test"]
    det = C.Detector(train, val)

    # Use a representative subset of test patients so Ed25519 signing/verification completes in seconds
    rng = np.random.default_rng(settings_cfg["split"]["seed"])
    unique_pids = test_raw["patient_id"].unique()
    sample_pids = rng.choice(unique_pids, size=min(250, len(unique_pids)), replace=False)
    sub_mask = test_raw["patient_id"].isin(sample_pids).to_numpy()
    sub_test = test_raw[sub_mask].reset_index(drop=True)

    time_col = "ICULOS" if "ICULOS" in sub_test.columns else sub_test.columns[0]
    clean_flags = det.detect(sub_test)

    # Register isolated Ed25519 keys per hospital hop
    registry = KeyRegistry()
    for src in ("bedside_monitor", "nurse_workstation", "interface_engine"):
        registry.register_source(src)

    print(f"Signing clean baseline events for {len(sample_pids)} test patients ({len(sub_test)} rows) ...")
    clean_ledger, sign_ms_per_rec = build_signed_ledger(sub_test, vitals, allowed_vars, registry, time_col)
    trusted_external_anchor = clean_ledger.head_hash
    print(f"Signed {len(clean_ledger.events)} vital events | Signing latency: {sign_ms_per_rec:.4f} ms/record")

    # Test subtle (0.1%, 1%, 2%) and large (10%, 20%) perturbation budgets
    budgets = [0.001, 0.01, 0.02, 0.10, 0.20]
    target = C.target_rows(sub_test)
    results = []

    for eps in budgets:
        full_signs = C.attack_signs(exp, eps)
        sub_signs = {col: arr[sub_mask] for col, arr in full_signs.items()}
        attacked_df = C.run_attack(sub_test, eps, sub_signs, target)

        # ------------------------------------------------------------------
        # SCENARIO 1: Direct DB edit after capture (attacker alters DB only)
        # ------------------------------------------------------------------
        m1 = eval_combined(sub_test, attacked_df, vitals, det, clean_flags, clean_ledger, time_col, trusted_external_anchor)
        results.append({"scenario": "1_direct_db_edit", "eps": eps, **m1})

        # ------------------------------------------------------------------
        # SCENARIO 2: Hacked interface engine (attacker signs tampered data
        #             using compromised engine key BEFORE DB storage)
        # ------------------------------------------------------------------
        engine_ledger, _ = build_signed_ledger(attacked_df, vitals, allowed_vars, registry, time_col)
        m2 = eval_combined(sub_test, attacked_df, vitals, det, clean_flags, engine_ledger, time_col, engine_ledger.head_hash)
        results.append({"scenario": "2_hacked_interface_engine", "eps": eps, **m2})

        # ------------------------------------------------------------------
        # SCENARIO 3: Hacked bedside monitor (sensor/device signs falsified
        #             values at initial capture; pre-signing blind spot)
        # ------------------------------------------------------------------
        monitor_ledger, _ = build_signed_ledger(attacked_df, vitals, allowed_vars, registry, time_col)
        m3 = eval_combined(sub_test, attacked_df, vitals, det, clean_flags, monitor_ledger, time_col, monitor_ledger.head_hash)
        results.append({"scenario": "3_hacked_bedside_monitor", "eps": eps, **m3})

        # ------------------------------------------------------------------
        # SCENARIO 4: Rogue IT admin (edits DB + rewrites local log, tested
        #             both WITHOUT and WITH external hash anchor)
        # ------------------------------------------------------------------
        rogue_ledger = copy.deepcopy(clean_ledger)
        # Admin alters DB and tries to recompute local hashes without private keys
        db_lookup = df_to_lookup(attacked_df, vitals, time_col)
        for ev in rogue_ledger.events:
            key = (ev.patient_id, ev.timestamp, ev.vital_name)
            if key in db_lookup:
                ev.value = round(db_lookup[key], 6)
                ev.event_hash = ev.compute_event_hash()

        m4_no_anchor = eval_combined(sub_test, attacked_df, vitals, det, clean_flags, rogue_ledger, time_col, external_anchor=None)
        results.append({"scenario": "4a_rogue_admin_key_isolated", "eps": eps, **m4_no_anchor})

        m4_with_anchor = eval_combined(sub_test, attacked_df, vitals, det, clean_flags, rogue_ledger, time_col, external_anchor=trusted_external_anchor)
        results.append({"scenario": "4b_rogue_admin_with_anchor", "eps": eps, **m4_with_anchor})

    res_df = pd.DataFrame(results)
    out_csv = C.RESULTS_DIR / "provenance_breach_eval.csv"
    res_df.to_csv(out_csv, index=False)

    # Save standalone latency benchmark summary
    lat_df = pd.DataFrame([{
        "events_evaluated": len(clean_ledger.events),
        "sign_ms_per_record": round(sign_ms_per_rec, 4),
        "verify_ms_per_record": round(res_df["verify_ms_per_record"].mean(), 4),
        "total_overhead_ms_per_record": round(sign_ms_per_rec + res_df["verify_ms_per_record"].mean(), 4),
    }])
    lat_csv = C.RESULTS_DIR / "provenance_latency.csv"
    lat_df.to_csv(lat_csv, index=False)

    print("\n=== FOUR HOSPITAL BREACH SCENARIOS: DETECTION COMPARISON ===")
    print(res_df.to_string(index=False))
    print("\n=== REAL-TIME PROVENANCE LATENCY BENCHMARK ===")
    print(lat_df.to_string(index=False))
    print(f"\nSaved results to:\n  - {out_csv}\n  - {lat_csv}")



    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))

        # Panel A: Combined Detection across the 4 Breach Scenarios
        labels = {
            "1_direct_db_edit": "1. Direct DB Edit (Aegis Combined)",
            "2_hacked_interface_engine": "2. Hacked Interface Engine (Stat Floor)",
            "3_hacked_bedside_monitor": "3. Hacked Bedside Monitor (Stat Floor)",
            "4b_rogue_admin_with_anchor": "4. Rogue IT Admin + Anchor (Aegis Combined)",
        }
        markers = {
            "1_direct_db_edit": "o",
            "2_hacked_interface_engine": "s",
            "3_hacked_bedside_monitor": "^",
            "4b_rogue_admin_with_anchor": "D",
        }
        for scen, label in labels.items():
            sub = res_df[res_df["scenario"] == scen].sort_values("eps")
            ax[0].plot(sub["eps"], sub["combined_detection"], marker=markers[scen], label=label)

        stat_only = res_df[res_df["scenario"] == "1_direct_db_edit"].sort_values("eps")
        ax[0].plot(stat_only["eps"], stat_only["stat_row_detection"], linestyle="--", color="black", label="Statistical Checks Only")
        ax[0].set(
            title="Tamper Detection by Breach Scenario & Budget",
            xlabel="Perturbation Budget (eps)",
            ylabel="Share of Tampered Rows Caught",
            ylim=(-0.05, 1.08),
        )
        ax[0].grid(alpha=0.3)
        ax[0].legend(fontsize=7.5, loc="center right")

        # Panel B: Per-Record Cryptographic Overhead (ms/record)
        s_ms = float(lat_df["sign_ms_per_record"].iloc[0])
        v_ms = float(lat_df["verify_ms_per_record"].iloc[0])
        tot_ms = float(lat_df["total_overhead_ms_per_record"].iloc[0])
        bars = ax[1].bar(
            ["Ed25519 Sign", "Chain + Sig Verify", "Total Overhead"],
            [s_ms, v_ms, tot_ms],
            color=["#2b5c8f", "#3a8f6e", "#1f3b5c"],
        )
        ax[1].set(
            title="Real-Time Provenance Overhead (46,790 Events)",
            ylabel="Latency (ms / record)",
            ylim=(0, max(tot_ms * 1.35, 0.2)),
        )
        ax[1].grid(axis="y", alpha=0.3)
        for b in bars:
            h = b.get_height()
            ax[1].text(b.get_x() + b.get_width() / 2, h + 0.004, f"{h:.4f} ms", ha="center", va="bottom", fontsize=9)

        plt.tight_layout()
        fig_path = C.RESULTS_DIR / "provenance_breach_eval.png"
        plt.savefig(fig_path, dpi=150)
        print(f"  - {fig_path}")
    except ImportError:
        pass

if __name__ == "__main__":
    main()



