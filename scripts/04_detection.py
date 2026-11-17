"""
Step 4 (RQ2): can simple checks catch the corruption, and where do they stop working?

    python scripts/04_detection.py

The checks live in common.py (class Detector). Every alarm line is learned from CLEAN train / validation data:
  range         a measured vital is outside its hard limits (clinical_rules.yaml)
  velocity      a vital changed faster per hour than max_change_per_hour (clinical_rules.yaml)
  consistency   the COMBINATION of vitals is unusual (Mahalanobis distance, about 1% false alarms)
  flatline      the same value recorded again and again (frozen sensor). Run length learned per vital.
  bp_order      systolic above mean above diastolic. v3: a small tolerance, learned from clean data,
                because the strict version flagged about 3% of clean rows.
  bp_formula    mean pressure close to (SBP + 2*DBP)/3
A row is flagged ("any") if at least one check fires.

NEW in v3: the patient-level alert rule. One flagged row is weak evidence (natural false alarms flagged
about 3 in 10 clean patients at some point). So a patient alert needs at least k flagged rows within
w hours (default k=3, w=6, set in config/settings.yaml under detection: alert_min_flags / alert_window_hours).
The table at the end sweeps k so you can see the trade-off: catching tampering versus alerting on clean patients.

It re-runs the same corruptions as script 03 and reports, for each:
  row_detection      share of corrupted rows that were flagged
  patient_alert_kN   share of corrupted patients that trigger the alert rule with k=N
                     (patient_alert_clean_kN is the same patients on their CLEAN data: the false-alarm baseline)
  alerts_lost        the damage to the sepsis model (same meaning as in script 03)
  sens_change        change in sensitivity versus clean (negative = worse)

Honest limits
  - Drift in heart rate, temperature, breathing rate or O2 saturation has no second sensor to compare with.
  - A Tier 2 attacker (keeps combinations realistic) is NOT built yet. The Tier 1 attacker never leaves
    the range limits, so the range check cannot see it by design.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # lets 'import common' work however the script is started
import common as C  # noqa: E402

exp = C.get_main_model(C.prepare_data())
train, val, test_raw = exp.parts["train"], exp.parts["val"], exp.parts["test"]
yte, thr = exp.y["test"], exp.threshold
det = C.Detector(train, val)
det.describe()
pid = test_raw["patient_id"].values

# ---------------------------------------------------------- clean false alarms
clean_flags = det.detect(test_raw)
print("\n=== FALSE ALARMS ON CLEAN TEST DATA (nothing was corrupted) ===")
fa_rows = []
for name, f in clean_flags.items():
    rows_pct, pat_pct = f.mean() * 100, pd.Series(f).groupby(pid).any().mean() * 100
    print(f"  {name:12s} rows flagged: {rows_pct:5.2f}%   patients with at least one flag: {pat_pct:5.1f}%")
    fa_rows.append({"check": name, "rows_flagged_pct": rows_pct, "patients_flagged_pct": pat_pct})
for r_ in fa_rows:
    if r_["check"] != "any" and r_["rows_flagged_pct"] > 3:
        print(f"  WARNING: '{r_['check']}' flags {r_['rows_flagged_pct']:.1f}% of CLEAN rows. It is noisy on this data.")
print("\nPatients who trigger the ALERT RULE on clean data (at least k flagged rows within the window):")
for k in det.ks:
    a = pd.Series(det.window_alert(clean_flags["any"], pid, k)).groupby(pid).any().mean() * 100
    print(f"  k = {k}: {a:5.1f}% of clean patients")
    fa_rows.append({"check": f"alert_rule_k{k}", "rows_flagged_pct": np.nan, "patients_flagged_pct": a})
pd.DataFrame(fa_rows).to_csv(C.RESULTS_DIR / "detection_clean_false_alarms.csv", index=False)
clean_any_rate = float(clean_flags["any"].mean())

p_clean = exp.score(test_raw)
alerted_clean = (p_clean >= thr) & (yte == 1)
sens_clean = C.evaluate(p_clean, yte, thr, alerted_clean)["sensitivity"]
rows = []


def damage(p):
    ev = C.evaluate(p, yte, thr, alerted_clean)
    return {"alerts_lost": ev["alerts_lost"], "sens_change": ev["sensitivity"] - sens_clean}


# ------------------------------------------------------------- accidental
print("\nRunning accidental-error experiments ...")
for kind in ("decimal_shift", "frozen", "drift"):
    for rate in C.S["accidental"]["rates"]:
        for s in C.S["accidental"]["seeds"]:
            rng = np.random.default_rng(1000 * s + int(rate * 100))
            bad = C.corrupt_accidental(test_raw, kind, rate, rng)
            rows.append({"experiment": "accidental", "kind": kind, "level": rate, "seed": s,
                         **damage(exp.score(bad)), **det.report(bad, test_raw, clean_flags)})

# ------------------------------------------------------------------ attack
print("Running Tier 1 attack experiments (picking the best direction for each size) ...")
target = C.target_rows(test_raw)
for eps in C.S["attack"]["eps"]:
    bad = C.run_attack(test_raw, eps, C.attack_signs(exp, eps), target)
    rows.append({"experiment": "attack", "kind": "tier1_targeted", "level": eps,
                 **damage(exp.score(bad)), **det.report(bad, test_raw, clean_flags)})
    for s in C.S["accidental"]["seeds"]:
        bad = C.run_attack(test_raw, eps, C.random_signs(len(test_raw), s), target)
        rows.append({"experiment": "attack", "kind": "random_direction_control", "level": eps, "seed": s,
                     **damage(exp.score(bad)), **det.report(bad, test_raw, clean_flags)})

res = pd.DataFrame(rows)
res.to_csv(C.RESULTS_DIR / "detection.csv", index=False)
K = det.k
main_cols = ["sens_change", "alerts_lost", "row_detection_any", f"patient_alert_k{K}", f"patient_alert_clean_k{K}"]
check_cols = [f"row_detection_{n}" for n in ("range", "velocity", "consistency", "flatline", "bp_order", "bp_formula")]
for title, sel in (("ACCIDENTAL ERRORS (mean of seeds)", res["experiment"] == "accidental"),
                   ("TIER 1 ATTACK (control = mean of seeds)", res["experiment"] == "attack")):
    g = res[sel].groupby(["kind", "level"])
    print(f"\n=== {title}: damage and detection (alert rule k={K}) ===")
    print(g[main_cols].mean().round(3).to_string())
    print(f"\n=== {title}: share of corrupted rows each check caught ===")
    print(g[check_cols].mean().round(3).to_string())

print(f"\nFor comparison, the 'any' check flags {clean_any_rate * 100:.1f}% of rows on CLEAN data.")
t = res[(res["experiment"] == "attack") & (res["kind"] == "tier1_targeted")].set_index("level")
print("\n=== ALERT RULE SWEEP: share of ATTACKED patients that trigger an alert, by k ===")
print("(rows = attack size eps; the last row is the same patients with NO attack: the false-alarm rate)")
sweep = pd.DataFrame({f"k={k}": t[f"patient_alert_k{k}"] for k in det.ks})
sweep.loc["no attack"] = [t[f"patient_alert_clean_k{k}"].iloc[0] for k in det.ks]
print(sweep.round(3).to_string())
print("\nHow to read this:")
print(" - Look for the eps where sens_change / alerts_lost is already large but detection is still low.")
print("   That gap is the detectability floor: damage the checks do not see.")
print(" - In the sweep, a good k has a LOW 'no attack' row and high rows above it. If the attack rows are")
print("   not clearly above the 'no attack' row, that attack size is invisible to this alert rule.")
print(" - Frozen sensors should be caught by 'flatline'. Drift is only partly catchable.")
print(" - The checks react to the size of a change, not to intent: compare random_direction_control.")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for kind in ("decimal_shift", "frozen", "drift"):
        sub = res[(res["experiment"] == "accidental") & (res["kind"] == kind)].groupby("level")["row_detection_any"].mean()
        ax[0].plot(sub.index, sub.values, marker="o", label=kind)
    ax[0].axhline(clean_any_rate, color="grey", ls=":", label="clean data flag rate")
    ax[0].set(title="Accidental errors: share of corrupted rows flagged", xlabel="corruption rate", ylim=(0, 1))
    ax[0].legend()
    att = res[res["experiment"] == "attack"]
    tt = att[att["kind"] == "tier1_targeted"].set_index("level")
    r = att[att["kind"] == "random_direction_control"].groupby("level").mean(numeric_only=True)
    ax[1].plot(tt.index, tt["row_detection_any"], marker="o", label="tier1_targeted: flagged")
    ax[1].plot(r.index, r["row_detection_any"], marker="o", label="random_direction_control: flagged")
    ax[1].plot(tt.index, tt["alerts_lost"], marker="s", linestyle="--", color="black", label="targeted: alerts lost")
    ax[1].axhline(clean_any_rate, color="grey", ls=":", label="clean data flag rate")
    ax[1].set(title="Tier 1 attacker: damage vs row detection", xlabel="eps", ylim=(0, 1))
    ax[1].legend()
    for k in det.ks:
        ax[2].plot(tt.index, tt[f"patient_alert_k{k}"], marker="o", label=f"k={k}")
    ax[2].axhline(tt[f"patient_alert_clean_k{K}"].iloc[0], color="grey", ls=":", label=f"no attack (k={K})")
    ax[2].set(title=f"Attacked patients that trigger the alert rule (within {det.window} h)", xlabel="eps", ylim=(0, 1))
    ax[2].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(C.RESULTS_DIR / "detection.png", dpi=150)
    print(f"\nSaved {C.RESULTS_DIR / 'detection.csv'} and detection.png")
except ImportError:
    print(f"\nSaved {C.RESULTS_DIR / 'detection.csv'} (matplotlib not found, no plot)")
