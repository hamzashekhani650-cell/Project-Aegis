"""
Step 11: is the random-noise control built fairly?  (tests the open issue in the thesis, Section 5.8)

    python scripts/11_control_check.py

Why this exists
  In script 03 the random-direction control changes ONLY the rows of patients who go on to develop sepsis.
  Random noise that appears only on future-sepsis patients can make them look more volatile (the model uses
  6-hour change features), which can RAISE their risk score and push AUROC up. That would be an artefact of
  how the control was built, not a property of the model.

What it does
  Runs the same random-direction noise (same sizes, same seeds) on three different sets of rows:
    A. future_sepsis_patients   (what script 03 does now)
    B. all_rows                 (every patient: the fair control)
    C. non_sepsis_patients      (the opposite of A)
  and reports AUROC, AUPRC, alerts lost (with a 95% interval from resampling patients), specificity,
  sensitivity change and the change in false alarms.

How to read it
  - If A raises AUROC above the clean value but B and C do not, the earlier result was a construction
    artefact. Say so in the thesis and use B as the control from now on.
  - If B ALSO raises AUROC, the model really reacts to noise and we have a new finding to explain.
Saves results/control_check.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

exp = C.get_main_model(C.prepare_data())
test_raw, yte = exp.parts["test"], exp.y["test"]
thr = exp.threshold
pids = test_raw["patient_id"].values
p_clean = exp.score(test_raw)
alerted_clean = (p_clean >= thr) & (yte == 1)
fa_clean = float((p_clean[yte == 0] >= thr).mean())
sepsis_pat = C.target_rows(test_raw)          # True for every row of a patient who develops sepsis
masks = {
    "future_sepsis_patients (as in script 03)": sepsis_pat,
    "all_rows (fair control)": np.ones(len(test_raw), bool),
    "non_sepsis_patients": ~sepsis_pat,
}

# patient-level counts, so the bootstrap for 'alerts lost' is fast
upid, inv = np.unique(pids, return_inverse=True)
n_alerted = np.bincount(inv, weights=alerted_clean.astype(float), minlength=len(upid))


def alerts_lost_ci(p, n_boot=None, seed=0):
    """Alerts lost with a 95% interval from resampling whole patients."""
    n_boot = n_boot or C.S["evaluation"]["n_bootstrap"]
    lost_rows = alerted_clean & (p < thr)
    n_lost = np.bincount(inv, weights=lost_rows.astype(float), minlength=len(upid))
    est = n_lost.sum() / n_alerted.sum()
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(upid), len(upid))
        d = n_alerted[pick].sum()
        if d > 0:
            vals.append(n_lost[pick].sum() / d)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(est), float(lo), float(hi)


def describe(p):
    ev = C.evaluate(p, yte, thr, alerted_clean)
    lost, lo, hi = alerts_lost_ci(p)
    return {"AUROC": ev["AUROC"], "AUPRC": ev["AUPRC"], "specificity": ev["specificity"],
            "sensitivity": ev["sensitivity"], "alerts_lost": lost, "alerts_lost_lo": lo, "alerts_lost_hi": hi,
            "false_alarm_change": float((p[yte == 0] >= thr).mean()) - fa_clean}


rows = [{"noise_on": "clean (no change)", "level": 0.0, "seed": 0, **describe(p_clean)}]
print(f"Clean AUROC {rows[0]['AUROC']:.4f}, threshold {thr:.4f}")
for label, mask in masks.items():
    for eps in C.S["attack"]["eps"]:
        for s in C.S["accidental"]["seeds"]:
            attacked = C.run_attack(test_raw, eps, C.random_signs(len(test_raw), s), mask)
            rows.append({"noise_on": label, "level": eps, "seed": s, **describe(exp.score(attacked))})
    print(f"  done: {label}")

res = pd.DataFrame(rows)
res.to_csv(C.RESULTS_DIR / "control_check.csv", index=False)
show = ["AUROC", "AUPRC", "alerts_lost", "alerts_lost_lo", "alerts_lost_hi", "false_alarm_change"]
print("\n=== RANDOM NOISE BY WHICH ROWS IT TOUCHES (mean of seeds) ===")
print(res[res["level"] > 0].groupby(["noise_on", "level"])[show].mean().round(3).to_string())
print(f"\nClean AUROC for reference: {rows[0]['AUROC']:.3f}")
print("\nHow to read this:")
print(" - If 'future_sepsis_patients' pushes AUROC above the clean value but 'all_rows' does not, the earlier")
print("   odd result came from how the control was built. Use 'all_rows' as the control in the thesis.")
print(" - If 'all_rows' also raises AUROC, the model really reacts to noise. Send me the table.")
