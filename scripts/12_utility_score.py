"""
Step 12: score the attacks with the OFFICIAL PhysioNet/CinC 2019 utility score.

    python scripts/12_utility_score.py

The Challenge rewards an alert that comes early (up to 12 hours before onset, best at 6 hours), and penalises
late alerts, missed sepsis and false alarms. Using it puts your results in the competition's own terms.

The score is normalised the way the Challenge does it: 0 = never alerting, 1 = a perfect alert pattern. It can
go below 0 when false alarms outweigh the early warnings.

What it does
  - Converts each hour's model score into an alert using the SAME fixed threshold as everywhere else.
  - Scores, per patient, with the Challenge's rules, then sums over patients.
  - Reports it for: clean data, the Tier 1 targeted attack, random noise on all rows (control), and the
    misplaced-decimal accident at 20%.

IMPORTANT LIMIT
  Your pipeline cuts each sepsis patient's rows at 6 hours after the first positive label (the early-warning
  window, config/settings.yaml -> window). The official score is defined on complete records. Hours after the cut
  are simply missing here, which slightly changes the late-alert part of the score. For exact official numbers,
  set hours_kept_after_first_positive to null, delete artifacts/ so the model retrains, and rerun. Until then,
  call these numbers "utility score on the early-warning window", and compare them only with each other.

Saves results/utility_score.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

# Official Challenge parameters
DT_EARLY, DT_OPTIMAL, DT_LATE = -12, -6, 3
MAX_U_TP, MIN_U_FN, U_FP, U_TN = 1.0, -2.0, -0.05, 0.0


def patient_utility(labels, preds):
    """Utility for one patient: labels, preds are 0/1 arrays in time order. Returns the summed utility."""
    n = len(labels)
    if labels.max() > 0:
        t_sepsis = int(np.argmax(labels)) - DT_OPTIMAL      # official definition of onset
    else:
        t_sepsis = float("inf")
    m1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY)
    b1 = -m1 * DT_EARLY
    m2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL)
    b2 = -m2 * DT_LATE
    m3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL)
    b3 = -m3 * DT_OPTIMAL
    u = np.zeros(n)
    for t in range(n):
        if t_sepsis == float("inf"):
            u[t] = U_FP if preds[t] else U_TN
        elif DT_EARLY <= t - t_sepsis <= DT_LATE:
            if preds[t]:                                      # true positive window
                if t - t_sepsis <= DT_OPTIMAL:
                    u[t] = max(m1 * (t - t_sepsis) + b1, U_FP)
                else:
                    u[t] = m2 * (t - t_sepsis) + b2
            else:                                             # missed
                u[t] = 0.0 if t - t_sepsis <= DT_OPTIMAL else m3 * (t - t_sepsis) + b3
        elif t - t_sepsis < DT_EARLY:                         # far too early
            u[t] = U_FP if preds[t] else U_TN
        # later than the late limit: no utility either way
    return float(u.sum())


def normalised_utility(df, alerts):
    """Sum utility over patients; normalise between 'never alert' (0) and the best possible pattern (1)."""
    obs = inaction = best = 0.0
    d = df[["patient_id", "hour", "SepsisLabel"]].copy()
    d["alert"] = alerts.astype(int)
    for _, g in d.sort_values(["patient_id", "hour"]).groupby("patient_id", sort=False):
        lab, pr = g["SepsisLabel"].values.astype(int), g["alert"].values
        obs += patient_utility(lab, pr)
        inaction += patient_utility(lab, np.zeros_like(pr))
        b = np.zeros_like(pr)
        if lab.max() > 0:
            ts = int(np.argmax(lab)) - DT_OPTIMAL
            b[max(0, ts + DT_EARLY):min(len(lab), ts + DT_LATE + 1)] = 1
        best += patient_utility(lab, b)
    return (obs - inaction) / (best - inaction) if best != inaction else float("nan")


def self_test():
    """Tiny checks so you know the function behaves before trusting the numbers."""
    lab = np.zeros(40, int); lab[20:] = 1                      # onset (official) at hour 26
    never = np.zeros(40, int)
    perfect = np.zeros(40, int); perfect[14:30] = 1
    assert patient_utility(lab, never) < 0, "missing sepsis should cost something"
    assert patient_utility(lab, perfect) > patient_utility(lab, never), "early alerts must beat silence"
    healthy = np.zeros(40, int)
    assert patient_utility(healthy, np.ones(40, int)) == U_FP * 40, "false alarms cost U_FP each"
    print("self-test passed")


if __name__ == "__main__":
    self_test()
    exp = C.get_main_model(C.prepare_data())
    test_raw, yte = exp.parts["test"], exp.y["test"]
    thr = exp.threshold
    target = C.target_rows(test_raw)
    everything = np.ones(len(test_raw), bool)
    cases = [("clean", 0.0, test_raw)]
    for eps in C.S["attack"]["eps"]:
        cases.append(("tier1_targeted", eps, C.run_attack(test_raw, eps, C.attack_signs(exp, eps), target)))
        cases.append(("random_all_rows (control)", eps,
                      C.run_attack(test_raw, eps, C.random_signs(len(test_raw), C.S["accidental"]["seeds"][0]), everything)))
    rng = np.random.default_rng(1000 * 1 + 20)
    cases.append(("decimal_shift_accident", 0.20, C.corrupt_accidental(test_raw, "decimal_shift", 0.20, rng)))

    rows = []
    for kind, level, data in cases:
        p = exp.score(data)
        rows.append({"kind": kind, "level": level, "AUROC": C.evaluate(p, yte, thr)["AUROC"],
                     "utility_normalised": normalised_utility(test_raw, p >= thr)})
        print(f"  {kind:28s} {level:5.2f}  utility {rows[-1]['utility_normalised']:.4f}")
    res = pd.DataFrame(rows)
    res.to_csv(C.RESULTS_DIR / "utility_score.csv", index=False)
    print("\nHow to read this: 0 = never alerting, 1 = perfect timing. Compare each attack with 'clean'.")
    print("A fall in utility is the Challenge's own measure of how much the attack hurt early warning.")
    print(f"Saved {C.RESULTS_DIR / 'utility_score.csv'}")
