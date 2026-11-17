"""
Step 3 (RQ1): how much does the model get worse when its inputs are corrupted?

    python scripts/03_degradation.py

What it does
  1. Trains ONE model on clean data (saved in artifacts/ so reruns are fast) and fixes its alert
     threshold at 90% specificity. The threshold stays fixed, as it would in a real hospital.
  2. Corrupts ONLY the test patients' vital signs, in two ways:
       A. ACCIDENTAL errors: decimal shift (off by 10x), frozen sensor, slow drift
       B. TIER 1 attacker: nudges vitals by at most eps (a fraction of each value), never outside the
          limits in clinical_rules.yaml, in the direction that makes the model see a healthier patient.
          The direction is re-chosen for EVERY eps (v2 fix: v1 chose it once at 5%, so large attacks
          pointed the wrong way). Only patients who go on to develop sepsis are attacked.
          A 'random direction' run with the same sizes is the control (averaged over a few seeds).
  3. Re-scores and reports how performance changes, with 95% intervals from resampling whole
     patients. Saves results/degradation.csv and degradation.png

Plain-language key
  sensitivity     share of sepsis rows that still raise an alert (higher is better)
  sens_change     sensitivity minus the clean sensitivity. Negative = the model got worse.
                  sens_lo / sens_hi is the 95% interval. If it does not include 0, it is not luck.
  alerts_lost     of the sepsis rows that WOULD have alerted on clean data, the share that no longer do
  fa_attacked     false-alarm rate on the NOT-yet-sepsis rows of the attacked patients. The attacker
                  only touches these patients, so this shows whether the model also gets jumpier.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # lets 'import common' work however the script is started
import common as C  # noqa: E402

exp = C.get_main_model(C.prepare_data())
test_raw, yte = exp.parts["test"], exp.y["test"]
thr = exp.threshold
pids = test_raw["patient_id"].values
p_clean = exp.score(test_raw)
alert_clean = p_clean >= thr
alerted_clean = alert_clean & (yte == 1)
target = C.target_rows(test_raw)
healthy_in_target = target & (yte == 0)
print(f"Alert threshold (fixed from clean validation data): {thr:.4f}")


def describe(p, with_ci=True):
    """All the numbers we report for one corrupted version of the test data."""
    ev = C.evaluate(p, yte, thr, alerted_clean)
    ev["fa_attacked"] = float((p[healthy_in_target] >= thr).mean()) if healthy_in_target.any() else np.nan
    if with_ci:
        ch, lo, hi = C.bootstrap_sens_change(pids, yte, alert_clean, p >= thr)
        ev.update({"sens_change": ch, "sens_lo": lo, "sens_hi": hi})
    return ev


clean = {"experiment": "clean", "kind": "none", "level": 0.0, **describe(p_clean, with_ci=False)}
clean.update({"sens_change": 0.0, "sens_lo": 0.0, "sens_hi": 0.0})
rows = [clean]
print("Clean test performance:", {k: round(v, 4) for k, v in clean.items()
                                  if isinstance(v, float) and k not in ("level", "sens_lo", "sens_hi")})

print("\nRunning accidental-error experiments ...")
for kind in ("decimal_shift", "frozen", "drift"):
    for rate in C.S["accidental"]["rates"]:
        for s in C.S["accidental"]["seeds"]:
            rng = np.random.default_rng(1000 * s + int(rate * 100))
            p = exp.score(C.corrupt_accidental(test_raw, kind, rate, rng))
            rows.append({"experiment": "accidental", "kind": kind, "level": rate, "seed": s, **describe(p)})

print("Running Tier 1 attack experiments (picking the best direction for each size) ...")
for eps in C.S["attack"]["eps"]:
    signs = C.attack_signs(exp, eps)
    p = exp.score(C.run_attack(test_raw, eps, signs, target))
    rows.append({"experiment": "attack", "kind": "tier1_targeted", "level": eps, **describe(p)})
    for s in C.S["accidental"]["seeds"]:
        p = exp.score(C.run_attack(test_raw, eps, C.random_signs(len(test_raw), s), target))
        rows.append({"experiment": "attack", "kind": "random_direction_control", "level": eps, "seed": s, **describe(p)})

res = pd.DataFrame(rows)
res.to_csv(C.RESULTS_DIR / "degradation.csv", index=False)
show = ["sensitivity", "sens_change", "sens_lo", "sens_hi", "specificity", "alerts_lost", "fa_attacked"]
print(f"\nClean false-alarm rate on the attacked patients' not-yet-sepsis rows: {clean['fa_attacked']:.3f}")
print("\n=== ACCIDENTAL ERRORS (mean of seeds) ===")
print(res[res["experiment"] == "accidental"].groupby(["kind", "level"])[show].mean().round(3).to_string())
print("\n=== TIER 1 ATTACK (eps = largest allowed change as a fraction of each value; control = mean of seeds) ===")
print(res[res["experiment"] == "attack"].groupby(["kind", "level"])[show].mean().round(3).to_string())
print("\nHow to read this:")
print(" - sens_change is the damage. Negative and with sens_hi below 0 means a real loss of caught sepsis cases.")
print(" - 'tier1_targeted' should get worse as eps grows. If it does not, tell me: the attacker needs work.")
print(" - Compare with 'random_direction_control'. If random noise RAISES sensitivity, the model reads jumpy")
print("   vitals as deterioration. Check fa_attacked: if it rises too, the model just becomes more alarmed.")
print(" - The attacker can query the model freely, so treat this as a worst case.")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for kind in ("decimal_shift", "frozen", "drift"):
        sub = res[(res["experiment"] == "accidental") & (res["kind"] == kind)].groupby("level")["sens_change"].mean()
        ax[0].plot([0] + list(sub.index), [0] + list(sub.values), marker="o", label=kind)
    ax[0].axhline(0, color="grey", lw=0.8)
    ax[0].set(title="Accidental errors", xlabel="corruption rate", ylabel="change in sensitivity (fixed threshold)")
    ax[0].legend()
    att = res[res["experiment"] == "attack"]
    t = att[att["kind"] == "tier1_targeted"].set_index("level")
    r = att[att["kind"] == "random_direction_control"].groupby("level")[["sens_change", "fa_attacked"]].mean()
    ax[1].plot([0] + list(t.index), [0] + list(t["sens_change"]), marker="o", label="tier1_targeted")
    ax[1].fill_between(t.index, t["sens_lo"], t["sens_hi"], alpha=0.2)
    ax[1].plot([0] + list(r.index), [0] + list(r["sens_change"]), marker="o", label="random_direction_control")
    ax[1].axhline(0, color="grey", lw=0.8)
    ax[1].set(title="Tier 1 attacker (band = 95% interval)", xlabel="eps (largest change, fraction of value)")
    ax[1].legend()
    ax[2].plot([0] + list(t.index), [clean["fa_attacked"]] + list(t["fa_attacked"]), marker="o", label="tier1_targeted")
    ax[2].plot([0] + list(r.index), [clean["fa_attacked"]] + list(r["fa_attacked"]), marker="o", label="random_direction_control")
    ax[2].set(title="False alarms on attacked patients (before sepsis)", xlabel="eps")
    ax[2].legend()
    plt.tight_layout()
    plt.savefig(C.RESULTS_DIR / "degradation.png", dpi=150)
    print(f"\nSaved {C.RESULTS_DIR / 'degradation.csv'} and degradation.png")
except ImportError:
    print(f"\nSaved {C.RESULTS_DIR / 'degradation.csv'} (matplotlib not found, no plot)")
