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
          Only patients who go on to develop sepsis are attacked.
          A 'random direction' run with the same sizes is the control.
  3. Re-scores and reports how performance changes. Saves results/degradation.csv and .png

Plain-language key
  sensitivity   share of sepsis rows that still raise an alert (higher is better)
  specificity   share of healthy rows that stay quiet
  alerts_lost   of the sepsis rows that WOULD have alerted on clean data, the share that no longer do
"""
import numpy as np
import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # lets 'import common' work however the script is started
import common as C  # noqa: E402

exp = C.get_main_model(C.prepare_data())
test_raw, yte = exp.parts["test"], exp.y["test"]
thr = exp.threshold
p_clean = exp.score(test_raw)
alerted_clean = (p_clean >= thr) & (yte == 1)
print(f"Alert threshold (fixed from clean validation data): {thr:.4f}")

clean = {"experiment": "clean", "kind": "none", "level": 0.0, **C.evaluate(p_clean, yte, thr, alerted_clean)}
rows = [clean]
print("Clean test performance:", {k: round(v, 4) for k, v in clean.items() if isinstance(v, float) and k != "level"})

print("\nRunning accidental-error experiments ...")
for kind in ("decimal_shift", "frozen", "drift"):
    for rate in C.S["accidental"]["rates"]:
        for s in C.S["accidental"]["seeds"]:
            rng = np.random.default_rng(1000 * s + int(rate * 100))
            p = exp.score(C.corrupt_accidental(test_raw, kind, rate, rng))
            rows.append({"experiment": "accidental", "kind": kind, "level": rate, "seed": s,
                         **C.evaluate(p, yte, thr, alerted_clean)})

print("Probing which direction makes the model see a healthier patient ...")
signs = C.best_directions(test_raw, exp.score, C.S["attack"]["probe_eps"])
target = test_raw["patient_id"].isin(set(test_raw.loc[test_raw["SepsisLabel"] == 1, "patient_id"])).values
rng = np.random.default_rng(C.S["model"]["seed"])
random_signs = {c: rng.choice([-1.0, 1.0], size=len(test_raw)) for c in C.VITALS}

print("Running Tier 1 attack experiments ...")
for eps in C.S["attack"]["eps"]:
    for label, sg in (("tier1_targeted", signs), ("random_direction_control", random_signs)):
        p = exp.score(C.run_attack(test_raw, eps, sg, target))
        rows.append({"experiment": "attack", "kind": label, "level": eps, **C.evaluate(p, yte, thr, alerted_clean)})

res = pd.DataFrame(rows)
res.to_csv(C.RESULTS_DIR / "degradation.csv", index=False)
show = ["AUROC", "AUPRC", "sensitivity", "specificity", "alerts_lost"]
print("\n=== ACCIDENTAL ERRORS (mean of seeds) ===")
print(res[res["experiment"] == "accidental"].groupby(["kind", "level"])[show].mean().round(3).to_string())
print("\n=== TIER 1 ATTACK (eps = largest allowed change as a fraction of each value) ===")
print(res[res["experiment"] == "attack"].set_index(["kind", "level"])[show].round(3).to_string())
print("\nHow to read this:")
print(" - Compare every row with the clean line printed above.")
print(" - Under 'tier1_targeted', alerts_lost is the share of correct alerts the attacker removed.")
print(" - If targeted is much worse than 'random_direction_control', the damage comes from the attacker's")
print("   choice of direction, not from the size of the change.")
print(" - The attacker can query the model freely, so treat this as a worst case.")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for kind in ("decimal_shift", "frozen", "drift"):
        sub = res[(res["experiment"] == "accidental") & (res["kind"] == kind)].groupby("level")["sensitivity"].mean()
        ax[0].plot([0] + list(sub.index), [clean["sensitivity"]] + list(sub.values), marker="o", label=kind)
    ax[0].set(title="Accidental errors", xlabel="corruption rate", ylabel="sensitivity (fixed threshold)")
    ax[0].legend()
    for kind in ("tier1_targeted", "random_direction_control"):
        sub = res[(res["experiment"] == "attack") & (res["kind"] == kind)].set_index("level")["sensitivity"]
        ax[1].plot([0] + list(sub.index), [clean["sensitivity"]] + list(sub.values), marker="o", label=kind)
    ax[1].set(title="Tier 1 attacker", xlabel="eps (largest change, fraction of value)")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(C.RESULTS_DIR / "degradation.png", dpi=150)
    print(f"\nSaved {C.RESULTS_DIR / 'degradation.csv'} and degradation.png")
except ImportError:
    print(f"\nSaved {C.RESULTS_DIR / 'degradation.csv'} (matplotlib not found, no plot)")
