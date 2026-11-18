"""
Step 8: a REALISTIC attacker. No access to the hospital model, no labels, no alert threshold.

    python scripts/08_realistic_attacker.py

The attackers in steps 3 to 6 are "oracles": they ask the hospital's own model for scores, know which patients
really get sepsis, and know the alert threshold. A reviewer will say a real outsider has none of that.
This script removes all three advantages.

The realistic attacker:
  - trains its OWN copy (a "surrogate") on a different hospital's public data (set B), never touching the
    hospital's model, labels or threshold;
  - uses that copy to choose which way to push each vital sign;
  - cannot tell who has sepsis, so it attacks either EVERY row of every patient, or only the rows its own copy
    scores as high risk.
Then we measure the damage on the real hospital model (using the true labels, only to MEASURE).

Surrogates: logistic regression (a very different model) and XGBoost (the same family, if installed).
Controls: the oracle (refined) attacker from step 6, and random directions on every row (same size of change).

The key question: does the damage TRANSFER? If a label-free, query-free attacker still removes alerts,
the threat model is believable. If it does about as little as random noise, the earlier results rest on the
oracle's extra knowledge, and we say so.
Also reported: the change in false alarms on healthy rows (a broad attack that makes the model quieter
for everyone could hide itself from ward staff), and the share of changed rows the integrity checks flag.

Honest limits: the attacker is given a public dataset from another hospital to train on, and it assumes the
same vital signs are measured. It is still a simulation on open data, and the results are preliminary.
Saves results/realistic.csv and results/realistic.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # lets 'import common' work however the script is started
import common as C  # noqa: E402

exp = C.get_main_model(C.prepare_data(external_features=False))
if "external" not in exp.parts:
    raise SystemExit("No set B data found. The realistic attacker trains its own copy on set B.\n"
                     "Run python scripts/download_data.py B, then python scripts/01_explore.py, then this script again.")

train, val, test_raw = exp.parts["train"], exp.parts["val"], exp.parts["test"]
yte, thr = exp.y["test"], exp.threshold
pids = test_raw["patient_id"].values
det = C.Detector(train, val)
K = det.k
target_oracle = C.target_rows(test_raw)
everything = np.ones(len(test_raw), bool)

p_clean = exp.score(test_raw)
alert_clean = p_clean >= thr
alerted_clean = alert_clean & (yte == 1)
fa_clean = float((p_clean[yte == 0] >= thr).mean())
clean_flags = det.detect(test_raw)


# ------------------------------------------------ the attacker's own copies, trained on set B only
class Surrogate:
    def __init__(self, name, model, medians):
        self.name, self.model, self.medians = name, model, medians

    def score(self, raw):
        X, _ = C.featurize(raw, self.medians, 0)
        return self.model.predict_proba(X)[:, 1]


ext = C.sample_patients(exp.parts["external"], C.S["data"].get("external_max_patients", 8000) or 8000)
Xs, med_s = C.featurize(ext, rich=0)
ys = ext["SepsisLabel"].values
print(f"Attacker's own training data: set B, {ext['patient_id'].nunique():,} patients, {len(ext):,} rows")
surrogates = []
models = C.make_models()
for name, key in (("surrogate_LR", "Logistic regression"), ("surrogate_XGB", "XGBoost")):
    if key in models:
        m = models[key]
        m.fit(Xs, ys)
        s = Surrogate(name, m, med_s)
        s.thr = float(np.quantile(s.score(ext)[ys == 0], C.S["model"]["target_specificity"]))
        surrogates.append(s)
        print(f"  trained {name}")


def measure(kind, eps, attacked):
    p = exp.score(attacked)
    ch, lo, hi = C.bootstrap_sens_change(pids, yte, alert_clean, p >= thr)
    ev = C.evaluate(p, yte, thr, alerted_clean)
    changed = C.changed_rows(attacked, test_raw)
    return {"kind": kind, "level": eps, "sens_change": ch, "sens_lo": lo, "sens_hi": hi,
            "alerts_lost": ev["alerts_lost"],
            "false_alarm_change": float((p[yte == 0] >= thr).mean()) - fa_clean,
            "rows_changed": float(changed.mean()),
            "row_detection_any": det.report(attacked, test_raw, clean_flags)["row_detection_any"]}


rows = []
print("\nRunning (the attacker only queries its OWN copies, so this is quicker than step 6) ...")
for eps in C.S["attack"]["eps"]:
    print(f"  eps = {eps}")
    rows.append(measure("oracle_refined (step 6)", eps,
                        C.run_attack(test_raw, eps, C.attack_signs(exp, eps), target_oracle)))
    rows.append(measure("random_all_rows (control)", eps,
                        C.run_attack(test_raw, eps, C.random_signs(len(test_raw), C.S["accidental"]["seeds"][0]), everything)))
    for s in surrogates:
        signs = C.best_directions(test_raw, s.score, eps, None)
        rows.append(measure(f"{s.name}_all_rows", eps, C.run_attack(test_raw, eps, signs, everything)))
        flagged = s.score(test_raw) >= s.thr
        if flagged.any():
            signs = C.best_directions(test_raw, s.score, eps, flagged)
            rows.append(measure(f"{s.name}_flagged_rows", eps, C.run_attack(test_raw, eps, signs, flagged)))

res = pd.DataFrame(rows)
res.to_csv(C.RESULTS_DIR / "realistic.csv", index=False)
cols = ["sens_change", "sens_lo", "sens_hi", "alerts_lost", "false_alarm_change", "rows_changed", "row_detection_any"]
print(f"\nClean false-alarm rate on healthy rows: {fa_clean:.3f}.  Integrity checks flag {clean_flags['any'].mean():.3f} of CLEAN rows.")
print("\n=== REALISTIC ATTACKER (no model access, no labels, no threshold) ===")
print(res.set_index(["kind", "level"])[cols].round(3).to_string())

print("\nHow to read this:")
print(" - sens_change: change in the share of sepsis hours the model alerts on (more negative = more damage).")
print(" - Compare each surrogate line with random_all_rows. If they are about the same, knowing a model's direction")
print("   adds nothing and the earlier damage came from the oracle's extra knowledge.")
print(" - If a surrogate line is clearly below the random line, the damage TRANSFERS: a label-free outsider can do it.")
print(" - false_alarm_change below 0 means healthy patients get FEWER alerts too, which makes a broad attack harder")
print("   for ward staff to notice. Above 0 means more alarms (alarm fatigue).")
print(" - row_detection_any: share of changed rows the integrity checks flag (clean rate printed above).")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    for kind, t in res.groupby("kind"):
        t = t.set_index("level")
        ls = "--" if "control" in kind else "-"
        ax[0].plot([0] + list(t.index), [0] + list(t["sens_change"]), marker="o", ls=ls, label=kind)
        ax[1].plot([0] + list(t.index), [0] + list(t["false_alarm_change"]), marker="o", ls=ls, label=kind)
        ax[2].plot(t.index, t["row_detection_any"], marker="o", ls=ls, label=kind)
    ax[0].set(title="Damage: change in sensitivity (lower = worse)", xlabel="attack size eps")
    ax[1].set(title="Change in false alarms on healthy rows", xlabel="attack size eps")
    ax[2].set(title="Changed rows flagged by integrity checks", xlabel="attack size eps", ylim=(0, 1))
    ax[2].axhline(clean_flags["any"].mean(), color="grey", ls=":")
    for a_ in ax[:2]:
        a_.axhline(0, color="grey", lw=0.8)
    ax[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(C.RESULTS_DIR / "realistic.png", dpi=150)
    print(f"\nSaved {C.RESULTS_DIR / 'realistic.csv'} and realistic.png")
except ImportError:
    print(f"\nSaved {C.RESULTS_DIR / 'realistic.csv'} (matplotlib not found, no plot)")
