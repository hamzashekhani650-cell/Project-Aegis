"""
Step 6: how strong can the attacker get, and how much damage survives the integrity checks?

    python scripts/06_tier2.py

Three attackers, each allowed to change every vital by at most eps (a fraction of its value):
  tier1_greedy    the old attacker (v1/v2): every vital's direction chosen on its own
  tier1_refined   the new stronger one (v3): may also leave a value alone, tries row-by-row and
                  patient-by-patient directions, then refines vital by vital. Defined in common.py.
  tier2_evasive   the refined attacker, then REPAIRED so the integrity checks stay quiet:
                  blood pressures kept consistent with each other, and any change the detector
                  would flag is shrunk or dropped. It knows how the defense works (worst case).

Reported for each, on the test patients, with the model and every alarm line learned from clean data:
  sens_change / sens_lo / sens_hi   change in sensitivity with a 95% interval (patients resampled)
  alerts_lost                       share of the model's correct alerts that disappeared
  row_detection_any                 share of changed rows flagged by the integrity checks
  patient_alert_k3                  share of attacked patients that trigger the alert rule (and the same patients
                                    with no attack, as the false-alarm baseline)
  row_detection_iforest             share of changed rows flagged by an INDEPENDENT detector (Isolation Forest on
                                    the vitals) that the attacker never saw. This is the check against circularity.
  nudge_kept                        (tier 2) average share of the Tier 1 change that survived the repair

The question this answers: what is the most damage an attacker can do while staying invisible to the checks?
Honest limits: the attacker uses the model's scores, the labels and the alert threshold to choose its
changes (a worst case, not a realistic outsider). Tier 2 is built against the same checks it is measured by,
so only the independent detector says anything fresh about it. Results are for sepsis patients only.
Saves results/tier2.csv and results/tier2.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

sys.path.insert(0, str(Path(__file__).resolve().parent))   # lets 'import common' work however the script is started
import common as C  # noqa: E402

exp = C.get_main_model(C.prepare_data())
train, val, test_raw = exp.parts["train"], exp.parts["val"], exp.parts["test"]
yte, thr = exp.y["test"], exp.threshold
pids = test_raw["patient_id"].values
det = C.Detector(train, val)
K = det.k
target = C.target_rows(test_raw)

p_clean = exp.score(test_raw)
alert_clean = p_clean >= thr
alerted_clean = alert_clean & (yte == 1)
clean_flags = det.detect(test_raw)

# ----------------------------------------------- an independent detector the attacker never sees
ff_tr = train.groupby("patient_id")[C.VITALS].ffill()
med = ff_tr.median()
X_tr = ff_tr.fillna(med).values
pick = np.random.default_rng(0).choice(len(X_tr), size=min(150_000, len(X_tr)), replace=False)
iso = IsolationForest(n_estimators=100, random_state=0, n_jobs=-1).fit(X_tr[pick])


def iso_score(raw):
    return -iso.score_samples(raw.groupby("patient_id")[C.VITALS].ffill().fillna(med).values)


iso_thr = float(np.quantile(iso_score(val), 0.99))
print(f"Independent detector (Isolation Forest) flags {np.mean(iso_score(test_raw) > iso_thr) * 100:.2f}% of CLEAN test rows")
print(f"Integrity checks ('any') flag {clean_flags['any'].mean() * 100:.2f}% of CLEAN test rows")


def measure(kind, eps, attacked, extra=None):
    p = exp.score(attacked)
    ev = C.evaluate(p, yte, thr, alerted_clean)
    ch, lo, hi = C.bootstrap_sens_change(pids, yte, alert_clean, p >= thr)
    changed = C.changed_rows(attacked, test_raw)
    row = {"kind": kind, "level": eps, "sens_change": ch, "sens_lo": lo, "sens_hi": hi,
           "alerts_lost": ev["alerts_lost"],
           "row_detection_iforest": float((iso_score(attacked)[changed] > iso_thr).mean()) if changed.any() else np.nan,
           **det.report(attacked, test_raw, clean_flags)}
    row.update(extra or {})
    return row


rows = []
print("\nRunning the three attackers (the refined attacker searches for good directions, so this takes a while) ...")
for eps in C.S["attack"]["eps"]:
    print(f"  eps = {eps}")
    greedy = C.best_directions(test_raw, exp.score, eps, target)
    rows.append(measure("tier1_greedy", eps, C.run_attack(test_raw, eps, greedy, target)))
    refined = C.attack_signs(exp, eps)
    rows.append(measure("tier1_refined", eps, C.run_attack(test_raw, eps, refined, target)))
    evasive, kept = C.run_attack_tier2(test_raw, eps, refined, target, det)
    rows.append(measure("tier2_evasive", eps, evasive, {"nudge_kept": kept}))

res = pd.DataFrame(rows)
res.to_csv(C.RESULTS_DIR / "tier2.csv", index=False)
cols = ["sens_change", "sens_lo", "sens_hi", "alerts_lost", "row_detection_any", f"patient_alert_k{K}",
        f"patient_alert_clean_k{K}", "row_detection_iforest", "nudge_kept"]
print("\n=== THREE ATTACKERS, BY ATTACK SIZE eps ===")
print(res.set_index(["kind", "level"])[cols].round(3).to_string())

print("\nHow to read this:")
print(" - tier1_refined versus tier1_greedy: if sens_change is clearly more negative, the old numbers UNDERSTATED the damage.")
print(" - tier2_evasive: look at alerts_lost next to row_detection_any. If alerts_lost stays high while")
print("   row_detection_any stays near the clean rate printed at the top, that damage is invisible to the checks.")
print(" - patient_alert versus patient_alert_clean: the same patients without any attack. Equal means invisible.")
print(" - row_detection_iforest is a detector Tier 2 never saw. If it is well above its 1% clean rate, a")
print("   differently built detector still notices what the checks cannot.")
print(" - nudge_kept: how much of its change the evasive attacker had to give up to stay quiet.")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    names = {"tier1_greedy": "tier 1 greedy (old)", "tier1_refined": "tier 1 refined (new)", "tier2_evasive": "tier 2 evasive"}
    for kind, label in names.items():
        t = res[res["kind"] == kind].set_index("level")
        ax[0].plot([0] + list(t.index), [0] + list(t["sens_change"]), marker="o", label=label)
        if kind != "tier1_greedy":
            ax[0].fill_between(t.index, t["sens_lo"], t["sens_hi"], alpha=0.15)
        ax[1].plot(t.index, t["row_detection_any"], marker="o", label=label)
        ax[2].plot(t.index, t[f"patient_alert_k{K}"], marker="o", label=label)
    t2 = res[res["kind"] == "tier2_evasive"].set_index("level")
    ax[1].plot(t2.index, t2["row_detection_iforest"], marker="s", ls="--", color="black", label="independent detector, tier 2")
    ax[1].axhline(clean_flags["any"].mean(), color="grey", ls=":")
    ax[2].axhline(t2[f"patient_alert_clean_k{K}"].iloc[0], color="grey", ls=":")
    ax[0].axhline(0, color="grey", lw=0.8)
    ax[0].set(title="Damage: change in sensitivity (bands = 95%)", xlabel="eps")
    ax[1].set(title="Changed rows flagged", xlabel="eps", ylim=(0, 1))
    ax[2].set(title=f"Attacked patients that trigger the alert rule (k={K})", xlabel="eps", ylim=(0, 1))
    for a_ in ax:
        a_.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(C.RESULTS_DIR / "tier2.png", dpi=150)
    print(f"\nSaved {C.RESULTS_DIR / 'tier2.csv'} and tier2.png")
except ImportError:
    print(f"\nSaved {C.RESULTS_DIR / 'tier2.csv'} (matplotlib not found, no plot)")
