"""
Step 5: does everything still hold at a DIFFERENT hospital? (outside check on set B)

    python scripts/05_external.py

The model, its alert threshold and every detector alarm line are learned from set A only, exactly as
in scripts 03 and 04. This script then points them at set B (another hospital system) WITHOUT any
re-tuning and repeats the key experiments:
  1. How well does the model work on set B, at the alert threshold chosen on set A?
  2. How many false alarms do the integrity checks raise on clean set B data, compared with set A?
  3. Does the Tier 1 attacker still do damage, and do the checks still miss it?

Needs set B. If you only have set A:
    python scripts/download_data.py B
    python scripts/01_explore.py
(01 rebuilds the combined table with both sets. The trained model is reused, so it is quick.)

To keep the run time sensible, set B is sampled down to `data: external_max_patients` patients
(default 8000, same share of sepsis patients). Set the number to null in settings.yaml to use all of them.
Results: results/external.csv, external_clean_false_alarms.csv and external.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))   # lets 'import common' work however the script is started
import common as C  # noqa: E402

exp = C.get_main_model(C.prepare_data())
if "external" not in exp.parts:
    raise SystemExit("No set B data found in the processed table.\n"
                     "Run:  python scripts/download_data.py B\n"
                     "Then: python scripts/01_explore.py\n"
                     "Then run this script again.")

ext = exp.parts["external"]
max_n = C.S["data"].get("external_max_patients", 8000)
pat = ext.groupby("patient_id")["SepsisLabel"].max().reset_index()
if max_n and len(pat) > max_n:
    _, keep = train_test_split(pat, test_size=int(max_n), stratify=pat["SepsisLabel"], random_state=C.S["split"]["seed"])
    ext = ext[ext["patient_id"].isin(set(keep["patient_id"]))]
ext = ext.reset_index(drop=True)
yext, thr = ext["SepsisLabel"].values, exp.threshold
pid = ext["patient_id"].values
print(f"Set B: {ext['patient_id'].nunique():,} patients, {len(ext):,} rows, "
      f"{ext.groupby('patient_id')['SepsisLabel'].max().mean() * 100:.1f}% of patients get sepsis")

test_raw, yte = exp.parts["test"], exp.y["test"]
det = C.Detector(exp.parts["train"], exp.parts["val"])
det.describe()
K = det.k

# ---------------------------------------------------------- 1. the model on set B
p_clean = exp.score(ext)
p_test = exp.score(test_raw)
ci = C.bootstrap_ci(p_clean, yext, pid)
ev_b, ev_a = C.evaluate(p_clean, yext, thr), C.evaluate(p_test, yte, thr)
print("\n=== 1. THE MODEL, SAME ALERT THRESHOLD (chosen on set A validation data) ===")
print(f"                       set A test    set B")
print(f"  AUROC                {ev_a['AUROC']:10.3f}   {ev_b['AUROC']:6.3f}   (set B 95% range {ci['AUROC_lo']:.3f} to {ci['AUROC_hi']:.3f})")
print(f"  AUPRC                {ev_a['AUPRC']:10.3f}   {ev_b['AUPRC']:6.3f}   (a useless model scores about {yext.mean():.3f} on B)")
print(f"  sensitivity          {ev_a['sensitivity']:10.3f}   {ev_b['sensitivity']:6.3f}")
print(f"  specificity          {ev_a['specificity']:10.3f}   {ev_b['specificity']:6.3f}   (the target was {C.S['model']['target_specificity']})")

# ---------------------------------------------------------- 2. false alarms of the checks
flags_b, flags_a = det.detect(ext), det.detect(test_raw)
pid_a = test_raw["patient_id"].values
print("\n=== 2. FALSE ALARMS ON CLEAN DATA: do the alarm lines learned on A transfer to B? ===")
print(f"  {'check':14s}{'rows A':>9s}{'rows B':>9s}{'patients A':>13s}{'patients B':>13s}")
fa = []
for name in flags_b:
    ra, rb = flags_a[name].mean() * 100, flags_b[name].mean() * 100
    pa = pd.Series(flags_a[name]).groupby(pid_a).any().mean() * 100
    pb = pd.Series(flags_b[name]).groupby(pid).any().mean() * 100
    print(f"  {name:14s}{ra:8.2f}%{rb:8.2f}%{pa:12.1f}%{pb:12.1f}%")
    fa.append({"check": name, "rows_A_pct": ra, "rows_B_pct": rb, "patients_A_pct": pa, "patients_B_pct": pb})
for k in det.ks:
    pa = pd.Series(det.window_alert(flags_a["any"], pid_a, k)).groupby(pid_a).any().mean() * 100
    pb = pd.Series(det.window_alert(flags_b["any"], pid, k)).groupby(pid).any().mean() * 100
    print(f"  {'alert rule k=' + str(k):14s}{'':>9s}{'':>9s}{pa:12.1f}%{pb:12.1f}%")
    fa.append({"check": f"alert_rule_k{k}", "patients_A_pct": pa, "patients_B_pct": pb})
pd.DataFrame(fa).to_csv(C.RESULTS_DIR / "external_clean_false_alarms.csv", index=False)

# ---------------------------------------------------------- 3. the attack on set B
alert_clean = p_clean >= thr
alerted_clean = alert_clean & (yext == 1)
target = C.target_rows(ext)
healthy_in_target = target & (yext == 0)
fa_clean = float((p_clean[healthy_in_target] >= thr).mean())
rows = []


def one(kind, eps, p, bad, seed=None):
    ev = C.evaluate(p, yext, thr, alerted_clean)
    ch, lo, hi = C.bootstrap_sens_change(pid, yext, alert_clean, p >= thr)
    r = {"kind": kind, "level": eps, "sens_change": ch, "sens_lo": lo, "sens_hi": hi,
         "alerts_lost": ev["alerts_lost"], "fa_attacked": float((p[healthy_in_target] >= thr).mean()),
         **det.report(bad, ext, flags_b)}
    if seed is not None:
        r["seed"] = seed
    return r


print("\nRunning the Tier 1 attack on set B (picking the best direction for each size) ...")
for eps in C.S["attack"]["eps"]:
    bad = C.run_attack(ext, eps, C.attack_signs(exp, eps, "external", ext), target)
    rows.append(one("tier1_targeted", eps, exp.score(bad), bad))
    s = C.S["accidental"]["seeds"][0]
    bad = C.run_attack(ext, eps, C.random_signs(len(ext), s), target)
    rows.append(one("random_direction_control", eps, exp.score(bad), bad, s))
resB = pd.DataFrame(rows)
resB.to_csv(C.RESULTS_DIR / "external.csv", index=False)
tB = resB[resB["kind"] == "tier1_targeted"].set_index("level")
rB = resB[resB["kind"] == "random_direction_control"].set_index("level")

# set A numbers from scripts 03 and 04 (if they have been run with this version)
A = pd.DataFrame(index=tB.index)
try:
    d3 = pd.read_csv(C.RESULTS_DIR / "degradation.csv")
    d3 = d3[(d3["experiment"] == "attack") & (d3["kind"] == "tier1_targeted")].set_index("level")
    A["sens_change"], A["alerts_lost"] = d3["sens_change"], d3["alerts_lost"]
    d4 = pd.read_csv(C.RESULTS_DIR / "detection.csv")
    d4 = d4[(d4["experiment"] == "attack") & (d4["kind"] == "tier1_targeted")].set_index("level")
    A["row_detection_any"], A[f"patient_alert_k{K}"] = d4["row_detection_any"], d4[f"patient_alert_k{K}"]
except (FileNotFoundError, KeyError):
    print("(Set A result files are missing or from an older version. Run scripts 03 and 04 first for the side-by-side.)")

show = pd.DataFrame(index=tB.index)
show["sensΔ A"] = A.get("sens_change")
show["sensΔ B"] = tB["sens_change"]
show["B 95% low"], show["B 95% high"] = tB["sens_lo"], tB["sens_hi"]
show["lost A"], show["lost B"] = A.get("alerts_lost"), tB["alerts_lost"]
show["flagged A"], show["flagged B"] = A.get("row_detection_any"), tB["row_detection_any"]
show[f"alert k={K} A"], show[f"alert k={K} B"] = A.get(f"patient_alert_k{K}"), tB[f"patient_alert_k{K}"]
show[f"no attack B"] = tB[f"patient_alert_clean_k{K}"]
print("\n=== 3. TIER 1 ATTACK: set A versus set B, by attack size eps ===")
print("  sensΔ  = change in sensitivity (negative = the model catches fewer sepsis cases)")
print("  lost   = share of the model's correct alerts that disappeared")
print("  flagged = share of tampered rows the checks flagged;  alert = share of tampered patients that trigger the alert rule")
print(show.round(3).to_string())
print(f"\nFalse-alarm rate on the attacked patients' not-yet-sepsis rows, clean: {fa_clean:.3f}")
print("  with the targeted attack:        ", ", ".join(f"{e}: {v:.3f}" for e, v in tB["fa_attacked"].items()))
print("  with random-direction noise:     ", ", ".join(f"{e}: {v:.3f}" for e, v in rB["fa_attacked"].items()))

small = [e for e in tB.index if e <= 0.05]
dmg = bool((tB.loc[small, "sens_hi"] < 0).all())
quiet = bool((tB.loc[small, "row_detection_any"] < 0.25).all())
print("\nQuick verdict (set B):")
print(f"  - Small attacks (eps up to 0.05) significantly reduce sensitivity: {'YES' if dmg else 'NOT ON EVERY SIZE'}")
print(f"  - Small attacks stay below 25% row detection:                      {'YES' if quiet else 'NO'}")
print("If both are YES, the detectability-floor finding held at a second hospital.")
print("If not, tell me which line, and what the tables above show. That is a result too.")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    if "sens_change" in A:
        ax[0].plot([0] + list(A.index), [0] + list(A["sens_change"]), marker="o", label="set A")
    ax[0].plot([0] + list(tB.index), [0] + list(tB["sens_change"]), marker="o", label="set B")
    ax[0].fill_between(tB.index, tB["sens_lo"], tB["sens_hi"], alpha=0.2, color="tab:orange")
    ax[0].axhline(0, color="grey", lw=0.8)
    ax[0].set(title="Damage: change in sensitivity (band = 95% on B)", xlabel="eps")
    ax[0].legend()
    for a_, col, title in ((ax[1], "row_detection_any", "Tampered rows flagged"),
                           (ax[2], f"patient_alert_k{K}", f"Tampered patients that trigger the alert rule (k={K})")):
        if col in A:
            a_.plot(A.index, A[col], marker="o", label="set A")
        a_.plot(tB.index, tB[col], marker="o", label="set B")
        a_.set(title=title, xlabel="eps", ylim=(0, 1))
        a_.legend()
    ax[1].axhline(flags_b["any"].mean(), color="grey", ls=":")
    ax[2].axhline(tB[f"patient_alert_clean_k{K}"].iloc[0], color="grey", ls=":")
    plt.tight_layout()
    plt.savefig(C.RESULTS_DIR / "external.png", dpi=150)
    print(f"\nSaved {C.RESULTS_DIR / 'external.csv'}, external_clean_false_alarms.csv and external.png")
except ImportError:
    print(f"\nSaved {C.RESULTS_DIR / 'external.csv'} (matplotlib not found, no plot)")
