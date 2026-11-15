"""
Step 4 (RQ2): can simple checks catch the corruption, and where do they stop working?

    python scripts/04_detection.py

Three checks, all built from the clinical rules and from CLEAN training data only:
  range         a measured vital is outside its hard limits (clinical_rules.yaml)
  velocity      a vital changed faster per hour than max_change_per_hour (clinical_rules.yaml)
  consistency   the COMBINATION of vitals is unusual (Mahalanobis distance from clean training data;
                the alarm line lets only about 1% of clean rows through, see settings.yaml)
A row is flagged ("any") if at least one check fires.

It then re-runs the same corruptions as script 03 and reports, for each:
  row_detection      share of corrupted rows that were flagged
  patient_detection  share of corrupted patients with at least one flag during their stay
  alerts_lost        the damage to the sepsis model (same meaning as in script 03)
Reading damage next to detection shows the detectability floor: the size of change where the
model is already hurt but the checks no longer notice.

Honest limits: the Tier 1 attacker never leaves the range limits, so the range check cannot see it
by design. A Tier 2 attacker (keeps combinations realistic) is NOT built yet. Patient-level flags are
inflated by natural false alarms, so always compare with the clean-data rates printed first.
"""
import numpy as np
import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # lets 'import common' work however the script is started
import common as C  # noqa: E402

exp = C.get_main_model(C.prepare_data())
train, val, test_raw = exp.parts["train"], exp.parts["val"], exp.parts["test"]
yte, thr = exp.y["test"], exp.threshold

# ---------------------------------------------------------------- the checks
ff_train = train.groupby("patient_id")[C.VITALS].ffill()
vit_median = ff_train.median()
Xt = ff_train.fillna(vit_median).values
mu = Xt.mean(axis=0)
inv_cov = np.linalg.pinv(np.cov(Xt.T) + 1e-6 * np.eye(len(C.VITALS)))


def consistency_distance(raw):
    X = raw.groupby("patient_id")[C.VITALS].ffill().fillna(vit_median).values
    d = X - mu
    return np.einsum("ij,jk,ik->i", d, inv_cov, d)


dist_thr = float(np.quantile(consistency_distance(val), 1 - C.S["detection"]["consistency_false_alarm_rate"]))


def range_flags(raw):
    flag = np.zeros(len(raw), bool)
    for c in C.VITALS:
        lo, hi = C.LIMITS[c]
        flag |= ((raw[c] < lo) | (raw[c] > hi)).values
    return flag


def velocity_flags(raw):
    flag = np.zeros(len(raw), bool)
    pid = raw["patient_id"]
    for c in C.VITALS:
        measured = raw[c].notna()
        prev_val = raw[c].groupby(pid).shift(1).groupby(pid).ffill()                 # last earlier reading
        prev_hr = raw["hour"].where(measured).groupby(pid).shift(1).groupby(pid).ffill()
        rate = (raw[c] - prev_val).abs() / (raw["hour"] - prev_hr).clip(lower=1)
        flag |= (measured & (rate > C.MAX_CHANGE[c])).values
    return flag


def detect(raw):
    f = {"range": range_flags(raw), "velocity": velocity_flags(raw),
         "consistency": consistency_distance(raw) > dist_thr}
    f["any"] = f["range"] | f["velocity"] | f["consistency"]
    return f


def report(raw, clean_raw):
    """Detection rates for corrupted data compared with the clean version of the same rows."""
    changed = C.changed_rows(raw, clean_raw)
    pid = raw["patient_id"].values
    flags = detect(raw)
    out = {}
    changed_pat = pd.Series(changed).groupby(pid).any()
    for name, f in flags.items():
        out[f"row_detection_{name}"] = float(f[changed].mean()) if changed.any() else np.nan
        flagged_pat = pd.Series(f).groupby(pid).any()
        out[f"patient_detection_{name}"] = float(flagged_pat[changed_pat].mean()) if changed_pat.any() else np.nan
    return out


# ---------------------------------------------------------- clean false alarms
clean_flags = detect(test_raw)
pid = test_raw["patient_id"].values
print(f"Consistency alarm line (from clean validation data): {dist_thr:.2f}")
print("\n=== FALSE ALARMS ON CLEAN TEST DATA (nothing was corrupted) ===")
for name, f in clean_flags.items():
    print(f"  {name:12s} rows flagged: {f.mean() * 100:5.2f}%   patients with at least one flag: "
          f"{pd.Series(f).groupby(pid).any().mean() * 100:5.1f}%")

p_clean = exp.score(test_raw)
alerted_clean = (p_clean >= thr) & (yte == 1)
rows = []

# ------------------------------------------------------------- accidental
print("\nRunning accidental-error experiments ...")
for kind in ("decimal_shift", "frozen", "drift"):
    for rate in C.S["accidental"]["rates"]:
        for s in C.S["accidental"]["seeds"]:
            rng = np.random.default_rng(1000 * s + int(rate * 100))
            bad = C.corrupt_accidental(test_raw, kind, rate, rng)
            ev = C.evaluate(exp.score(bad), yte, thr, alerted_clean)
            rows.append({"experiment": "accidental", "kind": kind, "level": rate, "seed": s,
                         "alerts_lost": ev["alerts_lost"], **report(bad, test_raw)})

# ------------------------------------------------------------------ attack
print("Running Tier 1 attack experiments ...")
signs = C.best_directions(test_raw, exp.score, C.S["attack"]["probe_eps"])
target = test_raw["patient_id"].isin(set(test_raw.loc[test_raw["SepsisLabel"] == 1, "patient_id"])).values
rng = np.random.default_rng(C.S["model"]["seed"])
random_signs = {c: rng.choice([-1.0, 1.0], size=len(test_raw)) for c in C.VITALS}
for eps in C.S["attack"]["eps"]:
    for label, sg in (("tier1_targeted", signs), ("random_direction_control", random_signs)):
        bad = C.run_attack(test_raw, eps, sg, target)
        ev = C.evaluate(exp.score(bad), yte, thr, alerted_clean)
        rows.append({"experiment": "attack", "kind": label, "level": eps,
                     "alerts_lost": ev["alerts_lost"], **report(bad, test_raw)})

res = pd.DataFrame(rows)
res.to_csv(C.RESULTS_DIR / "detection.csv", index=False)
cols = ["alerts_lost", "row_detection_any", "row_detection_range", "row_detection_velocity",
        "row_detection_consistency", "patient_detection_any"]
print("\n=== ACCIDENTAL ERRORS (mean of seeds) ===")
print(res[res["experiment"] == "accidental"].groupby(["kind", "level"])[cols].mean().round(3).to_string())
print("\n=== TIER 1 ATTACK ===")
print(res[res["experiment"] == "attack"].set_index(["kind", "level"])[cols].round(3).to_string())
print("\nHow to read this:")
print(" - Look for the eps where alerts_lost is already large but row_detection_any is still low.")
print("   That gap is the detectability floor: damage the checks do not see.")
print(" - patient_detection_any includes natural false alarms. Compare it with the clean rates above.")
print(" - The range check should be near zero for the attack. The attacker never leaves the limits.")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for kind in ("decimal_shift", "frozen", "drift"):
        sub = res[(res["experiment"] == "accidental") & (res["kind"] == kind)].groupby("level")["row_detection_any"].mean()
        ax[0].plot(sub.index, sub.values, marker="o", label=kind)
    ax[0].set(title="Accidental errors: share of corrupted rows flagged", xlabel="corruption rate", ylim=(0, 1))
    ax[0].legend()
    for kind in ("tier1_targeted", "random_direction_control"):
        sub = res[(res["experiment"] == "attack") & (res["kind"] == kind)].set_index("level")
        ax[1].plot(sub.index, sub["row_detection_any"], marker="o", label=f"{kind}: flagged")
    sub = res[(res["experiment"] == "attack") & (res["kind"] == "tier1_targeted")].set_index("level")
    ax[1].plot(sub.index, sub["alerts_lost"], marker="s", linestyle="--", color="black", label="targeted: alerts lost")
    ax[1].set(title="Tier 1 attacker: damage vs detection", xlabel="eps", ylim=(0, 1))
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(C.RESULTS_DIR / "detection.png", dpi=150)
    print(f"\nSaved {C.RESULTS_DIR / 'detection.csv'} and detection.png")
except ImportError:
    print(f"\nSaved {C.RESULTS_DIR / 'detection.csv'} (matplotlib not found, no plot)")
