"""
Step 4 (RQ2): can simple checks catch the corruption, and where do they stop working?

    python scripts/04_detection.py

Five checks, all built from the clinical rules and from CLEAN training data only:
  range         a measured vital is outside its hard limits (clinical_rules.yaml)
  velocity      a vital changed faster per hour than max_change_per_hour (clinical_rules.yaml)
  consistency   the COMBINATION of vitals is unusual (Mahalanobis distance from clean training data;
                the alarm line lets only about 1% of clean rows through, see settings.yaml)
  flatline      (new in v2) the exact same value was recorded again and again. Catches a frozen sensor.
                The run length that counts is learned per vital from clean data (a patient can sit at
                O2Sat 100 for hours, so that vital gets a longer allowance than heart rate).
  bp_order      (new in v2) rule BP_ORDER: systolic must exceed mean pressure, which must exceed diastolic.
  bp_formula    (new in v2) mean pressure should match (SBP + 2*DBP)/3. The allowed gap is learned from
                clean data (1% false alarms). Catches one blood-pressure number drifting or being nudged.
A row is flagged ("any") if at least one check fires.

It then re-runs the same corruptions as script 03 and reports, for each:
  row_detection      share of corrupted rows that were flagged
  patient_detection  share of corrupted patients with at least one flag during their stay
  alerts_lost        the damage to the sepsis model (same meaning as in script 03)
  sens_change        change in sensitivity versus clean (negative = worse)
Reading damage next to detection shows the detectability floor: the size of change where the
model is already hurt but the checks no longer notice.

Honest limits
  - Drift in heart rate, temperature, breathing rate or O2 saturation has no second sensor to compare
    with, so only the range, speed and combination checks can see it. Expect low detection there.
  - Adding checks also adds false alarms. The clean-data false-alarm rates are printed first and saved to
    results/detection_clean_false_alarms.csv. Always compare detection with them.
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
DET = C.S.get("detection", {})
FA_RATE = DET.get("consistency_false_alarm_rate", 0.01)
FLAT_MIN = int(DET.get("flatline_min_readings", 6))
BP = ["SBP", "MAP", "DBP"]

# ---------------------------------------------------------------- consistency check
ff_train = train.groupby("patient_id")[C.VITALS].ffill()
vit_median = ff_train.median()
Xt = ff_train.fillna(vit_median).values
mu = Xt.mean(axis=0)
inv_cov = np.linalg.pinv(np.cov(Xt.T) + 1e-6 * np.eye(len(C.VITALS)))


def consistency_distance(raw):
    X = raw.groupby("patient_id")[C.VITALS].ffill().fillna(vit_median).values
    d = X - mu
    return np.einsum("ij,jk,ik->i", d, inv_cov, d)


dist_thr = float(np.quantile(consistency_distance(val), 1 - FA_RATE))


# ---------------------------------------------------------------- flatline check
def run_position(raw, col):
    """For each measured reading: how many readings in a row (in this patient) had exactly this value."""
    s = raw[col].dropna()
    pid_s = raw.loc[s.index, "patient_id"]
    same = s == s.groupby(pid_s).shift(1)
    run_id = (~same).cumsum()
    return s.groupby(run_id).cumcount() + 1


FLAT_N = {c: int(max(FLAT_MIN, np.ceil(np.quantile(run_position(train, c), 0.999)) + 1)) for c in C.VITALS}


def flatline_flags(raw):
    flag = np.zeros(len(raw), bool)
    for c in C.VITALS:
        pos = run_position(raw, c)
        flag[pos[pos >= FLAT_N[c]].index.values] = True
    return flag


# ---------------------------------------------------------------- blood-pressure cross checks
def bp_residual(raw):
    f = raw.groupby("patient_id")[BP].ffill()
    return (f["MAP"] - (f["SBP"] + 2 * f["DBP"]) / 3).values


bp_thr = float(np.nanquantile(np.abs(bp_residual(val)), 1 - FA_RATE))


def bp_order_flags(raw):
    f = raw.groupby("patient_id")[BP].ffill()
    complete = f.notna().all(axis=1).values
    ok = ((f["SBP"] > f["MAP"]) & (f["MAP"] > f["DBP"])).values
    return complete & ~ok


def bp_formula_flags(raw):
    return np.abs(bp_residual(raw)) > bp_thr    # NaN compares as False, so missing data never flags


# ---------------------------------------------------------------- range and velocity checks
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
         "consistency": consistency_distance(raw) > dist_thr, "flatline": flatline_flags(raw),
         "bp_order": bp_order_flags(raw), "bp_formula": bp_formula_flags(raw)}
    f["any"] = np.logical_or.reduce(list(f.values()))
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
print(f"Blood-pressure formula gap allowed (from clean validation data): {bp_thr:.2f} mmHg")
print("Flatline: same value this many readings in a row counts as frozen:", FLAT_N)
print("\n=== FALSE ALARMS ON CLEAN TEST DATA (nothing was corrupted) ===")
fa_rows = []
for name, f in clean_flags.items():
    rows_pct, pat_pct = f.mean() * 100, pd.Series(f).groupby(pid).any().mean() * 100
    print(f"  {name:12s} rows flagged: {rows_pct:5.2f}%   patients with at least one flag: {pat_pct:5.1f}%")
    fa_rows.append({"check": name, "rows_flagged_pct": rows_pct, "patients_flagged_pct": pat_pct})
pd.DataFrame(fa_rows).to_csv(C.RESULTS_DIR / "detection_clean_false_alarms.csv", index=False)
for r_ in fa_rows:
    if r_["check"] != "any" and r_["rows_flagged_pct"] > 3:
        print(f"  WARNING: '{r_['check']}' flags {r_['rows_flagged_pct']:.1f}% of CLEAN rows. It is noisy on this data,")
        print("           so treat its detection numbers with care and tell me (the rule or its limit may need a fix).")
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
                         **damage(exp.score(bad)), **report(bad, test_raw)})

# ------------------------------------------------------------------ attack
print("Running Tier 1 attack experiments (picking the best direction for each size) ...")
target = C.target_rows(test_raw)
for eps in C.S["attack"]["eps"]:
    bad = C.run_attack(test_raw, eps, C.attack_signs(exp, eps), target)
    rows.append({"experiment": "attack", "kind": "tier1_targeted", "level": eps,
                 **damage(exp.score(bad)), **report(bad, test_raw)})
    for s in C.S["accidental"]["seeds"]:
        bad = C.run_attack(test_raw, eps, C.random_signs(len(test_raw), s), target)
        rows.append({"experiment": "attack", "kind": "random_direction_control", "level": eps, "seed": s,
                     **damage(exp.score(bad)), **report(bad, test_raw)})

res = pd.DataFrame(rows)
res.to_csv(C.RESULTS_DIR / "detection.csv", index=False)
main_cols = ["sens_change", "alerts_lost", "row_detection_any", "patient_detection_any"]
check_cols = [f"row_detection_{n}" for n in ("range", "velocity", "consistency", "flatline", "bp_order", "bp_formula")]
for title, sel in (("ACCIDENTAL ERRORS (mean of seeds)", res["experiment"] == "accidental"),
                   ("TIER 1 ATTACK (control = mean of seeds)", res["experiment"] == "attack")):
    g = res[sel].groupby(["kind", "level"])
    print(f"\n=== {title}: damage and overall detection ===")
    print(g[main_cols].mean().round(3).to_string())
    print(f"\n=== {title}: share of corrupted rows each check caught ===")
    print(g[check_cols].mean().round(3).to_string())
print(f"\nFor comparison, the 'any' check flags {clean_any_rate * 100:.1f}% of rows on CLEAN data.")
print("\nHow to read this:")
print(" - Look for the eps where sens_change / alerts_lost is already large but row_detection_any is still low.")
print("   That gap is the detectability floor: damage the checks do not see.")
print(" - Frozen sensors should now be caught by 'flatline'. Drift is only partly catchable (see the top note).")
print(" - Did bp_formula catch the attacker? If yes, a smarter attacker must also keep blood pressures consistent.")
print(" - patient_detection_any includes natural false alarms. Compare it with the clean rates above.")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for kind in ("decimal_shift", "frozen", "drift"):
        sub = res[(res["experiment"] == "accidental") & (res["kind"] == kind)].groupby("level")["row_detection_any"].mean()
        ax[0].plot(sub.index, sub.values, marker="o", label=kind)
    ax[0].axhline(clean_any_rate, color="grey", ls=":", label="clean data flag rate")
    ax[0].set(title="Accidental errors: share of corrupted rows flagged", xlabel="corruption rate", ylim=(0, 1))
    ax[0].legend()
    att = res[res["experiment"] == "attack"]
    t = att[att["kind"] == "tier1_targeted"].set_index("level")
    r = att[att["kind"] == "random_direction_control"].groupby("level").mean(numeric_only=True)
    ax[1].plot(t.index, t["row_detection_any"], marker="o", label="tier1_targeted: flagged")
    ax[1].plot(r.index, r["row_detection_any"], marker="o", label="random_direction_control: flagged")
    ax[1].plot(t.index, t["alerts_lost"], marker="s", linestyle="--", color="black", label="targeted: alerts lost")
    ax[1].axhline(clean_any_rate, color="grey", ls=":", label="clean data flag rate")
    ax[1].set(title="Tier 1 attacker: damage vs detection", xlabel="eps", ylim=(0, 1))
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(C.RESULTS_DIR / "detection.png", dpi=150)
    print(f"\nSaved {C.RESULTS_DIR / 'detection.csv'} and detection.png")
except ImportError:
    print(f"\nSaved {C.RESULTS_DIR / 'detection.csv'} (matplotlib not found, no plot)")
