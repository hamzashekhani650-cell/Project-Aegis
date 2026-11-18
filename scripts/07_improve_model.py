"""
Step 7: can we make the sepsis model stronger WITHOUT making it easier to fool?

    python scripts/07_improve_model.py --quick      # rough first look, uses 25% of the training patients
    python scripts/07_improve_model.py              # full run (long: plan for 30 to 60 minutes)
    python scripts/07_improve_model.py --adopt trends_labs     # make a variant the model used by scripts 03 to 06

It trains five versions of the model and compares them on the same test patients:
  base          the current model (feature level 0)
  trends        + changes over 2 and 12 hours, spread / lowest / highest over 6 hours, shock index, pulse pressure
  trends_labs   + the other lab tests (value, measured flag, hours since measured)
  best_noise    the better of the two above, trained also on copies of the training patients with random noise
  best_adv      the better of the two above, trained also on copies of the training sepsis patients that a
                greedy attacker (aimed at the version WITHOUT this training) has nudged toward "looks healthy".
                This is adversarial training: showing the model the tricks so it learns to resist them.

For every version it reports two kinds of numbers, because a stronger model is only useful if it is not more fragile:
  ACCURACY    AUROC and AUPRC on the test patients (with 95% intervals), Brier score after calibration,
              sensitivity at 90% specificity, and the same on set B (a different hospital) without re-tuning.
  FRAGILITY   change in sensitivity when vital signs get random noise (5%), and under a greedy Tier 1 attacker at
              2%, 5% and 10%. The attacker is re-aimed at each version (so it is not a stale attack).
              More negative = easier to fool. Random noise that RAISES sensitivity means the model reads noise as danger.

How to choose: prefer the version with the best VALIDATION AUPRC (val_AUPRC column) that is not clearly more fragile.
The test numbers are for reporting, not for choosing. After choosing, adopt it and rerun:
    python scripts/07_improve_model.py --adopt <name>
    python scripts/run_all.py --from 2
To undo: delete the file artifacts/adopted_model.json.

Honest limits: the greedy attacker here is weaker than the refined one in script 06. After adopting a model, script 06
re-measures it against the strongest attacker. Any gain on one hospital needs set B to be believed.
Saves results/model_variants.csv and model_variants.png
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))   # lets 'import common' work however the script is started
import common as C  # noqa: E402

ARGS = sys.argv[1:]
if "--adopt" in ARGS:
    name = ARGS[ARGS.index("--adopt") + 1]
    meta = C.ARTIFACT_DIR / f"variant_{name}.json"
    if not meta.exists():
        have = sorted(p.stem.replace("variant_", "") for p in C.ARTIFACT_DIR.glob("variant_*.json"))
        raise SystemExit(f"No saved variant called '{name}'. Saved variants: {have or 'none yet (run this script first)'}")
    info = json.loads(meta.read_text())
    C.ADOPT_FILE.write_text(json.dumps({"variant": name, "rich": info["rich"], "file": f"variant_{name}.joblib"}))
    raise SystemExit(f"Adopted '{name}' (feature level {info['rich']}). Now run:  python scripts/run_all.py --from 2\n"
                     "To undo, delete artifacts/adopted_model.json")

QUICK = "--quick" in ARGS
SEEDS = C.S["accidental"]["seeds"]
NOISE_EPS, ATTACK_EPS = 0.05, (0.02, 0.05, 0.10)
C.ARTIFACT_DIR.mkdir(exist_ok=True)

base = C.prepare_data(rich=0, external_features=False, train_fraction=0.25 if QUICK else 1.0)
parts = base.parts
test_raw, yte = parts["test"], base.y["test"]
test_ids = test_raw["patient_id"].values
target = C.target_rows(test_raw)
ext_raw = C.sample_patients(parts["external"], C.S["data"].get("external_max_patients", 8000)) if "external" in parts else None
if ext_raw is not None:
    yext = ext_raw["SepsisLabel"].values
    print(f"Set B sample: {ext_raw['patient_id'].nunique():,} patients")
del base


def new_model():
    models = C.make_models()
    return models["XGBoost"] if "XGBoost" in models else models["Logistic regression"]


def fragility(exp):
    """Noise and greedy-attack damage for the model inside exp (sensitivity change, fixed threshold)."""
    thr = exp.threshold
    p0 = exp.score(test_raw)
    alert0 = p0 >= thr
    out = {}
    ch, fa = [], []
    healthy_target = target & (yte == 0)
    for s in SEEDS:
        p = exp.score(C.run_attack(test_raw, NOISE_EPS, C.random_signs(len(test_raw), s), target))
        ch.append(C.bootstrap_sens_change(test_ids, yte, alert0, p >= thr, n_boot=50)[0])
        fa.append(float((p[healthy_target] >= thr).mean()) - float((p0[healthy_target] >= thr).mean()))
    out["noise5_sens_change"], out["noise5_false_alarm_change"] = float(np.mean(ch)), float(np.mean(fa))
    for eps in ATTACK_EPS:
        signs = C.best_directions(test_raw, exp.score, eps, target)
        p = exp.score(C.run_attack(test_raw, eps, signs, target))
        c, lo, hi = C.bootstrap_sens_change(test_ids, yte, alert0, p >= thr)
        out[f"greedy{int(eps * 100)}_sens_change"] = c
        out[f"greedy{int(eps * 100)}_lo"], out[f"greedy{int(eps * 100)}_hi"] = lo, hi
    return out


def evaluate_variant(name, exp, model, rich, note):
    exp.model, exp.model_name = model, name
    pv = model.predict_proba(exp.X["val"])[:, 1]
    exp.threshold = float(np.quantile(pv[exp.y["val"] == 0], C.S["model"]["target_specificity"]))
    pt = model.predict_proba(exp.X["test"])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(pv, exp.y["val"])
    ci = C.bootstrap_ci(pt, yte, test_ids)
    sens, spec = C.sens_at_spec(pv, exp.y["val"], pt, yte, 0.90)
    row = {"variant": name, "features": rich, "note": note,
           "val_AUROC": C.roc_auc_score(exp.y["val"], pv), "val_AUPRC": C.average_precision_score(exp.y["val"], pv),
           "AUROC": C.roc_auc_score(yte, pt), "AUROC_lo": ci["AUROC_lo"], "AUROC_hi": ci["AUROC_hi"],
           "AUPRC": C.average_precision_score(yte, pt), "AUPRC_lo": ci["AUPRC_lo"], "AUPRC_hi": ci["AUPRC_hi"],
           "Brier_calibrated": brier_score_loss(yte, iso.predict(pt)),
           "Brier_if_always_guess_base_rate": brier_score_loss(yte, np.full(len(yte), exp.y["train"].mean())),
           "sens_at_90spec": sens, "actual_spec": spec}
    if ext_raw is not None:
        pe = exp.score(ext_raw)
        ev = C.evaluate(pe, yext, exp.threshold)
        row.update({"setB_AUROC": ev["AUROC"], "setB_AUPRC": ev["AUPRC"], "setB_sensitivity": ev["sensitivity"],
                    "setB_specificity": ev["specificity"]})
    print(f"  measuring fragility of '{name}' ...")
    row.update(fragility(exp))
    joblib.dump(model, C.ARTIFACT_DIR / f"variant_{name}.joblib")
    (C.ARTIFACT_DIR / f"variant_{name}.json").write_text(json.dumps({"rich": rich}))
    print(f"  {name}: test AUROC {row['AUROC']:.3f}, AUPRC {row['AUPRC']:.3f}, greedy 5% sens change {row['greedy5_sens_change']:+.3f}")
    return row


def train_exp(rich):
    return C.with_features(parts, rich, external_features=False)


rows, val_auprc = [], {}
for name, rich, note in (("base", 0, "current features"), ("trends", 1, "+ multi-window trends, spread, shock index"),
                         ("trends_labs", 2, "+ all other lab tests")):
    print(f"\n=== {name} ===")
    exp = train_exp(rich)
    model = new_model()
    print("  training ...")
    model.fit(exp.X["train"], exp.y["train"])
    row = evaluate_variant(name, exp, model, rich, note)
    rows.append(row)
    val_auprc[rich] = row["val_AUPRC"]
    del exp, model

best_rich = 2 if val_auprc[2] >= val_auprc[1] else 1
best_name = "trends_labs" if best_rich == 2 else "trends"
print(f"\nBest feature set on validation data: {best_name}. Building the two training-augmentation variants on it.")

exp = train_exp(best_rich)
train = parts["train"]
ever = train.groupby("patient_id")["SepsisLabel"].max()
rng_keep = np.random.default_rng(C.S["split"]["seed"])
others = ever[ever == 0].index.to_series().sample(frac=0.3, random_state=C.S["split"]["seed"])
keep_ids = set(ever[ever == 1].index) | set(others)
aug_base = train[train["patient_id"].isin(keep_ids)].reset_index(drop=True)
sep_only = train[train["patient_id"].isin(set(ever[ever == 1].index))].reset_index(drop=True)
allrows = lambda df: np.ones(len(df), bool)  # noqa: E731

print("\n=== best_noise ===")
Xs, ys = [exp.X["train"]], [exp.y["train"]]
for i, eps in enumerate((0.02, 0.05)):
    noisy = C.run_attack(aug_base, eps, C.random_signs(len(aug_base), 100 + i), allrows(aug_base))
    Xs.append(C.featurize(noisy, exp.medians, best_rich)[0])
    ys.append(aug_base["SepsisLabel"].values)
model = new_model()
print(f"  training on {sum(len(y) for y in ys):,} rows (clean + noisy copies) ...")
model.fit(np.vstack(Xs), np.concatenate(ys))
rows.append(evaluate_variant("best_noise", exp, model, best_rich, f"{best_name} + random noise in training"))
del Xs, ys, model

print("\n=== best_adv ===")
ref = joblib.load(C.ARTIFACT_DIR / f"variant_{best_name}.joblib")
ref_score = lambda raw: ref.predict_proba(C.featurize(raw, exp.medians, best_rich)[0])[:, 1]  # noqa: E731
Xs, ys = [exp.X["train"]], [exp.y["train"]]
for eps in (0.02, 0.05, 0.10):
    signs = C.best_directions(sep_only, ref_score, eps, None)
    attacked = C.run_attack(sep_only, eps, signs, allrows(sep_only))
    Xs.append(C.featurize(attacked, exp.medians, best_rich)[0])
    ys.append(sep_only["SepsisLabel"].values)
model = new_model()
print(f"  training on {sum(len(y) for y in ys):,} rows (clean + attacked sepsis copies) ...")
model.fit(np.vstack(Xs), np.concatenate(ys))
rows.append(evaluate_variant("best_adv", exp, model, best_rich, f"{best_name} + adversarial training"))

res = pd.DataFrame(rows)
res.to_csv(C.RESULTS_DIR / "model_variants.csv", index=False)
show = ["variant", "val_AUPRC", "AUROC", "AUPRC", "Brier_calibrated", "sens_at_90spec"]
if ext_raw is not None:
    show += ["setB_AUROC", "setB_AUPRC"]
print("\n=== ACCURACY ===")
print(res[show].round(4).to_string(index=False))
print("\n=== FRAGILITY (change in sensitivity; more negative = easier to fool) ===")
fr = ["variant", "noise5_sens_change", "noise5_false_alarm_change", "greedy2_sens_change", "greedy5_sens_change", "greedy10_sens_change"]
print(res[fr].round(3).to_string(index=False))
print("\nHow to read this:")
print(" - A variant is better only if accuracy goes up AND fragility does not get clearly worse (compare with 'base').")
print(" - Compare AUPRC with the base rate printed in baseline_metrics.csv. AUROC differences under about 0.01 are within noise.")
print(" - Check setB_*: if the gain disappears on the other hospital, it was overfitting to set A.")
print(" - noise5_sens_change above zero means random noise made the model alarm MORE. Smaller is more robust.")
print("Choose by val_AUPRC (not the test columns), then:  python scripts/07_improve_model.py --adopt <variant>")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    x = np.arange(len(res))
    ax[0].bar(x, res["AUROC"], yerr=[res["AUROC"] - res["AUROC_lo"], res["AUROC_hi"] - res["AUROC"]], capsize=3)
    ax[0].set(title="AUROC on test patients (bars = 95% range)", ylim=(max(0.5, res["AUROC_lo"].min() - 0.03), 1.0))
    ax[1].bar(x, res["AUPRC"], yerr=[res["AUPRC"] - res["AUPRC_lo"], res["AUPRC_hi"] - res["AUPRC"]], capsize=3, color="tab:green")
    ax[1].set(title="AUPRC on test patients (bars = 95% range)")
    w = 0.38
    ax[2].bar(x - w / 2, res["greedy5_sens_change"], w, label="greedy attacker 5%")
    ax[2].bar(x + w / 2, res["noise5_sens_change"], w, label="random noise 5%")
    ax[2].axhline(0, color="grey", lw=0.8)
    ax[2].set(title="Change in sensitivity (more negative = easier to fool)")
    ax[2].legend(fontsize=8)
    for a_ in ax:
        a_.set_xticks(x)
        a_.set_xticklabels(res["variant"], rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(C.RESULTS_DIR / "model_variants.png", dpi=150)
    print(f"\nSaved {C.RESULTS_DIR / 'model_variants.csv'} and model_variants.png")
except ImportError:
    print(f"\nSaved {C.RESULTS_DIR / 'model_variants.csv'} (matplotlib not found, no plot)")
