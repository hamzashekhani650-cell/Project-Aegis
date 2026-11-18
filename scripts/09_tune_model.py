"""
Step 9: tune the XGBoost model properly (the settings in settings.yaml were never searched).

    python scripts/09_tune_model.py --quick      # rough first look: 25% of the training patients, 6 settings
    python scripts/09_tune_model.py              # full run: 14 settings (plan for 30 to 60 minutes)
    python scripts/07_improve_model.py --adopt tuned     # only if the tuned model wins (see below)

Why: the current model uses fixed settings (300 trees, depth 5, learning rate 0.1) with no early stopping and no
regularisation. Step 7 showed that adding features does not help. This step changes the model's SETTINGS instead.
It tries the current settings plus random alternatives (tree depth, learning rate, minimum leaf size, row and column
sampling, regularisation, positive-class weight), each with early stopping on the validation patients, and keeps the
one with the best validation AUPRC. The test patients are never used for choosing.

Reports the same two kinds of numbers as step 7, for the current model and the tuned one:
  ACCURACY    AUROC and AUPRC on test patients (95% intervals), Brier after calibration, sensitivity at 90% specificity,
              and the same on set B (a different hospital) with no re-tuning.
  FRAGILITY   change in sensitivity under random noise (5%) and a greedy attacker (2%, 5%, 10%), re-aimed at each model.
A tuned model is only worth adopting if accuracy is clearly better (also on set B) and fragility is not clearly worse.

Honest expectation: tuning usually gives a small gain (AUROC around +0.01 to +0.03 at best). It will not turn this into
a state-of-the-art model. If nothing beats the current settings, that is the answer and we keep the current model.

Saves results/tuning_candidates.csv (every setting tried) and results/tuned_vs_current.csv, plus artifacts/variant_tuned.*
"""
import json
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))   # lets 'import common' work however the script is started
import common as C  # noqa: E402

try:
    from xgboost import XGBClassifier
except ImportError:
    raise SystemExit("xgboost is not installed here. Run:  pip install -r requirements.txt")

QUICK = "--quick" in sys.argv[1:]
N_TRIES = 6 if QUICK else 14
SEEDS = C.S["accidental"]["seeds"]
NOISE_EPS, ATTACK_EPS = 0.05, (0.02, 0.05, 0.10)
C.ARTIFACT_DIR.mkdir(exist_ok=True)

exp = C.prepare_data(rich=0, external_features=False, train_fraction=0.25 if QUICK else 1.0)
parts = exp.parts
Xtr, ytr, Xva, yva = exp.X["train"], exp.y["train"], exp.X["val"], exp.y["val"]
test_raw, yte = parts["test"], exp.y["test"]
test_ids = test_raw["patient_id"].values
target = C.target_rows(test_raw)
ext_raw = C.sample_patients(parts["external"], C.S["data"].get("external_max_patients", 8000)) if "external" in parts else None
yext = ext_raw["SepsisLabel"].values if ext_raw is not None else None
pos_ratio = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
cur = dict(C.S["model"]["xgboost"])


def build(params):
    p = {**params, "tree_method": "hist", "n_jobs": -1, "random_state": C.S["model"]["seed"],
         "early_stopping_rounds": 30, "eval_metric": "aucpr"}
    return XGBClassifier(**p)


def candidates():
    rng = random.Random(C.S["model"]["seed"])
    yield "current_settings", {**cur, "n_estimators": 1000}          # same settings, but early stopping picks the tree count
    for i in range(N_TRIES - 1):
        yield f"try_{i + 1}", {
            "n_estimators": 1000,
            "max_depth": rng.choice([3, 4, 5, 6, 8]),
            "learning_rate": rng.choice([0.03, 0.05, 0.1]),
            "min_child_weight": rng.choice([1, 5, 20, 50]),
            "subsample": rng.choice([0.6, 0.8, 1.0]),
            "colsample_bytree": rng.choice([0.5, 0.8, 1.0]),
            "reg_lambda": rng.choice([1, 5, 20]),
            "scale_pos_weight": rng.choice([1, 1, float(np.sqrt(pos_ratio))])}


print(f"Trying {N_TRIES} settings with early stopping on the validation patients ...")
tried, best = [], None
for name, params in candidates():
    m = build(params)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    pv = m.predict_proba(Xva)[:, 1]
    row = {"name": name, "val_AUPRC": average_precision_score(yva, pv), "val_AUROC": roc_auc_score(yva, pv),
           **{k: v for k, v in params.items() if k != "n_estimators"}}
    tried.append(row)
    print(f"  {name:16s} val AUPRC {row['val_AUPRC']:.4f}  val AUROC {row['val_AUROC']:.4f}  "
          f"(depth {params.get('max_depth')}, lr {params.get('learning_rate')})")
    if best is None or row["val_AUPRC"] > best[0]:
        best = (row["val_AUPRC"], name, m, params)
pd.DataFrame(tried).sort_values("val_AUPRC", ascending=False).to_csv(C.RESULTS_DIR / "tuning_candidates.csv", index=False)
print(f"\nBest on validation data: {best[1]} (val AUPRC {best[0]:.4f})")
tuned_model, tuned_params = best[2], best[3]


def fragility(e):
    thr = e.threshold
    p0 = e.score(test_raw)
    alert0 = p0 >= thr
    out, ch, fa = {}, [], []
    healthy_target = target & (yte == 0)
    for s in SEEDS:
        p = e.score(C.run_attack(test_raw, NOISE_EPS, C.random_signs(len(test_raw), s), target))
        ch.append(C.bootstrap_sens_change(test_ids, yte, alert0, p >= thr, n_boot=50)[0])
        fa.append(float((p[healthy_target] >= thr).mean()) - float((p0[healthy_target] >= thr).mean()))
    out["noise5_sens_change"], out["noise5_false_alarm_change"] = float(np.mean(ch)), float(np.mean(fa))
    for eps in ATTACK_EPS:
        signs = C.best_directions(test_raw, e.score, eps, target)
        p = e.score(C.run_attack(test_raw, eps, signs, target))
        c, lo, hi = C.bootstrap_sens_change(test_ids, yte, alert0, p >= thr)
        out[f"greedy{int(eps * 100)}_sens_change"], out[f"greedy{int(eps * 100)}_lo"], out[f"greedy{int(eps * 100)}_hi"] = c, lo, hi
    return out


def measure(name, model):
    e = C.Experiment(parts, exp.X, exp.y, exp.medians, 0)
    e.model, e.model_name = model, name
    pv = model.predict_proba(Xva)[:, 1]
    e.threshold = float(np.quantile(pv[yva == 0], C.S["model"]["target_specificity"]))
    pt = model.predict_proba(exp.X["test"])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(pv, yva)
    ci = C.bootstrap_ci(pt, yte, test_ids)
    sens, _ = C.sens_at_spec(pv, yva, pt, yte, 0.90)
    row = {"model": name, "val_AUPRC": average_precision_score(yva, pv),
           "AUROC": roc_auc_score(yte, pt), "AUROC_lo": ci["AUROC_lo"], "AUROC_hi": ci["AUROC_hi"],
           "AUPRC": average_precision_score(yte, pt), "AUPRC_lo": ci["AUPRC_lo"], "AUPRC_hi": ci["AUPRC_hi"],
           "Brier_calibrated": brier_score_loss(yte, iso.predict(pt)), "sens_at_90spec": sens}
    if ext_raw is not None:
        ev = C.evaluate(e.score(ext_raw), yext, e.threshold)
        row.update({"setB_AUROC": ev["AUROC"], "setB_AUPRC": ev["AUPRC"]})
    print(f"  measuring fragility of '{name}' ...")
    row.update(fragility(e))
    return row


print("\nMeasuring the current model and the tuned model on the test patients and set B ...")
current = C.get_main_model(exp).model
rows = [measure("current", current), measure("tuned", tuned_model)]
res = pd.DataFrame(rows)
res.to_csv(C.RESULTS_DIR / "tuned_vs_current.csv", index=False)
joblib.dump(tuned_model, C.ARTIFACT_DIR / "variant_tuned.joblib")
(C.ARTIFACT_DIR / "variant_tuned.json").write_text(json.dumps({"rich": 0}))

acc = ["model", "val_AUPRC", "AUROC", "AUROC_lo", "AUROC_hi", "AUPRC", "Brier_calibrated", "sens_at_90spec"]
if ext_raw is not None:
    acc += ["setB_AUROC", "setB_AUPRC"]
print("\n=== ACCURACY ===")
print(res[acc].round(4).to_string(index=False))
print("\n=== FRAGILITY (change in sensitivity; more negative = easier to fool) ===")
print(res[["model", "noise5_sens_change", "noise5_false_alarm_change", "greedy2_sens_change", "greedy5_sens_change",
           "greedy10_sens_change"]].round(3).to_string(index=False))
print("\nTuned settings:", {k: v for k, v in tuned_params.items()})
print("\nHow to read this:")
print(" - Adopt the tuned model only if AUROC and AUPRC are higher than 'current' by more than the width of the 95% range,")
print("   the gain also shows on set B, and the fragility rows are not clearly more negative.")
print(" - A small gain (under about 0.01 AUROC) is within noise. Then we keep the current model and say so.")
print(" - To adopt:  python scripts/07_improve_model.py --adopt tuned   then   python scripts/run_all.py --from 2")
print(f"\nSaved {C.RESULTS_DIR / 'tuned_vs_current.csv'} and tuning_candidates.csv")
