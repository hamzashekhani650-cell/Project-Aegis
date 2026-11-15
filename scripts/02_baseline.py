"""
Step 2: train baseline models and report how well they do, with confidence intervals.

    python scripts/02_baseline.py

What it does
  - Builds features (carried-forward values, 'was it measured', 'hours since', 6-hour trends)
  - Splits PATIENTS into train / validation / test (see config/settings.yaml)
  - Trains logistic regression and XGBoost (if installed)
  - Reports AUROC and AUPRC with 95% intervals (resampling whole patients), Brier score before
    and after calibration, and sensitivity at 85% and 90% specificity
  - If the other hospital set (set B) was downloaded, also reports how the model does there
  - Saves results/baseline_metrics.csv
"""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # lets 'import common' work however the script is started
import common as C  # noqa: E402

exp = C.prepare_data()
ytr, yva, yte = exp.y["train"], exp.y["val"], exp.y["test"]
test_ids = exp.parts["test"]["patient_id"].values
const_brier = brier_score_loss(yte, np.full(len(yte), ytr.mean()))

rows = []
for name, model in C.make_models().items():
    print(f"\nTraining {name} ...")
    model.fit(exp.X["train"], ytr)
    pv = model.predict_proba(exp.X["val"])[:, 1]
    pt = model.predict_proba(exp.X["test"])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(pv, yva)       # calibration learned on validation data
    ci = C.bootstrap_ci(pt, yte, test_ids)
    row = {"model": name, "test_positive_rate": round(float(yte.mean()), 4),
           "AUROC": round(C.roc_auc_score(yte, pt), 4),
           "AUROC_95%": f"{ci['AUROC_lo']:.3f} to {ci['AUROC_hi']:.3f}",
           "AUPRC": round(C.average_precision_score(yte, pt), 4),
           "AUPRC_95%": f"{ci['AUPRC_lo']:.3f} to {ci['AUPRC_hi']:.3f}",
           "Brier_raw": round(brier_score_loss(yte, pt), 5),
           "Brier_calibrated": round(brier_score_loss(yte, iso.predict(pt)), 5),
           "Brier_if_always_guess_base_rate": round(const_brier, 5)}
    for s in (0.85, 0.90):
        sens, got = C.sens_at_spec(pv, yva, pt, yte, s)
        row[f"sens@spec{int(s * 100)}"] = round(sens, 3)
        row[f"actual_spec{int(s * 100)}"] = round(got, 3)
    if "external" in exp.X:                                            # outside check on the other hospital
        pe = model.predict_proba(exp.X["external"])[:, 1]
        ye = exp.y["external"]
        sens, got = C.sens_at_spec(pv, yva, pe, ye, 0.90)
        row.update({"setB_positive_rate": round(float(ye.mean()), 4),
                    "setB_AUROC": round(C.roc_auc_score(ye, pe), 4),
                    "setB_AUPRC": round(C.average_precision_score(ye, pe), 4),
                    "setB_sens@spec90": round(sens, 3), "setB_actual_spec90": round(got, 3)})
    rows.append(row)

out = pd.DataFrame(rows)
print("\n=== TEST SET RESULTS (row level, patients resampled for the intervals) ===")
print(out.T.to_string(header=False))
print("\nHow to read this:")
print(" - AUPRC should be compared with test_positive_rate. A useless model scores about that number.")
print(" - AUROC 0.5 is chance, 1.0 is perfect. The 95% range shows how much it wobbles with different patients.")
print(" - Brier: lower is better. If Brier_calibrated is not below Brier_if_always_guess_base_rate,")
print("   the percentages are not trustworthy as real risks, even if the ranking is useful.")
print(" - setB_* rows (if present) are the outside check: trained on set A, tested on a different hospital.")
out.to_csv(C.RESULTS_DIR / "baseline_metrics.csv", index=False)
print(f"\nSaved {C.RESULTS_DIR / 'baseline_metrics.csv'}")
