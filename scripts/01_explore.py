"""
Step 1: load the raw patient files, summarise them, and compare with the clinical rules.

    python scripts/01_explore.py

Reads every .psv file under data/raw/, joins them into one table (one row per patient per hour),
prints the basic facts, checks every value against the hard limits in config/clinical_rules.yaml,
and saves the table to data/processed/ (git-ignored).
"""
import numpy as np
import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # lets 'import common' work however the script is started
import common as C  # noqa: E402

files = sorted(C.RAW_DIR.rglob("*.psv"))
if not files:
    raise SystemExit(f"No .psv files found under {C.RAW_DIR}. Run: python scripts/download_data.py")

print(f"Reading {len(files):,} patient files (this can take a minute or two)...")
frames = []
for f in files:
    df = pd.read_csv(f, sep="|")
    df.insert(0, "patient_id", f"{f.parent.name}_{f.stem}")   # folder name keeps ids from clashing
    df.insert(1, "hospital_set", f.parent.name)
    df.insert(2, "hour", np.arange(len(df)))
    frames.append(df)
data = pd.concat(frames, ignore_index=True)

print("\n=== BASIC FACTS ===")
per_patient = data.groupby("patient_id")["SepsisLabel"].max()
print(f"Patients:                 {data['patient_id'].nunique():,}")
print(f"Patient-hours (rows):     {len(data):,}")
print(f"Patients who get sepsis:  {int(per_patient.sum()):,} ({per_patient.mean() * 100:.1f}%)")
print(f"Sepsis hours:             {int(data['SepsisLabel'].sum()):,} ({data['SepsisLabel'].mean() * 100:.2f}% of all hours)")
print(f"Median stay length:       {data.groupby('patient_id').size().median():.0f} hours")
print("\nPatients per hospital set:")
print(data.groupby("hospital_set")["patient_id"].nunique().to_string())

print("\n=== PERCENT MISSING, BY COLUMN (most complete first) ===")
print((data.isna().mean() * 100).sort_values().round(1).to_string())

print("\n=== VALUES OUTSIDE THE HARD LIMITS IN clinical_rules.yaml ===")
rows = []
for name, r in C.RULES["variables"].items():
    if name not in data.columns:
        print(f"(note) '{name}' is in the rules file but not in the data. Check the spelling.")
        continue
    if r.get("hard_min") is None or r.get("hard_max") is None:
        continue
    col = data[name].dropna()
    if col.empty:
        continue
    rows.append({"variable": name, "unit": r["unit"], "hard_min": r["hard_min"], "hard_max": r["hard_max"],
                 "data_min": round(col.min(), 2), "data_max": round(col.max(), 2),
                 "p0.1": round(col.quantile(0.001), 2), "p99.9": round(col.quantile(0.999), 2),
                 "n_below": int((col < r["hard_min"]).sum()), "n_above": int((col > r["hard_max"]).sum())})
print(pd.DataFrame(rows).to_string(index=False))
print("\nHow to read this: a hard limit should sit OUTSIDE nearly all real values.")
print("Do not widen a limit just to fit the data. Check the unit first, then ask whether")
print("the extreme values are physiologically possible or look like recording errors.")

C.PROC_DIR.mkdir(parents=True, exist_ok=True)
try:
    out = C.PROC_DIR / "challenge2019.parquet"
    data.to_parquet(out, index=False)
except ImportError:
    out = C.PROC_DIR / "challenge2019.csv.gz"
    data.to_csv(out, index=False)
    print("(pyarrow not found, saved as csv.gz instead. Run: pip install pyarrow)")
print(f"\nSaved table to {out}")
