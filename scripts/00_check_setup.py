"""
Step 0: check that the project is set up correctly BEFORE running anything.

    python scripts/00_check_setup.py

It looks for the most common problems: wrong file names (spaces, missing underscores),
missing packages, missing data, and data accidentally tracked by git.
It never changes anything. It only tells you what to fix.
"""
import importlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
problems, warnings = [], []


def norm(name):
    return name.lower().replace(" ", "_").replace("-", "_")


# ---------------------------------------------------------------- 1. files
required = [
    "config/clinical_rules.yaml", "config/settings.yaml",
    "scripts/common.py", "scripts/01_explore.py", "scripts/02_baseline.py",
    "scripts/03_degradation.py", "scripts/04_detection.py", "scripts/download_data.py",
    ".gitignore", "README.md",
]
print("== Files ==")
for rel in required:
    path = ROOT / rel
    if path.exists():
        print(f"  ok       {rel}")
        continue
    folder = path.parent
    near = [p.name for p in folder.glob("*") if norm(p.name) == norm(path.name)] if folder.exists() else []
    if near:
        problems.append(f"'{folder.relative_to(ROOT)}/{near[0]}' should be named exactly '{path.name}'")
        print(f"  WRONG    {rel}   (found '{near[0]}')")
    else:
        problems.append(f"missing file: {rel}")
        print(f"  MISSING  {rel}")

# ---------------------------------------------------------------- 2. packages
print("\n== Python packages ==")
for pkg, needed in [("pandas", True), ("numpy", True), ("sklearn", True), ("yaml", True), ("joblib", True),
                    ("pyarrow", False), ("xgboost", False), ("matplotlib", False)]:
    try:
        importlib.import_module(pkg)
        print(f"  ok       {pkg}")
    except ImportError:
        label = "MISSING " if needed else "optional"
        print(f"  {label} {pkg}")
        (problems if needed else warnings).append(f"{pkg} is not installed (pip install -r requirements.txt)")

# ---------------------------------------------------------------- 3. rules version
try:
    import yaml
    rules = yaml.safe_load((ROOT / "config" / "clinical_rules.yaml").read_text(encoding="utf-8"))
    print(f"\n== Rules file ==\n  version {rules['meta']['version']}, reviewed_by: {rules['meta']['reviewed_by']}")
    if rules["meta"]["reviewed_by"] is None:
        warnings.append("clinical_rules.yaml has not been reviewed by a clinician yet")
except Exception as e:  # noqa: BLE001
    problems.append(f"could not read clinical_rules.yaml: {e}")

# ---------------------------------------------------------------- 4. data
print("\n== Data ==")
raw = ROOT / "data" / "raw"
files = list(raw.rglob("*.psv")) if raw.exists() else []
if files:
    sets = sorted({f.parent.name for f in files})
    print(f"  {len(files):,} patient files in {len(sets)} folder(s): {sets}")
else:
    print("  no .psv files found in data/raw/")
    warnings.append("no data yet. Run: python scripts/download_data.py")
print("  processed table:", "found" if list((ROOT / 'data' / 'processed').glob('challenge2019.*')) else "not yet created")

# ---------------------------------------------------------------- 5. git safety
try:
    out = subprocess.run(["git", "ls-files", "data", "*.psv", "*.parquet"], cwd=ROOT,
                         capture_output=True, text=True, timeout=20).stdout.split()
    if out:
        problems.append(f"git is tracking {len(out):,} data files. Run: git rm -r --cached data && git commit")
        print(f"\n  WARNING: git is tracking {len(out):,} data files")
except Exception:  # noqa: BLE001
    pass

print("\n== Summary ==")
for w in warnings:
    print("  note:   ", w)
for p in problems:
    print("  FIX:    ", p)
if not problems:
    print("  Everything needed is in place.")
sys.exit(1 if problems else 0)
