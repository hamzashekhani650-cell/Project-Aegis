"""
Run the whole pipeline in order, stopping at the first problem.

    python scripts/run_all.py              # checks, explore, baseline, degradation, detection, set B check, stronger attackers
    python scripts/run_all.py --from 2     # start from step 2 (for example after step 1 already ran)

Download the data first (once):  python scripts/download_data.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
steps = ["00_check_setup.py", "01_explore.py", "02_baseline.py", "03_degradation.py", "04_detection.py",
         "05_external.py", "06_tier2.py", "10_provenance_eval.py"]
start = int(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else 0
for step in steps[start:]:
    if step == "05_external.py" and not any((ROOT / "data" / "raw" / "training_setB").glob("*.psv")):
        print("\nSkipping 05_external.py: set B is not downloaded. To add it later:")
        print("  python scripts/download_data.py B   then   python scripts/01_explore.py   then   python scripts/05_external.py")
        continue
    print(f"\n{'=' * 70}\nRUNNING {step}\n{'=' * 70}")
    code = subprocess.run([sys.executable, str(ROOT / "scripts" / step)], cwd=ROOT).returncode
    if code != 0:
        raise SystemExit(f"\n{step} stopped with an error. Fix it, then rerun with: python scripts/run_all.py --from {steps.index(step)}")
print("\nAll steps finished. Results are in the results/ folder.")

