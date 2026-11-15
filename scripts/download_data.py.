"""
Download the open PhysioNet/Computing in Cardiology Challenge 2019 sepsis data into data/raw/.

    python scripts/download_data.py            # set A only (about 20,000 patients)
    python scripts/download_data.py A B        # both sets (B = a different hospital, for outside validation)

Needs the AWS command line tool (pip install awscli). No account is needed: the data is open access.
Check the dataset's terms on its PhysioNet page before using or sharing it.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sets = [s.upper() for s in sys.argv[1:]] or ["A"]

if shutil.which("aws") is None:
    print("Installing the AWS command line tool ...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "awscli"], check=False)
if shutil.which("aws") is None:
    raise SystemExit("The 'aws' command is not available. Run: pip install awscli   then try again.")

for s in sets:
    if s not in ("A", "B"):
        raise SystemExit(f"Unknown set '{s}'. Use A and/or B.")
    dest = ROOT / "data" / "raw" / f"training_set{s}"
    dest.mkdir(parents=True, exist_ok=True)
    src = f"s3://physionet-open/challenge-2019/1.0.0/training/training_set{s}/"
    print(f"Downloading set {s} to {dest} (a few minutes) ...")
    subprocess.run(["aws", "s3", "sync", "--no-sign-request", "--only-show-errors", src, str(dest)], check=True)
    print(f"  files now in folder: {len(list(dest.glob('*.psv'))):,}")
print("Done. Next: python scripts/01_explore.py")
