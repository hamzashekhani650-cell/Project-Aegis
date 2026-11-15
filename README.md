# Project Aegis

**Can clinical AI trust its inputs?**
An open research project on input integrity, adversarial fragility and tamper detection in sepsis prediction.

> **Research use only.** Nothing here is a medical device or clinical advice.
> **No patient data is stored in this repository.** The `data/` folder is git-ignored.

## The idea in 30 seconds

Hospitals use AI that reads a patient's vital signs and labs and warns when someone may be developing sepsis. Almost nobody checks whether those numbers are correct before the model sees them. They can be wrong by accident (decimal slips, stuck sensors, drift) or changed on purpose. Aegis measures how much that matters, whether simple checks can catch it, and where they stop working.

| Question | Script | What it produces |
|---|---|---|
| Is the baseline model any good? | `02_baseline.py` | AUROC, AUPRC, calibration, outside-hospital check |
| **RQ1:** how much does corruption hurt the model? | `03_degradation.py` | Degradation curves for accidental errors and a Tier 1 attacker |
| **RQ2:** can simple checks catch it, and where do they fail? | `04_detection.py` | Detection rates and the detectability floor |

Planned next: a Tier 2 attacker (keeps values consistent with each other), a provenance layer (who or what wrote each value, with a tamper-evident log), and an optional clinician study.

## Folder layout

```
project-aegis/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── clinical_rules.yaml   physiological limits and rules (clinical lead owns this)
│   └── settings.yaml         technical settings (features, seeds, attack sizes)
├── scripts/
│   ├── common.py             shared code (all scripts use it)
│   ├── 00_check_setup.py     checks names, packages and data before you run anything
│   ├── download_data.py      downloads the open data
│   ├── 01_explore.py         loads the data, summarises it, checks it against the rules
│   ├── 02_baseline.py        trains baseline models
│   ├── 03_degradation.py     RQ1 experiment
│   ├── 04_detection.py       RQ2 experiment
│   └── run_all.py            runs the steps in order
├── results/                  small result files (CSV and PNG) are safe to commit
├── data/                     NOT committed (raw and processed data)
└── artifacts/                NOT committed (saved models)
```

## Quick start in Google Colab

Run each block as its own cell.

```python
# 1. Get the code (use your own repository URL)
!git clone https://github.com/<your-username>/project-aegis.git
%cd project-aegis
!pip install -q -r requirements.txt
```
```python
# 2. Download the open data (set A; add B for the outside-hospital check)
!python scripts/download_data.py A B
```
```python
# 3. Check that everything is set up correctly
!python scripts/00_check_setup.py
```
```python
# 4. Run everything (about 15 to 30 minutes in total)
!python scripts/run_all.py
```

Or run one step at a time, for example `!python scripts/03_degradation.py`.
If a step fails, `run_all.py` tells you which step to restart from with `--from N`.

Colab erases its files when a session resets. Your code is safe on GitHub. The data and saved models are not, but both are rebuilt by the steps above.

## Data

PhysioNet/Computing in Cardiology Challenge 2019 sepsis data (open access; check the terms on its PhysioNet page).
Set A is used for training, validation and testing. Set B (a different hospital system) is used only as an outside check.
Splits are always **by patient**, never by row.

Rules for working with data:
- Never commit data. `.gitignore` blocks `data/`, `.psv`, `.parquet` and `.csv.gz`.
- If you later use credentialed data such as MIMIC-IV or eICU, every person needs their own PhysioNet credentials, and no patient rows may be pasted into online AI tools or shared.

## Naming rules (these caused trouble before)

- File names use underscores and no spaces: `clinical_rules.yaml`, not `clinical rules.yaml`.
- Folders are exactly `config`, `scripts`, `results`.
- `.gitignore` starts with a dot.
- Run `python scripts/00_check_setup.py` any time something feels off. It spots near-miss names.

## Limitations

- Results on US ICU data may not transfer to other regions.
- The Tier 1 attacker can query the model freely, which is a strong assumption, so results are a worst case.
- Perturbation experiments show vulnerability under stated assumptions. They do not show that real attacks occur.
- `clinical_rules.yaml` is a draft and has not yet been reviewed by a clinician.
- A literature review is still pending, so no novelty claim is made yet.

## Status

Early research. Baseline, degradation and detection scripts are in place. Results are not yet reported.

## License

To be decided before the first public release.
