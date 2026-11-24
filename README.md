# Project Aegis

**Can clinical AI trust its inputs?**
Open research on input integrity, adversarial fragility and tamper detection in sepsis prediction.

> **Research use only.** Nothing here is a medical device or clinical advice.
> **No patient data is stored in this repository.** The `data/` and `artifacts/` folders are git-ignored.

---

## The idea in 30 seconds

Hospitals are starting to use AI that reads a patient's vital signs and blood tests and warns when someone may be developing **sepsis**, a dangerous reaction to infection. These models trust their numbers completely. Almost nobody checks whether the numbers are correct before the model sees them.

Numbers can go wrong **by accident** (a decimal slip, a stuck sensor, a drifting sensor) or **on purpose** (someone nudges values so a sick patient looks healthier). Aegis measures how much that matters, whether simple checks can catch it, and where those checks stop working.

Sepsis is the proof of concept. The larger idea is a trust layer that sits in front of any clinical AI and answers one question: **can we trust the numbers going in?**

## What we found so far

All numbers are from the sepsis model (XGBoost, AUROC 0.81) on **real, de-identified ICU records** from the open PhysioNet/CinC 2019 data. The tampering is **simulated**. Nothing was tested in a live hospital. Results are preliminary.

| # | Finding | Evidence |
|---|---|---|
| 1 | **Small changes do real damage.** Changing vital signs by only 1 to 2% removes 12 to 17% of the model's correct alerts, when the attacker has full access to the model, labels and alert threshold (a worst case). | `results/tier2.csv` |
| 2 | **Simple checks do not see small changes.** At 1 to 5% the integrity checks flag changed rows at about the normal false-alarm rate. They start to notice only at about 10% and above. | `results/detection.csv`, `tier2.csv` |
| 3 | **A smarter attacker is worse than our first one.** At 20% the refined attacker removes 43% of correct alerts, against 28% for the old one. | `results/tier2.csv` |
| 4 | **An attacker who knows the checks can hide.** It still removes about 22% of correct alerts while staying at the clean flag rate. An independent detector (Isolation Forest) catches only 1 to 7% of its changed rows. | `results/tier2.csv` |
| 5 | **A realistic outsider does less, but still something.** With no access to the model, labels or threshold (it trains its own copy on another hospital's data), it lowers sensitivity by about 3 to 4 points at 1 to 2%, unflagged. Larger changes stop working. | `results/realistic.csv` |
| 6 | **It held on a second hospital**, with a smaller effect (roughly half). | `results/external.csv` |
| 7 | **A better model is not the fix.** Extra trend features did not improve accuracy and made the model easier to attack. Tuning the model's settings did not improve accuracy at one hospital, but a more regularised model carried over better to a second hospital (set B AUROC 0.72 to 0.77). | `results/model_variants.csv`, `tuned_vs_current.csv` |

**What this means:** statistics alone cannot protect the data. That is the case for the next layer, signed data provenance, which checks where a value came from, not just whether it looks normal.

**What this does not mean:** that anyone is attacking hospital AI today, or that these numbers would match a real hospital.

## How the pipeline works

Everything runs from numbered scripts. Each reads the results of the earlier ones.

| Step | Script | Question it answers | Output |
|---|---|---|---|
| 0 | `00_check_setup.py` | Is everything named and installed correctly? | a list of any problem |
| 1 | `01_explore.py` | What is in the data, and does it match the clinical rules? | `data/processed/` table |
| 2 | `02_baseline.py` | How good is the model, and is its risk score calibrated? | `baseline_metrics.csv` |
| 3 | `03_degradation.py` | **RQ1:** how much does corruption hurt the model? | `degradation.csv` and `.png` |
| 4 | `04_detection.py` | **RQ2:** can simple checks catch it? | `detection.csv`, `.png` |
| 5 | `05_external.py` | Does it hold at a different hospital (set B)? | `external.csv`, `.png` |
| 6 | `06_tier2.py` | How much damage survives if the attacker is stronger and evasive? | `tier2.csv`, `.png` |
| 7 | `07_improve_model.py` | Do more features or noise training make the model stronger without making it easier to fool? | `model_variants.csv`, `.png` |
| 8 | `08_realistic_attacker.py` | What can an outsider do with no access to the model or labels? | `realistic.csv`, `.png` |
| 9 | `09_tune_model.py` | Does tuning the model's settings help? | `tuned_vs_current.csv`, `tuning_candidates.csv` |

`run_all.py` runs steps 0 to 6. Steps 7 to 9 are experiments you run on their own.

### The attackers

| Attacker | What it can do |
|---|---|
| Old (Tier 1, greedy) | Pushes every vital sign up or down, whichever lowers the model's risk. |
| Refined (Tier 1) | Can also leave a value alone, tries several strategies and keeps the best. |
| Evasive (Tier 2) | The refined changes, repaired so the integrity checks stay quiet. Knows how the defense works. |
| Realistic (step 8) | **No** access to the model, labels or threshold. Trains its own copy on set B. |
| Random control | Same size of change in random directions. Shows whether damage comes from being clever. |

Attackers 1 to 3 are **oracles**: they ask the hospital's model for scores and know which patients have sepsis. Treat their numbers as a worst case.

### The integrity checks

Range, velocity (change per hour), consistency (an unusual combination of vitals), flatline (a frozen sensor), blood-pressure order, and a blood-pressure formula check. All alarm lines are learned from clean training and validation data only. A patient triggers an **alert** only if at least 3 rows are flagged within 6 hours.

### The model improvement experiments (steps 7 and 9)

We tried to make the model stronger and measured whether it became easier to fool.

- **Step 7** trained trend features, extra labs, noise training and adversarial training. In a quick run, none beat the current model, trend features made it easier to attack, and noise or adversarial training made it alarm more under random noise.
- **Step 9** searched XGBoost settings (depth, learning rate, regularisation and others) with early stopping, choosing by validation data only. On the full run, accuracy at the main hospital did not change within the 95% ranges (AUROC 0.814 current, 0.808 tuned). The tuned model reacted less to random noise and transferred better to set B (AUROC 0.72 to 0.77). We kept the current model, because adopting a new one would mean rerunning every result for no clear gain at the main hospital.

To adopt a variant anyway: `python scripts/07_improve_model.py --adopt <name>`, then `python scripts/run_all.py --from 2`. To undo, delete `artifacts/adopted_model.json`.

## Folder layout

```
Project-Aegis/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── clinical_rules.yaml   physiological limits and rules (a draft, not clinician-reviewed)
│   └── settings.yaml         technical settings (features, seeds, attack sizes, detection)
├── scripts/                  steps 0 to 9, shared code in common.py
├── results/                  small CSV and PNG files, safe to commit
├── data/                     NOT committed
└── artifacts/                NOT committed (saved models)
```

## Quick start (GitHub Codespaces or any Python 3 environment)

## Run the dashboard

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Run **one command, then wait** until it prints its final message.

```bash
pip install -r requirements.txt
python scripts/download_data.py A B      # open data; set B is the outside-hospital check
python scripts/00_check_setup.py
python scripts/run_all.py                # steps 0 to 6; the attacker steps (3 and 6) take longest
```

Then, optionally:

```bash
python scripts/08_realistic_attacker.py
python scripts/09_tune_model.py --quick  # rough first look; drop --quick for the full run (30 to 60 minutes)
```

If a step fails, `run_all.py` prints the step to restart from, for example `python scripts/run_all.py --from 2`.
Deleting `artifacts/` makes the model retrain.

In `config/settings.yaml`, the data block should read `train_sets: ["training_setA"]` and `external_sets: ["training_setB"]`. Mixing set B into training removes the outside check.

## How to read the result charts

- A grey dotted line shows the clean baseline. Anything near it is invisible to the checks.
- On damage charts, lower is worse for the model (more negative means more damage).
- The x-axis is attack size. 0.05 means each value may change by up to 5%.
- Shaded bands and bars are 95% ranges. If a band does not include zero, the change is unlikely to be luck.

## Data

PhysioNet/Computing in Cardiology Challenge 2019 sepsis data: real, de-identified ICU records, open access. Follow the terms on its PhysioNet page and cite the challenge paper (Reyna et al., *Critical Care Medicine*, 2020).
Set A is used for training, validation and testing. Set B (a different hospital system) is only the outside check. Splits are always **by patient**, never by row.

- Never commit data. `.gitignore` blocks `data/`, `artifacts/`, `.psv`, `.parquet` and `.csv.gz`.
- Do not redistribute the raw data.
- No real patient rows may be pasted into online AI tools.

## Naming rules (these caused trouble before)

- File names use underscores and no spaces: `clinical_rules.yaml`, not `clinical rules.yaml`.
- Folders are exactly `config`, `scripts`, `results`.
- `.gitignore` starts with a dot.
- Run `python scripts/00_check_setup.py` any time something feels off. It spots near-miss names.

## Limitations

- The data are US ICU records collected for a 2019 challenge and may not transfer to other regions.
- The oracle attackers use the model's scores, the true labels and the alert threshold, which a real outsider would not have. Step 8 removes those advantages, and the damage there is smaller.
- The evasive attacker is built against the same checks it is measured by. Only the independent detector says anything fresh about it.
- The patient-level percentages rest on about 269 sepsis patients in the test set.
- The sepsis model is modest (AUROC 0.81, AUPRC 0.078), so it should not be read as a state-of-the-art predictor.
- Perturbation experiments show vulnerability under stated assumptions. They do not show that real attacks occur.
- `clinical_rules.yaml` is a draft and has not been reviewed by a clinician.
- A full literature review is still pending, so no novelty claim is made yet.

## Status and next steps

| Item | Status |
|---|---|
| Pipeline, steps 0 to 6, on real data | Done |
| Second-hospital check (set B) | Done |
| Stronger attackers (refined, evasive) | Done |
| Realistic attacker (step 8) | Done |
| Model improvement experiments (steps 7 and 9) | Done, no model change adopted |
| Signed-source (provenance) layer and cybersecurity layer | Next |
| Same attacks on a second model type (for example a neural network) | Planned |
| Clinician review of the rules file | Needed |
| Clinician study | Later, needs ethics approval |

## License

To be decided before the first public release.
