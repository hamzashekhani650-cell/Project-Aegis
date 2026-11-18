# Project Aegis: Securing Clinical AI Against Data Corruption and Tampering

Project Aegis is a security and data integrity framework designed to protect clinical machine learning models from data corruption, sensor failures, and adversarial manipulation. 

While modern clinical AI models demonstrate high predictive accuracy, they operate on the assumption that input data is pristine. In real-world Intensive Care Unit (ICU) environments, data is frequently compromised by broken sensors, clerical errors, or malicious tampering. Project Aegis addresses this vulnerability by implementing a multi-layered defense system that validates data plausibility and cryptographic provenance before it reaches the predictive model.

## Problem Statement

Hospitals increasingly rely on AI to predict conditions such as sepsis hours before clinical onset. However, these models are highly fragile:
1. Accidental Errors: Sensor malfunctions (e.g., frozen values) or data entry errors (e.g., decimal shifts) cause false alarms and clinician alert fatigue.
2. Targeted Manipulation: Adversarial actors can subtly nudge vital signs within normal physiological limits to mask a patient's deteriorating condition.
3. The Statistical Blind Spot: Sophisticated, coordinated edits can bypass standard statistical anomaly detectors entirely, rendering the AI blind to critical events.

## The Aegis Framework

Aegis operates as an intermediary layer between the hospital data pipeline and the clinical AI, enforcing three distinct levels of validation:

### Layer 1: Baseline Predictive Model
A calibrated machine learning model (XGBoost) trained exclusively on continuous vital signs. This layer provides the baseline sepsis risk assessment using robust, trend-aware features, intentionally excluding lab values which are frequently missing in real-time ICU streams.

### Layer 2: Statistical Integrity Detector
An automated plausibility engine that flags physiological anomalies. It enforces rules based on:
- Range checks (impossible physiological values)
- Velocity checks (impossible rates of change)
- Covariance checks (Mahalanobis distance for multivariate vital sign relationships)
- Flatline detection (repeated identical values indicating sensor failure)

### Layer 3: Cryptographic Provenance (Digital Receipts)
Because statistical rules cannot detect tiny, coordinated edits that remain within normal physiological bounds, Layer 3 provides cryptographic security. It stamps every data point with a digital receipt and locks them in a hash chain. If a historical record is altered—even by a fraction of a percent—the chain breaks, identifying the exact point of tampering.

## Key Experimental Findings

Experiments were conducted using the PhysioNet/Computing in Cardiology Challenge 2019 dataset (20,336 ICU patients).

**Baseline Performance and Generalization**
- The baseline model achieves an AUROC of 0.814 on the primary test set using only vital signs.
- Applying heavy regularization to prevent overfitting improved cross-hospital generalization on an external dataset (Set B), increasing the AUROC from 0.720 to 0.774.

**Model Fragility to Adversarial Attacks**
- A Tier 1 targeted attack, which nudges vital signs by up to 10% within normal limits, reduces the model's sensitivity by approximately 20%.
- Under sophisticated attack conditions, up to 42% of genuine sepsis alerts are silently suppressed.

**The Statistical Blind Spot**
- The Layer 2 Statistical Integrity Detector successfully identifies approximately 98% of accidental errors and large-scale attacks.
- However, against a Tier 2 evasive attacker designed to bypass statistical thresholds, the detection rate drops to less than 2%. This finding empirically demonstrates that statistical validation alone is insufficient, necessitating the cryptographic provenance of Layer 3.

## Repository Structure

project-aegis/
├── README.md
├── config/
│   ├── clinical_rules.yaml   # Physiological limits and velocity rules
│   └── settings.yaml         # Technical settings (features, seeds, attack sizes)
├── scripts/
│   ├── common.py             # Shared code (features, corruption, detection logic)
│   ├── 01_explore.py         # Data loading, summarization, and rule validation
│   ├── 02_baseline.py        # Baseline AI training and calibration
│   ├── 03_degradation.py     # AI fragility testing (accidental and Tier 1 attacks)
│   ├── 04_detection.py       # Layer 2 Statistical Integrity Detector evaluation
│   ├── 05_external.py        # Cross-hospital validation (Set B)
│   ├── 08_realistic_attacker.py # Tier 2 Evasive Attacker simulation
│   └── run_all.py            # End-to-end pipeline execution
├── results/                  # Output CSVs and visualizations
├── data/                     # Raw and processed data (git-ignored)
└── artifacts/                # Saved models and attack signatures (git-ignored)

## Implementation and Quick Start

### Prerequisites
- Python 3.8+
- Dependencies listed in `requirements.txt`

### Execution
To run the full experimental pipeline:

```bash
git clone https://github.com/hamzashekhani650-cell/Project-Aegis.git
cd Project-Aegis
pip install -r requirements.txt

# Download the open dataset (Sets A and B)
python scripts/download_data.py A B

# Execute the full pipeline
python scripts/run_all.py
