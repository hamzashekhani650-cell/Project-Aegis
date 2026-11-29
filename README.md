# Project Aegis: Attack Lab

An interactive dashboard that asks one question: **can hospital AI be trusted when its data can be changed?**

Hospitals are starting to use AI to warn doctors early about sepsis, a life-threatening reaction to infection. That AI only knows what the bedside numbers tell it. Project Aegis tests what happens when those numbers are altered, by mistake or on purpose, and what actually protects patients.

## What you can do in the dashboard

- **Watch an attack:** a made-up patient, 24 hours of readings. Choose what happens to the data and see what the AI, the data sanity checks and the digital signatures each do about it.
- **Mistakes vs attacks:** how a deliberate attack compares with everyday data errors.
- **Outsider attacks:** what someone can do without access to the real AI.
- **Data sanity checks:** which simple rules catch tampering, and which attackers get past them.
- **Signed records:** what digital signatures catch, and what they cannot.
- **Summary report:** a plain-English summary you can download.
- **How it works:** the approach, a glossary, and the limits.

## Main findings

- A small, targeted attack on 1% of readings hides about 12.7% of real sepsis warnings. Misplaced decimals on 20% of readings hide about 10.8%.
- Basic data checks catch crude attackers but not careful ones. A stealth attacker can hide over 20% of warnings while only about 2% of its edits are flagged.
- Digital signatures stop tampering after data is recorded, but not a faulty sensor that signs wrong numbers.

Figures are read from the CSV files in the results folder, so the dashboard always matches them.

## Data and privacy

- The research behind the results uses the public PhysioNet/CinC Challenge 2019 sepsis dataset.
- This repository contains **only aggregate result tables**. It contains no patient records.
- The live demo page uses a made-up patient and a simple, transparent warning score. It illustrates the mechanism and is not evidence.

## Run it on your own computer

1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Create and switch on a virtual environment (Windows PowerShell):
   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
4. Install the requirements:
   ```
   pip install -r requirements.txt
   ```
5. Start the app:
   ```
   python -m streamlit run app.py
   ```
6. Stop the app:
   - Press `Ctrl + C` in the terminal where Streamlit is running.
   - If it is still running in the background on port `8501` (Windows PowerShell):
     ```powershell
     Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique | Where-Object { $_ -gt 0 } | ForEach-Object { Stop-Process -Id $_ -Force }
     ```

## Files

- `app.py`: the dashboard.
- `.streamlit/config.toml`: the light colour theme.
- `requirements.txt`: Python packages needed.
- `results/degradation.csv`: mistakes versus a targeted attack.
- `results/tier2.csv`: crude, skilled and stealth attackers, with the data check results.
- `results/realistic.csv`: outsider attackers using stand-in models.
- `results/provenance_breach_eval.csv`: tampering scenarios against signed records.
- `results/baseline_metrics.csv`: baseline model scores (optional).

## Limits

- One public dataset from one hospital system. Results may not transfer to other hospitals.
- Attackers are simulated by code. No real hospital system was tested.
- The alert level was fixed before the attacks, and results depend on that choice.
- Signed records protect data after capture only. They do not protect against a broken sensor or a stolen signing key.
- This is a research prototype. It is not a medical device and is not for clinical use.

