from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import yaml


def load_clinical_config(
    rules_path: str | Path = "config/clinical_rules.yaml",
    settings_path: str | Path = "config/settings.yaml",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load dataset-agnostic clinical bounds and technical settings from YAML."""
    with open(rules_path, "r", encoding="utf-8") as f:
        rules = yaml.safe_load(f)
    with open(settings_path, "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)
    return rules, settings


def check_univariate_bounds(
    vital_name: str, value: float, rules_cfg: Dict[str, Any]
) -> Tuple[bool, str]:
    """Check a single reading against hard_min and hard_max in clinical_rules.yaml."""
    spec = rules_cfg.get("variables", {}).get(vital_name)
    if not spec or value is None or math.isnan(value):
        return True, "OK"
    h_min = spec.get("hard_min")
    h_max = spec.get("hard_max")
    if h_min is not None and value < h_min:
        return False, f"{vital_name}={value} < hard_min ({h_min})"
    if h_max is not None and value > h_max:
        return False, f"{vital_name}={value} > hard_max ({h_max})"
    return True, "OK"


def evaluate_cross_rules(row: Dict[str, float]) -> List[Dict[str, str]]:
    """Evaluate cross-variable physiological rules defined in config/clinical_rules.yaml."""
    violations: List[Dict[str, str]] = []

    def _has(*keys: str) -> bool:
        return all(k in row and row[k] is not None and not math.isnan(row[k]) for k in keys)

    if _has("SBP", "MAP", "DBP") and not (row["SBP"] > row["MAP"] > row["DBP"]):
        violations.append({"id": "BP_ORDER", "severity": "hard"})

    if _has("SBP", "MAP", "DBP"):
        est_map = (row["SBP"] + 2.0 * row["DBP"]) / 3.0
        if abs(row["MAP"] - est_map) > 15.0:
            violations.append({"id": "MAP_FORMULA", "severity": "review"})

    if _has("HR", "SBP") and row["SBP"] > 0:
        si = row["HR"] / row["SBP"]
        if not (0.2 <= si <= 3.0):
            violations.append({"id": "SHOCK_INDEX_EXTREME", "severity": "review"})

    if _has("pH", "HCO3", "PaCO2") and row["PaCO2"] > 0 and row["HCO3"] > 0:
        expected_ph = 6.1 + math.log10(row["HCO3"] / (0.03 * row["PaCO2"]))
        if abs(row["pH"] - expected_ph) > 0.15:
            violations.append({"id": "ACID_BASE_CONSISTENCY", "severity": "review"})

    if _has("Hct", "Hgb") and abs(row["Hct"] - 3.0 * row["Hgb"]) > 6.0:
        violations.append({"id": "HGB_HCT_RULE_OF_THREE", "severity": "review"})

    if _has("O2Sat", "SaO2") and abs(row["O2Sat"] - row["SaO2"]) > 10.0:
        violations.append({"id": "SAT_AGREEMENT", "severity": "review"})

    if _has("Bilirubin_direct", "Bilirubin_total") and row["Bilirubin_direct"] > row["Bilirubin_total"]:
        violations.append({"id": "BILIRUBIN_ORDER", "severity": "hard"})

    if _has("Lactate", "HR", "MAP") and (row["Lactate"] > 4.0 and row["HR"] < 100.0 and row["MAP"] > 70.0):
        violations.append({"id": "HIGH_LACTATE_NORMAL_HEMODYNAMICS", "severity": "review"})

    return violations


def flatline_check(df: pd.DataFrame, vitals: List[str], min_consecutive: int = 6) -> np.ndarray:
    """Flag the entire frozen run once a vital stays unchanged for >= min_consecutive readings."""
    flagged = np.zeros(len(df), dtype=bool)
    for _, grp in df.groupby("patient_id", sort=False):
        idx = grp.index.to_numpy()
        for v in vitals:
            if v not in grp.columns:
                continue
            vals = grp[v].to_numpy(dtype=float)
            run_len = 1
            for i in range(1, len(vals)):
                if not np.isnan(vals[i]) and vals[i] == vals[i - 1]:
                    run_len += 1
                    if run_len >= min_consecutive:
                        flagged[idx[i - run_len + 2 : i + 1]] = True
                else:
                    run_len = 1
    return flagged


def cross_sensor_check(df: pd.DataFrame, max_bpm_diff: float = 15.0) -> np.ndarray:
    """Flag rows where ECG HR and secondary pulse-oximeter pulse rate differ by > max_bpm_diff."""
    if "HR" not in df.columns or "SpO2_pulse" not in df.columns:
        return np.zeros(len(df), dtype=bool)
    hr = df["HR"].to_numpy(dtype=float)
    spo2_hr = df["SpO2_pulse"].to_numpy(dtype=float)
    valid = (~np.isnan(hr)) & (~np.isnan(spo2_hr))
    return valid & (np.abs(hr - spo2_hr) > max_bpm_diff)


def run_statistical_rule_engine(
    df: pd.DataFrame, vitals: List[str], rules_cfg: Dict[str, Any]
) -> np.ndarray:
    """Combine univariate bounds, cross-variable rules, flatline_check, and cross_sensor_check."""
    flagged = flatline_check(df, vitals, min_consecutive=6) | cross_sensor_check(df, max_bpm_diff=15.0)
    for i, row in enumerate(df.to_dict(orient="records")):
        if flagged[i]:
            continue
        for v in vitals:
            val = row.get(v)
            if val is not None and not (isinstance(val, float) and math.isnan(val)):
                ok, _ = check_univariate_bounds(v, float(val), rules_cfg)
                if not ok:
                    flagged[i] = True
                    break
        if not flagged[i] and evaluate_cross_rules(row):
            flagged[i] = True
    return flagged

