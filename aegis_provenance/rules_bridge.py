from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Tuple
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
    """
    Evaluate cross-variable physiological rules defined in config/clinical_rules.yaml
    for a single patient-hour observation dictionary.
    """
    violations: List[Dict[str, str]] = []

    def _has(*keys: str) -> bool:
        return all(k in row and row[k] is not None and not math.isnan(row[k]) for k in keys)

    # 1. BP_ORDER: SBP > MAP > DBP
    if _has("SBP", "MAP", "DBP"):
        if not (row["SBP"] > row["MAP"] > row["DBP"]):
            violations.append({"id": "BP_ORDER", "severity": "hard"})

    # 2. MAP_FORMULA: abs(MAP - (SBP + 2*DBP)/3) <= 15
    if _has("SBP", "MAP", "DBP"):
        est_map = (row["SBP"] + 2.0 * row["DBP"]) / 3.0
        if abs(row["MAP"] - est_map) > 15.0:
            violations.append({"id": "MAP_FORMULA", "severity": "review"})

    # 3. SHOCK_INDEX_EXTREME: 0.2 <= HR/SBP <= 3.0
    if _has("HR", "SBP") and row["SBP"] > 0:
        si = row["HR"] / row["SBP"]
        if not (0.2 <= si <= 3.0):
            violations.append({"id": "SHOCK_INDEX_EXTREME", "severity": "review"})

    # 4. ACID_BASE_CONSISTENCY: Henderson-Hasselbalch
    if _has("pH", "HCO3", "PaCO2") and row["PaCO2"] > 0 and row["HCO3"] > 0:
        expected_ph = 6.1 + math.log10(row["HCO3"] / (0.03 * row["PaCO2"]))
        if abs(row["pH"] - expected_ph) > 0.15:
            violations.append({"id": "ACID_BASE_CONSISTENCY", "severity": "review"})

    # 5. HGB_HCT_RULE_OF_THREE: abs(Hct - 3*Hgb) <= 6
    if _has("Hct", "Hgb"):
        if abs(row["Hct"] - 3.0 * row["Hgb"]) > 6.0:
            violations.append({"id": "HGB_HCT_RULE_OF_THREE", "severity": "review"})

    # 6. SAT_AGREEMENT: abs(O2Sat - SaO2) <= 10
    if _has("O2Sat", "SaO2"):
        if abs(row["O2Sat"] - row["SaO2"]) > 10.0:
            violations.append({"id": "SAT_AGREEMENT", "severity": "review"})

    # 7. BILIRUBIN_ORDER: Bilirubin_direct <= Bilirubin_total
    if _has("Bilirubin_direct", "Bilirubin_total"):
        if row["Bilirubin_direct"] > row["Bilirubin_total"]:
            violations.append({"id": "BILIRUBIN_ORDER", "severity": "hard"})

    # 8. HIGH_LACTATE_NORMAL_HEMODYNAMICS
    if _has("Lactate", "HR", "MAP"):
        if row["Lactate"] > 4.0 and row["HR"] < 100.0 and row["MAP"] > 70.0:
            violations.append({"id": "HIGH_LACTATE_NORMAL_HEMODYNAMICS", "severity": "review"})

    return violations