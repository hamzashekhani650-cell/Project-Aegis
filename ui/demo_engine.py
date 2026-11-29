"""Synthetic 24-hour patient simulator, sanity checks, and HMAC hash chain for Interactive Lab."""
from __future__ import annotations

import hashlib
import hmac
import json

import numpy as np
import pandas as pd

LIMITS = {  # hard_min, hard_max, max_change_per_hour (from clinical_rules.yaml draft v0.3)
    "HR": (20, 300, 80),
    "O2Sat": (30, 100, 30),
    "Temp": (25, 44, 3.0),
    "SBP": (30, 300, 100),
    "DBP": (10, 200, 70),
    "MAP": (20, 220, 70),
    "Resp": (2, 80, 30),
}
HEALTHY = dict(HR=76, O2Sat=98, Temp=36.8, SBP=122, DBP=74, Resp=15)
COLS = ["HR", "O2Sat", "Temp", "SBP", "DBP", "MAP", "Resp"]
DEMO_KEY = b"monitor-signing-key-demo"

ATTACK_OPTIONS = [
    "No tampering",
    "Crude overwrite (paste healthy values)",
    "Evasive (knows the checks)",
    "Stuck sensor (accident)",
]

GUIDED_PRESETS = {
    "Clean patient": {
        "patient": "Developing sepsis",
        "attack": "No tampering",
        "start": 8,
        "strength": 0.8,
        "signed": True,
        "stolen": False,
        "caption": "Baseline: no tampering. As sepsis develops, the early-warning score crosses 4 cleanly and every check stays quiet.",
    },
    "Stealth attack (invisible)": {
        "patient": "Developing sepsis",
        "attack": "Evasive (knows the checks)",
        "start": 8,
        "strength": 0.8,
        "signed": False,
        "stolen": False,
        "caption": "Dangerous blind spot: without signatures, an evasive attacker gently nudges vitals toward healthy values—hiding the warning while sanity checks stay silent.",
    },
    "Caught by signatures": {
        "patient": "Developing sepsis",
        "attack": "Evasive (knows the checks)",
        "start": 8,
        "strength": 0.8,
        "signed": True,
        "stolen": False,
        "caption": "Monitor-level signing enabled: the exact same stealth attack immediately breaks the hash chain at the first altered hour.",
    },
    "Stolen signing key": {
        "patient": "Developing sepsis",
        "attack": "Evasive (knows the checks)",
        "start": 8,
        "strength": 0.8,
        "signed": True,
        "stolen": True,
        "caption": "Key compromise limit: if an attacker steals the signing key, they can re-sign forged readings—signatures validate even though the warning is hidden.",
    },
    "Broken sensor blind spot": {
        "patient": "Developing sepsis",
        "attack": "Stuck sensor (accident)",
        "start": 8,
        "strength": 0.8,
        "signed": True,
        "stolen": False,
        "caption": "Why signatures need sanity checks: a stuck physical sensor signs its own frozen readings cleanly, so signatures pass—while the flatline check catches it.",
    },
}


def make_patient(kind: str, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 24
    t = np.arange(n) / (n - 1)
    if kind == "Developing sepsis":
        base_v = dict(
            HR=84 + 36 * t**1.3,
            Temp=37.0 + 1.6 * t**1.5,
            Resp=16 + 10 * t**1.4,
            SBP=124 - 28 * t**1.2,
            DBP=76 - 16 * t,
            O2Sat=97.5 - 5 * t,
        )
    else:
        base_v = dict(
            HR=np.full(n, 78.0),
            Temp=np.full(n, 36.8),
            Resp=np.full(n, 15.0),
            SBP=np.full(n, 122.0),
            DBP=np.full(n, 74.0),
            O2Sat=np.full(n, 98.0),
        )
    sd = dict(HR=1.5, Temp=0.1, Resp=0.6, SBP=2.0, DBP=1.5, O2Sat=0.4)
    df = pd.DataFrame({k: v + rng.normal(0, sd[k], n) for k, v in base_v.items()})
    df["MAP"] = df["DBP"] + (df["SBP"] - df["DBP"]) / 3 + rng.normal(0, 1, n)
    df = df.round({"HR": 0, "Resp": 0, "SBP": 0, "DBP": 0, "O2Sat": 0, "Temp": 1, "MAP": 0})
    df.index.name = "hour"
    return df[COLS]


def apply_attack(true: pd.DataFrame, kind: str, strength: float, start: int) -> pd.DataFrame:
    d = true.copy()
    n = len(d)
    if kind == "Crude overwrite (paste healthy values)":
        for k in ["HR", "SBP", "Resp", "Temp", "O2Sat"]:
            const = true[k].iloc[start] * (1 - strength) + HEALTHY[k] * strength
            d.loc[start:, k] = const
    elif kind == "Evasive (knows the checks)":
        ramp = 8
        smooth = true.rolling(5, center=True, min_periods=1).mean()
        for i in range(start, n):
            w = strength * min(1.0, (i - start + 1) / ramp)
            for k in ["HR", "Resp", "Temp", "O2Sat", "SBP", "DBP"]:
                d.loc[i, k] = true.loc[i, k] + w * (HEALTHY[k] - smooth.loc[i, k])
            resid = true.loc[i, "MAP"] - (true.loc[i, "SBP"] + 2 * true.loc[i, "DBP"]) / 3
            d.loc[i, "MAP"] = (d.loc[i, "SBP"] + 2 * d.loc[i, "DBP"]) / 3 + resid
    elif kind == "Stuck sensor (accident)":
        for k in ["HR", "SBP"]:
            d.loc[start:, k] = true[k].iloc[start - 1]
    return d.round({"HR": 0, "Resp": 0, "SBP": 0, "DBP": 0, "O2Sat": 0, "Temp": 1, "MAP": 0})


def run_checks(d: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=d.index)
    rng_flag = pd.Series(False, index=d.index)
    vel_flag = pd.Series(False, index=d.index)
    for k, (lo, hi, dmax) in LIMITS.items():
        rng_flag |= (d[k] < lo) | (d[k] > hi)
        vel_flag |= d[k].diff().abs() > dmax
    out["range"] = rng_flag
    out["velocity"] = vel_flag
    out["consistency"] = (d["MAP"] - (d["SBP"] + 2 * d["DBP"]) / 3).abs() > 6
    flat = pd.Series(False, index=d.index)
    for k in ["HR", "SBP"]:
        run = d[k].rolling(6).apply(lambda w: float(np.all(w == w[0])), raw=True)
        flat |= run.fillna(0).astype(bool)
    out["flatline"] = flat
    out["bp_order"] = d["SBP"] <= d["DBP"]
    return out


def toy_risk(d: pd.DataFrame) -> pd.Series:
    """Transparent toy early-warning score (NOT the Aegis XGBoost model)."""
    s = (d["HR"] > 90).astype(int) + (d["HR"] > 110).astype(int)
    s += (d["Resp"] > 20).astype(int) + (d["Resp"] > 24).astype(int)
    s += ((d["Temp"] > 38.0) | (d["Temp"] < 36.0)).astype(int)
    s += (d["SBP"] < 100).astype(int) + (d["SBP"] < 90).astype(int)
    s += (d["O2Sat"] < 94).astype(int) + (d["MAP"] < 65).astype(int)
    return s


def rec_bytes(row: pd.Series, hour: int) -> bytes:
    payload = {"h": int(hour), **{k: float(row[k]) for k in COLS}}
    return json.dumps(payload, sort_keys=True).encode()


def make_chain(d: pd.DataFrame) -> list[str]:
    prev, chain = "GENESIS", []
    for i in d.index:
        mac = hmac.new(DEMO_KEY, prev.encode() + rec_bytes(d.loc[i], i), hashlib.sha256).hexdigest()
        chain.append(mac)
        prev = mac
    return chain


def verify_chain(displayed: pd.DataFrame, stored: list[str]) -> list[int]:
    bad = []
    for j, i in enumerate(displayed.index):
        prev = "GENESIS" if j == 0 else stored[j - 1]
        mac = hmac.new(DEMO_KEY, prev.encode() + rec_bytes(displayed.loc[i], i), hashlib.sha256).hexdigest()
        if mac != stored[j]:
            bad.append(int(i))
    return bad


def first_hour(mask: pd.Series) -> int | None:
    idx = mask[mask].index
    return int(idx[0]) if len(idx) else None
