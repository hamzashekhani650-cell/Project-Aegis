"""
Shared code for every Aegis script.

All the scripts import this file, so settings, feature building, corruption code
and scoring live in ONE place. If something needs changing, change it here (or in
config/settings.yaml), not in several scripts.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.isotonic import IsotonicRegression  # noqa: F401  (used by script 02)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
ARTIFACT_DIR = ROOT / "artifacts"
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------- config files
def _norm(name):
    return name.lower().replace(" ", "_").replace("-", "_")


def load_yaml(filename):
    """Load a config file, and give a clear message if the file name is slightly wrong."""
    path = CONFIG_DIR / filename
    if not path.exists():
        found = sorted(p.name for p in CONFIG_DIR.glob("*")) if CONFIG_DIR.exists() else []
        lines = [f"Could not find {path}", f"Files actually in {CONFIG_DIR}: {found}"]
        close = [n for n in found if _norm(n) == _norm(filename)]
        if close:
            lines.append(f"Looks like a naming slip. Rename '{close[0]}' to exactly '{filename}'.")
        raise SystemExit("\n".join(lines))
    return yaml.safe_load(path.read_text(encoding="utf-8"))


S = load_yaml("settings.yaml")
RULES = load_yaml("clinical_rules.yaml")

VITALS = S["features"]["vitals"]
LABS = S["features"]["labs"]
STATIC = S["features"]["static"]
FEATURES = VITALS + LABS
TREND_H = int(S["features"]["trend_hours"])
LIMITS = {v: (RULES["variables"][v]["hard_min"], RULES["variables"][v]["hard_max"]) for v in VITALS}
MAX_CHANGE = {v: RULES["variables"][v]["max_change_per_hour"] for v in VITALS}


# ------------------------------------------------------------------- loading
def load_table():
    """Load the combined table made by scripts/01_explore.py."""
    pq = PROC_DIR / "challenge2019.parquet"
    cz = PROC_DIR / "challenge2019.csv.gz"
    if pq.exists():
        try:
            return pd.read_parquet(pq)
        except ImportError:
            pass
    if cz.exists():
        return pd.read_csv(cz)
    raise SystemExit("Processed table not found. Run scripts/01_explore.py first.")


def apply_window(df):
    """Keep each sepsis patient's first positive hour plus a few hours after it.

    The dataset's label switches on about 6 hours before clinical onset and then stays on.
    Scoring the later hours would be too easy, so we focus on the early-warning window.
    """
    hours = S["window"]["hours_kept_after_first_positive"]
    if hours is None:
        return df
    first_pos = df[df["SepsisLabel"] == 1].groupby("patient_id")["hour"].min().rename("first_pos")
    df = df.merge(first_pos, on="patient_id", how="left")
    keep = df["first_pos"].isna() | (df["hour"] <= df["first_pos"] + hours)
    return df[keep].drop(columns="first_pos").reset_index(drop=True)


def assign_splits(df):
    """Split PATIENTS (never rows) into train / val / test. Patients from external sets get 'external'."""
    pat = df.groupby("patient_id").agg(ever=("SepsisLabel", "max"), hospital_set=("hospital_set", "first")).reset_index()
    ext_sets = S["data"]["external_sets"]
    main = pat[~pat["hospital_set"].isin(ext_sets)]
    ext = pat[pat["hospital_set"].isin(ext_sets)]
    seed = S["split"]["seed"]
    held = S["split"]["val_fraction"] + S["split"]["test_fraction"]
    train_p, rest_p = train_test_split(main, test_size=held, stratify=main["ever"], random_state=seed)
    val_p, test_p = train_test_split(rest_p, test_size=S["split"]["test_fraction"] / held,
                                     stratify=rest_p["ever"], random_state=seed)
    assign = {}
    for name, part in (("train", train_p), ("val", val_p), ("test", test_p), ("external", ext)):
        for pid in part["patient_id"]:
            assign[pid] = name
    return assign


# ------------------------------------------------------------------ features
EXTRA_LABS = ["Bilirubin_total", "Bilirubin_direct", "BUN", "Glucose", "pH", "PaCO2", "HCO3", "BaseExcess", "FiO2",
              "SaO2", "Potassium", "Chloride", "Calcium", "Magnesium", "Phosphate", "Hgb", "Hct", "AST", "Alkalinephos",
              "PTT", "Fibrinogen", "TroponinI"]


def featurize(raw, medians=None, rich=0):
    """Turn raw hourly rows into model inputs. Rows must be sorted by patient and hour.

    For each variable we make: the carried-forward value, 'was it measured this hour',
    'hours since it was last measured', and (vitals only) the change over the last few hours.
    Anything still missing is filled with TRAIN medians, so nothing leaks from test data.

    rich = 0  the original feature set
    rich = 1  adds, for each vital: changes over 2 and 12 hours, and the spread (standard deviation),
              lowest and highest value over the last 6 hours; plus shock index (HR / SBP) and pulse pressure
    rich = 2  everything in level 1, plus the other lab tests (each with value, measured flag, hours since)
    """
    rich = int(rich)
    static_cols = [c for c in STATIC if c in raw.columns]
    feat = FEATURES + ([c for c in EXTRA_LABS if c in raw.columns and c not in FEATURES] if rich >= 2 else [])
    pid = raw["patient_id"]
    grp = raw.groupby("patient_id")
    new = {}
    for c in feat:
        measured = raw[c].notna()
        last_hour = raw["hour"].where(measured).groupby(pid).ffill()
        ff = grp[c].ffill()
        new[f"{c}_ffill"] = ff
        new[f"{c}_measured"] = measured.astype("int8")
        new[f"{c}_age_h"] = raw["hour"] - last_hour
        if c in VITALS:
            new[f"{c}_trend"] = ff - ff.groupby(pid).shift(TREND_H)
    zero_cols, span_cols, derived = [], [], []
    if rich >= 1:
        for c in VITALS:
            ff = new[f"{c}_ffill"]
            g = ff.groupby(pid)
            new[f"{c}_d2"], new[f"{c}_d12"] = ff - g.shift(2), ff - g.shift(12)
            roll = g.rolling(6, min_periods=2)
            for name, fn in (("sd6", roll.std), ("min6", roll.min), ("max6", roll.max)):
                new[f"{c}_{name}"] = fn().reset_index(level=0, drop=True).reindex(raw.index)
            zero_cols += [f"{c}_d2", f"{c}_d12", f"{c}_sd6"]
            span_cols += [(f"{c}_min6", f"{c}_ffill"), (f"{c}_max6", f"{c}_ffill")]
        if "HR" in VITALS and "SBP" in VITALS:
            new["shock_index"] = new["HR_ffill"] / new["SBP_ffill"].where(new["SBP_ffill"] > 0)
            derived.append("shock_index")
        if "SBP" in VITALS and "DBP" in VITALS:
            new["pulse_pressure"] = new["SBP_ffill"] - new["DBP_ffill"]
            derived.append("pulse_pressure")
    F = pd.concat([raw[static_cols].reset_index(drop=True), pd.DataFrame(new).reset_index(drop=True)], axis=1)
    fill_cols = [f"{c}_ffill" for c in feat] + static_cols + derived
    trend_cols = [f"{c}_trend" for c in VITALS]
    age_cols = [f"{c}_age_h" for c in feat]
    if medians is None:
        medians = F[fill_cols].median()
    F[fill_cols] = F[fill_cols].fillna(medians).fillna(0)
    F[trend_cols] = F[trend_cols].fillna(0)
    F[age_cols] = F[age_cols].fillna(99)
    if rich >= 1:
        F[zero_cols] = F[zero_cols].fillna(0)
        for col, base in span_cols:
            F[col] = F[col].fillna(F[base])
    cols = (fill_cols + trend_cols + age_cols + [f"{c}_measured" for c in feat] + zero_cols
            + [c for c, _ in span_cols])
    return F[cols].astype("float32").values, medians


ADOPT_FILE = ARTIFACT_DIR / "adopted_model.json"


def adopted():
    """The model chosen with scripts/07_improve_model.py --adopt NAME, or None. Delete the json file to undo."""
    if ADOPT_FILE.exists():
        try:
            return json.loads(ADOPT_FILE.read_text())
        except ValueError:
            return None
    return None


class Experiment:
    """Everything the scripts need: split data, features, labels, and (later) the main model."""

    def __init__(self, parts, X, y, medians, rich=0):
        self.parts, self.X, self.y, self.medians, self.rich = parts, X, y, medians, rich
        self.model = None
        self.model_name = None
        self.model_key = None
        self.threshold = None

    def score(self, raw):
        X, _ = featurize(raw, self.medians, self.rich)
        return self.model.predict_proba(X)[:, 1]


def prepare_data(rich=None, external_features=True, train_fraction=1.0):
    """Load the table, split by patient, and build features.

    rich: feature level (0, 1, 2). None means: the adopted model's level, else settings features: rich, else 0.
    external_features: set False to skip building features for set B (it can still be scored later).
    train_fraction: below 1 uses only that share of the training patients (a quick, rough run).
    """
    if rich is None:
        ad = adopted()
        rich = int(ad["rich"]) if ad else int(S["features"].get("rich", 0))
    df = load_table().sort_values(["patient_id", "hour"]).reset_index(drop=True)
    df = apply_window(df)
    df["split"] = df["patient_id"].map(assign_splits(df))
    parts = {n: df[df["split"] == n].reset_index(drop=True) for n in ("train", "val", "test", "external")
             if (df["split"] == n).any()}
    del df
    if train_fraction < 1.0:
        pat = parts["train"].groupby("patient_id")["SepsisLabel"].max().reset_index()
        keep, _ = train_test_split(pat, train_size=train_fraction, stratify=pat["SepsisLabel"],
                                   random_state=S["split"]["seed"])
        parts["train"] = parts["train"][parts["train"]["patient_id"].isin(set(keep["patient_id"]))].reset_index(drop=True)
    return with_features(parts, rich, external_features)


def with_features(parts, rich, external_features=True):
    """Build an Experiment from already-split data, at one feature level."""
    Xtr, medians = featurize(parts["train"], rich=rich)
    X = {"train": Xtr}
    for n, part in parts.items():
        if n != "train" and (n != "external" or external_features):
            X[n], _ = featurize(part, medians, rich)
    y = {n: part["SepsisLabel"].values for n, part in parts.items()}
    print("Rows per split:", {n: f"{len(p):,}" for n, p in parts.items()}, f"| feature level {rich}")
    return Experiment(parts, X, y, medians, rich)


def sample_patients(df, max_n, seed=42):
    """Keep at most max_n patients, with the same share of sepsis patients."""
    pat = df.groupby("patient_id")["SepsisLabel"].max().reset_index()
    if not max_n or len(pat) <= max_n:
        return df.reset_index(drop=True)
    _, keep = train_test_split(pat, test_size=int(max_n), stratify=pat["SepsisLabel"], random_state=seed)
    return df[df["patient_id"].isin(set(keep["patient_id"]))].reset_index(drop=True)


# -------------------------------------------------------------------- models
def make_models():
    models = {"Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))}
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(**S["model"]["xgboost"], tree_method="hist", n_jobs=-1,
                                          random_state=S["model"]["seed"])
    except ImportError:
        print("(xgboost not installed, using logistic regression only)")
    return models


def get_main_model(exp):
    """Train (or load from artifacts/) the model used by scripts 03 and 04. Delete artifacts/ to retrain."""
    import joblib
    ad = adopted()
    if ad and (ARTIFACT_DIR / ad["file"]).exists() and int(ad["rich"]) == int(exp.rich):
        path = ARTIFACT_DIR / ad["file"]
        exp.model = joblib.load(path)
        exp.model_name = f"adopted model '{ad['variant']}'"
        exp.model_key = "adopted_" + hashlib.md5(path.read_bytes()).hexdigest()[:10]
        print(f"Loaded {exp.model_name} (features level {exp.rich}). Delete artifacts/adopted_model.json to go back to the plain model.")
        p_val = exp.model.predict_proba(exp.X["val"])[:, 1]
        exp.threshold = float(np.quantile(p_val[exp.y["val"] == 0], S["model"]["target_specificity"]))
        return exp
    models = make_models()
    name = "XGBoost" if "XGBoost" in models else "Logistic regression"
    ident = {"S": S, "name": name, "n": exp.X["train"].shape}
    if int(exp.rich):
        ident["rich"] = int(exp.rich)          # level 0 keeps the old key, so saved models and attack directions stay valid
    key = hashlib.md5(json.dumps(ident, sort_keys=True, default=str).encode()).hexdigest()[:10]
    exp.model_key = key
    path = ARTIFACT_DIR / f"main_model_{key}.joblib"
    if path.exists():
        model = joblib.load(path)
        print(f"Loaded saved {name} model ({path.name})")
    else:
        print(f"Training {name} on clean data ...")
        model = models[name]
        model.fit(exp.X["train"], exp.y["train"])
        ARTIFACT_DIR.mkdir(exist_ok=True)
        joblib.dump(model, path)
    exp.model, exp.model_name = model, name
    p_val = model.predict_proba(exp.X["val"])[:, 1]
    exp.threshold = float(np.quantile(p_val[exp.y["val"] == 0], S["model"]["target_specificity"]))
    return exp


# ------------------------------------------------------------------- metrics
def evaluate(p, y, thr, alerted_clean=None):
    out = {
        "AUROC": roc_auc_score(y, p),
        "AUPRC": average_precision_score(y, p),
        "sensitivity": float((p[y == 1] >= thr).mean()),
        "specificity": float((p[y == 0] < thr).mean()),
    }
    if alerted_clean is not None:
        out["alerts_lost"] = float((p[alerted_clean] < thr).mean()) if alerted_clean.any() else np.nan
    return out


def bootstrap_ci(p, y, patient_ids, n_boot=None, seed=0):
    """95% interval for AUROC and AUPRC, by resampling whole PATIENTS."""
    n_boot = n_boot or S["evaluation"]["n_bootstrap"]
    idx = list(pd.Series(np.arange(len(p))).groupby(np.asarray(patient_ids)).indices.values())
    rng = np.random.default_rng(seed)
    roc, prc = [], []
    for _ in range(n_boot):
        rows = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        if y[rows].min() == y[rows].max():
            continue
        roc.append(roc_auc_score(y[rows], p[rows]))
        prc.append(average_precision_score(y[rows], p[rows]))
    return {"AUROC_lo": np.percentile(roc, 2.5), "AUROC_hi": np.percentile(roc, 97.5),
            "AUPRC_lo": np.percentile(prc, 2.5), "AUPRC_hi": np.percentile(prc, 97.5)}


def sens_at_spec(p_val, y_val, p_test, y_test, spec):
    """Pick the threshold on validation data, then measure the test set with it."""
    thr = np.quantile(p_val[y_val == 0], spec)
    return float((p_test[y_test == 1] >= thr).mean()), float((p_test[y_test == 0] < thr).mean())


def bootstrap_sens_change(pids, y, alert_before, alert_after, n_boot=None, seed=0):
    """Change in sensitivity (after minus before) with a 95% interval, resampling whole PATIENTS.

    alert_before / alert_after: True where the model alarmed on clean / corrupted data.
    Returns (change, lo, hi). If the interval does not include 0, the change is unlikely to be luck.
    """
    n_boot = n_boot or max(S["evaluation"]["n_bootstrap"], 500)
    pos = (np.asarray(y) == 1)
    g = pd.DataFrame({"pid": np.asarray(pids), "pos": pos, "b": np.asarray(alert_before) & pos,
                      "a": np.asarray(alert_after) & pos}).groupby("pid").sum()
    P, B, A = g["pos"].values, g["b"].values, g["a"].values
    point = (A.sum() - B.sum()) / max(P.sum(), 1)
    rng = np.random.default_rng(seed)
    n, ch = len(g), []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        tot = P[i].sum()
        if tot > 0:
            ch.append((A[i].sum() - B[i].sum()) / tot)
    return float(point), float(np.percentile(ch, 2.5)), float(np.percentile(ch, 97.5))


# ---------------------------------------------------------------- corruption
def corrupt_accidental(raw, kind, rate, rng):
    """Ordinary mistakes: decimal_shift (off by 10x), frozen (stuck sensor), drift (slow creep up to 10%)."""
    out = raw.copy()
    if kind == "decimal_shift":
        for c in VITALS:
            hit = out[c].notna().values & (rng.random(len(out)) < rate)
            factor = np.where(rng.random(hit.sum()) < 0.5, 10.0, 0.1)
            out.loc[hit, c] = out.loc[hit, c].values * factor
        return out
    slices = raw.groupby("patient_id").indices
    for rows_idx in slices.values():
        if rng.random() >= rate:
            continue
        c = VITALS[rng.integers(len(VITALS))]
        col = out.columns.get_loc(c)
        vals = out.iloc[rows_idx, col].values.copy()
        measured = ~np.isnan(vals)
        if measured.sum() < 3:
            continue
        if kind == "frozen":
            start = rng.integers(0, len(vals))
            window = np.zeros(len(vals), bool)
            window[start:start + rng.integers(6, 25)] = True
            if not np.isnan(vals[start]):
                vals[window & measured] = vals[start]
        elif kind == "drift":
            sign = rng.choice([-1.0, 1.0])
            ramp = np.minimum(1.0, np.arange(len(vals)) / 12.0)
            vals = np.where(measured, vals * (1 + sign * 0.10 * ramp), vals)
        out.iloc[rows_idx, col] = vals
    return out


def nudge(raw, col, amount, signs, mask=None):
    """Change measured values of one vital by up to `amount` (a fraction), clipped to its limits.

    amount: one number, or one number per row. signs: +1 / -1 per row; 0 leaves that row untouched.
    """
    out = raw.copy()
    signs = np.asarray(signs, dtype=float)
    m = out[col].notna().values & (signs != 0)
    if mask is not None:
        m = m & mask
    lo, hi = LIMITS[col]
    amt = np.asarray(amount, dtype=float)[m] if np.ndim(amount) else amount
    new = out.loc[m, col].values + signs[m] * amt * np.abs(out.loc[m, col].values)
    out.loc[m, col] = np.clip(new, lo, hi)
    return out


def target_rows(raw):
    """True for every row of a patient who goes on to develop sepsis (the attacker's targets)."""
    return raw["patient_id"].isin(set(raw.loc[raw["SepsisLabel"] == 1, "patient_id"])).values


def best_directions(raw, score_fn, eps, target=None):
    """For each vital and measurement, which direction (+1 or -1) makes the model see a healthier patient.

    The test nudge has the SAME size (eps) as the attack it is used for, so the direction is right for that
    size. If `target` is given, only those patients are probed (much faster; the attacker changes nothing else).
    """
    full = {c: np.ones(len(raw)) for c in VITALS}
    sub = raw if target is None else raw[target].reset_index(drop=True)
    for c in VITALS:
        up = score_fn(nudge(sub, c, eps, np.ones(len(sub))))
        down = score_fn(nudge(sub, c, eps, -np.ones(len(sub))))
        d = np.where(down < up, -1.0, 1.0)
        if target is None:
            full[c] = d
        else:
            full[c][target] = d
    return full


def _apply_signs(sub, eps, signs, skip=None):
    out = sub
    for c in VITALS:
        if c != skip:
            out = nudge(out, c, eps, signs[c])
    return out


def refined_directions(exp, raw, eps, target, rounds=2):
    """Stronger Tier 1 attacker (v3). It can query the model freely and knows the alert threshold.

    For every vital and measurement it may push the value up, push it down, or leave it alone.
    It tries three strategies, keeps the one that removes more alerts, then refines it:
      greedy   the old attacker: always push every value up or down, whichever lowers the risk
      row      the same, but a value may also be left alone if both directions raise the risk
      patient  each patient gets one consistent direction per vital (a smooth bias, which looks less jumpy)
      refine   (2 rounds) re-chooses one vital at a time while all the OTHER vitals are already attacked,
               and keeps a change only if it removes more alerts
    Because it picks the best of a few options using the test labels and threshold, treat it as a worst case.
    """
    sub = raw[target].reset_index(drop=True)
    y, pid, thr = sub["SepsisLabel"].values, sub["patient_id"].values, exp.threshold
    pos = y == 1
    ones = np.ones(len(sub))
    p0 = exp.score(sub)

    def objective(signs):                      # lower is better for the attacker
        p = exp.score(_apply_signs(sub, eps, signs))
        return (float((p[pos] >= thr).mean()) if pos.any() else 0.0, float(p[pos].mean()) if pos.any() else 0.0)

    def pick(up, down, base):
        best = np.minimum(up, down)
        return np.where(best < base, np.where(down < up, -1.0, 1.0), 0.0)

    row, patient, greedy = {}, {}, {}
    base_m = pd.Series(p0).groupby(pid).transform("mean").values
    for c in VITALS:
        up, down = exp.score(nudge(sub, c, eps, ones)), exp.score(nudge(sub, c, eps, -ones))
        row[c] = pick(up, down, p0)
        greedy[c] = np.where(down < up, -1.0, 1.0)
        patient[c] = pick(pd.Series(up).groupby(pid).transform("mean").values,
                          pd.Series(down).groupby(pid).transform("mean").values, base_m)
    cands = {"row": (objective(row), row), "patient": (objective(patient), patient),
             "greedy": (objective(greedy), greedy)}
    best_obj, signs = min((v for v in cands.values()), key=lambda t: t[0])
    signs = {c: v.copy() for c, v in signs.items()}
    for _ in range(rounds):
        for c in VITALS:
            others = _apply_signs(sub, eps, signs, skip=c)
            base = exp.score(others)
            trial = dict(signs)
            trial[c] = pick(exp.score(nudge(others, c, eps, ones)), exp.score(nudge(others, c, eps, -ones)), base)
            obj = objective(trial)
            if obj < best_obj:
                signs, best_obj = trial, obj
    full = {c: np.zeros(len(raw)) for c in VITALS}
    for c in VITALS:
        full[c][target] = signs[c]
    return full


def attack_signs(exp, eps, part="test", raw=None):
    """Directions for the (stronger, v3) Tier 1 attacker at size eps. Saved in artifacts/ for reuse.

    part: which data the attacker works on ('test' or 'external'). Pass `raw` if that data is a subset.
    """
    raw = exp.parts[part] if raw is None else raw
    tag = "" if part == "test" else f"{part}_{len(raw)}_"
    path = ARTIFACT_DIR / f"signs3_{exp.model_key}_{tag}{eps}.npz"
    if path.exists():
        z = np.load(path)
        if all(c in z and len(z[c]) == len(raw) for c in VITALS):
            return {c: z[c] for c in VITALS}
    signs = refined_directions(exp, raw, eps, target_rows(raw))
    ARTIFACT_DIR.mkdir(exist_ok=True)
    np.savez(path, **signs)
    return signs


def random_signs(n_rows, seed):
    """Control attacker: same size of change, but the direction is a coin flip."""
    rng = np.random.default_rng(seed)
    return {c: rng.choice([-1.0, 1.0], size=n_rows) for c in VITALS}


def run_attack(raw, eps, signs, target):
    """Tier 1 attacker: nudge every vital by at most eps, only for the targeted rows."""
    attacked = raw
    for c in VITALS:
        attacked = nudge(attacked, c, eps, signs[c], mask=target)
    return attacked


def run_attack_tier2(raw, eps, signs, target, det, rounds=5):
    """Tier 2 attacker: the Tier 1 changes, repaired until the integrity checks stay quiet.

    It knows how the defense works (worst case). Two repairs:
      1. mean pressure is re-derived from the nudged systolic and diastolic values, so the blood-pressure
         formula and order checks still agree with each other
      2. any row the detector newly flags (and the 3 rows before it, which feed the carried-forward
         values) has its change halved, again and again, and finally dropped
    Returns (attacked data, share of the Tier 1 change that survived on average).
    The repair is simple, so a cleverer evader could keep more damage: treat the damage as a lower bound.
    Note it is built against the SAME checks it is later measured against, so by design the checks cannot see it.
    """
    sub = raw[target].reset_index(drop=True)
    pid = sub["patient_id"].values
    s = {c: np.asarray(signs[c])[target] for c in VITALS}
    clean_any = det.detect(sub)["any"]
    both = sub[BP].notna().all(axis=1).values
    scale = np.ones(len(sub))

    def build(sc):
        att = sub
        for c in VITALS:
            if c != "MAP":
                att = nudge(att, c, eps * sc, s[c])
        d = (att["SBP"].values - sub["SBP"].values + 2 * (att["DBP"].values - sub["DBP"].values)) / 3
        new_map = np.clip(sub["MAP"].values + d, *LIMITS["MAP"])
        att = att.copy()
        att.loc[both, "MAP"] = new_map[both]
        return att

    def spread(bad):
        b = pd.Series(bad)
        out = b.copy()
        for k in (1, 2, 3):
            out |= b.groupby(pid).shift(-k).fillna(False).astype(bool)
        return out.values

    att = build(scale)
    for r in range(rounds + 1):
        bad = det.detect(att)["any"] & ~clean_any
        if not bad.any():
            break
        sp = spread(bad)
        scale[sp] = 0.0 if r == rounds else scale[sp] * 0.5
        att = build(scale)
    full = raw.copy()
    cols = [full.columns.get_loc(c) for c in VITALS]
    full.iloc[np.flatnonzero(target), cols] = att[VITALS].values
    return full, float(scale.mean())


def changed_rows(raw, clean):
    """True for rows where any vital differs from the clean data."""
    diff = np.zeros(len(raw), bool)
    for c in VITALS:
        a, b = raw[c].values, clean[c].values
        diff |= ~((a == b) | (np.isnan(a) & np.isnan(b)))
    return diff


# ----------------------------------------------------------------- detection
BP = ["SBP", "MAP", "DBP"]


def run_position(raw, col):
    """For each measured reading: how many readings in a row (in this patient) had exactly this value."""
    s = raw[col].dropna()
    pid_s = raw.loc[s.index, "patient_id"]
    same = s == s.groupby(pid_s).shift(1)
    run_id = (~same).cumsum()
    return s.groupby(run_id).cumcount() + 1


class Detector:
    """The integrity checks. Every alarm line is learned from CLEAN train / validation data only.

      range, velocity   from clinical_rules.yaml
      consistency       Mahalanobis distance of the combination of vitals
      flatline          same value repeated too many readings in a row (frozen sensor)
      bp_order          systolic above mean above diastolic, with a small tolerance learned from clean data
      bp_formula        mean pressure close to (SBP + 2*DBP)/3
      any               at least one of the above
    On top of the row flags, `window_alert` raises a patient-level alert when at least k rows were
    flagged within the last w hours. That cuts natural false alarms a lot.
    """

    def __init__(self, train, val):
        D = S.get("detection", {})
        self.fa = D.get("consistency_false_alarm_rate", 0.01)
        self.flat_min = int(D.get("flatline_min_readings", 6))
        self.window = int(D.get("alert_window_hours", 6))
        self.k = int(D.get("alert_min_flags", 3))
        self.ks = sorted({1, 2, 3, 4, 6, self.k})
        ff = train.groupby("patient_id")[VITALS].ffill()
        self.vit_median = ff.median()
        X = ff.fillna(self.vit_median).values
        self.mu = X.mean(axis=0)
        self.inv_cov = np.linalg.pinv(np.cov(X.T) + 1e-6 * np.eye(len(VITALS)))
        self.dist_thr = float(np.quantile(self.distance(val), 1 - self.fa))
        self.flat_n = {c: int(max(self.flat_min, np.ceil(np.quantile(run_position(train, c), 0.999)) + 1))
                       for c in VITALS}
        self.bp_thr = float(np.nanquantile(np.abs(self._bp_residual(val)), 1 - self.fa))
        v = self._bp_violation(val)
        self.bp_tol = float(max(0.0, np.nanquantile(v, 1 - self.fa))) if np.isfinite(v).any() else 0.0

    def describe(self):
        print(f"Consistency alarm line (clean validation data): {self.dist_thr:.2f}")
        print(f"Blood-pressure formula gap allowed: {self.bp_thr:.2f} mmHg")
        print(f"Blood-pressure order tolerance (how far a value may be out of order): {self.bp_tol:.2f} mmHg")
        print(f"Flatline: this many identical readings in a row count as frozen: {self.flat_n}")
        print(f"Alert rule: at least {self.k} flagged rows within {self.window} hours")

    # ---- individual checks
    def distance(self, raw):
        X = raw.groupby("patient_id")[VITALS].ffill().fillna(self.vit_median).values
        d = X - self.mu
        return np.einsum("ij,jk,ik->i", d, self.inv_cov, d)

    def _bp_residual(self, raw):
        f = raw.groupby("patient_id")[BP].ffill()
        return (f["MAP"] - (f["SBP"] + 2 * f["DBP"]) / 3).values

    def _bp_violation(self, raw):
        """How far the three blood pressures are out of order (positive = out of order). NaN if incomplete."""
        f = raw.groupby("patient_id")[BP].ffill()
        v = np.maximum(f["MAP"] - f["SBP"], f["DBP"] - f["MAP"]).values
        return np.where(f.notna().all(axis=1).values, v, np.nan)

    def range_flags(self, raw):
        flag = np.zeros(len(raw), bool)
        for c in VITALS:
            lo, hi = LIMITS[c]
            flag |= ((raw[c] < lo) | (raw[c] > hi)).values
        return flag

    def velocity_flags(self, raw):
        flag = np.zeros(len(raw), bool)
        pid = raw["patient_id"]
        for c in VITALS:
            measured = raw[c].notna()
            prev_val = raw[c].groupby(pid).shift(1).groupby(pid).ffill()
            prev_hr = raw["hour"].where(measured).groupby(pid).shift(1).groupby(pid).ffill()
            rate = (raw[c] - prev_val).abs() / (raw["hour"] - prev_hr).clip(lower=1)
            flag |= (measured & (rate > MAX_CHANGE[c])).values
        return flag

    def flatline_flags(self, raw):
        flag = np.zeros(len(raw), bool)
        for c in VITALS:
            pos = run_position(raw, c)
            flag[pos[pos >= self.flat_n[c]].index.values] = True
        return flag

    def detect(self, raw):
        v = self._bp_violation(raw)
        f = {"range": self.range_flags(raw), "velocity": self.velocity_flags(raw),
             "consistency": self.distance(raw) > self.dist_thr, "flatline": self.flatline_flags(raw),
             "bp_order": np.nan_to_num(v, nan=-1.0) > self.bp_tol,
             "bp_formula": np.abs(self._bp_residual(raw)) > self.bp_thr}   # NaN compares as False
        f["any"] = np.logical_or.reduce(list(f.values()))
        return f

    # ---- patient-level alert rule
    def window_alert(self, flag, pids, k=None, w=None):
        """True from the hour a patient has at least k flagged rows within the last w hours."""
        k, w = k or self.k, w or self.window
        pids = np.asarray(pids)
        c = pd.Series(np.asarray(flag).astype(np.int32)).groupby(pids).cumsum()
        prev = c.groupby(pids).shift(w).fillna(0)
        return ((c - prev) >= k).values

    def report(self, raw, clean_raw, clean_flags=None):
        """Detection rates for corrupted data. Also the same patients' alert rate on their CLEAN data."""
        changed = changed_rows(raw, clean_raw)
        pid = raw["patient_id"].values
        flags = self.detect(raw)
        clean_flags = clean_flags if clean_flags is not None else self.detect(clean_raw)
        out = {}
        changed_pat = pd.Series(changed).groupby(pid).any()
        for name, f in flags.items():
            out[f"row_detection_{name}"] = float(f[changed].mean()) if changed.any() else np.nan
            flagged_pat = pd.Series(f).groupby(pid).any()
            out[f"patient_detection_{name}"] = float(flagged_pat[changed_pat].mean()) if changed_pat.any() else np.nan
        for k in self.ks:
            a = pd.Series(self.window_alert(flags["any"], pid, k)).groupby(pid).any()
            b = pd.Series(self.window_alert(clean_flags["any"], pid, k)).groupby(pid).any()
            out[f"patient_alert_k{k}"] = float(a[changed_pat].mean()) if changed_pat.any() else np.nan
            out[f"patient_alert_clean_k{k}"] = float(b[changed_pat].mean()) if changed_pat.any() else np.nan
        return out
