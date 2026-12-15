"""Check R (reliability): can we tell in advance for which patients the model's risk ranking is wrong, and is the
model more or less accurate for some groups of patients than overall?

For each set of predictors (an "arm": clinical variables, or a feature family) and each cut-off (the median and the
70th, 80th and 90th percentiles of the patient error): each patient's error is their share of comparable pairs the
model orders wrongly (within group); patients at or above the cut-off are labelled high-error. On a fixed 60/40
discovery/evaluation split, MED3pa (200 runs) learns which predictor values mark high-error patients.
Errors predictable: AUROC of the error classifier on the evaluation set > 0.5 with permutation p < 0.05/16.
Differs: a patient group found in at least 5% of runs whose C-index 95% interval (bootstrap) excludes the evaluation
set's C-index. Beside each setting, the no-skill reference: the same check on risk scores shuffled within group (20
shuffles for the classifier, MED3pa on 3 of them); it is reported, never graded.

Ported from analysis/pancan/check_r.py, check_r_core.py and analysis/profile_metrics.py; tests pin it to that code.
Needs MED3pa: pip install "ier-audit[med3pa]" (MED3pa 1.0.4 needs Python 3.12 or newer).
"""
import copy
import importlib.util
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import _med3pa as med
from .rules import DEFAULTS, grade, r_differs, r_predictable
from .stats import cindex, patient_error

INSTALL = "install ier-audit[med3pa] (Python 3.12 or newer)"


def install_hint():
    """What to do when MED3pa is missing; MED3pa 1.0.4 cannot be installed before Python 3.12."""
    v = sys.version_info
    hint = "install ier-audit[med3pa]"
    if tuple(v[:2]) < (3, 12):
        hint += f" (MED3pa needs Python 3.12 or newer; this is Python {v[0]}.{v[1]})"
    return hint
GRADE = {"G1": 1, "G2": 2, "G3": 3, "G4": 4, "Low Grade": 1, "High Grade": 3, "GB": 1}


class MissingDependency(ImportError):
    """MED3pa is not installed."""


def has_med3pa():
    return importlib.util.find_spec("MED3pa") is not None


# ── predictors ──────────────────────────────────────────────────────────────────────────────────────────────────

def _stage_num(s):
    m = re.match(r"^Stage (IV|III|II|I)", str(s).strip())
    return {"I": 1, "II": 2, "III": 3, "IV": 4}[m.group(1)] if m else np.nan


def clinical_matrix_tcga(c):
    """The paper's clinical arm from TCGA-style columns (patient or patient_id, age, sex, ajcc_pathologic_tumor_stage,
    clinical_stage, histological_grade, type): age (z, median-filled), male, stage and grade (0 plus a missing
    indicator), cancer type one-hot."""
    pid = c["patient"] if "patient" in c.columns else c["patient_id"]
    age = pd.to_numeric(c["age"], errors="coerce")
    X = pd.DataFrame(index=pid.values)
    X["age"] = ((age.fillna(age.median()) - age.median()) / (age.std() or 1.0)).values
    X["male"] = (c["sex"].values == "MALE").astype(int)
    stage = c["ajcc_pathologic_tumor_stage"].map(_stage_num).fillna(c["clinical_stage"].map(_stage_num))
    grade_ = c["histological_grade"].map(GRADE)
    for name, v in (("stage", stage), ("grade", grade_)):
        X[name] = v.fillna(0).values
        X[name + "_na"] = v.isna().astype(int).values
    for t in sorted(c["type"].unique()):
        X[f"type_{t}"] = (c["type"].values == t).astype(int)
    return X


def clean_names(X):
    """Spaces in predictor names become underscores: MED3pa writes its rules as 'name > value' and they are read back
    by splitting on spaces, so a name with a space would silently lose its condition."""
    X = X.copy()
    X.columns = [re.sub(r"\s+", "_", str(c)) for c in X.columns]
    return X


def encode(table):
    """Predictors for MED3pa from a table with patient_id: numbers kept (median fill, plus a 0/1 column when any are
    missing), other columns one-hot. Spaces in names become underscores (MED3pa's rules are split on spaces)."""
    t = table.set_index(table["patient_id"].astype(str)).drop(columns="patient_id")
    t.index.name = None
    t.columns = [re.sub(r"\s+", "_", str(c)) for c in t.columns]
    num = [c for c in t.columns if pd.api.types.is_numeric_dtype(t[c]) and not pd.api.types.is_bool_dtype(t[c])]
    X = pd.DataFrame(index=t.index)
    for c in num:
        v = t[c].astype(float)
        X[c] = v.fillna(v.median())
        if v.isna().any():
            X[c + "_na"] = v.isna().astype(int)
    for c in [c for c in t.columns if c not in num]:
        v = t[c].astype("string")
        for level in sorted(v.dropna().unique()):
            X[f"{c}_{re.sub(r'[^0-9A-Za-z.-]+', '_', str(level))}"] = (v == level).fillna(False).astype(int)
        if v.isna().any():
            X[c + "_na"] = v.isna().astype(int)
    return X


# ── pieces that need no MED3pa ──────────────────────────────────────────────────────────────────────────────────

def classifier_metrics(y_true, y_score, n_perm=2000, seed=0):
    from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
    y = np.asarray(y_true).astype(int)
    s = np.asarray(y_score, dtype=float)
    ok = np.isfinite(s) & np.isfinite(y)
    y, s = y[ok], s[ok]
    n = len(y)
    if n == 0 or len(np.unique(y)) < 2:
        return {"n": int(n), "error": "degenerate label, metrics undefined"}
    prevalence = float(y.mean())
    auroc = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    null = np.array([roc_auc_score(rng.permutation(y), s) for _ in range(n_perm)])
    p = float((np.sum(np.abs(null - 0.5) >= abs(auroc - 0.5)) + 1) / (n_perm + 1))
    yhat = (s >= np.quantile(s, 1.0 - prevalence)).astype(int)
    return {"n": int(n), "prevalence_high_error": prevalence,
            "majority_class_accuracy": float(max(prevalence, 1.0 - prevalence)),
            "plain_accuracy": float((yhat == y).mean()), "balanced_accuracy": float(balanced_accuracy_score(y, yhat)),
            "auroc": auroc, "auroc_p_vs_0.5": p, "auroc_n_permutations": int(n_perm),
            "average_precision": float(average_precision_score(y, s)), "average_precision_baseline": prevalence,
            "note": ("Accuracy must be read against majority_class_accuracy, not 0.50. "
                     "AUROC is the threshold-free metric; its null is 0.50.")}


def discovery_eval_split(patient_ids, frac_discovery=0.6, seed=20260908, stratify=None):
    n = len(np.asarray(patient_ids))
    rng = np.random.default_rng(seed)
    disc = np.zeros(n, dtype=bool)
    if stratify is None:
        disc[rng.permutation(n)[: int(round(frac_discovery * n))]] = True
    else:
        strat = np.asarray(stratify)
        for level in np.unique(strat):
            pos = np.flatnonzero(strat == level)
            pos = pos[rng.permutation(len(pos))]
            disc[pos[: int(round(frac_discovery * len(pos)))]] = True
    if disc.all() or (~disc).all():
        raise ValueError("split produced an empty side; check frac_discovery")
    return disc, ~disc


def null_risk(risk, groups, seed):
    """A model with no skill: the risk scores shuffled within each group."""
    rng = np.random.default_rng(seed)
    out = np.asarray(risk, dtype=float).copy()
    groups = np.asarray(groups)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        out[idx] = out[rng.permutation(idx)]
    return out


def rf_scores(X_disc, y_disc, X_eval, names, run_idx, test_size=0.3, ref_size=0.25):
    """The error classifier of one MED3pa run (same seed, splits and forest) without the profile search."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    seed = 1000 + run_idx
    xd = pd.DataFrame(X_disc, columns=names)
    pool, _, ypool, _ = train_test_split(xd, y_disc, test_size=test_size, random_state=seed, stratify=y_disc)
    xt, _, yt, _ = train_test_split(pool, ypool, test_size=ref_size, random_state=seed, stratify=ypool)
    clf = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=seed, class_weight="balanced", n_jobs=1)
    return clf.fit(xt, yt).predict_proba(pd.DataFrame(X_eval, columns=names))[:, 1]


def profile_cindex(mask, t, e, r, groups, n_boot=1000, seed=0):
    m = np.flatnonzero(np.asarray(mask, bool))
    c = cindex(t[m], e[m], r[m], groups[m])
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        s = m[rng.integers(0, len(m), len(m))]
        v = cindex(t[s], e[s], r[s], groups[s])
        if np.isfinite(v):
            vals.append(v)
    ci = (float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))) if vals else (np.nan, np.nan)
    return c, ci


# ── one setting ─────────────────────────────────────────────────────────────────────────────────────────────────

def _frame(X, risk, outcomes):
    """Patients with predictors and a risk score, sorted by id (the paper's order)."""
    ids = np.sort(np.intersect1d(X.index.astype(str), risk.patient_id))
    o = outcomes.frame().loc[ids]
    return (ids, X.loc[ids].to_numpy(dtype=float), o["time"].to_numpy(), o["event"].to_numpy(),
            o["group"].to_numpy(), risk.series().loc[ids].to_numpy())


def _check(q, ids, Xa, names, t, e, g, r, s, n_runs, outdir, use_med3pa=True, params=None):
    err, _ = patient_error(t, e, r, g)
    finite = np.isfinite(err)
    thr = float(np.quantile(err[finite], q))
    y = np.zeros(len(err), dtype=int)
    y[finite] = (err[finite] >= thr).astype(int)          # no comparable pair -> label 0, as in the paper
    disc, ev = discovery_eval_split(ids, frac_discovery=s["disc_frac"], seed=s["split_seed"], stratify=y)
    out = {"cutoff": q, "error_threshold": thr, "n_discovery": int(disc.sum()), "n_eval": int(ev.sum())}
    if not use_med3pa:
        scores = np.mean([rf_scores(Xa[disc], y[disc], Xa[ev], names, i, s["test_size"], s["ref_size"])
                          for i in range(n_runs)], 0)
        cm = classifier_metrics(y[ev], scores)
        auroc, p = cm.get("auroc", float("nan")), cm.get("auroc_p_vs_0.5", 1.0)
        return {**out, "auroc": auroc, "p": p,
                "predictable": r_predictable(auroc, p, s["r_n_tests"], s["r_alpha"]) if np.isfinite(auroc) else False}
    n_test = int(round(s["test_size"] * disc.sum()))
    results = [med.run_single_med3pa(i, Xa[disc], y[disc], names, Xa[ev], s["test_size"], s["ref_size"],
                                     params, n_test, outdir) for i in range(n_runs)]
    cm = classifier_metrics(y[ev], np.vstack([x[1] for x in results]).mean(0))
    agg, summ = med.aggregate_profiles(results, n_runs)
    cohort_c = cindex(t[ev], e[ev], r[ev], g[ev])
    n_done = summ["n_runs_completed"]
    profiles = []
    if not agg.empty:
        for _, row in agg[agg["runs_appeared"] >= max(1, math.ceil(s["min_run_share"] * n_done))].head(20).iterrows():
            mask = med.apply_profile_to_X(row["_conditions_median"], Xa[ev], names)
            if mask.sum() < 2:
                continue
            c, ci = profile_cindex(mask, t[ev], e[ev], r[ev], g[ev], n_boot=s["group_boot"])
            profiles.append({"profile": row["readable_rule"], "runs_appeared": int(row["runs_appeared"]),
                             "run_share": row["runs_appeared"] / max(n_done, 1), "n_eval_patients": int(mask.sum()),
                             "cindex": c, "ci": list(ci)})
    auroc, p = cm.get("auroc", float("nan")), cm.get("auroc_p_vs_0.5", 1.0)
    return {**out, "auroc": auroc, "p": p, "classifier_metrics": cm, "eval_cindex": cohort_c,
            "n_runs_completed": n_done, "profiles": profiles,
            "predictable": r_predictable(auroc, p, s["r_n_tests"], s["r_alpha"]) if np.isfinite(auroc) else False,
            "differs": r_differs(profiles, cohort_c, s["min_run_share"])}


def fresh_med3pa_params():
    """A new copy of the paper's MED3pa settings. MED3pa writes its tuned settings back into the dict it is given, so
    each run starts from what the runs before it left; the paper ran each arm in its own process, so each arm starts
    from a fresh copy that is carried across that arm's runs (run_check_r does the same)."""
    return copy.deepcopy(med.MED3PA_PARAMS)


def run_setting(arm, cutoff, X, risk, outcomes, settings=DEFAULTS, outdir=Path("ier_audit_out"), med3pa_params=None):
    ids, Xa, t, e, g, r = _frame(X, risk, outcomes)
    od = Path(outdir) / f"med3pa_{arm}_q{int(round(cutoff * 100))}"
    params = fresh_med3pa_params() if med3pa_params is None else med3pa_params
    return _check(cutoff, ids, Xa, [str(c) for c in X.columns], t, e, g, r, settings, settings["med3pa_runs"], od,
                  params=params)


def no_skill(arm, cutoff, X, risk, outcomes, real, settings=DEFAULTS, outdir=Path("ier_audit_out"),
             med3pa_params=None):
    s = settings
    params = fresh_med3pa_params() if med3pa_params is None else med3pa_params
    ids, Xa, t, e, g, r = _frame(X, risk, outcomes)
    names = [str(c) for c in X.columns]
    od = Path(outdir) / f"med3pa_{arm}_q{int(round(cutoff * 100))}"
    au, pred, diff = [], [], []
    for k in range(s["n_null"]):
        x = _check(cutoff, ids, Xa, names, t, e, g, null_risk(r, g, seed=k), s, s["med3pa_runs"], od, use_med3pa=False)
        au.append(x["auroc"])
        pred.append(x["predictable"])
    for k in range(s["n_null_med3pa"]):
        x = _check(cutoff, ids, Xa, names, t, e, g, null_risk(r, g, seed=k), s, s["null_med3pa_runs"],
                   Path(str(od) + f"_null{k}"), params=params)
        diff.append(x["differs"])
    au = np.array(au, dtype=float)
    p95 = float(np.nanquantile(au, 0.95)) if np.isfinite(au).any() else float("nan")
    return {"shuffles_predictable": s["n_null"], "null_auroc": au.tolist(),
            "null_auroc_mean": float(np.nanmean(au)) if np.isfinite(au).any() else float("nan"),
            "null_auroc_p95": p95, "null_share_passing_predictable": float(np.mean(pred)) if pred else float("nan"),
            "real_auroc_above_null_p95": bool(real["auroc"] > p95),
            "shuffles_differs": s["n_null_med3pa"], "null_med3pa_runs": s["null_med3pa_runs"],
            "null_share_passing_differs": float(np.mean(diff)) if diff else float("nan")}


def _stderr(line):
    print(line, file=sys.stderr, flush=True)


def run_check_r(predictor_sets, risk, outcomes, settings=DEFAULTS, outdir=Path("ier_audit_out"), progress=_stderr):
    """predictor_sets: {arm name: patients x predictors (numbers, index = patient id)}. progress gets one line per
    setting (a full run takes hours)."""
    if not has_med3pa():
        raise MissingDependency(f"check R needs MED3pa: {install_hint()}")
    arms, predictable, differs = {}, [], []
    total, done = len(predictor_sets) * len(settings["cutoffs"]), 0
    for arm, X in predictor_sets.items():
        rows, params = [], fresh_med3pa_params()
        for q in settings["cutoffs"]:
            done += 1
            if progress:
                progress(f"check R: {arm}, cut-off {q} ({done} of {total})")
            res = run_setting(arm, q, X, risk, outcomes, settings, outdir, params)
            res["no_skill"] = no_skill(arm, q, X, risk, outcomes, res, settings, outdir, params)
            rows.append(res)
            predictable.append(res["predictable"])
            differs.append(res["differs"])
        arms[arm] = {"n_patients": int(len(np.intersect1d(X.index.astype(str), risk.patient_id))),
                     "predictors": [str(c) for c in X.columns], "settings": rows}
    return {"arms": arms, "grades": {"predictable": grade(predictable), "differs": grade(differs)},
            "n_settings": len(predictable), "n_predictable": int(sum(predictable)), "n_differs": int(sum(differs))}
