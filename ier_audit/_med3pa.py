"""The paper's MED3pa runner (analysis/blca_clinical_linear_med3pa.py), without its machine paths. MED3pa (med3pa==1.0.4)
is imported only when a run starts, so the rest of the package works without it.
"""
import json
import os
import shutil
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

MED3PA_PARAMS = {  # the paper's settings
    "uncertainty_metric": "sigmoidal_error", "ipc_type": "RandomForestRegressor",
    "ipc_params": {"n_estimators": 100}, "apc_params": {"max_depth": 4},
    "ipc_grid_params": {"n_estimators": [50, 100, 200], "max_depth": [2, 4, 6]},
    "apc_grid_params": {"min_samples_leaf": [2, 4, 6]},
    "samples_ratio_min": 0, "samples_ratio_max": 10, "samples_ratio_step": 5, "evaluate_models": True}


def _experiment():
    from MED3pa.med3pa import Med3paExperiment
    # Med3paExperiment.run is wrapped by checkpointer's @checkpoint, which cannot hash the models; unwrap it (as the
    # paper did).
    raw = getattr(Med3paExperiment.run, "__wrapped__", None)
    if raw is not None:
        Med3paExperiment.run = staticmethod(raw)
    return Med3paExperiment


def parse_condition_dir(cond_str):
    parts = cond_str.strip().split(" ")
    if len(parts) < 3:
        return None, None
    feature, op = parts[0], parts[1]
    try:
        threshold = float(parts[2])
    except ValueError:
        return None, None
    return f"{feature}_{'UP' if op in ('>', '>=') else 'DOWN'}", threshold


def canonicalize_path_dir(path):
    if path == ["*"]:
        return None, {}
    conds, thresholds = [], {}
    for c in path:
        if c == "*":
            continue
        key, thresh = parse_condition_dir(c)
        if key is None:
            continue
        conds.append(key)
        thresholds[key] = thresh
    if not conds:
        return None, {}
    return " | ".join(sorted(conds)), thresholds


def extract_profiles_from_run(profiles_path, n_test_approx, min_patients=1):
    if not os.path.exists(profiles_path):
        return []
    with open(profiles_path) as f:
        profiles = json.load(f)
    try:
        nodes = profiles["0"]["100"]
    except KeyError:
        return []
    results = []
    for node in nodes:
        acc = node["metrics"].get("Accuracy")
        if acc is None:
            continue
        info = node.get("node information", {})
        pop_abs, pop_pct = info.get("Population", None), info.get("Population%", None)
        if pop_abs is not None and pop_abs > 1:
            n_patients = int(pop_abs)
        elif pop_pct is not None:
            n_patients = int(round(pop_pct * n_test_approx / 100.0))
        else:
            n_patients = 0
        if n_patients < min_patients:
            continue
        key, thresholds = canonicalize_path_dir(node["path"])
        if key is None:
            continue
        results.append({"path_key": key, "path_raw": node["path"], "thresholds": thresholds, "n_patients": n_patients,
                        "pop_pct": pop_pct if pop_pct is not None else 0, "accuracy": acc,
                        "n_conditions": len([c for c in node["path"] if c != "*"])})
    return results


def apply_profile_to_X(conditions_median, X_eval, feature_names):
    """Boolean mask of the patients a profile's median thresholds select ('age_UP': age > t; 'x_DOWN': x <= t)."""
    feat_idx = {f: i for i, f in enumerate(feature_names)}
    mask = np.ones(len(X_eval), dtype=bool)
    for cond_key, thresh in conditions_median.items():
        parts = cond_key.rsplit("_", 1)
        if len(parts) != 2 or parts[0] not in feat_idx:
            continue
        col = X_eval[:, feat_idx[parts[0]]]
        mask &= (col > thresh) if parts[1] == "UP" else (col <= thresh)
    return mask


def run_single_med3pa(run_idx, X_disc, y_disc, feature_names, X_eval, test_size, ref_size, med3pa_params,
                      n_test_approx, outdir, save_runs=False):
    """One MED3pa run on the discovery set. Returns (profiles, error-classifier scores on the evaluation set)."""
    from MED3pa.datasets import DatasetsManager
    from MED3pa.models import BaseModelManager
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    experiment = _experiment()
    seed = 1000 + run_idx
    x_df = pd.DataFrame(X_disc, columns=feature_names)
    x_pool, x_test, y_pool, y_test = train_test_split(x_df, y_disc, test_size=test_size, random_state=seed,
                                                      stratify=y_disc)
    x_train, x_ref, y_train, y_ref = train_test_split(x_pool, y_pool, test_size=ref_size, random_state=seed,
                                                      stratify=y_pool)
    clf = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=seed, class_weight="balanced", n_jobs=1)
    clf.fit(x_train, y_train)
    eval_scores = clf.predict_proba(pd.DataFrame(X_eval, columns=feature_names))[:, 1]
    datasets = DatasetsManager()
    datasets.set_from_data("reference", x_ref.to_numpy(), y_ref, list(x_ref.columns))
    datasets.set_from_data("testing", x_test.to_numpy(), y_test, list(x_test.columns))
    run_dir = os.path.join(str(outdir), "runs", f"run_{run_idx:04d}")
    os.makedirs(run_dir, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = experiment.run(datasets_manager=datasets, base_model_manager=BaseModelManager(model=clf),
                                 **med3pa_params)
        results.save(file_path=run_dir)
    profiles = extract_profiles_from_run(os.path.join(run_dir, "reference", "profiles.json"), n_test_approx, 1)
    if not save_runs:
        shutil.rmtree(run_dir, ignore_errors=True)
    return profiles, eval_scores


def aggregate_profiles(all_run_profiles, n_runs_requested):
    records_by_key, n_completed = defaultdict(list), 0
    for run_profiles, _ in all_run_profiles:
        if run_profiles is not None:
            n_completed += 1
            for p in run_profiles:
                records_by_key[p["path_key"]].append(p)
    rows = []
    for key, records in records_by_key.items():
        thresholds = defaultdict(list)
        for r in records:
            for cond_key, value in r["thresholds"].items():
                thresholds[cond_key].append(value)
        summary, median = {}, {}
        for cond_key, vals in sorted(thresholds.items()):
            m = float(np.median(vals))
            summary[cond_key] = {"median": round(m, 4), "min": round(float(np.min(vals)), 4),
                                 "max": round(float(np.max(vals)), 4)}
            median[cond_key] = m
        readable = []
        for cond_key in sorted(thresholds):
            feature, direction = cond_key.rsplit("_", 1)
            s = summary[cond_key]
            readable.append(f"{feature} {'>' if direction == 'UP' else '<='} {s['median']} [{s['min']}, {s['max']}]")
        rows.append({"profile": key, "readable_rule": " AND ".join(readable), "n_conditions": records[0]["n_conditions"],
                     "runs_appeared": len(records),
                     "run_freq_pct": round(100 * len(records) / max(n_completed, 1), 1),
                     "avg_n_patients": round(float(np.mean([r["n_patients"] for r in records])), 1),
                     "avg_accuracy": round(float(np.mean([r["accuracy"] for r in records])), 4),
                     "_conditions_median": median})
    agg = pd.DataFrame(rows).sort_values("runs_appeared", ascending=False) if rows else pd.DataFrame()
    return agg, {"n_runs_requested": n_runs_requested, "n_runs_completed": n_completed,
                 "n_unique_profiles": len(records_by_key)}
