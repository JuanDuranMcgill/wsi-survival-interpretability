"""Check E for the pan-carcinoma runs (Beast, env audit): do the pathomic features carry prognostic information, and
how much of the model's risk do they explain.

  python -I check_e.py <run_dir> [--variant stroma]   -> <run_dir>/check_e.json (aggregates only)
  python -I check_e.py table [--variant stroma]       -> /data/processed/juan/pancan/pathomics_<variant>_table.csv
                                                         (patient x feature, patient-level: never in git; the
                                                         pathomic arm of check R reads it with --features)

Table: one row per patient, the features of the slide in its bag (pathomics.py), aligned by feature name.
Cleaning as the paper (analysis/pathomic_vs_survival.py): keep features present for more than 90% of the patients,
fill the rest with the median, drop constant features and degenerate ones (modal value shared by more than half the
patients, or fewer than 20 distinct values), z-score.
E verdict (frozen rule, verdicts.e_check): a univariate Cox model per feature against PFI, stratified by cancer type
(the paper had one cancer type), Benjamini-Hochberg over all features; passes if any q < 0.05. Reported per
compartment as well.
Surrogate (as the paper's permutation_importance.py, reported beside the verdict): a random forest regressor (1,000
trees, 30% held out, seed 20260908) from the features to the run's OOB risk (check_r_core.oob_risk: best mean epoch,
z-scored within type, averaged over rounds); OOB and held-out R^2; permutation importance (10 repeats) on the held-out
part, summed per compartment as a share of the total.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from pathomic_vs_survival import bh_fdr  # noqa: E402  (the paper's Benjamini-Hochberg)

from analysis.pancan.verdicts import e_check  # noqa: E402

PANCAN = Path("/data/processed/juan/pancan")
SEED = 20260908


def compartment_of(name, comps):
    """The compartment a feature name starts with (longest match, so 'normal_epithelium_...' is not 'normal')."""
    hits = [c for c in comps if str(name).startswith(c + "_")]
    return max(hits, key=len) if hits else str(name).split("_")[0]


def load_table(rows, variant):
    """rows: DataFrame with patient, type, bag. Returns (patient x feature table, compartments, patients without a
    pathomics file)."""
    recs, missing, comps = {}, [], None
    for _, r in rows.iterrows():
        stem = Path(r["bag"]).stem
        f = PANCAN / f"pathomics_{variant}" / r["type"] / f"{stem}.npz"
        if not f.exists():
            missing.append(r["patient"])
            continue
        o = np.load(f, allow_pickle=False)
        recs[r["patient"]] = pd.Series(o["feature_vector"], index=[str(n) for n in o["feature_names"]])
        comps = comps or [str(c) for c in o["compartments"]]
    X = pd.DataFrame(recs).T if recs else pd.DataFrame()
    return X, comps or [], missing


def clean(X):
    """The paper's feature cleaning. Returns (z-scored table, counts of what was dropped)."""
    n0 = X.shape[1]
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().mean() > 0.9]
    n_present = X.shape[1]
    X = X.fillna(X.median(numeric_only=True))
    X = X.loc[:, X.std(ddof=0) > 1e-9]
    n_varying = X.shape[1]
    modal = X.apply(lambda c: (c == c.mode().iloc[0]).mean())
    degenerate = (modal > 0.5) | (X.nunique() < 20)
    X = X.loc[:, ~degenerate]
    Z = (X - X.mean()) / X.std(ddof=0)
    return Z, {"features_in": n0, "dropped_missing": n0 - n_present, "dropped_constant": n_present - n_varying,
               "dropped_degenerate": int(degenerate.sum()), "features_tested": Z.shape[1]}


def cox_per_feature(Z, time, event, types, comps):
    """Univariate Cox per feature, stratified by cancer type; BH q over all features with a fit."""
    from lifelines import CoxPHFitter
    rows = []
    base = pd.DataFrame({"_t": np.asarray(time, float), "_e": np.asarray(event, float),
                         "_type": np.asarray(types)}, index=Z.index)
    for col in Z.columns:
        df = base.assign(x=Z[col].to_numpy())
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cph = CoxPHFitter().fit(df, duration_col="_t", event_col="_e", strata=["_type"])
            rows.append({"feature": col, "compartment": compartment_of(col, comps),
                         "coef": float(cph.params_["x"]), "hr": float(np.exp(cph.params_["x"])),
                         "p": float(cph.summary.loc["x", "p"])})
        except Exception:  # noqa: BLE001 - as the paper: a feature whose fit fails gets no p-value
            rows.append({"feature": col, "compartment": compartment_of(col, comps), "coef": np.nan,
                         "hr": np.nan, "p": np.nan})
    cox = pd.DataFrame(rows)
    ok = cox["p"].notna()
    cox["q"] = np.nan
    cox.loc[ok, "q"] = bh_fdr(cox.loc[ok, "p"].to_numpy())
    return cox


def per_compartment(cox):
    out = {}
    for c, g in cox.groupby("compartment"):
        has = g["q"].notna().any()
        best = g.loc[g["q"].idxmin()] if has else None
        out[c] = {"n_features": int(len(g)), "n_q_below_0.05": int((g["q"] < 0.05).sum()),
                  "min_q": float(best["q"]) if has else None, "best_feature": str(best["feature"]) if has else None,
                  "best_hr": float(best["hr"]) if has else None}
    return out


def surrogate(Z, y, comps, n_trees=1000, n_repeats=10, seed=SEED, n_jobs=-1):
    """The paper's surrogate forest: features -> OOB risk."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import train_test_split
    Xtr, Xte, ytr, yte = train_test_split(Z, y, test_size=0.3, random_state=seed)
    rf = RandomForestRegressor(n_estimators=n_trees, n_jobs=n_jobs, random_state=seed, oob_score=True).fit(Xtr, ytr)
    pi = permutation_importance(rf, Xte, yte, n_repeats=n_repeats, random_state=seed, n_jobs=n_jobs)
    imp = pd.DataFrame({"feature": Z.columns, "compartment": [compartment_of(c, comps) for c in Z.columns],
                        "perm": pi.importances_mean})
    reg = imp.groupby("compartment")["perm"].sum()
    pos = reg.clip(lower=0)
    return {"n_trees": n_trees, "oob_r2": float(rf.oob_score_), "test_r2": float(rf.score(Xte, yte)),
            "perm_share_by_compartment": (pos / pos.sum() if pos.sum() > 0 else pos).round(4).to_dict(),
            "perm_sum_by_compartment": reg.round(6).to_dict(),
            "top_10_features": imp.nlargest(10, "perm")[["feature", "perm"]].to_dict("records")}


def run_check(run_dir, variant):
    from analysis.pancan.check_r_core import oob_risk
    from analysis.pancan.train import run_table
    run = Path(run_dir)
    meta = json.loads((run / "meta.json").read_text())
    d = oob_risk(run)
    epoch = d.attrs["epoch"]
    d = d.set_index("patient")
    t = run_table(meta).set_index("patient").loc[d.index].reset_index()
    X, comps, missing = load_table(t, variant)
    d = d.loc[X.index]
    Z, cleaning = clean(X)
    cox = cox_per_feature(Z, d["time"], d["event"], d["type"], comps)
    q = cox["q"].dropna().to_numpy()
    out = {"run_dir": str(run), "variant": variant, "epoch": epoch, "n_patients": int(len(Z)),
           "n_events": int(d["event"].sum()), "patients_without_pathomics": len(missing), "compartments": comps,
           "cleaning": cleaning, "n_features_with_fit": int(len(q)), "n_q_below_0.05": int((q < 0.05).sum()),
           "min_q": float(q.min()) if len(q) else None, "verdict_e": e_check(q),
           "per_compartment": per_compartment(cox),
           "top_10_by_q": cox.nsmallest(10, "q")[["feature", "hr", "p", "q"]].to_dict("records"),
           "surrogate": surrogate(Z, d["risk"].to_numpy(), comps)}
    (run / "check_e.json").write_text(json.dumps(out, indent=2, default=float))
    return out


def write_table(variant):
    from analysis.pancan.train import patient_table
    t = patient_table(variant, "all", "")
    X, _, missing = load_table(t, variant)
    out = PANCAN / f"pathomics_{variant}_table.csv"
    X.to_csv(out)
    print(f"{out}: {X.shape[0]} patients x {X.shape[1]} features; {len(missing)} patients without pathomics")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="a run folder, or 'table'")
    ap.add_argument("--variant", default="stroma")
    a = ap.parse_args(argv)
    if a.run_dir == "table":
        return write_table(a.variant)
    o = run_check(a.run_dir, a.variant)
    print(f"E: {o['n_q_below_0.05']} of {o['n_features_with_fit']} features with q < 0.05 (min q {o['min_q']}); "
          f"verdict {o['verdict_e']}; surrogate test R2 {o['surrogate']['test_r2']:.3f}; "
          f"{o['n_patients']} patients, {o['patients_without_pathomics']} without pathomics")


if __name__ == "__main__":
    main()
