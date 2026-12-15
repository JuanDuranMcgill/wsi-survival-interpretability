"""Check E (explainability): are named, measurable features of the slides linked to the outcome, and do they explain
the model's risk score?

First question, per feature family: features present on fewer than half of the patients and constant features are
dropped, missing values filled with the median, features z-scored; one Cox model per feature against the outcome,
stratified by group; Benjamini-Hochberg within the family. The family passes if any q < alpha, with alpha = 0.05 split
over the primary families (0.025 for two); further families use the same alpha.
Second question, per set of features: a random forest (500 trees) fitted to the risk score on 70% of the patients;
passes if its R2 on the other 30% is above the 95th percentile of the same fit on risk scores shuffled within group
(20 shuffles). A family with explain_with joins that family's features (as the paper joined each cell family with
tissue arrangement); a family that another one joins is not run alone.

Ported from analysis/pancan/check_e.py (cox_per_feature, surrogate) and check_e_cell.py (keep_present, _z, the
shuffles); tests pin the results to that code.
"""
import warnings

import numpy as np
import pandas as pd

from .rules import DEFAULTS, family_passes
from .rules import explains as explains_rule
from .stats import bh_fdr


def prepare(table, min_present=DEFAULTS["min_present"]):
    """table: patients x features. Returns (z-scored table, names of the dropped features)."""
    F = table.apply(pd.to_numeric, errors="coerce")
    K = F.loc[:, F.notna().mean() >= min_present]
    K = K.fillna(K.median())
    K = K.loc[:, K.std() > 1e-9]
    return (K - K.mean()) / K.std(), [c for c in F.columns if c not in K.columns]


def _cox(Z, time, event, group):
    from lifelines import CoxPHFitter
    base = pd.DataFrame({"_t": np.asarray(time, float), "_e": np.asarray(event, float), "_g": np.asarray(group)},
                        index=Z.index)
    rows = []
    for col in Z.columns:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cph = CoxPHFitter().fit(base.assign(x=Z[col].to_numpy()), duration_col="_t", event_col="_e",
                                        strata=["_g"])
            rows.append({"feature": col, "hr": float(np.exp(cph.params_["x"])), "p": float(cph.summary.loc["x", "p"])})
        except Exception:  # noqa: BLE001 - as the paper: a feature whose fit fails gets no p-value
            rows.append({"feature": col, "hr": np.nan, "p": np.nan})
    cox = pd.DataFrame(rows, columns=["feature", "hr", "p"])
    ok = cox["p"].notna()
    cox["q"] = np.nan
    if ok.any():
        cox.loc[ok, "q"] = bh_fdr(cox.loc[ok, "p"].to_numpy())
    return cox


def linked_to_outcome(family, outcomes, alpha, control=None, min_present=DEFAULTS["min_present"]):
    F = family.table.set_index("patient_id")
    o = outcomes.frame().loc[F.index]
    Z, dropped = prepare(F, min_present)
    if Z.shape[1] == 0:
        return {"family": family.name, "primary": family.primary, "alpha": alpha, "patients": int(len(F)),
                "events": int(o["event"].sum()), "dropped": dropped, "n_tested": 0, "n_linked": 0, "pass": False,
                "features": [], "control": None, "not_tested": "no usable features (each was on fewer than half of the patients, or constant)"}
    cox = _cox(Z, o["time"], o["event"], o["group"])
    q = cox["q"].dropna()
    out = {"family": family.name, "primary": family.primary, "alpha": alpha, "patients": int(len(Z)),
           "events": int(o["event"].sum()), "dropped": dropped, "n_tested": int(len(cox)),
           "n_linked": int((cox["q"] < alpha).sum()), "pass": family_passes(q, alpha),
           "features": cox.sort_values("p").to_dict("records"), "control": None}
    if control is not None:
        hr = cox.set_index("feature")["hr"].get(control, np.nan)
        out["control"] = {"feature": control, "hr": float(hr), "protective": bool(hr < 1)}
    return out


def _forest_r2(Z, y, n_trees, test_size, seed, importance):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    Xtr, Xte, ytr, yte = train_test_split(Z, y, test_size=test_size, random_state=seed)
    rf = RandomForestRegressor(n_estimators=n_trees, n_jobs=-1, random_state=seed, oob_score=True).fit(Xtr, ytr)
    r2 = float(rf.score(Xte, yte))
    if not importance:
        return r2, None
    from sklearn.inspection import permutation_importance
    pi = permutation_importance(rf, Xte, yte, n_repeats=10, random_state=seed, n_jobs=-1)
    imp = pd.DataFrame({"feature": Z.columns, "perm": pi.importances_mean})
    return r2, imp.nlargest(10, "perm").to_dict("records")


def explains_risk(table, risk, outcomes, n_trees=DEFAULTS["n_trees"], n_null=DEFAULTS["n_null"],
                  seed=DEFAULTS["e_null_seed"], test_size=DEFAULTS["e_test_size"], split_seed=DEFAULTS["split_seed"],
                  min_present=DEFAULTS["min_present"]):
    F = table.set_index("patient_id")
    rs = risk.series()
    F = F.loc[F.index.isin(rs.index)]
    if len(F) == 0:
        return {"patients": 0, "n_features": 0, "dropped": [], "pass": False, "not_tested": "no patient with a risk score"}
    Z, dropped = prepare(F, min_present)
    if Z.shape[1] == 0:
        return {"patients": int(len(F)), "n_features": 0, "dropped": dropped, "pass": False, "not_tested": "no usable features (each was on fewer than half of the patients, or constant)"}
    y = pd.DataFrame({"risk": rs.loc[Z.index], "group": outcomes.frame().loc[Z.index, "group"]})
    r2, top = _forest_r2(Z, y["risk"].to_numpy(), n_trees, test_size, split_seed, importance=True)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_null):
        r = y["risk"].copy()
        for _, idx in y.groupby("group").groups.items():
            r.loc[idx] = rng.permutation(r.loc[idx].to_numpy())
        null.append(_forest_r2(Z, r.to_numpy(), n_trees, test_size, split_seed, importance=False)[0])
    return {"patients": int(len(Z)), "n_features": int(Z.shape[1]), "dropped": dropped, "n_trees": n_trees,
            "test_size": test_size, "split_seed": split_seed, "null_seed": seed, "test_r2": r2,
            "null_r2_p95": float(np.nanquantile(null, 0.95)), "null_r2": null, "pass": explains_rule(r2, null),
            "top_10_features": top}


def explain_sets(families):
    """[(name, table)]: each family joined with its explain_with family (that family's columns first, patients in
    both), any family that no other family joins on its own."""
    by_name = {f.name: f for f in families}
    joined = {f.explain_with for f in families if f.explain_with}
    sets = []
    for f in families:
        if f.explain_with:
            base = by_name[f.explain_with].table.set_index("patient_id")
            t = base.join(f.table.set_index("patient_id"), how="inner").reset_index()
            sets.append((f"{f.name}+{f.explain_with}", t))
        elif f.name not in joined:
            sets.append((f.name, f.table))
    return sets


def run_check_e(families, risk, outcomes, alpha_total=DEFAULTS["e_alpha_total"], controls=None,
                n_trees=DEFAULTS["n_trees"], n_null=DEFAULTS["n_null"], min_present=DEFAULTS["min_present"],
                test_size=DEFAULTS["e_test_size"], split_seed=DEFAULTS["split_seed"], null_seed=DEFAULTS["e_null_seed"]):
    controls = controls or {}
    n_primary = sum(f.primary for f in families)
    alpha = alpha_total / n_primary if n_primary else alpha_total
    linked = {f.name: linked_to_outcome(f, outcomes, alpha, controls.get(f.name), min_present) for f in families}
    explains = {name: explains_risk(t, risk, outcomes, n_trees=n_trees, n_null=n_null, seed=null_seed,
                                    test_size=test_size, split_seed=split_seed, min_present=min_present)
                for name, t in explain_sets(families)}
    return {"alpha_total": alpha_total, "n_primary": n_primary, "alpha_per_family": alpha,
            "linked": linked, "explains": explains}
