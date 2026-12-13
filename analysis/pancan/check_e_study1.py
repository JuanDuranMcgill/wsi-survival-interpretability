"""Check E on the Study 1 patients with Study 2's biomarker families (declared 2026-12-13 in docs/PANCAN_AUDIT_NOTES.md,
"Check E on the Study 1 patients with the biomarker families"). Study 2's code and rules, unchanged, run on the Study 1
cohorts (bladder and breast cancer), each cancer on its own. Beast, env audit.

  python -I check_e_study1.py prognostic                 -> results/pancan/check_e_study1_prognostic.json
  python -I check_e_study1.py explains <risk_dir> [sets] -> results/pancan/check_e_study1_explains[_sets].json
        [sets]: any of hovernet+tissue, histoplus+tissue, histoatlas (default all three).
        <risk_dir> holds oob_risk_{blca,brca}.npz (our model) and abmil_oob_risk_{blca,brca}.npz (ABMIL), each with
        patient_ids and mean_risk (analysis/oob_risk.py, analysis/abmil_oob_risk.py).

First question: features linked to PFI (check_e_interp._test for tissue arrangement, primary without the explored
patients and secondary with all; check_e_cell's rule for HoVer-Net and HistoPLUS; check_e_histoatlas's for
HistoAtlas). One cancer type per test, so the Cox strata hold a single level. Second question: the paper's surrogate
forest from the tissue features plus one cell family, or HistoAtlas alone, to the Study 1 model's out-of-bag risk;
held-out R2 against the 95th percentile of 20 fits on shuffled risks (check_e_cell.explains).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

CANCERS = ("blca", "brca")
CELL_MODELS = ("hovernet", "histoplus")
FEATURE_SETS = ("hovernet+tissue", "histoplus+tissue", "histoatlas")


def study1_patients(path):
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def restrict(F, c, patients):
    keep = [p for p in F.index if p in set(patients)]
    return F.loc[keep], c.loc[keep]


def load_risk(path):
    z = np.load(path, allow_pickle=True)
    r = pd.Series(np.asarray(z["mean_risk"], dtype=float), index=[str(p) for p in z["patient_ids"]])
    return r[np.isfinite(r.values)]


def _patients(cancer):
    return study1_patients(ROOT / "results" / f"modelled_patients_{cancer}.txt")


def _cell_test(F, c, model):
    from analysis.pancan.check_e import cox_per_feature
    from analysis.pancan.check_e_cell import ALPHA, _z, keep_present, positive_control, prognostic_verdict
    K = keep_present(F)
    cox = cox_per_feature(_z(K), c["pfi_time"], c["pfi_event"], c["type"], ["x"])
    return {"model": model, "alpha": ALPHA, "patients": int(len(K)), "events": int(c["pfi_event"].sum()),
            "dropped_under_half_present": sorted(set(F.columns) - set(K.columns)),
            "n_q_below_alpha": int((cox["q"] < ALPHA).sum()), "features_tested": int(len(cox)),
            "verdict": prognostic_verdict(cox["q"].dropna()), "positive_control": positive_control(cox, model),
            "features": cox.sort_values("p")[["feature", "hr", "p", "q"]].round(6).to_dict("records")}


def _histoatlas_test(T, c):
    from analysis.pancan.check_e import cox_per_feature
    from analysis.pancan.check_e_cell import ALPHA, _z, keep_present, prognostic_verdict
    from analysis.pancan.check_e_histoatlas import CONTROL
    K = keep_present(T)
    cox = cox_per_feature(_z(K), c["pfi_time"], c["pfi_event"], c["type"], ["x"])
    ctrl = cox.set_index("feature").loc[CONTROL] if CONTROL in set(cox["feature"]) else None
    return {"alpha": ALPHA, "patients": int(len(K)), "events": int(c["pfi_event"].sum()),
            "dropped_under_half_present": sorted(set(T.columns) - set(K.columns)),
            "n_q_below_alpha": int((cox["q"] < ALPHA).sum()), "features_tested": int(len(cox)),
            "verdict": prognostic_verdict(cox["q"].dropna()),
            "positive_control": None if ctrl is None else {"feature": CONTROL, "hr": float(ctrl["hr"]),
                                                            "protective": bool(ctrl["hr"] < 1)},
            "features": cox.sort_values("p")[["feature", "hr", "p", "q"]].round(6).to_dict("records")}


def prognostic():
    from analysis.pancan.check_e_cell import cell_table
    from analysis.pancan.check_e_histoatlas import _load as histoatlas
    from analysis.pancan.check_e_interp import _table as tissue_table, _test as tissue_test, primary_patients
    Ft, ct = tissue_table("stroma")
    cells = {m: cell_table(m) for m in CELL_MODELS}
    Th, ch = histoatlas()
    out = {"declared": "docs/PANCAN_AUDIT_NOTES.md, 2026-12-13", "cancers": {}}
    for cancer in CANCERS:
        pats = _patients(cancer)
        F, c = restrict(Ft, ct, pats)
        prim = primary_patients(list(F.index))
        res = {"study1_patients": len(pats),
               "tissue": {"primary_excluding_explored": tissue_test(F.loc[prim], c.loc[prim]),
                          "secondary_all": tissue_test(F, c)}}
        for m in CELL_MODELS:
            Fm, cm = restrict(*cells[m], pats)
            res[m] = _cell_test(Fm, cm, m)
        Fh, chh = restrict(Th, ch, pats)
        res["histoatlas"] = _histoatlas_test(Fh, chh)
        out["cancers"][cancer] = res
    (ROOT / "results" / "pancan" / "check_e_study1_prognostic.json").write_text(json.dumps(out, indent=2, default=float))
    for cancer, res in out["cancers"].items():
        t = res["tissue"]["primary_excluding_explored"]
        print(f"{cancer.upper()} tissue (primary): {t['patients']} patients, {t['events']} events, "
              f"{t['n_q_below_alpha']} of {t['features_tested']} with q < 0.025; verdict {t['verdict']}")
        t = res["tissue"]["secondary_all"]
        print(f"{cancer.upper()} tissue (all): {t['n_q_below_alpha']} of {t['features_tested']}; verdict {t['verdict']}")
        for k in (*CELL_MODELS, "histoatlas"):
            r = res[k]
            print(f"{cancer.upper()} {k}: {r['patients']} patients, {r['events']} events, {r['n_q_below_alpha']} of "
                  f"{r['features_tested']} with q < 0.025; verdict {r['verdict']}; control {r['positive_control']}")


def explains(risk_dir, feature_sets=FEATURE_SETS):
    """feature_sets: any of FEATURE_SETS; only the data those need is loaded (HistoAtlas alone needs no tissue or
    cell tables, so it can run on a machine that has only the cohort table and the HistoAtlas table)."""
    unknown = [s for s in feature_sets if s not in FEATURE_SETS]
    if unknown:
        raise ValueError(f"unknown feature sets {unknown}; choose from {FEATURE_SETS}")
    from analysis.pancan.check_e import surrogate
    from analysis.pancan.check_e_cell import N_NULL, N_TREES, _z, cell_table, explains as passes, keep_present
    sets = {}
    cell_sets = [s for s in feature_sets if s != "histoatlas"]
    if cell_sets:
        from analysis.pancan.check_e_interp import _table as tissue_table
        Ft, _ = tissue_table("stroma")
        for s in cell_sets:
            sets[s] = Ft.join(cell_table(s.split("+")[0])[0], how="inner")
    if "histoatlas" in feature_sets:
        from analysis.pancan.check_e_histoatlas import _load as histoatlas
        sets["histoatlas"] = histoatlas()[0]
    out = {"declared": "docs/PANCAN_AUDIT_NOTES.md, 2026-12-13", "feature_sets": list(feature_sets), "runs": []}
    for cancer in CANCERS:
        pats = set(_patients(cancer))
        for model, fname in (("ours", f"oob_risk_{cancer}.npz"), ("abmil", f"abmil_oob_risk_{cancer}.npz")):
            risk = load_risk(Path(risk_dir) / fname)
            for name, X in sets.items():
                X = X.loc[[p for p in X.index if p in pats and p in risk.index]]
                Z = _z(keep_present(X))
                y = risk.loc[Z.index].to_numpy()
                real = surrogate(Z, y, ["x"], n_trees=N_TREES)
                rng = np.random.default_rng(0)
                null = [surrogate(Z, rng.permutation(y), ["x"], n_trees=N_TREES, n_repeats=1)["test_r2"]
                        for _ in range(N_NULL)]
                out["runs"].append({"cancer": cancer, "model": model, "features": name, "patients": int(len(Z)),
                                    "n_features": int(Z.shape[1]), "test_r2": real["test_r2"],
                                    "null_r2_p95": float(np.nanquantile(null, 0.95)), "null_r2": null,
                                    "verdict": passes(real["test_r2"], null),
                                    "top_10_features": real["top_10_features"]})
    tag = "" if tuple(feature_sets) == FEATURE_SETS else "_" + "_".join(s.replace("+", "") for s in feature_sets)
    (ROOT / "results" / "pancan" / f"check_e_study1_explains{tag}.json").write_text(
        json.dumps(out, indent=2, default=float))
    for r in out["runs"]:
        print(f"{r['cancer'].upper()} {r['model']} {r['features']}: {r['patients']} patients, held-out R2 "
              f"{r['test_r2']:.3f} vs no-skill p95 {r['null_r2_p95']:.3f}; explains {r['verdict']}")


if __name__ == "__main__":
    if sys.argv[1] == "prognostic":
        prognostic()
    else:
        explains(sys.argv[2], tuple(sys.argv[3:]) or FEATURE_SETS)
