"""Check E, cell tier: named cell-level spatial biomarkers (frozen 2026-11-27; spec
docs/superpowers/specs/2026-11-27-check-e-cell-tier-design.md; git tag pancan-e-cell-frozen). Beast, env audit.

  python -I check_e_cell.py prognostic <model> [--subset S]         -> results/pancan/check_e_cell_prognostic_<model>_<S>.json
  python -I check_e_cell.py explains <model> <run_dir> ... [--subset S]
                                                   -> results/pancan/check_e_cell_explains_<model>_<S>.json
S: all (default), no20x (without true-20x slides), nokidney (without KIRC, KIRP): declared sensitivity analyses.

<model>: histoplus if Owkin granted access by MODEL_RULE_DEADLINE, otherwise hovernet (decided by that date only).
Features per slide: /data/processed/juan/pancan/cells_<model>/<type>/<slide>.npz (cells_run.py).
Prognostic: features on fewer than half the slides dropped; median fill, z-score, univariate Cox against PFI stratified
by cancer type (check_e.cox_per_feature), Benjamini-Hochberg over the family; passes if any q < ALPHA. Positive
control (declared before results): lymphocytes (HoVer-Net: immune cells) in tumour should be protective (HR < 1).
Explains: the run's out-of-bag risk (check_r_core.oob_risk) from the tissue family (23) plus the cell family with the
paper's surrogate forest (check_e.surrogate, 30% held out); passes if the held-out R2 is above the 95th percentile of
the same fit on risks shuffled within cancer type (20 shuffles).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

PANCAN = Path("/data/processed/juan/pancan")
ALPHA = 0.025
MODEL_RULE_DEADLINE = "2026-11-30"
N_NULL, N_TREES = 20, 500
CONTROL = {"histoplus": "lymph_density_tumour", "hovernet": "immune_density_tumour"}


def prognostic_verdict(q):
    q = np.asarray(q, dtype=float)
    return bool(len(q) and np.nanmin(q) < ALPHA)


def keep_present(F, min_share=0.5):
    return F.loc[:, F.notna().mean() >= min_share]


def explains(r2, null_r2):
    return bool(r2 > np.nanquantile(np.asarray(null_r2, dtype=float), 0.95))


def positive_control(cox, model):
    row = cox.set_index("feature").loc[CONTROL[model]]
    return {"feature": CONTROL[model], "hr": float(row["hr"]), "protective": bool(row["hr"] < 1)}


def _z(F):
    F = F.apply(pd.to_numeric, errors="coerce")
    F = F.fillna(F.median())
    F = F.loc[:, F.std() > 1e-9]
    return (F - F.mean()) / F.std()


def in_subset(types, mpps, subset):
    """Declared sensitivity analyses (spec addenda 2026-11-27 and 2026-12-03): 'no20x' drops true-20x slides
    (mpp >= 0.4); 'nokidney' drops KIRC and KIRP (outside HistoPLUS's training domain); 'all' keeps every slide."""
    types, mpps = np.asarray(types), np.asarray(mpps, dtype=float)
    if subset == "no20x":
        return mpps < 0.4
    if subset == "nokidney":
        return ~np.isin(types, ["KIRC", "KIRP"])
    if subset == "all":
        return np.ones(len(types), dtype=bool)
    raise ValueError(f"unknown subset {subset}")


def cell_table(model, subset="all"):
    from analysis.pancan.cells import FROZEN_CELL
    c = pd.read_csv(PANCAN / "cohort.csv")
    rows, mpp = {}, {}
    for _, r in c.iterrows():
        f = PANCAN / f"cells_{model}" / r["type"] / f"{r['slide']}.npz"
        if f.exists():
            z = np.load(f)
            names = [str(n) for n in z["feature_names"]]
            if names != FROZEN_CELL[model]:
                raise ValueError(f"{f}: features differ from the frozen list")
            rows[r["patient"]] = pd.Series(z["feature_values"], index=names)
            mpp[r["patient"]] = float(z["mpp"])
    F = pd.DataFrame(rows).T
    c = c.set_index("patient").loc[F.index]
    keep = in_subset(c["type"].to_numpy(), [mpp[p] for p in F.index], subset)
    return F.loc[keep], c.loc[keep]


def _out(test, model, subset):
    return ROOT / "results" / "pancan" / f"check_e_cell_{test}_{model}_{subset}.json"


def prognostic(model, subset="all"):
    from analysis.pancan.check_e import cox_per_feature
    F, c = cell_table(model, subset)
    K = keep_present(F)
    cox = cox_per_feature(_z(K), c["pfi_time"], c["pfi_event"], c["type"], ["x"])
    out = {"model": model, "subset": subset, "alpha": ALPHA, "patients": int(len(K)), "events": int(c["pfi_event"].sum()),
           "dropped_under_half_present": sorted(set(F.columns) - set(K.columns)),
           "verdict": prognostic_verdict(cox["q"].dropna()), "positive_control": positive_control(cox, model),
           "features": cox.sort_values("p")[["feature", "hr", "p", "q"]].round(6).to_dict("records")}
    _out("prognostic", model, subset).write_text(json.dumps(out, indent=2, default=float))
    print(f"E (cells, {model}, {subset}): {out['patients']} patients, {int((cox['q'] < ALPHA).sum())} of {len(cox)} "
          f"with q < {ALPHA}; verdict {out['verdict']}; control {out['positive_control']}")


def explains_run(model, run_dir, subset="all"):
    from analysis.pancan.check_e import surrogate
    from analysis.pancan.check_e_interp import _table as tissue_table
    from analysis.pancan.check_r_core import oob_risk
    d = oob_risk(Path(run_dir)).set_index("patient")
    T, _ = tissue_table("stroma")
    F, _ = cell_table(model, subset)
    X = keep_present(T.join(F, how="inner")).loc[lambda x: x.index.isin(d.index)]
    Z = _z(X)
    y = d.loc[Z.index]
    real = surrogate(Z, y["risk"].to_numpy(), ["x"], n_trees=N_TREES)
    rng = np.random.default_rng(0)
    null = []
    for _ in range(N_NULL):
        r = y["risk"].copy()
        for _, idx in y.groupby("type").groups.items():
            r.loc[idx] = rng.permutation(r.loc[idx].to_numpy())
        null.append(surrogate(Z, r.to_numpy(), ["x"], n_trees=N_TREES, n_repeats=1)["test_r2"])
    return {"run_dir": str(run_dir), "patients": int(len(Z)), "features": int(Z.shape[1]),
            "test_r2": real["test_r2"], "null_r2_p95": float(np.nanquantile(null, 0.95)), "null_r2": null,
            "verdict": explains(real["test_r2"], null), "top_10_features": real["top_10_features"]}


def main(argv):
    subset = "all"
    if "--subset" in argv:
        i = argv.index("--subset")
        subset, argv = argv[i + 1], argv[:i] + argv[i + 2:]
    if argv[0] == "prognostic":
        return prognostic(argv[1], subset)
    out = {"model": argv[1], "subset": subset, "runs": [explains_run(argv[1], r, subset) for r in argv[2:]]}
    _out("explains", argv[1], subset).write_text(json.dumps(out, indent=2, default=float))
    for r in out["runs"]:
        print(f"{r['run_dir']}: held-out R2 {r['test_r2']:.3f} vs no-skill p95 {r['null_r2_p95']:.3f}; "
              f"explains {r['verdict']}")


if __name__ == "__main__":
    main(sys.argv[1:])
