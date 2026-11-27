"""Why does check E fail? Diagnostics (2026-11-27, Juan: "what if we did something wrong in the design").
Beast, env audit, read-only on the run's files. -> results/pancan/check_e_diagnostics.json (aggregates only)

1. Controls through check E's own Cox function (check_e.cox_per_feature), same patients: the model's OOB risk and
   stage must come out significant, random noise must not. If they do, features and outcomes are aligned.
2. The 312 tested pathomic features: p-value spread against what noise gives.
3. How much of each feature's within-type variation is the hospital (site): R^2 of the feature on site within type.
4. The compartments the paper's 90%-present rule drops (immune, fat, normal epithelium), each feature on the
   patients who have it, Cox + BH as check E.
5. Interpretable slide features (info_kinds: tissue shares, which tissues touch which, tumour pieces, spread),
   Cox + BH as check E, on the patients whose info_kinds features exist.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
warnings.filterwarnings("ignore")

from pathomic_vs_survival import bh_fdr  # noqa: E402

from analysis.pancan.check_e import clean, cox_per_feature, load_table  # noqa: E402
from analysis.pancan.check_r_core import oob_risk  # noqa: E402
from analysis.pancan.train import run_table  # noqa: E402

PANCAN = Path("/data/processed/juan/pancan")
RUN = PANCAN / "runs_audit/stroma/ours/n1853_rw1e-2"


def _z(v, index):
    v = pd.to_numeric(pd.Series(np.asarray(v), index=index), errors="coerce")
    v = v.fillna(v.median())
    return (v - v.mean()) / v.std()


def _cox_table(c):
    return c.sort_values("p")[["feature", "hr", "p", "q"]].round(6).to_dict("records")


def main():
    meta = json.loads((RUN / "meta.json").read_text())
    d = oob_risk(RUN).set_index("patient")
    t = run_table(meta).set_index("patient").loc[d.index]
    X, comps, _ = load_table(t.reset_index(), "stroma")
    dx = d.loc[X.index]
    Z, cleaning = clean(X)
    coh = pd.read_csv(PANCAN / "cohort.csv").set_index("patient").loc[Z.index]
    stage = coh["stage"].astype(str).str.extract(r"Stage (IV|III|II|I)")[0].map({"I": 1, "II": 2, "III": 3, "IV": 4})
    ctrl = pd.DataFrame({"model_oob_risk": _z(dx.loc[Z.index, "risk"], Z.index), "age": _z(coh["age"], Z.index),
                         "stage": _z(stage, Z.index),
                         "noise": np.random.default_rng(0).standard_normal(len(Z))}, index=Z.index)
    dz = dx.loc[Z.index]
    controls = cox_per_feature(ctrl, dz["time"], dz["event"], dz["type"], ["x"])
    real = cox_per_feature(Z, dz["time"], dz["event"], dz["type"], comps)
    p = real["p"].dropna().to_numpy()
    site, ty = coh["site"].astype(str), coh["type"].astype(str)
    r2 = []
    for col in Z.columns:
        y = Z[col]
        r2.append(1 - ((y - y.groupby([ty, site]).transform("mean")) ** 2).sum()
                  / ((y - y.groupby(ty).transform("mean")) ** 2).sum())
    dropped = []
    for col in X.columns:
        if not any(col.startswith(k + "_") for k in ("immune", "fat", "normal_epithelium")):
            continue
        v = pd.to_numeric(X[col], errors="coerce")
        m = v.notna()
        if m.mean() < 0.5 or v[m].std() < 1e-9:
            continue
        r = cox_per_feature(((v[m] - v[m].mean()) / v[m].std()).to_frame("x"), dx.loc[m, "time"],
                            dx.loc[m, "event"], dx.loc[m, "type"], ["x"]).iloc[0]
        dropped.append({"feature": col, "n": int(m.sum()), "hr": r["hr"], "p": r["p"]})
    D = pd.DataFrame(dropped)
    D["q"] = bh_fdr(D["p"].to_numpy())
    rows = {}
    for pt, r in t.iterrows():
        f = PANCAN / "info_kinds_stroma" / r["type"] / f"{Path(r['bag']).stem}.npz"
        if f.exists():
            z = np.load(f)
            rows[pt] = pd.Series(z["values"], index=[str(n) for n in z["names"]])
    F = pd.DataFrame(rows).T.apply(pd.to_numeric, errors="coerce")
    F = F.fillna(F.median())
    F = F.loc[:, F.std() > 1e-9]
    F = (F - F.mean()) / F.std()
    dF = d.loc[F.index]
    interp = cox_per_feature(F, dF["time"], dF["event"], dF["type"], ["x"])
    out = {"run": str(RUN), "patients": int(len(Z)), "events": int(dz["event"].sum()), "cleaning": cleaning,
           "controls": _cox_table(controls),
           "pathomic": {"n": int(len(p)), "min_p": float(p.min()), "p_below_0.05": int((p < 0.05).sum()),
                        "p_below_0.01": int((p < 0.01).sum()), "noise_expects_0.05": 0.05 * len(p),
                        "noise_expects_0.01": 0.01 * len(p),
                        "p_deciles": np.round(np.quantile(p, np.linspace(0.1, 0.9, 9)), 3).tolist(),
                        "top5": _cox_table(real)[:5]},
           "site_share_of_within_type_variance": {"median": float(np.median(r2)),
                                                  "iqr": np.round(np.quantile(r2, [0.25, 0.75]), 3).tolist()},
           "dropped_compartments": {"features": int(len(D)), "q_below_0.05": int((D["q"] < 0.05).sum()),
                                    "min_p": float(D["p"].min()), "top5": _cox_table(D)[:5]},
           "interpretable": {"patients": int(len(F)), "events": int(dF["event"].sum()), "features": int(F.shape[1]),
                             "q_below_0.05": int((interp["q"] < 0.05).sum()), "all": _cox_table(interp)}}
    out_path = ROOT / "results" / "pancan" / "check_e_diagnostics.json"
    out_path.write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({k: out[k] for k in ("controls", "site_share_of_within_type_variance")}, default=float))
    print({k: v for k, v in out["pathomic"].items() if k != "top5"})
    print({k: v for k, v in out["dropped_compartments"].items() if k != "top5"})
    print({k: out["interpretable"][k] for k in ("patients", "events", "features", "q_below_0.05")},
          out["interpretable"]["all"][:3])


if __name__ == "__main__":
    main()
