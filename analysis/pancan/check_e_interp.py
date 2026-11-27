"""Check E, second family: interpretable tissue features, frozen 2026-11-27 before the full cohort existed
(spec docs/superpowers/specs/2026-11-27-check-e-tissue-arrangement.md; git tag pancan-e-tissue-frozen).

  python -I check_e_interp.py [variant]   (Beast, env audit) -> results/pancan/check_e_tissue.json (aggregates only)

Features per slide from info_kinds.py (stroma-kept labels); per feature a univariate Cox model against PFI stratified
by cancer type (check_e.cox_per_feature), Benjamini-Hochberg over the 23; the family passes if any q < ALPHA.
Primary patients: the cohort minus the 1,052 explored before the freeze (their list is checked against its sha256).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

PANCAN = Path("/data/processed/juan/pancan")
FROZEN = ["share_tumour", "share_normal_epithelium", "share_stroma", "share_immune", "share_fat", "share_other",
          "log_tissue_tiles", "tumour_to_tumour", "tumour_to_stroma", "tumour_to_immune", "stroma_to_tumour",
          "stroma_to_stroma", "stroma_to_immune", "immune_to_tumour", "immune_to_stroma", "immune_to_immune",
          "tumour_pieces_per_100", "largest_tumour_piece_share", "spread_tumour", "spread_stroma", "spread_immune",
          "regions_tumour", "regions_tissue"]
ALPHA = 0.025  # the paper's 0.05 split between the two E families
EXPLORED = PANCAN / "check_e_explored_patients.csv"
EXPLORED_SHA256 = "b806a3d0749d4baf1a4bd3a5842565c19cfe85b648504b689b6385816d5cbe7e"


def verdict(q):
    q = np.asarray(q, dtype=float)
    return bool(len(q) and np.nanmin(q) < ALPHA)


def primary_patients(patients, explored_csv=EXPLORED, sha256=EXPLORED_SHA256):
    seen = pd.read_csv(explored_csv)["patient"].astype(str).tolist()
    if hashlib.sha256("\n".join(seen).encode()).hexdigest() != sha256:
        raise ValueError(f"{explored_csv} is not the list frozen on 2026-11-27")
    seen = set(seen)
    return [p for p in patients if p not in seen]


def _table(variant):
    c = pd.read_csv(PANCAN / "cohort.csv")
    rows = {}
    for _, r in c.iterrows():
        f = PANCAN / f"info_kinds_{variant}" / r["type"] / f"{r['slide']}.npz"
        if f.exists():
            z = np.load(f)
            names = [str(n) for n in z["names"]]
            if names != FROZEN:
                raise ValueError(f"{f}: features differ from the frozen list")
            rows[r["patient"]] = pd.Series(z["values"], index=names)
    F = pd.DataFrame(rows).T
    return F, c.set_index("patient").loc[F.index]


def _test(F, c):
    from analysis.pancan.check_e import cox_per_feature
    F = F.apply(pd.to_numeric, errors="coerce")
    F = F.fillna(F.median())
    F = F.loc[:, F.std() > 1e-9]
    Z = (F - F.mean()) / F.std()
    cox = cox_per_feature(Z, c["pfi_time"], c["pfi_event"], c["type"], ["x"])
    return {"patients": int(len(Z)), "events": int(c["pfi_event"].sum()), "features_tested": int(Z.shape[1]),
            "n_q_below_alpha": int((cox["q"] < ALPHA).sum()), "min_q": float(cox["q"].min()),
            "verdict": verdict(cox["q"].dropna()),
            "features": cox.sort_values("p")[["feature", "hr", "p", "q"]].round(6).to_dict("records")}


def main(variant="stroma"):
    F, c = _table(variant)
    keep = primary_patients(list(F.index))
    out = {"spec": "docs/superpowers/specs/2026-11-27-check-e-tissue-arrangement.md", "alpha": ALPHA,
           "variant": variant, "primary_excluding_explored": _test(F.loc[keep], c.loc[keep]),
           "secondary_all": _test(F, c)}
    (ROOT / "results" / "pancan" / "check_e_tissue.json").write_text(json.dumps(out, indent=2, default=float))
    p = out["primary_excluding_explored"]
    print(f"E (tissue): primary {p['patients']} patients, {p['events']} events, {p['n_q_below_alpha']} of "
          f"{p['features_tested']} with q < {ALPHA} (min q {p['min_q']:.4f}); verdict {p['verdict']}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "stroma")
