"""Compare fusion screens with the paper's model on the same rounds (Beast or medomics-juan, env audit/pilot).

  python -I compare_screens.py [--rounds 0:5] run_dir [run_dir ...]      first run_dir = the reference

Per run, on the given rounds only: the epoch with the best mean within-type OOB C-index over those rounds, the mean
C-index there (and per round, paired with the reference), the stated compartment weights at that epoch, and from the
run's shapley/ folder (check I) the mean local Shapley share, the C-index Shapley values, and the faithful verdict
(verdicts.faithful: weights vs local shares) plus the weights-vs-C-index-Shapley Spearman, both over those rounds.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.pancan.metrics import best_mean_epoch  # noqa: E402
from analysis.pancan.verdicts import faithful  # noqa: E402


def summarise(run, lo, hi):
    rounds = [run / f"round_{r:03d}" for r in range(lo, hi) if (run / f"round_{r:03d}" / "oob.npz").exists()]
    if not rounds:
        return None
    oo = [np.load(rd / "oob.npz") for rd in rounds]
    ep = best_mean_epoch([o["cindex"] for o in oo])
    c = np.array([o["cindex"][ep] for o in oo])
    w = np.array([o["region_weights"][ep] for o in oo]) if oo[0]["region_weights"].size else None
    out = {"run": str(run), "rounds": [int(rd.name[6:]) for rd in rounds], "epoch": ep + 1,
           "cindex_mean": float(c.mean()), "cindex_by_round": c.round(4).tolist(),
           "weights": None if w is None else w.mean(0).round(4).tolist()}
    sh = [run / "shapley" / f"{rd.name}.json" for rd in rounds]
    if all(p.exists() for p in sh):
        recs = [json.loads(p.read_text()) for p in sh]
        fw = np.mean([r["fusion_weights"] for r in recs], 0)
        share = np.mean([r["local_share_mean"] for r in recs], 0)
        phi = np.mean([r["phi_perf"] for r in recs], 0)
        out.update({"check_i_epochs": sorted({r.get("epoch", r.get("best_epoch")) for r in recs}),
                    "local_share": share.round(4).tolist(), "shapley_cindex_pp": (100 * phi).round(2).tolist(),
                    "faithful": faithful(fw, share),
                    "weights_vs_cindex_shapley_rho": float(spearmanr(fw, phi).correlation),
                    "local_share_vs_cindex_shapley_rho": float(spearmanr(share, phi).correlation)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--rounds", default="0:5")
    ap.add_argument("--short", action="store_true", help="one line per run instead of JSON")
    a = ap.parse_args(argv)
    lo, hi = (int(x) for x in a.rounds.split(":"))
    res = [s for s in (summarise(Path(r), lo, hi) for r in a.runs) if s]
    ref = res[0]
    for s in res:
        common = [r for r in s["rounds"] if r in ref["rounds"]]
        d = [s["cindex_by_round"][s["rounds"].index(r)] - ref["cindex_by_round"][ref["rounds"].index(r)]
             for r in common]
        s["vs_reference"] = {"mean_diff": float(np.mean(d)) if d else None, "better_rounds": int(np.sum(np.array(d) > 0)),
                             "n_rounds": len(d)}
    if not a.short:
        print(json.dumps(res, indent=1, default=float))
        return
    def pct(x):
        return "/".join(f"{100 * y:.0f}" for y in x) if x else "-"

    for s in res:
        v, f = s["vs_reference"], s.get("faithful")
        verdict = "-" if f is None else "%.1f/%s" % (f["rho"], "PASS" if f["pass"] else "fail")
        name = "/".join(Path(s["run"]).parts[-2:])
        print(f"{name:32s} ep{s['epoch']:>2} C={s['cindex_mean']:.4f} d={v['mean_diff']:+.4f} "
              f"({v['better_rounds']}/{v['n_rounds']}) w%={pct(s['weights'])} share%={pct(s.get('local_share'))} "
              f"faithful={verdict}")


if __name__ == "__main__":
    main()
