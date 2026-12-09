"""One table of the audit's verdicts: the main models and the events curve (Beast, env audit).

  python -I summarise_checks.py   -> results/pancan/audit_summary.json, results/pancan/curve_summary.csv

Reads each run folder's own check outputs, aggregates only: shapley/check_i.json (I faithful, I prognostic) and
check_r_<arm>.json for the arms present (clinical; tissue and histoatlas = the image-feature arm). Check R is
reported per cut-off (predictable, differs, AUROC above the no-skill 95th percentile): the frozen rules
(verdicts.py) define no run-level R verdict, so none is made here. Curve: at each events size, the number of the 3
repeats that pass each test, and the frozen curve rule (verdicts.curve_pass: at least 2 of 3).
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis.pancan.verdicts import curve_pass  # noqa: E402

RUNS = Path("/data/processed/juan/pancan")
MAIN = {"ours (paper's setting)": "runs_audit/stroma/ours/full",
        "ours, region weights 1e-2": "runs_audit/stroma/ours/full_rw1e-2",
        "experts_cal": "runs_fusion/stroma/experts_cal/full_rw1e-2",
        "experts_calpair": "runs_fusion/stroma/experts_calpair/full_rw1e-2",
        "abmil": "runs_audit/stroma/abmil/full"}
CURVE = "runs_audit/stroma/ours/curve_e{size}_r{rep}_rw1e-2"
SIZES, REPEATS = (150, 300, 600, 1200), (0, 1, 2)
ARMS = ("clinical", "tissue", "histoatlas")


def run_summary(run_dir):
    run = Path(run_dir)
    out = {"run": str(run)}
    ci = run / "shapley" / "check_i.json"
    if ci.exists():
        d = json.loads(ci.read_text())
        out["I_faithful"] = {"rho": d["faithful"]["rho"], "p": d["faithful"]["p"], "pass": d["faithful"]["pass"]}
        out["I_prognostic"] = {"rho": d["prognostic"]["rho"], "ci95": d["prognostic"]["ci95"],
                               "pass": d["prognostic"]["pass"]}
    for arm in ARMS:
        f = run / f"check_r_{arm}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        if arm == "clinical":
            out.update({"n_patients": d["n_patients"], "n_events": d["n_events"], "epoch": d["epoch"],
                        "oob_cindex_within": d["oob_cindex_within"]})
        rows = []
        for q in d["quantiles"]:
            nc, cm = q.get("null_control", {}), q.get("classifier_metrics_on_eval", {})
            rows.append({"quantile": q["quantile"], "auroc": cm.get("auroc"),
                         "null_auroc_p95": nc.get("null_auroc_p95"),
                         "above_null_p95": nc.get("real_auroc_above_null_p95"),
                         "predictable": q["verdict_predictable"], "differs": q.get("verdict_differs")})
        out[f"R_{arm}"] = rows
    return out


def curve_rows(runs_root=RUNS, sizes=SIZES, repeats=REPEATS):
    """Per events size and test: repeats passing, out of those with the output, and the 2-of-3 curve verdict."""
    rows = []
    for size in sizes:
        reps = [run_summary(Path(runs_root) / CURVE.format(size=size, rep=r)) for r in repeats]
        tests = {"I faithful": [r["I_faithful"]["pass"] for r in reps if "I_faithful" in r],
                 "I prognostic": [r["I_prognostic"]["pass"] for r in reps if "I_prognostic" in r]}
        for q in (0.5, 0.7, 0.8, 0.9):
            for key, name in (("predictable", "predictable"), ("differs", "differs"),
                              ("above_null_p95", "AUROC above no-skill p95")):
                tests[f"R clinical q{q} {name}"] = [
                    bool(x[key]) for r in reps for x in r.get("R_clinical", []) if x["quantile"] == q]
        for test, v in tests.items():
            rows.append({"events": size, "test": test, "repeats_passing": int(sum(v)), "repeats_with_output": len(v),
                         "curve_pass": curve_pass(v) if len(v) == len(repeats) else None})
    return pd.DataFrame(rows)


def main():
    res = ROOT / "results" / "pancan"
    summary = {"main": {name: run_summary(RUNS / p) for name, p in MAIN.items()},
               "curve_runs": {f"e{s}_r{r}": run_summary(RUNS / CURVE.format(size=s, rep=r))
                              for s in SIZES for r in REPEATS}}
    for v in list(summary["main"].values()) + list(summary["curve_runs"].values()):
        v["run"] = v["run"].replace(str(RUNS) + "/", "")
    (res / "audit_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    cr = curve_rows()
    cr.to_csv(res / "curve_summary.csv", index=False)
    print(cr[cr["test"].str.startswith("I") | cr["test"].str.contains("q0.5")].to_string(index=False))


if __name__ == "__main__":
    main()
