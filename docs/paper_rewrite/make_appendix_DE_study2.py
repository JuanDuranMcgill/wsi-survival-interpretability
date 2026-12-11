"""Study 2 tables for appendices D (check E) and E (check R), 2026-12-11 (Juan: give Study 2 the depth of Study 1).
Reads the aggregate result files copied from the Beast into results/pancan/appendix_DE/ (no patient-level data):
check_e_*.json from /home/users/juan/tissue/results/pancan and check_r_{clinical,tissue,histoatlas}.json from the run
folders runs_audit/stroma/{ours/full_rw1e-2, ours/full, abmil/full}. Prints LaTeX; first checks that the check R
builder reproduces the main model's rows already in the paper (Table tab:auroc17).

  python docs/paper_rewrite/make_appendix_DE_study2.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "results" / "pancan" / "appendix_DE"


def load(p):
    return json.loads((D / p).read_text())


def big(n):
    return f"${n:,}$".replace(",", "{,}")


# ---------------------------------------------------------------- check R rows (as make_appendix_study2.rtable)
NAMEF = {"clinical": "Clinical variables", "tissue": "Tissue arrangement", "histoatlas": "HistoAtlas"}
CUT = {0.5: "median", 0.7: "70th", 0.8: "80th", 0.9: "90th"}


def r_rows(run):
    rows = []
    for fam in ["clinical", "tissue", "histoatlas"]:
        for q in load(f"{run}/check_r_{fam}.json")["quantiles"]:
            cm, nc = q["classifier_metrics_on_eval"], q["null_control"]
            ev = q["eval_cindex_within"]
            n_diff = sum(1 for p in q["profiles"] if not (p["ci"][0] <= ev <= p["ci"][1]))
            rows.append(f"{NAMEF[fam] if q['quantile'] == 0.5 else ''} & {CUT[q['quantile']]} & {big(q['n_eval'])} & "
                        f"${round(cm['prevalence_high_error'], 3):.2f}$ & ${cm['auroc']:.3f}$ & ${nc['null_auroc_p95']:.3f}$ & "
                        f"${round(nc['null_share_passing_predictable'] * nc['shuffles_predictable'])}$ & "
                        f"${n_diff}$ of ${len(q['profiles'])}$ \\\\")
    return rows


# ---------------------------------------------------------------- check E summary
def e_summary():
    t = load("check_e_tissue.json")["primary_excluding_explored"]
    rows = [f"Tissue arrangement & all & {big(t['patients'])} & {big(t['events'])} & "
            f"${t['n_q_below_alpha']}$ of ${t['features_tested']}$ & -- \\\\"]
    for model, name, subsets in [("hovernet", "HoVer-Net", ["all", "no20x"]),
                                 ("histoplus", "HistoPLUS", ["all", "no20x", "nokidney"])]:
        for s in subsets:
            p = load(f"check_e_cell_prognostic_{model}_{s}.json")
            k = sum(1 for f in p["features"] if f["q"] is not None and f["q"] < p["alpha"])
            n = len(p["features"])
            rows.append(f"{name if s == 'all' else ''} & {SUB[s]} & {big(p['patients'])} & {big(p['events'])} & "
                        f"${k}$ of ${n}$ & ${p['positive_control']['hr']:.2f}$ \\\\")
    h = load("check_e_histoatlas_prognostic.json")
    k = sum(1 for f in h["features"] if f["q"] is not None and f["q"] < h["alpha"])
    rows.append(f"HistoAtlas & all & {big(h['patients'])} & {big(h['events'])} & ${k}$ of ${len(h['features'])}$ & "
                f"${h['positive_control']['hr']:.2f}$ \\\\")
    return rows


SUB = {"all": "all", "no20x": "no true 20$\\times$", "nokidney": "no kidney"}
RUNS = [("full_rw1e-2", "runs_audit/stroma/ours/full_rw1e-2"), ("ours_full", "runs_audit/stroma/ours/full"),
        ("abmil", "runs_audit/stroma/abmil/full")]


def e_explains():
    rows = []
    specs = [("HoVer-Net + tissue", "hovernet", ["all", "no20x"]),
             ("HistoPLUS + tissue", "histoplus", ["all", "no20x", "nokidney"])]
    for name, model, subsets in specs:
        for s in subsets:
            got = {}
            for f in [f"check_e_cell_explains_{model}_{s}.json", f"check_e_cell_explains_{model}_{s}_checksb.json"]:
                for r in load(f)["runs"]:
                    for key, rd in RUNS:
                        if r["run_dir"].rstrip("/").endswith(rd):
                            got[key] = r
            rows.append(row(name if s == "all" else "", SUB[s], got))
    got = {}
    for f in ["check_e_histoatlas_explains.json", "check_e_histoatlas_explains_checksb.json"]:
        for r in load(f)["runs"]:
            for key, rd in RUNS:
                if r["run_dir"].rstrip("/").endswith(rd):
                    got[key] = r
    rows.append(row("HistoAtlas", "all", got))
    return rows


def row(name, sub, got):
    cells = [f"${got[k]['test_r2']:.2f}$ (${got[k]['null_r2_p95']:.2f}$)" for k, _ in RUNS]
    assert all(got[k]["verdict"] for k, _ in RUNS)
    return f"{name} & {sub} & {big(got['full_rw1e-2']['patients'])} & " + " & ".join(cells) + " \\\\"


def agreement():
    return {m: load(f"check_e_histoatlas_agreement_{m}.json") for m in ["hovernet", "histoplus"]}


if __name__ == "__main__":
    print("% check R, main model (must match tab:auroc17)")
    print("\n".join(r_rows("ours_full_rw1e-2")))
    print("% check R, slower weight rate (ours/full)")
    print("\n".join(r_rows("ours_full")))
    print("% check R, ABMIL")
    print("\n".join(r_rows("abmil_full")))
    print("% check E summary")
    print("\n".join(e_summary()))
    print("% check E explains: main, slower rate, ABMIL")
    print("\n".join(e_explains()))
    print("% agreement", {m: (a["patients"], round(a["spearman"], 2)) for m, a in agreement().items()})
