"""Data panels (b) of the three Study 2 zoom figures (I, E, R), 17 carcinoma types, in the style of
make_audit_panels.py (same helpers, sizes and colours).

Sources (values copied here, each with its file):
  check I: results/pancan/audit_summary.json ("ours, region weights 1e-2"); per-tissue shares and Shapley values
           from runs_audit/stroma/ours/full_rw1e-2/shapley/region_shapley.json (Beast); planted stroma from
           docs/HANDOFF_2026-11-24.md (2026-12-07); events curve from results/pancan/curve_summary.csv.
  check E: results/pancan/check_e_tissue.json, check_e_cell_prognostic_{hovernet,histoplus}_all.json,
           check_e_histoatlas_prognostic.json, check_e_cell_explains_*_all.json, check_e_histoatlas_explains.json,
           check_e_diagnostics.json (texture).
  check R: results/pancan/audit_summary.json; flagged groups from runs_audit/.../check_r_{clinical,tissue,histoatlas}.json.
Writes paper_figures/panels/fig{2,3,4}s2b.{svg,pdf,png}.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from make_audit_panels import (BASE, GREEN, GREY, INK, LGREY, NAVY, OUTC, RED, TEAL, W, _axes,  # noqa: E402
                               _clean, _rho_rows, _signed, _title)

OUT = os.path.join(os.path.dirname(__file__), "..", "paper_figures", "panels")


def fig2s2b():
    fig = plt.figure(figsize=(W, 4.25))
    _title(fig, 0.02, "Both questions pass on 17 carcinoma types")
    ax = _axes(fig, 0.24, 0.72, left_in=1.45)
    _rho_rows(ax, [("Weights vs model use", 0.90, "yes"), ("Model use vs outcome", 0.70, "yes"),
                   ("Planted stroma: weights vs use", 0.30, "no"),
                   ("Planted stroma: use vs outcome", 0.70, "yes")], "Spearman ρ across tissue types")

    _title(fig, 1.30, "What the model uses is what predicts outcome")
    ax = _axes(fig, 1.50, 0.95, left_in=0.06, right_in=0.06)
    use = [("Tumour", 40.2), ("Stroma", 27.1), ("Immune", 12.7), ("Normal epithelium", 10.8), ("Fat", 9.3)]
    out = [("Tumour", 5.33), ("Stroma", 5.04), ("Fat", 0.96), ("Immune", 0.75), ("Normal epithelium", 0.43)]
    lr = {k: i for i, (k, _) in enumerate(use)}
    rr = {k: i for i, (k, _) in enumerate(out)}
    hi = {"Tumour", "Stroma"}
    x0, x1 = 0.36, 0.64
    for k in lr:
        col = NAVY if k in hi else LGREY
        ax.plot([x0, x1], [-lr[k], -rr[k]], color=col, lw=1.5 if k in hi else 0.7, zorder=2 if k in hi else 1)
        ax.scatter([x0, x1], [-lr[k], -rr[k]], s=9, color=col, zorder=3, linewidths=0)
    for k, v in use:
        ax.text(x0 - 0.02, -lr[k], f"{k}  {v:.1f}%", ha="right", va="center", fontsize=BASE - 0.5,
                color=NAVY if k in hi else "#555555", fontweight="bold" if k in hi else "normal")
    for k, v in out:
        ax.text(x1 + 0.02, -rr[k], f"{_signed(v)} pp  {k}", ha="left", va="center", fontsize=BASE - 0.5,
                color=OUTC if k in hi else "#555555", fontweight="bold" if k in hi else "normal")
    ax.text(x0 - 0.02, 0.9, "share of what the\nmodel's score uses", ha="right", va="bottom", fontsize=BASE - 0.5,
            color=NAVY, linespacing=0.95)
    ax.text(x1 + 0.02, 0.9, "contribution to C-index, pp\n(outcome-based Shapley)", ha="left", va="bottom",
            fontsize=BASE - 0.5, color=OUTC, linespacing=0.95)
    ax.set_xlim(0, 1); ax.set_ylim(-len(use) + 0.5, 2.0); ax.axis("off")

    _title(fig, 2.72, "Check I needs about 600 events")
    ax = _axes(fig, 2.96, 0.80, left_in=0.55, right_in=0.12)
    sizes = ["150", "300", "600", "1,200"]
    faith, prog = [1, 1, 2, 3], [0, 1, 2, 3]
    xs = range(len(sizes))
    ax.bar([x - 0.18 for x in xs], faith, width=0.34, color=NAVY, label="weights vs model use")
    ax.bar([x + 0.18 for x in xs], prog, width=0.34, color=OUTC, label="model use vs outcome")
    ax.axhline(2, color=GREY, lw=0.8, ls=(0, (3, 2)))
    ax.text(-0.55, 2.05, "pass", fontsize=BASE - 0.5, color=GREY, ha="left", va="bottom")
    ax.set_xticks(list(xs)); ax.set_xticklabels(sizes)
    ax.set_yticks([0, 1, 2, 3]); ax.set_ylim(0, 3.2)
    ax.set_ylabel("repeats passing", labelpad=1)
    ax.set_xlabel("events in the training cohort", labelpad=1)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.08), frameon=False, fontsize=BASE - 0.8, handlelength=1.0, borderaxespad=0.1)
    _clean(ax)
    return fig


def fig3s2b():
    fig = plt.figure(figsize=(W, 3.95))
    _title(fig, 0.02, "Biomarkers are linked to outcome, texture is not")
    ax = _axes(fig, 0.24, 1.05, left_in=1.20, right_in=0.42)
    fams = [("Texture", 0, 312), ("Tissue arrangement", 10, 23), ("HoVer-Net cells", 5, 10),
            ("HistoPLUS cells", 8, 17), ("HistoAtlas", 11, 37)]
    y = list(range(len(fams)))[::-1]
    for yi, (n, k, tot) in zip(y, fams):
        v = 100 * k / tot
        ax.barh(yi, v, color=RED if k == 0 else GREEN, height=0.62)
        ax.text(v + 1.5, yi, f"{k} of {tot}", va="center", fontsize=BASE - 0.5, color=RED if k == 0 else INK)
    ax.set_yticks(y); ax.set_yticklabels([f[0] for f in fams])
    ax.set_xlim(0, 60); ax.set_xticks([0, 20, 40, 60])
    ax.set_xlabel("% of features linked to outcome (q < 0.025)", labelpad=1)
    _clean(ax)

    _title(fig, 1.64, "More immune cells in the tumour, later progression")
    ax = _axes(fig, 1.86, 0.62, left_in=1.20, right_in=0.42)
    hr = [("HoVer-Net", 0.90), ("HistoPLUS", 0.87), ("HistoAtlas", 0.87)]
    y = list(range(len(hr)))[::-1]
    ax.axvline(1.0, color=LGREY, lw=0.8)
    for yi, (n, v) in zip(y, hr):
        ax.scatter([v], [yi], s=22, color=TEAL, zorder=3, linewidths=0)
        ax.text(v - 0.006, yi + 0.32, f"{v:.2f}", ha="center", fontsize=BASE - 0.5)
    ax.set_yticks(y); ax.set_yticklabels(hr and [h[0] for h in hr])
    ax.set_xlim(0.80, 1.05); ax.set_ylim(-0.6, 2.7)
    ax.set_xticks([0.8, 0.9, 1.0])
    ax.set_xlabel("hazard ratio per SD of immune-cell density in tumour", labelpad=1)
    _clean(ax)

    _title(fig, 2.86, "The biomarkers explain the model's risk score")
    ax = _axes(fig, 3.08, 0.48, left_in=1.20, right_in=0.42)
    r2 = [("HoVer-Net cells", 0.29), ("HistoPLUS cells", 0.28), ("HistoAtlas", 0.26)]
    y = list(range(len(r2)))[::-1]
    for yi, (n, v) in zip(y, r2):
        ax.barh(yi, v, color=NAVY, height=0.6)
        ax.text(v + 0.006, yi, f"{v:.2f}", va="center", fontsize=BASE - 0.5)
    ax.axvline(-0.01, color=RED, lw=1.0, ls=(0, (2, 2)))
    ax.text(0.0, 2.55, "shuffled ≈ −0.01", color=RED, fontsize=BASE - 0.8, ha="left")
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in r2])
    ax.set_xlim(-0.03, 0.36); ax.set_ylim(-0.6, 2.9)
    ax.set_xlabel("held-out R²", labelpad=1)
    _clean(ax)
    return fig


def fig4s2b():
    fig = plt.figure(figsize=(W, 3.80))
    _title(fig, 0.02, "Errors are predictable beyond a model with no skill")
    ax = _axes(fig, 0.26, 1.55, left_in=1.20, right_in=0.10)
    arms = [("Clinical", [(0.612, 0.578), (0.610, 0.572), (0.566, 0.588), (0.570, 0.602)]),
            ("Tissue arrangement", [(0.610, 0.538), (0.613, 0.543), (0.611, 0.547), (0.639, 0.558)]),
            ("HistoAtlas", [(0.587, 0.558), (0.594, 0.550), (0.639, 0.555), (0.643, 0.583)])]
    cuts = ["median", "70th", "80th", "90th"]
    ticks, yy = [], 0.0
    for name, rows in arms:
        for cut, (auc, null) in zip(cuts, rows):
            above = auc > null
            ax.plot([null, null], [-yy - 0.3, -yy + 0.3], color=GREY, lw=1.2)
            ax.scatter([auc], [-yy], s=20, color=GREEN if above else "white", edgecolor=GREEN if above else RED,
                       linewidths=1.0, zorder=3)
            ticks.append((-yy, f"{name}, {cut}" if cut == "median" else cut))
            yy += 1
        yy += 0.5
    ax.set_yticks([t for t, _ in ticks]); ax.set_yticklabels([s for _, s in ticks], fontsize=BASE - 1.0)
    ax.set_xlim(0.50, 0.68); ax.set_xticks([0.50, 0.55, 0.60, 0.65])
    ax.set_xlabel("AUROC (dot) against no-skill 95th percentile (bar)", labelpad=1)
    _clean(ax)

    _title(fig, 2.30, "C-index inside three flagged groups")
    ax = _axes(fig, 2.52, 0.92, left_in=1.20, right_in=0.10)
    grp = [("Kidney, clear-cell", 0.777, 0.710, 0.838), ("Kidney, papillary", 0.766, 0.660, 0.860),
           ("Stroma rarely next to tumour", 0.538, 0.456, 0.623)]
    ax.axvspan(0.637, 0.649, color=LGREY, alpha=0.7, lw=0)
    ax.text(0.643, 2.75, "all patients", ha="center", fontsize=BASE - 0.8, color=GREY)
    y = list(range(len(grp)))[::-1]
    for yi, (n, c, lo, hi) in zip(y, grp):
        col = TEAL if c > 0.643 else RED
        ax.plot([lo, hi], [yi, yi], color=col, lw=1.3)
        ax.scatter([c], [yi], s=20, color=col, zorder=3, linewidths=0)
    ax.set_yticks(y); ax.set_yticklabels([g[0] for g in grp], fontsize=BASE - 0.8)
    ax.set_xlim(0.42, 0.90); ax.set_ylim(-0.6, 3.1)
    ax.set_xlabel("C-index within cancer type, with 95% interval", labelpad=1)
    _clean(ax)
    return fig


def main():
    for name, fn in [("fig2s2b", fig2s2b), ("fig3s2b", fig3s2b), ("fig4s2b", fig4s2b)]:
        fig = fn()
        for ext in ("svg", "pdf", "png"):
            fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=600, transparent=(ext == "svg"))
        plt.close(fig)
        print("wrote", name)


if __name__ == "__main__":
    main()
