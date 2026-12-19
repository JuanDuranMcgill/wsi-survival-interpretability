"""Figures for the hidden backup slides of the IER audit paper deck, one worked example per slide.

Toy examples are labelled as such on the slide. Every other number is read from results/ or copied from the
appendix table named next to it (docs/paper_rewrite/appendix_styled.tex).
Run: python build_backup_figs.py  ->  paper_figures/backup_figs/bk_*.png
"""
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "backup_figs"
OUT.mkdir(exist_ok=True)
RES = ROOT / "results" / "pancan"

NAVY, TEAL, GREY, INK, LIGHT, PANEL = "#002060", "#1F8A7E", "#6B6F7A", "#1A1A1A", "#C9CED8", "#F4F6FA"
I_COL, E_COL, R_COL, FAIL = "#B9770E", "#6C3483", "#117A65", "#B03A2E"
USE, OUTC = "#1F2A5C", "#117A65"          # what the model uses, link with outcome (as in fig_weights)
TISSUE_COL = {"Tumour": "#B03A2E", "Stroma": "#E89AB0", "Normal epith.": "#2E86C1", "Immune": "#6C3483",
              "Fat": "#E3B04B"}            # tumour, immune, stroma, normal from the tissue map legend of fig_case_study2
rcParams.update({"font.family": ["Calibri", "Segoe UI Symbol", "DejaVu Sans"], "font.size": 15,
                 "axes.edgecolor": "#9AA0AC", "axes.linewidth": 0.8, "xtick.color": GREY, "ytick.color": INK,
                 "xtick.labelsize": 14, "ytick.labelsize": 15, "axes.labelcolor": GREY, "axes.labelsize": 14,
                 "xtick.major.size": 3, "ytick.major.size": 0})
W, H = 6.0, 3.9
OK, NO = "✓", "✗"

# Study 2, Table tab:shapley17: weight (%), share of what the model uses (%), Shapley value on the C-index (points)
S2 = {"Tumour": (30.8, 40.2, 5.33), "Stroma": (23.4, 27.1, 5.04), "Normal epith.": (16.7, 10.8, 0.43),
      "Immune": (15.7, 12.7, 0.75), "Fat": (13.3, 9.3, 0.96)}


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)


def clean(ax, keep=("bottom",)):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)


def rbox(ax, x, y, w, h, fill, edge=None, lw=1.6, r=0.04):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fill,
                                ec=edge or fill, lw=lw, transform=ax.transAxes, zorder=2))


def arrow(ax, a, b, color=NAVY, lw=2.0, transform=None):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, color=color, lw=lw,
                                 transform=transform or ax.transAxes, zorder=3))


def slope(ax, left, right, lhead, rhead, highlight, lfmt=None, rfmt=None):
    """Two rankings side by side; lines join the same tissue type; lines that cross are highlighted."""
    n = len(left)
    for name in left:
        yl, yr = n - left.index(name), n - right.index(name)
        moved = yl != yr
        ax.plot([0.32, 0.68], [yl, yr], color=highlight if moved else LIGHT, lw=3.2 if moved else 2.2,
                solid_capstyle="round", zorder=1)
    for k, name in enumerate(left):
        ax.text(0.30, n - k, f"{k + 1}. {name}" + (lfmt(name) if lfmt else ""), ha="right", va="center", fontsize=14)
    for k, name in enumerate(right):
        ax.text(0.70, n - k, (rfmt(name) if rfmt else "") + name, ha="left", va="center", fontsize=14)
    ax.text(0.30, n + 0.85, lhead, ha="right", va="center", fontsize=14, fontweight="bold", color=GREY)
    ax.text(0.70, n + 0.85, rhead, ha="left", va="center", fontsize=14, fontweight="bold", color=GREY)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(-0.5, n + 1.3)
    ax.axis("off")


def spearman(a, b):
    n = len(a)
    return 1 - 6 * sum((a.index(x) - b.index(x)) ** 2 for x in a) / (n * (n * n - 1))


# ── the model: one patient through it ───────────────────────────────────────────────────────────────────────────
def fig_model():
    src = Image.open(HERE / "fig_case_study2.png").convert("RGB")
    he, tmap = src.crop((15, 125, 260, 282)), src.crop((272, 125, 518, 282))
    fig = plt.figure(figsize=(W, H))
    for k, (img, head) in enumerate([(he, "1  The slide"), (tmap, "2  A tissue type for each tile")]):
        ax = fig.add_axes([0.01 + 0.36 * k, 0.53, 0.33, 0.33])
        ax.imshow(img)
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(LIGHT)
        fig.text(0.01 + 0.36 * k, 0.9, head, fontsize=14, fontweight="bold", color=NAVY)
    fig.text(0.74, 0.86, "Patient (Study 2)", fontsize=14, fontweight="bold", color=NAVY, va="top")
    fig.text(0.74, 0.78, "Kidney clear-cell\ncarcinoma, stage IV.\nProgressed at\n48 days.", fontsize=13.5,
             color=INK, va="top", linespacing=1.25)
    ax = fig.add_axes([0.24, 0.03, 0.34, 0.32])
    names = list(S2)
    ax.barh(range(5)[::-1], [S2[n][0] for n in names], color=[TISSUE_COL[n] for n in names], height=0.7)
    for k, n in enumerate(names):
        ax.text(S2[n][0] + 0.8, 4 - k, f"{S2[n][0]:.0f}%", va="center", fontsize=13)
    ax.set_yticks(range(5)[::-1], names, fontsize=13)
    ax.set_xticks([])
    ax.set_xlim(0, 40)
    clean(ax, keep=())
    fig.text(0.01, 0.44, "3  One summary per tissue type, then one learned weight each", fontsize=14,
             fontweight="bold", color=NAVY)
    fig.text(0.045, 0.385, "(the same weights for every patient)", fontsize=12.5, color=GREY, style="italic")
    box = fig.add_axes([0.70, 0.08, 0.29, 0.28])
    box.axis("off")
    rbox(box, 0, 0, 1, 1, NAVY, r=0.1)
    box.text(0.5, 0.66, "4  Risk score", ha="center", va="center", color="white", fontsize=14, fontweight="bold")
    box.text(0.5, 0.3, "97th percentile", ha="center", va="center", color="#FFFF00", fontsize=15,
             fontweight="bold")
    root = fig.add_axes([0, 0, 1, 1], zorder=-1)
    root.axis("off")
    arrow(root, (0.335, 0.70), (0.36, 0.70))
    arrow(root, (0.62, 0.22), (0.69, 0.22))
    save(fig, "bk_model")


# ── outcome and C-index: four patients (toy) ────────────────────────────────────────────────────────────────────
TOY = [("A", 1, True, 0.9), ("B", 3, True, 0.2), ("C", 2, False, 0.6), ("D", 5, False, 0.4)]


def timeline(ax, pts, highlight=None, right=None):
    n = len(pts)
    for k, (name, t, event, risk) in enumerate(pts):
        y = n - 1 - k
        hot = name == highlight
        ax.plot([0, t], [y, y], color=NAVY if hot else "#8C93A3", lw=4 if hot else 3, solid_capstyle="butt")
        if event:
            ax.plot(t, y, marker="X", ms=15, color=FAIL, mec="white", mew=1)
        else:
            ax.plot(t, y, marker="o", ms=12, mfc="white", mec="#8C93A3", mew=2.2)
        ax.text(-0.25, y, name, ha="right", va="center", fontsize=16, fontweight="bold",
                color=NAVY if hot else INK)
        ax.text(5.9, y, f"risk {risk}", ha="left", va="center", fontsize=14, color=INK,
                fontweight="bold" if hot else "normal")
        if right:
            mark = right.get(name, "")
            ax.text(7.55, y, mark, ha="center", va="center", fontsize=17, fontweight="bold",
                    color=TEAL if mark == OK else FAIL)
    ax.set_xlim(-0.6, 8.0 if right else 7.0)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_yticks([])
    ax.set_xlabel("years from diagnosis")
    clean(ax)
    ax.spines["bottom"].set_bounds(0, 5)


def legend_marks(fig, y):
    fig.text(0.06, y, "✖", color=FAIL, fontsize=14, va="center")
    fig.text(0.10, y, "progressed", fontsize=13.5, va="center")
    fig.text(0.33, y, "○", color="#8C93A3", fontsize=15, va="center", fontweight="bold")
    fig.text(0.37, y, "left the study, no progression yet", fontsize=13.5, va="center")


def fig_cindex():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.07, 0.42, 0.9, 0.46])
    timeline(ax, TOY)
    legend_marks(fig, 0.94)
    pairs = [("A–B", OK), ("A–C", OK), ("A–D", OK), ("B–D", NO)]
    for k, (p, m) in enumerate(pairs):
        x = 0.04 + 0.16 * k
        fig.text(x, 0.17, f"{p} {m}", fontsize=15, fontweight="bold", color=TEAL if m == OK else FAIL,
                 bbox=dict(boxstyle="round,pad=0.3", fc=PANEL, ec=TEAL if m == OK else FAIL, lw=1.4))
    fig.text(0.70, 0.17, "B–C, C–D:\nskipped", fontsize=13, color=GREY, va="bottom")
    fig.text(0.04, 0.03, "C-index = 3 right out of 4 pairs = 0.75", fontsize=15, fontweight="bold", color=NAVY)
    save(fig, "bk_cindex")


# ── Shapley values: Study 2 result ──────────────────────────────────────────────────────────────────────────────
def fig_shapley():
    order = ["Tumour", "Stroma", "Immune", "Normal epith.", "Fat"]
    fig, axes = plt.subplots(1, 2, figsize=(W, H), sharey=True)
    for ax, j, col, head, fmt, lim in [(axes[0], 1, USE, "What the model uses\n(% of the risk score)", "{:.0f}%", 52),
                                       (axes[1], 2, OUTC, "Link with outcome\n(C-index points)", "+{:.1f}", 7.2)]:
        vals = [S2[n][j] for n in order]
        ax.barh(range(5)[::-1], vals, color=col, height=0.66)
        for k, v in enumerate(vals):
            ax.text(v + lim * 0.02, 4 - k, fmt.format(v), va="center", fontsize=14)
        ax.set_xlim(0, lim)
        ax.set_xticks([])
        ax.set_title(head, fontsize=14, color=col, fontweight="bold", loc="left")
        clean(ax, keep=("left",))
    axes[0].set_yticks(range(5)[::-1], order)
    fig.subplots_adjust(left=0.25, right=0.97, top=0.8, bottom=0.04, wspace=0.12)
    save(fig, "bk_shapley")


# ── Spearman rho and the exact permutation test: Study 2 ────────────────────────────────────────────────────────
def fig_spearman():
    by_w = sorted(S2, key=lambda n: -S2[n][0])
    by_use = sorted(S2, key=lambda n: -S2[n][1])
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.0, 0.05, 0.58, 0.88])
    slope(ax, by_w, by_use, "By weight", "By model use", I_COL)
    ax.text(0.5, -0.1, f"ρ = {spearman(by_w, by_use):.2f}", ha="center", fontsize=16, fontweight="bold",
            color=I_COL)
    rhos = [round(spearman(by_w, list(p)), 2) for p in itertools.permutations(by_w)]
    vals, counts = np.unique(rhos, return_counts=True)
    ax2 = fig.add_axes([0.62, 0.26, 0.36, 0.5])
    ax2.bar(vals, counts, width=0.085, color=[I_COL if v >= 0.9 else LIGHT for v in vals])
    ax2.set_xticks([-1, 0, 1])
    ax2.set_yticks([])
    ax2.set_xlabel("ρ of each ordering")
    clean(ax2)
    ax2.set_ylim(0, counts.max() * 1.6)
    fig.text(0.62, 0.9, "All 120 orderings", fontsize=14, fontweight="bold", color=GREY)
    n_hi = sum(r >= 0.9 for r in rhos)
    ax2.annotate(f"{n_hi} of 120 reach\nρ ≥ 0.90", xy=(0.9, counts[-2] + 0.3), xytext=(-0.05, counts.max() * 1.25), fontsize=13.5, color=I_COL,
                 fontweight="bold", ha="center", arrowprops=dict(arrowstyle="-|>", color=I_COL, lw=1.5))
    fig.text(0.62, 0.03, f"p = {n_hi}/120 = {n_hi / 120:.3f}", fontsize=15, fontweight="bold", color=NAVY)
    save(fig, "bk_spearman")


# ── the patient bootstrap: model use vs outcome ─────────────────────────────────────────────────────────────────
def fig_bootstrap():
    by_use = sorted(S2, key=lambda n: -S2[n][1])
    by_out = sorted(S2, key=lambda n: -S2[n][2])
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.0, 0.05, 0.55, 0.88])
    slope(ax, by_use, by_out, "By model use", "By outcome", I_COL)
    ax.text(0.5, -0.1, f"ρ = {spearman(by_use, by_out):.2f}", ha="center", fontsize=16, fontweight="bold",
            color=I_COL)
    # rho and 95% interval over 1,000 patient resamples: Study 2 reference_study2.json; Study 1
    # results/patient_bootstrap_shapley_{blca,brca}.json (local_share_vs_shapley)
    ref = json.load(open(RES / "reference_study2.json"))["check_i"]["prognostic"]
    rows = [("17 types", ref["rho"], ref["ci95"])]
    for c, name in [("blca", "Bladder"), ("brca", "Breast")]:
        d = json.load(open(ROOT / "results" / f"patient_bootstrap_shapley_{c}.json"))
        rows.append((name, d["point"]["local_share_vs_shapley"], d["bootstrap"]["local_share_vs_shapley"]["ci95"]))
    ax2 = fig.add_axes([0.66, 0.2, 0.32, 0.6])
    for k, (name, r, ci) in enumerate(rows):
        y = 2 - k
        col = TEAL if ci[0] > 0 else FAIL
        ax2.plot(ci, [y, y], color=col, lw=4, solid_capstyle="round")
        ax2.plot(r, y, "o", ms=11, color=col, mec="white", mew=1.5)
        ax2.text(-1.12, y, name, ha="right", va="center", fontsize=14)
    ax2.axvline(0, color=GREY, lw=1, ls=(0, (3, 2)))
    ax2.set_xlim(-1, 1)
    ax2.set_ylim(-0.6, 2.6)
    ax2.set_xticks([-1, 0, 1])
    ax2.set_yticks([])
    ax2.set_xlabel("ρ and 95% interval")
    clean(ax2)
    ax2.set_title("Passes if the interval\nis above 0", fontsize=13.5, color=GREY, loc="left", x=-0.45)
    save(fig, "bk_bootstrap")
    return rows


# ── stress tests: planted signal and events curve ───────────────────────────────────────────────────────────────
def fig_stress():
    fig = plt.figure(figsize=(W, H))
    # planted signal, weights (%): appendix Table tab:planted17
    planted = [("Stroma", 38.1), ("Normal epith.", 15.6), ("Immune", 15.5), ("Fat", 15.5), ("Tumour", 15.2)]
    ax = fig.add_axes([0.2, 0.12, 0.27, 0.66])
    ax.barh(range(5)[::-1], [v for _, v in planted], color=[I_COL] + [LIGHT] * 4, height=0.66)
    for k, (_, v) in enumerate(planted):
        ax.text(v + 1, 4 - k, f"{v:.1f}%", va="center", fontsize=13.5)
    ax.set_yticks(range(5)[::-1], [n for n, _ in planted], fontsize=14)
    ax.set_xticks([])
    ax.set_xlim(0, 52)
    clean(ax, keep=("left",))
    fig.text(0.01, 0.9, "Signal planted in stroma:\nweights after training", fontsize=14, fontweight="bold",
             color=I_COL, va="center")
    # events curve: results/pancan/curve_summary.csv, rows "I faithful" and "I prognostic"
    rows = [ln.strip().split(",") for ln in open(RES / "curve_summary.csv")][1:]
    ev = [150, 300, 600, 1200]
    q1 = [int(r[2]) for r in rows if r[1] == "I faithful"]
    q2 = [int(r[2]) for r in rows if r[1] == "I prognostic"]
    ax2 = fig.add_axes([0.62, 0.2, 0.36, 0.58])
    ax2.axvspan(139, 163, color=FAIL, alpha=0.15, lw=0)
    ax2.text(151, 3.3, "Study 1", ha="center", fontsize=12.5, color=FAIL)
    ax2.axhline(2, color=GREY, lw=1, ls=(0, (3, 2)))
    ax2.text(1250, 2.12, "pass", fontsize=12.5, color=GREY, ha="right", va="bottom")
    ax2.plot(ev, q1, "-o", color=I_COL, lw=7, ms=14, alpha=0.55, label="weights vs use")
    ax2.plot(ev, q2, "-s", color=NAVY, lw=2.2, ms=7, label="use vs outcome")
    ax2.set_xscale("log")
    ax2.set_xticks(ev, ["150", "300", "600", "1,200"])
    ax2.minorticks_off()
    ax2.set_yticks([0, 1, 2, 3])
    ax2.set_ylim(-0.2, 3.6)
    ax2.set_xlabel("events used to train")
    ax2.set_ylabel("repeats passing (of 3)")
    clean(ax2, keep=("bottom", "left"))
    ax2.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.42), frameon=False, fontsize=12.5, ncol=1,
               handlelength=1.5)
    save(fig, "bk_stress")
    return q1, q2


# ── Cox models and Benjamini-Hochberg: the 10 HoVer-Net features of Study 2 ─────────────────────────────────────
NICE = {"cancer_nuclear_area_mean": "Tumour nucleus size", "cancer_nuclear_area_cv": "Variation in nucleus size",
        "immune_density_stroma": "Immune cells in stroma", "immune_to_cancer_median_distance":
        "Immune–tumour distance", "immune_density_tumour": "Immune cells in tumour",
        "immune_exclusion": "Immune exclusion", "connective_density_stroma": "Connective cells in stroma",
        "cancer_density_tumour": "Tumour cell density", "dead_per_1000_cancer": "Dead cells per tumour cell",
        "immune_near_cancer_share": "Immune cells near tumour"}


def fig_bh():
    d = json.load(open(RES / "check_e_cell_prognostic_hovernet_all.json"))
    feats = sorted(d["features"], key=lambda f: f["p"])
    m, alpha = len(feats), d["alpha"]
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.5, 0.14, 0.47, 0.7])
    last = max(k for k, f in enumerate(feats, 1) if f["p"] <= k / m * alpha)
    for k, f in enumerate(feats, 1):
        y = m - k
        bar = k / m * alpha
        ax.plot([bar, bar], [y - 0.35, y + 0.35], color=E_COL, lw=2.2)
        ok = k <= last
        ax.plot(f["p"], y, "o", ms=10, color=E_COL if ok else LIGHT, mec="white", mew=1)
        ax.text(1.5e-6, y, f"{NICE[f['feature']]}  HR {f['hr']:.2f}", ha="right", va="center", fontsize=13,
                color=INK if ok else GREY, fontweight="bold" if f["feature"] == "immune_density_tumour" else "normal")
    ax.set_xscale("log")
    ax.set_xlim(3e-6, 1.5)
    ax.set_xticks([1e-5, 1e-3, 1e-1], ["0.00001", "0.001", "0.1"])
    ax.minorticks_off()
    ax.set_yticks([])
    ax.set_ylim(-0.7, m - 0.3)
    ax.set_xlabel("p-value of each feature (Cox model)")
    clean(ax)
    fig.text(0.02, 0.95, f"Bar: each feature's limit, (its rank / {m}) × {alpha}", fontsize=13.5, color=E_COL,
             va="center")
    fig.text(0.02, 0.885, f"Dot left of its bar: linked to outcome ({last} of {m})", fontsize=13.5, color=E_COL,
             va="center", fontweight="bold")
    save(fig, "bk_bh")
    return last, m


# ── feature families and the positive control ───────────────────────────────────────────────────────────────────
def fig_families():
    ref = json.load(open(RES / "reference_study2.json"))["check_e"]["linked"]
    fams = [("Tissue arrangement", ref["tissue_excluding_explored"], True),
            ("HoVer-Net cells", ref["hovernet"], True), ("HistoPLUS cells", ref["histoplus"], False),
            ("HistoAtlas", ref["histoatlas"], False)]
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.33, 0.52, 0.64, 0.36])
    for k, (name, f, primary) in enumerate(fams):
        y = 3 - k
        ax.barh(y, f["n_tested"], color=PANEL, edgecolor=E_COL if primary else LIGHT, height=0.7, lw=1.4)
        ax.barh(y, f["n_linked"], color=E_COL if primary else "#B39BC8", height=0.7)
        ax.text(f["n_tested"] + 0.6, y, f"{f['n_linked']} of {f['n_tested']}", va="center", fontsize=13.5)
        ax.text(-1, y, name + ("" if primary else " *"), ha="right", va="center", fontsize=13.5)
    ax.set_xlim(0, 44)
    ax.set_ylim(-0.5, 3.5)
    ax.axis("off")
    fig.text(0.01, 0.94, "Features linked to outcome (q < 0.025)", fontsize=14, fontweight="bold", color=E_COL)
    fig.text(0.01, 0.46, "* further family, reported, not graded", fontsize=12, color=GREY)
    ax2 = fig.add_axes([0.33, 0.13, 0.55, 0.22])
    ctrl = [("HoVer-Net", ref["hovernet"]["control_hr"]), ("HistoPLUS", ref["histoplus"]["control_hr"]),
            ("HistoAtlas", ref["histoatlas"]["control_hr"])]
    for k, (name, hr) in enumerate(ctrl):
        y = 2 - k
        ax2.plot([hr, 1], [y, y], color=LIGHT, lw=2)
        ax2.plot(hr, y, "o", ms=11, color=TEAL, mec="white", mew=1.2)
        ax2.text(hr - 0.012, y, f"{hr:.2f}", ha="right", va="center", fontsize=13)
        ax2.text(0.795, y, name, ha="right", va="center", fontsize=13.5)
    ax2.axvline(1, color=GREY, lw=1.2, ls=(0, (3, 2)))
    ax2.text(1.005, 2.0, "HR 1:\nno link", fontsize=12, color=GREY, va="center")
    ax2.set_xlim(0.8, 1.06)
    ax2.set_ylim(-0.6, 2.6)
    ax2.axis("off")
    fig.text(0.01, 0.38, "Positive control: immune cells in tumour", fontsize=14, fontweight="bold", color=TEAL)
    fig.text(0.33, 0.03, "◀ later progression (protective)", fontsize=12.5, color=TEAL)
    save(fig, "bk_families")
    return fams, ctrl


# ── does a family explain the risk score? held-out R2 ───────────────────────────────────────────────────────────
def fig_explains():
    s1 = json.load(open(RES / "check_e_study1_explains.json"))["runs"]
    s2 = json.load(open(RES / "reference_study2.json"))["check_e"]["explains"]
    sets = [("hovernet+tissue", "HoVer-Net\n+ tissue"), ("histoplus+tissue", "HistoPLUS\n+ tissue"),
            ("histoatlas", "HistoAtlas")]
    cohorts = [("Bladder", "#9AA0AC"), ("Breast", "#5D6475"), ("17 types", E_COL)]
    vals, nulls = {}, {}
    for key, _ in sets:
        for c, name in [("blca", "Bladder"), ("brca", "Breast")]:
            r = next(x for x in s1 if x["cancer"] == c and x["model"] == "ours" and x["features"] == key)
            vals[name, key], nulls[name, key] = r["test_r2"], r["null_r2_p95"]
        vals["17 types", key], nulls["17 types", key] = s2[key]["test_r2"], s2[key]["null_r2_p95"]
    fig, ax = plt.subplots(figsize=(W, H))
    for i, (key, label) in enumerate(sets):
        for j, (name, col) in enumerate(cohorts):
            x = i + (j - 1) * 0.27
            ax.bar(x, vals[name, key], width=0.25, color=col, label=name if i == 0 else None)
            ax.text(x, vals[name, key] + 0.008, f"{vals[name, key]:.2f}", ha="center", fontsize=12.5)
            ax.plot([x - 0.11, x + 0.11], [nulls[name, key]] * 2, color=FAIL, lw=2.5)
    ax.axhline(0, color="#9AA0AC", lw=0.8)
    ax.set_xticks(range(3), [s[1] for s in sets], fontsize=14, color=INK)
    ax.tick_params(axis="x", length=0)
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.set_ylim(-0.06, 0.4)
    ax.set_ylabel("held-out R²")
    clean(ax, keep=("left",))
    ax.plot([], [], color=FAIL, lw=2.5, label="shuffled scores")
    ax.legend(loc="upper left", ncol=4, frameon=False, fontsize=12.5, bbox_to_anchor=(-0.02, 1.13),
              handlelength=1.2, columnspacing=1.0)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.88, bottom=0.17)
    save(fig, "bk_explains")
    return vals, nulls


# ── patient error: one patient and their pairs (toy) ────────────────────────────────────────────────────────────
ERR = [("P", 2, True, 0.7), ("A", 1, True, 0.9), ("B", 1.5, True, 0.5), ("C", 4, True, 0.3),
       ("D", 5, False, 0.8), ("E", 3, False, 0.2)]


def fig_error(cutoffs):
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.07, 0.43, 0.9, 0.46])
    timeline(ax, ERR, highlight="P", right={"A": OK, "B": NO, "C": OK, "D": NO, "E": OK})
    ax.text(7.55, 5.75, "pair\nwith P", ha="center", va="center", fontsize=12.5, color=GREY)
    legend_marks(fig, 0.95)
    nl = fig.add_axes([0.07, 0.03, 0.86, 0.12])
    nl.plot([0, 1], [0, 0], color=INK, lw=1.2)
    for v, name in cutoffs:
        nl.plot([v, v], [-0.25, 0.25], color=R_COL, lw=2)
        nl.text(v, 0.4, name, ha="center", va="bottom", fontsize=12, color=R_COL)
    nl.plot(0.4, 0, "o", ms=13, color=NAVY, mec="white", mew=1.5)
    nl.text(0.4, -0.45, "P: 0.40", ha="center", va="top", fontsize=13, color=NAVY, fontweight="bold")
    for v in (0, 1):
        nl.text(v, -0.45, str(v), ha="center", va="top", fontsize=12.5, color=GREY)
    nl.set_xlim(-0.02, 1.02)
    nl.set_ylim(-1, 1)
    nl.axis("off")
    fig.text(0.07, 0.205, "Cut-offs for “high error” in Study 2 (percentiles of error):", fontsize=13,
             color=GREY)
    save(fig, "bk_error")


# ── MED3pa: one profile it found (Study 2, clinical predictors, 70th-percentile cut-off) ────────────────────────
def fig_med3pa(s):
    g = next(x for x in s["differ"] if x["rule"] == "type_KIRC > 0.5 [0.5, 0.5]")
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    rbox(ax, 0.27, 0.74, 0.46, 0.2, PANEL, edge=NAVY)
    ax.text(0.5, 0.84, f"All {s['n_eval']:,} evaluation patients\nC-index {s['eval_c']:.3f}", ha="center",
            va="center", fontsize=14.5, linespacing=1.3)
    rbox(ax, 0.22, 0.44, 0.56, 0.16, "white", edge=R_COL, lw=2.2)
    ax.text(0.5, 0.52, "Cancer type = kidney clear-cell?", ha="center", va="center", fontsize=15,
            fontweight="bold", color=R_COL)
    arrow(ax, (0.5, 0.735), (0.5, 0.605))
    arrow(ax, (0.36, 0.435), (0.24, 0.33), color=R_COL)
    arrow(ax, (0.64, 0.435), (0.76, 0.33), color=GREY)
    ax.text(0.27, 0.39, "yes", fontsize=13.5, color=R_COL, ha="right")
    ax.text(0.73, 0.39, "no", fontsize=13.5, color=GREY, ha="left")
    rbox(ax, 0.02, 0.02, 0.47, 0.31, R_COL)
    ax.text(0.255, 0.175, f"▲ Profile: {g['n']} patients\nC-index {g['c']:.3f} ({g['ci'][0]:.2f} to "
            f"{g['ci'][1]:.2f})\nfound in {g['share']:.0%} of 200 runs", ha="center", va="center", fontsize=13.5,
            color="white", fontweight="bold", linespacing=1.35)
    rbox(ax, 0.56, 0.02, 0.42, 0.31, PANEL, edge=LIGHT)
    ax.text(0.77, 0.175, "the other\npatients", ha="center", va="center", fontsize=14, color=GREY)
    save(fig, "bk_med3pa")
    return g


# ── group C-index with its interval: one group better, one worse ────────────────────────────────────────────────
def fig_groupc(clin7, tis8):
    kid = next(x for x in clin7["differ"] if x["rule"] == "type_KIRC > 0.5 [0.5, 0.5]")
    stro = next(x for x in tis8["differ"] if x["rule"].startswith("stroma_to_tumour"))
    rows = [("Kidney clear-cell", "clinical, 70th pct", kid, clin7["eval_c"], R_COL),
            ("Stroma rarely next\nto tumour", "tissue, 80th pct", stro, tis8["eval_c"], FAIL)]
    fig, ax = plt.subplots(figsize=(W, H))
    for k, (name, setting, g, allc, col) in enumerate(rows):
        y = 1 - k
        ax.plot([allc, allc], [y - 0.3, y + 0.3], color=GREY, lw=2.5)
        ax.text(allc, y + 0.36, f"all {allc:.3f}", ha="center", fontsize=12.5, color=GREY)
        ax.plot(g["ci"], [y, y], color=col, lw=5, solid_capstyle="round")
        ax.plot(g["c"], y, "o", ms=13, color=col, mec="white", mew=1.5)
        ax.text(g["c"], y - 0.3, f"{g['c']:.3f} ({g['ci'][0]:.2f} to {g['ci'][1]:.2f})", ha="center", va="top",
                fontsize=13, color=col, fontweight="bold")
        ax.text(0.405, y + 0.08, name, ha="right", va="center", fontsize=14, fontweight="bold")
        ax.text(0.405, y - 0.25, setting, ha="right", va="center", fontsize=12, color=GREY)
    ax.set_xlim(0.42, 0.86)
    ax.set_ylim(-0.8, 1.7)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8])
    ax.set_yticks([])
    ax.set_xlabel("C-index inside the group, 95% interval")
    clean(ax)
    fig.subplots_adjust(left=0.36, right=0.97, top=0.97, bottom=0.17)
    save(fig, "bk_groupc")
    return kid, stro


# ── the no-skill reference: real AUROC against shuffled risk scores, 12 settings ────────────────────────────────
def fig_noskill():
    ref = json.load(open(RES / "reference_study2.json"))["check_r"]
    fig, ax = plt.subplots(figsize=(W, H))
    y, ticks, n_beat = 0, [], 0
    for key, name in [("clinical", "Clinical"), ("tissue", "Tissue"), ("histoatlas", "HistoAtlas")]:
        for s in ref[key]["settings"]:
            beat = s["auroc"] > s["null_auroc_p95"]
            n_beat += beat
            ax.plot([0.5, s["null_auroc_p95"]], [y, y], color=LIGHT, lw=6, solid_capstyle="butt")
            ax.plot(s["auroc"], y, "o", ms=10, color=R_COL if beat else FAIL, mec="white", mew=1.2)
            ticks.append((y, f"{name}, {int(s['cutoff'] * 100)}th"))
            y -= 1
        y -= 0.6
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=12.5)
    ax.set_xlim(0.5, 0.66)
    ax.set_xticks([0.5, 0.55, 0.6, 0.65])
    ax.set_xlabel("AUROC of the error classifier")
    clean(ax)
    ax.plot([], [], color=LIGHT, lw=6, label="no skill (95th pct of 20 shuffles)")
    ax.plot([], [], "o", color=R_COL, ms=10, label="our model")
    ax.legend(loc="lower left", frameon=False, fontsize=12.5, bbox_to_anchor=(-0.45, 1.0), ncol=2,
              handlelength=1.3, columnspacing=1.2)
    fig.subplots_adjust(left=0.3, right=0.98, top=0.88, bottom=0.15)
    save(fig, "bk_noskill")
    return n_beat


# ── how a row is graded: the two questions of check R in Study 2 ────────────────────────────────────────────────
def fig_grade():
    ref = json.load(open(RES / "reference_study2.json"))["check_r"]
    fig, axes = plt.subplots(1, 2, figsize=(W, H))
    out = {}
    for ax, field, head in [(axes[0], "predictable", "Errors predictable"), (axes[1], "differs", "Groups differ")]:
        n = 0
        for i, key in enumerate(["clinical", "tissue", "histoatlas"]):
            for j, s in enumerate(ref[key]["settings"]):
                ok = s[field]
                n += ok
                ax.add_patch(plt.Rectangle((j, 2 - i), 0.92, 0.88, color=TEAL if ok else "#F2D7D5"))
                ax.text(j + 0.46, 2 - i + 0.44, OK if ok else NO, ha="center", va="center", fontsize=16,
                        color="white" if ok else FAIL, fontweight="bold")
        grade = "Pass" if n == 12 else ("Partly" if n else "Fail")
        out[field] = (n, grade)
        ax.set_xlim(-0.05, 4)
        ax.set_ylim(-1.3, 3.9)
        ax.axis("off")
        ax.text(0, 3.45, head, fontsize=14.5, fontweight="bold", color=R_COL)
        for j, c in enumerate(["50", "70", "80", "90"]):
            ax.text(j + 0.46, 3.0, c + "th", ha="center", fontsize=12, color=GREY)
        ax.text(2, -0.55, f"{n} of 12 → {grade}", ha="center", fontsize=15.5, fontweight="bold",
                color=TEAL if grade == "Pass" else I_COL)
    for i, name in enumerate(["Clinical", "Tissue", "HistoAtlas"]):
        axes[0].text(-0.12, 2 - i + 0.44, name, ha="right", va="center", fontsize=13, color=INK)
    fig.subplots_adjust(left=0.19, right=0.99, top=0.98, bottom=0.02, wspace=0.12)
    save(fig, "bk_grade")
    return out



# ── how each study assigns tissue types: one slide and its tissue map per study ─────────────────────────────────
def tissue_panel(name, he, tmap, legend, ncol):
    fig = plt.figure(figsize=(5.7, 2.9))
    for k, (img, head) in enumerate([(he, "H&E slide"), (tmap, "tissue map")]):
        ax = fig.add_axes([0.01 + 0.5 * k, 0.3, 0.48, 0.6])
        ax.imshow(img)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(LIGHT)
        ax.set_title(head, fontsize=13, color=GREY, pad=4)
    for k, (label, col) in enumerate(legend):
        x, y = 0.02 + (k % ncol) * (0.98 / ncol), 0.17 - (k // ncol) * 0.12
        fig.patches.append(FancyBboxPatch((x, y - 0.03), 0.028, 0.06, boxstyle="square,pad=0", fc=col, ec="none",
                                          transform=fig.transFigure, figure=fig))
        fig.text(x + 0.04, y, label, fontsize=12.5, va="center")
    save(fig, name)


def fig_tissue():
    d = HERE / "case_study" / "TCGA-2F-A9KT"                  # a bladder cancer patient of Study 1
    col = json.load(open(d / "images.json"))["colours"]
    s1 = [("Tumour", col["tumor"]), ("Necrosis", col["necrosis"]), ("Immune", col["immune"]),
          ("Lamina propria", col["lamina"]), ("Urothelium", col["urothelium"]), ("Muscularis", col["muscularis"]),
          ("Fat", col["adipose"]), ("Vessels", col["vessels"])]
    tissue_panel("tissue_s1", Image.open(d / "thumbnail.png").convert("RGB"),
                 Image.open(d / "tissue_map.png").convert("RGB"), s1, ncol=4)
    src = Image.open(HERE / "fig_case_study2.png").convert("RGB")   # the kidney cancer patient of Study 2
    s2 = [("Tumour", "#B03A2E"), ("Normal epith.", "#2E86C1"), ("Stroma", "#F1B5C6"), ("Immune", "#6C3483"),
          ("Fat", "#F7DC6F"), ("Other (unused)", "#E5E7EB")]
    tissue_panel("tissue_s2", src.crop((15, 125, 260, 282)), src.crop((272, 125, 518, 282)), s2, ncol=3)


if __name__ == "__main__":
    nums = json.load(open(RES / "appendix_study2_numbers.json"))["R"]["ours/full_rw1e-2"]
    clin = {round(q["q"], 1): q for q in nums["clinical"]["q"]}
    tis = {round(q["q"], 1): q for q in nums["tissue"]["q"]}
    fig_model()
    fig_tissue()
    fig_cindex()
    fig_shapley()
    fig_spearman()
    print("bootstrap", fig_bootstrap())
    print("stress", fig_stress())
    print("bh", fig_bh())
    print("families", fig_families())
    print("explains", fig_explains())
    fig_error([(clin[q]["thr"], f"{int(q * 100)}th") for q in (0.5, 0.7, 0.8, 0.9)])
    print("cutoffs", [(q, clin[q]["thr"]) for q in clin])
    print("med3pa", fig_med3pa(clin[0.7]))
    print("groupc", fig_groupc(clin[0.7], tis[0.8]))
    print("noskill beats", fig_noskill())
    print("grade", fig_grade())
