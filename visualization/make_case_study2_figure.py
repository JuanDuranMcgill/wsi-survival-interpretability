"""One patient through the audit, Study 2: a kidney clear-cell carcinoma patient (TCGA-CZ-5461) from the 17-type
model. Same four columns as the Study 1 case figure: the patient, check I, check E, check R.

Values (read on the Beast on 2026-12-10 and copied here):
  risk percentile within kidney clear-cell, error and per-tissue attribution: averaged over the 14 rounds in which
    he was held out, from runs_audit/stroma/ours/full_rw1e-2/shapley/round_*_local.npz (6,705 patients);
  cohort attribution shares: region_shapley.json (local_attribution_share);
  biomarker percentiles within kidney clear-cell (511 patients): cells_hovernet/KIRC/*.npz and
    check_r_features/tissue.csv; hazard ratios and q: results/pancan/check_e_cell_prognostic_hovernet_all.json and
    check_e_tissue.json (primary);
  flagged groups: check_r_clinical.json of the same run (groups whose rule includes him; age rules checked with his
    age 52 against the cohort mean 61.1 and SD 13.2).
Inputs: argv[1] = folder with his labels.npz and hovernet.npz (kept outside git); argv[2] = folder with
  thumb_0_0.png, thumb_1_0.png (level 10) and hires_16_47_32.png (level 16) from the GDC tile service for file
  b4d14612-beac-4424-874a-425f5ab158b4 (kept outside git).
Run: python make_case_study2_figure.py <folder> <gdc tile folder>  ->  paper_figures/fig_case_study2.{pdf,png}
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

SRC = Path(sys.argv[1])
OUT = Path(__file__).parent.parent / "paper_figures"
NAVY, GOLD, PURP, TEAL, GREY, INK, LG = "#1F2A5C", "#B9770E", "#6C3483", "#117A65", "#6B7280", "#222222", "#D5D8DC"
GREEN, RED = "#2E8B57", "#C0392B"
plt.rcParams.update({"font.family": "Calibri", "font.size": 7.6, "axes.edgecolor": GREY, "axes.linewidth": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 0, "pdf.fonttype": 42})

fig = plt.figure(figsize=(7.0, 4.45))
FW, FH = fig.get_size_inches()


def ax_at(x, y, w, h):  # inches from the top-left corner
    return fig.add_axes([x / FW, 1 - (y + h) / FH, w / FW, h / FH])


def txt(x, y, s, **k):
    fig.text(x / FW, 1 - y / FH, s, **{"va": "top", "ha": "left", "fontsize": 7.6, "color": INK, **k})


def header(x, letter, col, title):
    fig.patches.append(FancyBboxPatch((x / FW, 1 - 0.30 / FH), 0.24 / FW, 0.22 / FH, boxstyle="round,pad=0,rounding_size=0.01",
                                      transform=fig.transFigure, color=col))
    txt(x + 0.12, 0.10, letter, ha="center", color="white", fontweight="bold", fontsize=9)
    txt(x + 0.32, 0.09, title, color=NAVY, fontweight="bold", fontsize=10)


def verdict_box(x, w, col, lines):
    y0 = 3.08
    fig.patches.append(FancyBboxPatch((x / FW, 1 - (y0 + 0.78) / FH), w / FW, 0.78 / FH,
                                      boxstyle="round,pad=0,rounding_size=0.02", transform=fig.transFigure,
                                      fc="white", ec=col, lw=1.0))
    txt(x + 0.08, y0 + 0.06, "WHAT THE AUDIT SAYS", color=col, fontweight="bold", fontsize=7.2)
    for i, (mark, s) in enumerate(lines):
        txt(x + 0.08, y0 + 0.24 + i * 0.27, mark, color=GREEN if mark == "✓" else RED, fontsize=8.5,
            fontweight="bold", fontfamily="DejaVu Sans")
        txt(x + 0.24, y0 + 0.25 + i * 0.27, s, fontsize=7.2, linespacing=1.0)


# ---------------------------------------------------------------- P: the patient
header(0.06, "P", NAVY, "The patient")
L = np.load(SRC / "labels.npz")
coords, lab = L["coords"], L["label"]
d = np.diff(np.unique(coords[:, 0]))
step = int(d[d > 0].min())
g = coords // step
grid = np.full(g.max(0)[::-1] + 1, -1, dtype=int)
grid[g[:, 1], g[:, 0]] = lab
COL = {0: "#B03A2E", 1: "#2E86C1", 2: "#F1B5C6", 3: "#6C3483", 5: "#F7DC6F", 8: "#E5E7EB"}
rgba = np.ones(grid.shape + (4,))
for k, c in COL.items():
    rgba[grid == k] = matplotlib.colors.to_rgba(c)
rows, cols = np.where(grid >= 0)
img = rgba[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
# slide thumbnail (GDC tile service, level 10) and the tissue map, side by side
from PIL import Image  # noqa: E402
GDC = Path(sys.argv[2])
t0 = np.asarray(Image.open(GDC / "thumb_0_0.png").convert("RGB"))
t1 = np.asarray(Image.open(GDC / "thumb_1_0.png").convert("RGB"))
thumb = np.concatenate([t0[:, :-1], t1], axis=1)          # drop the 1-pixel tile overlap
a = ax_at(0.06, 0.42, 0.80, 0.52)
a.imshow(thumb); a.axis("off")
a = ax_at(0.92, 0.42, 0.80, 0.52)
a.imshow(img, interpolation="nearest"); a.axis("off")
H = np.load(SRC / "hovernet.npz", allow_pickle=True)
RX, RY, RS = 48128, 32768, 1024                           # the region of the level-16 tile, in level-0 pixels
a.add_patch(plt.Rectangle((RX / step - cols.min(), RY / step - rows.min()), RS / step, RS / step, fill=False,
                          ec="black", lw=1.0))
txt(0.06, 0.95, "H&E slide", fontsize=6.8, color=GREY)
txt(0.92, 0.95, "tissue map", fontsize=6.8, color=GREY)
# the boxed region: H&E and the nuclei HoVer-Net found there
tile = np.asarray(Image.open(GDC / "hires_16_47_32.png").convert("RGB"))[:512, :512]
a = ax_at(0.14, 1.10, 0.62, 0.62)
a.imshow(tile); a.set_xticks([]); a.set_yticks([])
for s_ in a.spines.values():
    s_.set_color("black"); s_.set_linewidth(1.0)
a = ax_at(0.92, 1.10, 0.62, 0.62)
c, t = H["centroid"], H["cell_type"]
m = (c[:, 0] >= RX) & (c[:, 0] < RX + RS) & (c[:, 1] >= RY) & (c[:, 1] < RY + RS)
for kind, colr in [("connective", "#1F618D"), ("inflammatory", "#6C3483"), ("neoplastic", "#B03A2E")]:
    k = m & (t == kind)
    a.scatter(c[k, 0] - RX, c[k, 1] - RY, s=2.5, color=colr, linewidths=0)
a.set_xlim(0, RS); a.set_ylim(RS, 0); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
for s_ in a.spines.values():
    s_.set_color("black"); s_.set_linewidth(1.0)
txt(0.14, 1.74, "boxed region, H&E", fontsize=6.5, color=GREY)
txt(0.92, 1.74, "its nuclei, HoVer-Net", fontsize=6.5, color=GREY)
for i, (k, n) in enumerate([(0, "tumour"), (2, "stroma"), (3, "immune"), (1, "normal epith.")]):
    txt(0.10 + (i % 2) * 0.80, 1.88 + (i // 2) * 0.13, "■", color=COL[k], fontsize=7, fontfamily="DejaVu Sans")
    txt(0.22 + (i % 2) * 0.80, 1.89 + (i // 2) * 0.13, n, fontsize=6.6)
facts = ["Kidney clear-cell carcinoma", "Stage IV, age 52; progressed at 48 days",
         "Model risk: 97th percentile", "Ranked correctly: wrong in 3%", "of his 492 comparisons"]
for i, s in enumerate(facts):
    txt(0.06, 2.18 + i * 0.15, s, fontweight="bold" if "Model risk" in s else "normal", fontsize=7.3)
verdict_box(0.06, 1.62, NAVY, [("✓", "Comparisons only within kidney\nclear-cell, from hospitals unseen")])

# ---------------------------------------------------------------- I: which tissue?
header(1.78 + 0.0 + 0.0 + 0.0 if False else 1.80, "I", GOLD, "Which tissue?")
txt(1.86, 0.40, "| = cohort average", color=GREY, fontsize=7.2)
tis = [("Tumour", 41.1, 40.2), ("Stroma", 36.9, 27.1), ("Immune", 11.2, 12.7), ("Normal epith.", 6.1, 10.8),
       ("Fat", 4.6, 9.3)]
a = ax_at(2.55, 0.62, 0.95, 1.30)
yy = np.arange(len(tis))[::-1]
for y, (n, v, cm) in zip(yy, tis):
    a.barh(y, v, color=GOLD if n in ("Tumour", "Stroma") else LG, height=0.62)
    a.plot([cm, cm], [y - 0.38, y + 0.38], color=INK, lw=1.4)
a.set_yticks(yy); a.set_yticklabels([x[0] for x in tis])
a.set_xlim(0, 45); a.set_xticks([0, 20, 40])
a.set_xlabel("share of his risk score (%)", labelpad=1)
for s_ in ("top", "right"):
    a.spines[s_].set_visible(False)
txt(1.86, 2.25, "Tumour and stroma carry most of his\nrisk score, as across all patients.", fontsize=7.4,
    linespacing=1.05)
verdict_box(1.80, 1.66, GOLD, [("✓", "Weights match what the\nmodel uses (ρ = +0.90)"),
                               ("✓", "What it uses matches\noutcome (ρ = +0.70)")])

# ---------------------------------------------------------------- E: which biomarkers?
header(3.58, "E", PURP, "Which biomarkers?")
txt(3.64, 0.40, "his percentile in kidney clear-cell", color=GREY, fontsize=7.2)
bio = [("Tumour nucleus size", 88, 1.11), ("Variation in nucleus size", 87, 1.12),
       ("Immune cells in tumour", 65, 0.90), ("Share of immune tissue", 97, 0.86)]
a = ax_at(4.55, 0.62, 0.62, 1.30)
yy = np.arange(len(bio))[::-1]
a.axvline(50, color=LG, lw=0.8)
for y, (n, p, hr) in zip(yy, bio):
    col = RED if hr > 1 else TEAL
    a.plot([50, p], [y, y], color=col, lw=1.3); a.scatter([p], [y], s=20, color=col, zorder=3, linewidths=0)
a.set_yticks(yy); a.set_yticklabels([b[0] for b in bio], fontsize=7.0)
a.set_xlim(0, 100); a.set_xticks([0, 50, 100])
a.set_xlabel("percentile", labelpad=1)
for s_ in ("top", "right"):
    a.spines[s_].set_visible(False)
txt(3.64, 2.26, "●", color=RED, fontsize=7, fontfamily="DejaVu Sans")
txt(3.76, 2.27, "higher goes with earlier progression", fontsize=7.0)
txt(3.64, 2.42, "●", color=TEAL, fontsize=7, fontfamily="DejaVu Sans")
txt(3.76, 2.43, "higher goes with later progression", fontsize=7.0)
txt(3.64, 2.62, "All four are linked to outcome across\nthe 17 types; two point each way for him.",
    fontsize=7.4, linespacing=1.05)
verdict_box(3.58, 1.66, PURP, [("✓", "Biomarkers linked to outcome\nafter correction"),
                               ("✓", "They explain about a quarter\nof the risk score")])

# ---------------------------------------------------------------- R: can it be trusted?
header(5.36, "R", TEAL, "Can it be trusted?")
txt(5.42, 0.40, "C-index in his flagged groups", color=GREY, fontsize=7.2)
grp = [("Kidney clear-cell (median)", 0.777, 0.710, 0.838), ("  stage II or higher", 0.736, 0.653, 0.813),
       ("  age 62 or younger", 0.749, 0.664, 0.824), ("Kidney clear-cell (70th)", 0.735, 0.662, 0.800),
       ("Kidney clear-cell (90th)", 0.783, 0.714, 0.846), ("  male", 0.799, 0.726, 0.870),
       ("  age 60 or younger", 0.784, 0.710, 0.857), ("  stage III or higher", 0.735, 0.645, 0.811)]
a = ax_at(6.38, 0.62, 0.55, 1.62)
yy = np.arange(len(grp))[::-1]
a.axvspan(0.634, 0.649, color=LG, alpha=0.8, lw=0)
for y, (n, cc, lo, hi) in zip(yy, grp):
    a.plot([lo, hi], [y, y], color=TEAL, lw=1.2); a.scatter([cc], [y], s=14, color=TEAL, zorder=3, linewidths=0)
a.set_yticks(yy); a.set_yticklabels([g_[0] for g_ in grp], fontsize=6.8)
a.set_xlim(0.6, 0.9); a.set_xticks([0.6, 0.7, 0.8]); a.set_xticklabels(["0.6", "0.7", "0.8"])
a.set_xlabel("C-index", labelpad=1)
for s_ in ("top", "right"):
    a.spines[s_].set_visible(False)
txt(5.42, 2.58, "Grey: all patients. In each group\nthe model ranks patients better.",
    fontsize=7.4, linespacing=1.05)
verdict_box(5.36, 1.60, TEAL, [("✓", "Errors predictable beyond\na model with no skill"),
                               ("✓", "His groups differ from all\npatients, for the better")])

# ---------------------------------------------------------------- what a report could show
fig.patches.append(FancyBboxPatch((0.06 / FW, 1 - 4.38 / FH), 6.88 / FW, 0.40 / FH,
                                  boxstyle="round,pad=0,rounding_size=0.03", transform=fig.transFigure, color=NAVY))
txt(0.16, 4.03, "After the audit, a report for him could give his risk score (97th percentile), the tissue types it rests on "
    "(tumour and stroma),\nbiomarkers linked to outcome across the 17 types, and a note that the model ranks patients in "
    "his groups better than overall.", color="white", fontsize=7.6, linespacing=1.1)

fig.savefig(OUT / "fig_case_study2.pdf")
fig.savefig(OUT / "fig_case_study2.png", dpi=300)
print("wrote fig_case_study2")
