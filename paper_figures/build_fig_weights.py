"""What the weights say, per tissue type, in bladder, breast and the 17 carcinoma types.

For each tissue type: its weight, its share of what the model's risk score uses (local Shapley attribution), and
its share of the link with outcome (Shapley value on the C-index, as a share of their sum). Markers differ in shape
as well as colour, so identity never rests on colour alone.

Sources:
  bladder, breast: Table tab:shapley of the manuscript (20 retrained models per cohort; now in Appendix B).
  17 types: runs_audit/stroma/ours/full_rw1e-2/shapley/region_shapley.json on the Beast (20 rounds, 6,705 patients).
Run: python build_fig_weights.py  ->  fig_weights.pdf, fig_weights.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import rcParams

HERE = Path(__file__).parent
NAVY, GOLD, TEAL, GREY, INK, EDGE = "#1F2A5C", "#B9770E", "#117A65", "#6B7280", "#222222", "#CDD4E2"
rcParams.update({"font.family": "Calibri", "font.size": 7.6, "axes.edgecolor": EDGE, "axes.linewidth": 0.6,
                 "xtick.color": GREY, "ytick.color": INK, "xtick.major.size": 2, "ytick.major.size": 0,
                 "pdf.fonttype": 42})

# name, weight (%), model use (%), Shapley on the C-index (C-index points)
BLADDER = [("Tumour", 12.98, 14.7, 2.99), ("Necrosis", 12.81, 13.5, 0.94),
           ("Inflammation", 12.62, 13.9, 1.55), ("Perivesical fat", 12.55, 12.8, 2.12),
           ("Normal urothelium", 12.33, 12.5, 1.38), ("Muscularis propria", 12.32, 10.6, 0.53),
           ("Lamina propria", 12.28, 11.8, 0.82), ("Blood vessels", 12.11, 10.2, -0.06)]
BREAST = [("Necrosis", 11.74, 12.6, 0.66), ("DCIS", 11.48, 18.2, 0.69), ("Immune (TILs)", 11.31, 10.4, 1.59),
          ("Normal glands", 11.11, 9.9, -0.12), ("Tumour", 11.00, 9.5, 1.15), ("Muscle", 10.93, 10.5, 2.20),
          ("Fat", 10.93, 9.7, 2.44), ("Fibrous stroma", 10.78, 9.4, 1.01), ("Blood vessels", 10.72, 9.8, 1.66)]
PANCAN = [("Tumour", 30.83, 40.23, 5.33), ("Stroma", 23.44, 27.05, 5.04), ("Normal epithelium", 16.74, 10.76, 0.43),
          ("Immune", 15.72, 12.65, 0.75), ("Fat", 13.28, 9.31, 0.96)]
PANELS = [("Bladder cancer", "163 events", BLADDER), ("Breast cancer", "139 events", BREAST),
          ("17 carcinoma types", "1,998 events", PANCAN)]


def panel(ax, title, sub, rows):
    total = sum(r[3] for r in rows)
    n = len(rows)
    for i, (name, w, use, shap) in enumerate(rows):
        y = n - 1 - i
        ax.axhline(y, color="#EEF0F4", lw=0.6, zorder=0)
        out = 100 * shap / total
        ax.scatter([out], [y], marker="s", s=22, color=TEAL, edgecolor="white", linewidth=0.8, zorder=3)
        ax.scatter([use], [y], marker="o", s=24, color=NAVY, edgecolor="white", linewidth=0.8, zorder=4)
        ax.scatter([w], [y], marker="D", s=22, color=GOLD, edgecolor="white", linewidth=0.8, zorder=5)
    ax.axvline(100 / n, color=GREY, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(-3, 46)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xticklabels(["0", "10", "20", "30", "40%"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"{title}\n", loc="left", fontsize=9, fontweight="bold", color=NAVY, pad=2)
    ax.text(0, 1.0, sub, transform=ax.transAxes, fontsize=7.2, color=GREY, va="bottom")


HANDLES = [plt.Line2D([], [], marker="D", ls="", color=GOLD, markeredgecolor="white", ms=5.5, label="Weight"),
           plt.Line2D([], [], marker="o", ls="", color=NAVY, markeredgecolor="white", ms=6, label="What the model uses"),
           plt.Line2D([], [], marker="s", ls="", color=TEAL, markeredgecolor="white", ms=5.5,
                      label="Link with outcome (Shapley share)"),
           plt.Line2D([], [], ls=(0, (3, 2)), color=GREY, lw=0.8, label="Equal share")]

# Bladder and breast cancer, shown in the first part of the Results.
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75))
for ax, (t, s, rows) in zip(axes, PANELS[:2]):
    panel(ax, t, s, rows)
fig.legend(handles=HANDLES, loc="lower center", ncol=4, frameon=False, fontsize=7.6, bbox_to_anchor=(0.5, -0.01),
           handletextpad=0.4, columnspacing=1.4)
fig.subplots_adjust(left=0.15, right=0.98, top=0.84, bottom=0.2, wspace=0.55)
fig.savefig(HERE / "fig_weights.pdf")
fig.savefig(HERE / "fig_weights.png", dpi=300)

# The 17 carcinoma types, shown in the second part.
fig, ax = plt.subplots(1, 1, figsize=(4.4, 2.4))
panel(ax, *PANELS[2])
fig.legend(handles=HANDLES, loc="lower center", ncol=2, frameon=False, fontsize=7.6, bbox_to_anchor=(0.55, -0.02),
           handletextpad=0.4, columnspacing=1.4)
fig.subplots_adjust(left=0.27, right=0.97, top=0.84, bottom=0.3)
fig.savefig(HERE / "fig_weights_pancan.pdf")
fig.savefig(HERE / "fig_weights_pancan.png", dpi=300)
print("wrote fig_weights and fig_weights_pancan (.pdf/.png)")
