"""How the model turns a slide into a risk score. Every element of the diagram carries a numbered circle, and the
box with the same number below explains it (its size, its equation, what it means).

Read from the code: analysis/region_ablation.py (AGTLayer, IPGGraphFormer.forward_bag and forward_batch,
normalize_xy) and analysis/region_shapley.py head_risk (how Shapley hides a tissue type).
Weights shown are Study 2's learned weights (appendix Table tab:shapley17; same values as S2 in build_backup_figs.py).
Run: python build_fig_architecture.py  ->  paper_figures/fig_architecture.png and .pdf
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
NAVY, GREY, INK, PANEL, LINE = "#002060", "#6B6F7A", "#1A1A1A", "#F4F6FA", "#9AA0AC"
TYPES = [("Tumour", "#B03A2E", 0.308), ("Stroma", "#E89AB0", 0.234), ("Normal epith.", "#2E86C1", 0.167),
         ("Immune", "#6C3483", 0.157), ("Fat", "#E3B04B", 0.133)]
ROWS = [92, 84, 76, 68, 60]
MID = 76
TOP = 100.9                     # y of the plain-word labels above the first row
rcParams.update({"font.family": ["Calibri", "Segoe UI Symbol", "DejaVu Sans"], "mathtext.fontset": "stixsans"})

fig = plt.figure(figsize=(16, 10.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 160)
ax.set_ylim(0, 104)
ax.axis("off")


def box(x, y, w, h, fc, ec=None, lw=1.4, r=0.8, ls="-", z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec or fc,
                                lw=lw, ls=ls, zorder=z))


def txt(x, y, s, size=12, color=INK, weight="normal", ha="center", va="center", style="normal", z=6, rot=0):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, fontstyle=style, zorder=z,
            linespacing=1.3, rotation=rot)


def arr(x1, y1, x2, y2, color=GREY, lw=1.3, ms=9):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, zorder=3))


def badge(x, y, n, r=1.55, size=10.5):
    """The numbered circle that links an element of the diagram to its info box."""
    ax.add_patch(Circle((x, y), r, fc=NAVY, ec="white", lw=1.4, zorder=8))
    txt(x, y - 0.05, str(n), size, "white", "bold", z=9)


def block(x, y, w, h, c, label, size=10.5):
    """The tiles of one type, drawn as a stack of cards (one card per tile), their size written inside."""
    for off in (1.0, 0.5):
        ax.add_patch(Rectangle((x + off, y - h / 2 + off), w, h, fc="white", ec=c, lw=1.0, zorder=3))
    ax.add_patch(Rectangle((x, y - h / 2), w, h, fc="white", ec="none", zorder=3))
    ax.add_patch(Rectangle((x, y - h / 2), w, h, fc=c, ec="none", alpha=0.18, zorder=3))
    ax.add_patch(Rectangle((x, y - h / 2), w, h, fc="none", ec=c, lw=1.4, zorder=4))
    txt(x + w / 2, y, label, size, INK)


def vector(x, y, w, h, c, label="384"):
    """One vector of numbers: solid tissue colour, its length written inside."""
    ax.add_patch(Rectangle((x, y - h / 2), w, h, fc=c, ec="white", lw=0.8, zorder=4))
    txt(x + w / 2, y, label, 10, "white", "bold", rot=90)


def symbol(x, s):
    txt(x, TOP, s, 10, GREY)


H = 5.6                          # height of a row's blocks
Y0 = ROWS[0] + H / 2             # top edge of the first row

# ---------------------------------------------------------------- diagram
# slide and UNI-2
grid = ["FFSNN", "FSSTN", "STTTS", "STTIS", "ITTTS", "SSTIF", "FSSFF"]
col = {"T": TYPES[0][1], "S": TYPES[1][1], "N": TYPES[2][1], "I": TYPES[3][1], "F": TYPES[4][1]}
t = 2.4
for i, row in enumerate(grid):
    for j, c in enumerate(row):
        ax.add_patch(Rectangle((1 + j * t, MID + 8.4 - (i + 1) * t), t, t, fc=col[c], ec="white", lw=1.0, zorder=3))
badge(1.2, MID + 8.4, 1)
arr(13.4, MID, 15.6, MID, NAVY, 1.6, 11)
box(15.6, MID - 6.5, 10.4, 13, NAVY)
txt(20.8, MID + 3.4, "UNI-2", 14, "white", "bold")
txt(20.8, MID - 2.4, "1 tile in,\n1,536 out", 10.5, "white")
badge(15.8, MID + 6.5, 2)

for (name, c, _), y in zip(TYPES, ROWS):
    arr(26.4, MID, 29.4, y, LINE, 1.0, 7)
    txt(30, y + 1.3, name, 12, "#C76B8A" if name == "Stroma" else c, "bold", ha="left")
    for k in range(4):
        ax.add_patch(Rectangle((30.1 + k * 1.65, y - 2.5), 1.35, 1.35, fc=c, ec="none", zorder=3))
    txt(37.2, y - 1.9, "…", 11, GREY, ha="left")

# tiles of one type, shrunk, tiles look at each other, tile weights, type summary
for (name, c, _), y in zip(TYPES, ROWS):
    block(40.8, y, 7.8, H, c, r"$n_r$ × 1,536")
    arr(48.6, y, 50.2, y)
    block(50.2, y, 6.6, H, c, r"$n_r$ × 384")
    arr(56.8, y, 58.2, y)
    block(58.2, y, 7.6, H, c, "attention ×2\n" + r"$n_r$" + " × 384", 9.5)
    arr(65.8, y, 67.2, y)
    ax.add_patch(Rectangle((67.2, y - H / 2), 6, H, fc="white", ec=LINE, lw=1.1, zorder=3))
    for k, hh in enumerate([1.0, 3.0, 0.6, 2.0]):
        ax.add_patch(Rectangle((67.9 + k * 1.3, y - 2.4), 0.9, hh, fc=c, ec="none", alpha=0.85, zorder=4))
    txt(70.2, y + 1.8, r"$n_r$ weights", 9, GREY)
    arr(73.2, y, 74.6, y)
    vector(74.6, y, 3.4, 6.2, c)
for x, s in ((45.2, r"$n_r$ tiles," + "\n1,536 each"), (54, r"$n_r$ tiles," + "\n384 each"),
             (62.5, r"$n_r$ tiles," + "\n384 each"), (70.2, "1 weight\nper tile"), (76.3, "1 vector\nper type")):
    symbol(x, s)
for x, n in ((40.8, 3), (50.2, 4), (58.2, 5), (67.2, 6), (74.6, 7)):
    badge(x + 0.2, Y0 + 1.3, n)

# types look at each other
box(80, ROWS[-1] - 4.2, 16, ROWS[0] - ROWS[-1] + 8.4, PANEL, NAVY, 1.6, 1.0)
for y1 in ROWS:
    for y2 in ROWS:
        ax.plot([83, 93], [y1, y2], color=NAVY, alpha=0.22, lw=1.0, zorder=3)
for (name, c, _), y in zip(TYPES, ROWS):
    arr(78, y, 80, y)
    ax.add_patch(Circle((83, y), 1.0, fc=c, ec="white", lw=1, zorder=4))
    ax.add_patch(Circle((93, y), 1.0, fc=c, ec="white", lw=1, zorder=4))
    arr(96, y, 97.4, y)
    vector(97.4, y, 3.4, 6.2, c)
txt(88, ROWS[-1] - 2.6, "in 5 × 384, out 5 × 384", 9.5, GREY)
symbol(88, "all 5 types\ntogether")
symbol(99.1, "1 vector\nper type")
badge(80.2, ROWS[0] + 4.2, 8)
badge(97.6, Y0 + 1.3, 9)

# weights, sum, risk score
for (name, c, w), y in zip(TYPES, ROWS):
    arr(100.8, y, 102.4, y)
    ax.add_patch(Circle((104.8, y), 2.4, fc="white", ec=c, lw=2.2, zorder=4))
    txt(104.8, y, f"{w:.2f}", 11, INK, "bold")
    ax.plot([107.2, 109.6], [y, MID], color=LINE, lw=1.2, zorder=2)
symbol(104.9, "1 number\nper type")
badge(101.9, ROWS[0] + 3.4, 10)
ax.add_patch(Circle((112, MID), 2.5, fc=NAVY, ec=NAVY, zorder=4))
txt(112, MID + 0.2, r"$\Sigma$", 16, "white", "bold")
arr(114.5, MID, 116, MID, NAVY, 1.4, 9)
vector(116, MID, 4, 14, NAVY)
txt(118, MID + 10.6, "1 vector\nper patient", 10, GREY)
badge(116, MID + 7, 11)
arr(120, MID, 122.6, MID, NAVY, 1.6, 11)
box(122.6, MID - 5, 14, 10, "white", NAVY, 1.6)
txt(129.6, MID + 1.6, r"$\theta^{\mathrm{T}} z + b$", 16, NAVY)
txt(129.6, MID - 2.6, "384 → 1", 10.5, GREY)
arr(136.6, MID, 139.2, MID, NAVY, 1.6, 11)
box(139.2, MID - 5.5, 19.8, 11, NAVY)
txt(149.1, MID + 2.2, "risk score", 15, "white", "bold")
txt(149.1, MID - 2, r"$\hat{s}$" + ": 1 number", 12, "white")
badge(122.8, MID + 5, 12)

# ---------------------------------------------------------------- one info box per number
INFO = [
    ("Tiles", None,
     "slide cut into tiles of 256 × 256 pixels;\neach tile labelled with a tissue type\n(Study 2: 5 types; Study 1: 8 or 9)"),
    ("UNI-2", r"$x_i = \mathrm{UNI2}(\mathrm{tile}_i)$",
     "pretrained and frozen (not trained here):\n1 tile in, 1,536 numbers out"),
    ("Tiles of one type", r"$x_1, \ldots, x_{n_r}$",
     r"one vector $x_i$ of 1,536 numbers per tile;" + "\n" + r"$n_r$ tiles of type $r$, a different number" + "\n"
     "on every slide"),
    ("Shrink each tile", r"$e_i = W_r\, x_i + g_r(p_i)$",
     r"$W_r$: 384 × 1,536;  $p_i$: tile position (x, y)," + "\n" + r"scaled 0 to 1;  $g_r$: 2 → 384; own per type"),
    ("Tiles look at each other", r"$E_r \leftarrow \mathrm{LN}(E_r + \mathrm{Attn}(E_r))$" + "  ×2",
     "same type only; 6 heads; stays " + r"$n_r$" + " × 384\n(Study 1, training only: tiles first mixed\n"
     "with their 16 most similar tiles, 3 hops)"),
    ("Tile weights", r"$a_i = \mathrm{softmax}_i\,(v^{\mathrm{T}} \tanh(U e_i))$",
     "one weight per tile, summing to 1 in a type;\nnew for every patient;  U: 192 × 384"),
    ("Type summary", r"$h_r = \sum_i a_i\, e_i$",
     "weighted average of the type's tiles:\n384 numbers per type"),
    ("Types look at each other", r"$\tilde{H} = \mathrm{LN}(H + \mathrm{MHA}(H))$",
     r"$H$: the 5 summaries $h_r$, 5 × 384; 4 heads;" + "\na missing type enters as 384 zeros"),
    ("Updated summary", r"$\tilde{h}_r$ = row $r$ of $\tilde{H}$",
     "384 numbers per type, now depending\non which other types are present"),
    ("Tissue weight", r"$w_r = \frac{\mathrm{ReLU}(\alpha_r) + 0.01}{\sum_j (\mathrm{ReLU}(\alpha_j) + 0.01)}$",
     "1 number per type, learned in training;\nsame for every patient; sum to 1"),
    ("Weighted sum", r"$z = \sum_r w_r\, \tilde{h}_r$",
     "384 numbers, the patient's summary;\n" + r"$w_r$" + " multiplies a vector, not a score"),
    ("Risk score", r"$\hat{s} = \theta^{\mathrm{T}} z + b$",
     r"$\theta$: 384 numbers, $b$: 1 number; Cox loss;" + "\n" + r"higher $\hat{s}$ = higher risk"),
]
BW, BH, GAP = 25.5, 15.6, 1.0
for k, (title, eq, body) in enumerate(INFO):
    x0 = 1 + (k % 6) * (BW + GAP)
    top = 53.6 if k < 6 else 36.6
    box(x0, top - BH, BW, BH, "white", LINE, 1.0, 0.8)
    badge(x0 + 2.2, top - 2.4, k + 1)
    txt(x0 + 4.4, top - 2.4, title, 12, NAVY, "bold", ha="left")
    cx = x0 + BW / 2
    if eq is None:
        txt(cx, top - 9.0, body, 10, GREY)
    else:
        frac = "frac" in eq
        txt(cx, top - (7.2 if frac else 6.4), eq, 12.5 if not frac else 12, INK)
        txt(cx, top - 12.0, body, 10, GREY)
txt(1, 19.6, "LN = layer norm, Attn = attention, MHA = multi-head attention; biases left out.", 9.5, GREY,
    ha="left", style="italic")
txt(159, 19.6, "Study 2 shown (5 types, its learned weights). Study 1: 8 or 9 types.", 9.5, GREY, ha="right",
    style="italic")

# ---------------------------------------------------------------- the three answers
for x0, x1 in ((1, 50), (52, 107), (109, 159)):
    box(x0, 0.8, x1 - x0, 16.8, PANEL, LINE, 1.0, 1.0)
txt(2.6, 15.0, "What the weight multiplies", 13, NAVY, "bold", ha="left")
txt(2.6, 7.4, "A vector of 384 numbers (" + r"$\tilde{h}_r$" + ", step 9), not a score.\n"
              r"$w_r$" + " is one number per tissue type, the same for every\n"
              "patient; the weights sum to 1. The tile weights " + r"$a_i$" + "\n"
              "(step 6) are different: they change with every patient.", 11.5, INK, ha="left")
txt(53.6, 15.0, "How the risk score arises, exactly", 13, NAVY, "bold", ha="left")
txt(79.5, 10.2, r"$\hat{s} \;=\; \theta^{\mathrm{T}} \sum_r w_r\, \tilde{h}_r \;+\; b \;=\; b \;+\; \sum_r w_r\, s_r$",
    16, INK)
txt(53.6, 4.4, "with " + r"$s_r = \theta^{\mathrm{T}} \tilde{h}_r$" + ", tissue type r's score for this patient "
               "(1 number).\nThe risk is a sum of one term per type: weight × score.", 11.5, INK, ha="left")
txt(110.6, 15.0, "Where types depend on each other", 13, NAVY, "bold", ha="left")
txt(110.6, 7.4, "In step 8, a type's vector changes with the other\n"
                "types present, so its score " + r"$s_r$" + " does too. The weight\n"
                "cannot see this. Shapley hides types in every\n"
                "combination (32 here), so it includes it.", 11.5, INK, ha="left")

for ext in ("png", "pdf"):
    fig.savefig(HERE / f"fig_architecture.{ext}", dpi=200)
print("wrote", HERE / "fig_architecture.png")
