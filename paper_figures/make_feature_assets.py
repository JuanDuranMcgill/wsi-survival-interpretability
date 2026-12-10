"""Image assets for the check-E feature figure (Methods), from real data.

  feat_he.png, feat_h.png, feat_e.png : an H&E tile and its haematoxylin and eosin channels (colour deconvolution,
                                        Ruifrok and Johnston), the channels PyRadiomics measures.
  feat_tissue.png                     : the tissue-type map of one TCGA bladder slide (tile labels from the classifier),
                                        with the 512 um window of the cell maps marked.
  feat_hovernet.png, feat_histoplus.png : cell maps of that window, nuclei coloured by type.

Inputs: assets/he_zoom_clean.jpg, and for one public TCGA bladder slide the tile labels and cell detections
copied from the Beast (coords_labels_stroma, cells_hovernet, cells_histoplus); pass their folder as argv[1].
Run: python make_feature_assets.py <folder with labels.npz, hovernet.npz, histoplus.npz>
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from PIL import Image

HERE = Path(__file__).parent
OUT = HERE / "assets"
SRC = Path(sys.argv[1])
WINDOW = 4                      # the window with tumour, stroma and immune cells together
WIN_PX = 2300                   # window side in pixels (512 um at 0.2277 um/px is about 2,249)

# ---------------------------------------------------------------- H&E tile and its two stain channels
rgb = np.asarray(Image.open(HERE / "assets" / "he_zoom_clean.jpg").convert("RGB")).astype(float)
od = -np.log((rgb + 1.0) / 256.0)
M = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
M = M / np.linalg.norm(M, axis=1, keepdims=True)
stains = od.reshape(-1, 3) @ np.linalg.inv(M)
for k, name in [(0, "h"), (1, "e")]:
    ch = stains[:, k].reshape(rgb.shape[:2])
    lo, hi = np.percentile(ch, [1, 99])
    ch = np.clip((ch - lo) / (hi - lo), 0, 1)
    plt.imsave(OUT / f"feat_{name}.png", 1 - ch, cmap="gray", vmin=0, vmax=1)
Image.fromarray(rgb.astype(np.uint8)).save(OUT / "feat_he.png")

# ---------------------------------------------------------------- tissue-type map
CLASSES = ["tumour", "normal_epithelium", "stroma", "immune", "necrosis", "fat", "vessels", "muscle", "other"]
COL = {"tumour": "#B03A2E", "normal_epithelium": "#2E86C1", "stroma": "#F1B5C6", "immune": "#6C3483",
       "fat": "#F7DC6F", "other": "#D5D8DC"}
L = np.load(SRC / "labels.npz")
coords, lab = L["coords"], L["label"]
step = 256
g = coords // step
grid = np.full(g.max(0)[::-1] + 1, -1, dtype=int)
grid[g[:, 1], g[:, 0]] = lab
rgba = np.ones(grid.shape + (4,))
for i, c in enumerate(CLASSES):
    if c in COL:
        rgba[grid == i] = plt.matplotlib.colors.to_rgba(COL[c])
rows, cols = np.where(grid >= 0)
r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
H = np.load(SRC / "hovernet.npz", allow_pickle=True)
wx, wy = H["windows"][WINDOW]
fig, ax = plt.subplots(figsize=(3, 3 * (r1 - r0) / (c1 - c0)))
ax.imshow(rgba[r0:r1, c0:c1], interpolation="nearest")
ax.add_patch(plt.Rectangle((wx / step - c0, wy / step - r0), WIN_PX / step, WIN_PX / step, fill=False, lw=1.6,
                           ec="black"))
ax.axis("off")
fig.savefig(OUT / "feat_tissue.png", dpi=300, bbox_inches="tight", pad_inches=0.01)
plt.close(fig)

# ---------------------------------------------------------------- cell maps of the same window
def cellmap(npz, colours, order, out):
    d = np.load(npz, allow_pickle=True)
    c, t = d["centroid"], d["cell_type"]
    m = (c[:, 0] >= wx) & (c[:, 0] < wx + WIN_PX) & (c[:, 1] >= wy) & (c[:, 1] < wy + WIN_PX)
    c, t = c[m] - [wx, wy], t[m]
    fig, ax = plt.subplots(figsize=(3, 3))
    for kind in order:
        k = np.isin(t, colours[kind][1])
        ax.scatter(c[k, 0], c[k, 1], s=5.0, color=colours[kind][0], linewidths=0)
    ax.set_xlim(0, WIN_PX); ax.set_ylim(WIN_PX, 0); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), WIN_PX, WIN_PX, fill=False, lw=0.8, ec="#CDD4E2"))
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    return {k: int(np.isin(t, v[1]).sum()) for k, v in colours.items()}

HV = {"other": ("#C8CCD3", ["dead", "no_label"]), "connective": ("#1F618D", ["connective"]),
      "epithelial": ("#229954", ["epithelial"]), "inflammatory": ("#6C3483", ["inflammatory"]),
      "neoplastic": ("#B03A2E", ["neoplastic"])}
HP = {"other": ("#C8CCD3", ["Apoptotic Body", "Mitotic Figures", "Minor Stromal Cell", "Muscle Cell",
                            "Red blood cell", "Endothelial Cell"]),
      "fibroblasts": ("#1F618D", ["Fibroblasts"]), "epithelial": ("#229954", ["Epithelial"]),
      "granulocytes": ("#E67E22", ["Neutrophils", "Eosinophils"]), "macrophages": ("#F4D03F", ["Macrophages"]),
      "plasmocytes": ("#C39BD3", ["Plasmocytes"]), "lymphocytes": ("#6C3483", ["Lymphocytes"]),
      "cancer": ("#B03A2E", ["Cancer cell"])}
print("hovernet", cellmap(SRC / "hovernet.npz", HV, list(HV), OUT / "feat_hovernet.png"))
print("histoplus", cellmap(SRC / "histoplus.npz", HP, list(HP), OUT / "feat_histoplus.png"))
print("window", int(wx), int(wy), "mpp", float(H["mpp"]))
