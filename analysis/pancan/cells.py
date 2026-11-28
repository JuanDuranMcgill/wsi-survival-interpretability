"""Check E cell tier: windows on the run's tile grid, HistoPLUS cells inside them, and the frozen cell features
(design docs/superpowers/specs/2026-11-27-check-e-cell-tier-design.md). Beast, env cells.

This first part chooses the windows: W squares of size x size tiles (8 x 8 = 512 um at 40x), each centred on a tumour
tile drawn at random (seed per slide), so each holds tumour and the stroma around it. A candidate overlapping a chosen
window by more than half is skipped; slides with little tumour get fewer windows (recorded).
"""
import numpy as np

from analysis.tissue.classes import CLASSES

STEP = 256  # tile size in level-0 pixels (the run's grid)


def sample_windows(coords, label, n_windows, size=8, seed=0, max_overlap=0.5):
    """Top-left level-0 pixel corners [(x0, y0), ...] of up to n_windows windows."""
    c = np.asarray(coords, dtype=np.int64)
    tum = np.flatnonzero(np.asarray(label) == CLASSES.index("tumour"))
    if len(tum) == 0:
        return []
    rng = np.random.default_rng(seed)
    half, side = size // 2, size * STEP
    chosen = []
    for i in rng.permutation(tum):
        x0, y0 = int(c[i, 0]) - half * STEP, int(c[i, 1]) - half * STEP
        ok = True
        for a, b in chosen:
            ov = max(0, side - abs(x0 - a)) * max(0, side - abs(y0 - b))
            if ov > max_overlap * side * side:
                ok = False
                break
        if ok:
            chosen.append((x0, y0))
            if len(chosen) == n_windows:
                break
    return chosen


# ---- frozen cell features (check E cell tier; spec docs/superpowers/specs/2026-11-27-check-e-cell-tier-design.md) ----
# Densities are per mm2 of the given tiles of that compartment (the tiles inside the slide's windows); "near" means
# the nearest cancer cell within 20 um; areas in um2. HistoPLUS is used if Owkin grants access by 2026-11-30,
# otherwise HoVer-Net (PanNuke), whose 5 classes allow the shorter list.
FROZEN_CELL = {
    "histoplus": ["lymph_density_tumour", "lymph_density_stroma", "immune_exclusion", "plasmocyte_density_stroma",
                  "macrophage_density_tumour", "macrophage_density_stroma", "neutrophil_density_tissue",
                  "eosinophil_density_tissue", "cancer_density_tumour", "fibroblast_density_stroma",
                  "mitotic_per_1000_cancer", "apoptotic_per_1000_cancer", "lymph_near_cancer_share",
                  "lymph_to_cancer_median_distance", "macrophage_near_cancer_share", "cancer_nuclear_area_mean",
                  "cancer_nuclear_area_cv"],
    "hovernet": ["immune_density_tumour", "immune_density_stroma", "immune_exclusion", "cancer_density_tumour",
                 "connective_density_stroma", "dead_per_1000_cancer", "immune_near_cancer_share",
                 "immune_to_cancer_median_distance", "cancer_nuclear_area_mean", "cancer_nuclear_area_cv"],
}
NEAR_UM = 20.0
_HISTOPLUS = [("cancer", "cancer"), ("lymph", "lymph"), ("plasm", "plasmocyte"), ("macroph", "macrophage"),
              ("neutro", "neutrophil"), ("eosin", "eosinophil"), ("fibro", "fibroblast"), ("mitot", "mitotic"),
              ("apopt", "apoptotic")]
_HOVERNET = {"neoplastic": "cancer", "inflammatory": "immune", "connective": "connective", "dead": "dead",
             "epithelial": "epithelial"}


def normalise_type(name, model="histoplus"):
    """A model's cell-type name -> the canonical name used by the features (None = not used)."""
    s = str(name).strip().lower()
    if model == "hovernet":
        return _HOVERNET.get(s)
    return next((canon for key, canon in _HISTOPLUS if key in s), None)


def cell_features(centroid, cell_type, area, coords, label, mpp, model):
    """Frozen features of one slide from its cells (level-0 px centroids, nuclear areas in px^2) and the tiles inside
    its windows (level-0 px corners, stroma-kept labels)."""
    from scipy.spatial import cKDTree
    tile_mm2 = (STEP * mpp / 1000.0) ** 2
    g = np.asarray(coords, dtype=np.int64) // STEP
    lab_of = {(int(a), int(b)): int(c) for (a, b), c in zip(g, np.asarray(label))}
    n_tiles = {k: sum(1 for v in lab_of.values() if v == CLASSES.index(k)) for k in ("tumour", "stroma")}
    n_tiles["tissue"] = len(lab_of)
    cen = np.asarray(centroid, dtype=float).reshape(-1, 2)
    canon = np.array([normalise_type(t, model) for t in cell_type], dtype=object)
    cg = (cen // STEP).astype(np.int64)
    comp = np.array([lab_of.get((int(a), int(b)), -1) for a, b in cg])
    keep = comp >= 0
    cen, canon, comp, area = cen[keep], canon[keep], comp[keep], np.asarray(area, dtype=float)[keep]
    T_, S_ = CLASSES.index("tumour"), CLASSES.index("stroma")

    def dens(kind, where):
        m = canon == kind
        if where == "tumour":
            m &= comp == T_
        elif where == "stroma":
            m &= comp == S_
        return float(m.sum() / (n_tiles[where] * tile_mm2)) if n_tiles[where] else np.nan

    cancer = cen[canon == "cancer"]
    tree = cKDTree(cancer) if len(cancer) else None

    def near(kind):
        pts = cen[canon == kind]
        if tree is None or not len(pts):
            return np.nan, np.nan
        d = tree.query(pts)[0] * mpp
        return float((d <= NEAR_UM).mean()), float(np.median(d))

    def per_1000(kind):
        n_c = int((canon == "cancer").sum())
        return float(1000.0 * (canon == kind).sum() / n_c) if n_c else np.nan

    ca = area[canon == "cancer"] * mpp ** 2
    a_mean = float(ca.mean()) if len(ca) else np.nan
    a_cv = float(ca.std() / ca.mean()) if len(ca) and ca.mean() > 0 else np.nan
    if model == "hovernet":
        it, is_ = dens("immune", "tumour"), dens("immune", "stroma")
        share, dist = near("immune")
        vals = [it, is_, float(np.log((is_ + 1) / (it + 1))), dens("cancer", "tumour"),
                dens("connective", "stroma"), per_1000("dead"), share, dist, a_mean, a_cv]
    else:
        lt, ls = dens("lymph", "tumour"), dens("lymph", "stroma")
        lshare, ldist = near("lymph")
        mshare, _ = near("macrophage")
        vals = [lt, ls, float(np.log((ls + 1) / (lt + 1))), dens("plasmocyte", "stroma"),
                dens("macrophage", "tumour"), dens("macrophage", "stroma"), dens("neutrophil", "tissue"),
                dens("eosinophil", "tissue"), dens("cancer", "tumour"), dens("fibroblast", "stroma"),
                per_1000("mitotic"), per_1000("apoptotic"), lshare, ldist, mshare, a_mean, a_cv]
    return dict(zip(FROZEN_CELL[model], vals))
