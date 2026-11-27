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
