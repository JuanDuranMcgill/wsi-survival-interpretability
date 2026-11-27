import numpy as np

from analysis.pancan.cells import sample_windows
from analysis.tissue.classes import CLASSES

T, S = CLASSES.index("tumour"), CLASSES.index("stroma")


def _slide(nx=60, ny=60, tumour_box=(10, 40)):
    coords = np.array([(x * 256, y * 256) for x in range(nx) for y in range(ny)])
    g = coords // 256
    a, b = tumour_box
    label = np.where((g[:, 0] >= a) & (g[:, 0] < b) & (g[:, 1] >= a) & (g[:, 1] < b), T, S)
    return coords, label


def test_windows_are_centred_on_tumour_and_do_not_overlap_much():
    coords, label = _slide()
    w = sample_windows(coords, label, n_windows=8, size=8, seed=1)
    assert len(w) == 8
    tum = {tuple(c) for c in coords[label == T] // 256}
    for x0, y0 in w:
        cx, cy = x0 // 256 + 4, y0 // 256 + 4
        assert (cx, cy) in tum                        # centre tile is tumour
    for i in range(len(w)):
        for j in range(i + 1, len(w)):
            ox = max(0, 8 * 256 - abs(w[i][0] - w[j][0]))
            oy = max(0, 8 * 256 - abs(w[i][1] - w[j][1]))
            assert ox * oy <= 0.5 * (8 * 256) ** 2      # at most half overlapping


def test_windows_are_reproducible_and_fewer_when_tumour_is_small():
    coords, label = _slide()
    assert sample_windows(coords, label, 8, seed=3) == sample_windows(coords, label, 8, seed=3)
    coords, label = _slide(tumour_box=(20, 22))       # 4 tumour tiles
    assert 1 <= len(sample_windows(coords, label, 8, seed=0)) < 8
    assert sample_windows(coords, np.full(len(coords), S), 8, seed=0) == []


def test_patch_origins_tile_the_window_once_with_the_predicted_centres():
    from analysis.pancan.cells_pilot_hv import MARGIN, OUTSZ, patch_origins
    o = patch_origins(1000, 2000, 2048)
    covered = np.zeros((2200, 2200), dtype=int)
    for x, y in o:
        covered[y + MARGIN - 2000 + 100:y + MARGIN - 2000 + 100 + OUTSZ, x + MARGIN - 1000 + 100:x + MARGIN - 1000 + 100 + OUTSZ] += 1
    win = covered[100:100 + 2048, 100:100 + 2048]
    assert win.min() == 1 and win.max() == 1
