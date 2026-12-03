import numpy as np
import pytest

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


def _cells_slide():
    """Two windows' worth of tiles: tumour tiles at x < 8, stroma at x >= 8 (one tile row band), 0.25 um/px."""
    coords = np.array([(x * 256, y * 256) for x in range(16) for y in range(8)])
    label = np.where(coords[:, 0] < 8 * 256, T, S)
    return coords, label


def test_hovernet_features_follow_the_frozen_list_and_count_by_compartment():
    from analysis.pancan.cells import FROZEN_CELL, cell_features
    coords, label = _cells_slide()
    cen = np.array([[100, 100], [300, 100], [100, 300],            # 3 cancer cells in tumour tiles
                    [180, 100],                                     # immune 20 px (5 um) from a cancer cell, tumour
                    [3000, 100], [3100, 300],                       # immune in stroma
                    [3200, 600]], dtype=float)                      # connective in stroma
    types = np.array(["neoplastic"] * 3 + ["inflammatory"] * 3 + ["connective"])
    area = np.array([400, 600, 800, 100, 100, 100, 150], dtype=float)  # px^2 at 0.25 um/px
    f = cell_features(cen, types, area, coords, label, mpp=0.25, model="hovernet")
    assert list(f) == FROZEN_CELL["hovernet"]
    tile_mm2 = (256 * 0.25 / 1000) ** 2
    assert f["immune_density_tumour"] == pytest.approx(1 / (64 * tile_mm2))
    assert f["immune_density_stroma"] == pytest.approx(2 / (64 * tile_mm2))
    assert f["immune_exclusion"] == pytest.approx(np.log((2 / (64 * tile_mm2) + 1) / (1 / (64 * tile_mm2) + 1)))
    assert f["immune_near_cancer_share"] == pytest.approx(1 / 3)       # only the tumour one is within 20 um
    assert f["cancer_nuclear_area_mean"] == pytest.approx(600 * 0.0625)
    assert f["cancer_nuclear_area_cv"] == pytest.approx(np.std([400, 600, 800]) / 600)


def test_histoplus_names_are_normalised_and_its_list_is_frozen():
    from analysis.pancan.cells import FROZEN_CELL, cell_features, normalise_type
    assert normalise_type("Cancer cells") == "cancer" and normalise_type("Plasmocyte") == "plasmocyte"
    assert normalise_type("Mitotic Figures") == "mitotic" and normalise_type("Red Blood Cells") is None
    coords, label = _cells_slide()
    f = cell_features(np.array([[100.0, 100.0], [3000.0, 100.0]]), np.array(["Cancer cell", "Lymphocyte"]),
                      np.array([400.0, 100.0]), coords, label, mpp=0.25, model="histoplus")
    assert list(f) == FROZEN_CELL["histoplus"] and len(FROZEN_CELL["histoplus"]) == 17
    assert len(FROZEN_CELL["hovernet"]) == 10


def test_polygon_area_ignores_the_padding_of_short_outlines():
    from analysis.pancan.cells_pilot_hv import polygon_area
    square = [[10, 10], [20, 10], [20, 20], [10, 20]]
    assert polygon_area(square) == pytest.approx(100.0)
    padded = np.array(square + [[-32768, -32768]] * 5, dtype=np.int32)    # TIAToolbox 2.1 pads to a fixed length
    assert polygon_area(padded) == pytest.approx(100.0)
    assert polygon_area(np.array(square + [[32767, 32767]] * 3, dtype=np.int32)) == pytest.approx(100.0)


def test_window_tiles_keep_512_um_at_40x_and_20x():
    from analysis.pancan.cells_run import window_tiles
    assert window_tiles(0.25) == 8 and window_tiles(0.2527) == 8 and window_tiles(0.5) == 4


def test_slide_mpp_falls_back_on_the_magnification_label():
    from analysis.pancan.cells_run import slide_mpp
    assert slide_mpp({"openslide.mpp-x": "0.2527"}) == pytest.approx(0.2527)
    assert slide_mpp({"aperio.AppMag": "20"}) == pytest.approx(0.5)
    assert slide_mpp({"aperio.AppMag": "40"}) == pytest.approx(0.25)
    assert slide_mpp({}) == pytest.approx(0.25)


def test_histoplus_cells_are_moved_from_their_tile_frame_to_level0_pixels():
    # HistoPLUS gives centroids and outlines in each tile's own frame at the DeepZoom level (0-224 per tile; seen on
    # TCGA-55-8205, 2026-12-02); level-0 = (tile origin + local) / sc, areas / sc^2
    from types import SimpleNamespace as N
    from analysis.pancan.cells_run import histoplus_level0
    sq = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]
    tile = N(x=2, y=3, width=224, height=224,
             masks=[N(centroid=[10.0, 20.0], cell_type="Lymphocytes", confidence=0.9, coordinates=sq)])
    (x, y, t, p, area), = histoplus_level0([tile], sc=0.5)
    assert (x, y) == pytest.approx(((448 + 10) / 0.5, (672 + 20) / 0.5))
    assert t == "Lymphocytes" and p == pytest.approx(0.9) and area == pytest.approx(100 / 0.25)


def test_ledger_rows_reads_the_given_ledger_and_state(tmp_path):
    # medomics-juan re-downloads its slides on a separate ledger where they are 'downloaded', not 'done'
    import sqlite3
    from analysis.pancan.cells_run import ledger_rows
    f = tmp_path / "cells_ledger.sqlite"
    c = sqlite3.connect(f)
    c.execute("create table slides(file_name text, type text, raw_loc text, state text)")
    c.executemany("insert into slides values (?,?,?,?)", [("A.svs", "BLCA", "/in/A.svs", "downloaded"),
                                                          ("B.svs", "BRCA", "/in/B.svs", "pending")])
    c.commit(); c.close()
    assert ledger_rows(f, "downloaded") == [("A.svs", "BLCA", "/in/A.svs")]


def test_hovernet_batch_fits_the_gpu():
    # batch 128 takes about 38 GB (Beast); on a 16 GB card Windows spills to system RAM and a slide takes over 30 min
    from analysis.pancan.cells_run import hv_batch
    assert hv_batch(96e9) == 128 and hv_batch(16e9) == 16


def test_histoplus_tiles_stay_on_the_deepzoom_grid():
    # a window at the slide edge reaches past the last 224 px tile, which DeepZoom refuses (seen 2026-12-03)
    from analysis.pancan.cells_run import histoplus_tiles
    t = histoplus_tiles([(0, 0), (1900, 1900)], sc=0.5, side0=2048, grid=(5, 5))
    assert t.shape[1] == 2 and t.max() == 4 and t.min() == 0
    assert histoplus_tiles([], sc=0.5, side0=2048, grid=(5, 5)).shape == (0, 2)


def test_histoplus_batch_fits_the_gpu():
    from analysis.pancan.cells_run import hp_batch
    assert hp_batch(96e9) == 16 and hp_batch(16e9) == 4


def test_a_failed_slide_leaves_a_marker_that_counts_as_handled(tmp_path):
    from analysis.pancan.cells_run import failure_marker, handled
    out = tmp_path / "BLCA" / "S.npz"
    assert not handled(out)
    failure_marker(out).parent.mkdir(parents=True)
    failure_marker(out).write_text("ValueError: x")
    assert failure_marker(out).name == "S.failed" and handled(out) and not handled(out, retry_failed=True)
