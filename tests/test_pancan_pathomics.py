import numpy as np
import pytest

CLASSES = ["tumour", "normal_epithelium", "stroma", "immune", "necrosis", "fat", "vessels", "muscle", "other"]


def _probs(label, own):
    P = np.full((len(label), 9), 0.01, dtype=np.float32)
    P[np.arange(len(label)), label] = own
    return P


def test_select_tiles_applies_each_class_cut_minimum_and_seeded_cap():
    from analysis.pancan.pathomics import select_tiles
    label = np.array([0] * 10 + [2] * 3 + [5] * 20 + [6] * 9)
    own = np.array([0.9] * 8 + [0.2] * 2 + [0.9] * 3 + [0.95] * 20 + [0.99] * 9)
    thr = np.array([0.5, 0.5, 0.5, 0.5, np.nan, 0.9, np.nan, np.nan, 0.9])
    comps = ["tumour", "stroma", "fat", "vessels"]
    sel, n_kept = select_tiles(label, _probs(label, own), thr, comps, CLASSES, seed=1, lo=5, hi=12)
    assert n_kept == {"tumour": 8, "stroma": 3, "fat": 20, "vessels": 0}
    assert sel["tumour"].tolist() == list(range(8))      # the two below the cut are left out
    assert sel["stroma"] is None and sel["vessels"] is None  # too few; no cut for the class (NaN) keeps none
    assert len(sel["fat"]) == 12 and np.all(np.diff(sel["fat"]) > 0) and set(sel["fat"]) <= set(range(13, 33))
    again, _ = select_tiles(label, _probs(label, own), thr, comps, CLASSES, seed=1, lo=5, hi=12)
    other, _ = select_tiles(label, _probs(label, own), thr, comps, CLASSES, seed=2, lo=5, hi=12)
    assert np.array_equal(again["fat"], sel["fat"]) and not np.array_equal(other["fat"], sel["fat"])


def test_he_channels_are_uint8_full_range():
    from analysis.pancan.pathomics import he_channels
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    h, e = he_channels(rgb)
    assert h.dtype == np.uint8 and e.dtype == np.uint8 and h.shape == (256, 256)
    assert h.min() == 0 and h.max() == 255 and e.min() == 0 and e.max() == 255


def _tiles(n, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, (256, 256, 3), dtype=np.uint8) for _ in range(n)]


def test_slide_features_mean_and_sd_per_compartment_match_direct_pyradiomics():
    pytest.importorskip("radiomics")
    from analysis.pancan.pathomics import he_channels, make_extractor, slide_features, tile_features
    tiles = _tiles(4)
    coords = np.array([[0, 0], [256, 0], [512, 0], [768, 0]])
    lookup = {(int(x), int(y)): t for (x, y), t in zip(coords, tiles)}
    sel = {"tumour": np.array([0, 1, 2]), "stroma": None, "fat": np.array([3])}
    comps = ["tumour", "stroma", "fat"]
    ex = make_extractor()
    vec, names, n_used = slide_features(lambda x, y: lookup[(x, y)], coords, sel, comps, ex)
    assert n_used == {"tumour": 3, "stroma": 0, "fat": 1}
    # direct: the paper's per-tile features of each channel
    direct = []
    for t in tiles[:3]:
        h, e = he_channels(t)
        fh, fe = tile_features(ex, h), tile_features(ex, e)
        base = sorted(fh)
        direct.append([fh[k] for k in base] + [fe[k] for k in base])
    direct = np.array(direct)
    nf = direct.shape[1]
    assert len(vec) == len(names) == 3 * nf * 2
    assert any(n == "tumour_H_original_firstorder_Mean_mean" for n in names)
    assert any(n == "fat_E_original_glcm_Contrast_sd" for n in names)
    tum = vec[: 2 * nf]
    assert np.allclose(tum[0::2], direct.mean(0)) and np.allclose(tum[1::2], direct.std(0))
    assert np.all(np.isnan(vec[2 * nf: 4 * nf]))           # stroma missing
    assert np.allclose(vec[4 * nf + 1::2], 0.0)            # fat: one tile, SD 0


def test_unreadable_tiles_are_skipped():
    pytest.importorskip("radiomics")
    from analysis.pancan.pathomics import make_extractor, slide_features
    tiles = _tiles(3, seed=1)
    coords = np.array([[0, 0], [256, 0], [512, 0]])
    lookup = {(0, 0): tiles[0], (256, 0): None, (512, 0): tiles[2]}
    vec, names, n_used = slide_features(lambda x, y: lookup[(x, y)], coords, {"tumour": np.array([0, 1, 2])},
                                        ["tumour"], make_extractor())
    assert n_used == {"tumour": 2} and np.isfinite(vec).all()
