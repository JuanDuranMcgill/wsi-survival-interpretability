import numpy as np
import pandas as pd
import pytest

from analysis.pancan.check_e_interp import ALPHA, FROZEN, primary_patients, verdict
from analysis.pancan.info_kinds import slide_feature_dict
from analysis.tissue.classes import CLASSES

KEPT = ["tumour", "normal_epithelium", "stroma", "immune", "fat", "other"]  # stroma-kept labels


def test_the_code_computes_exactly_the_frozen_features_in_order():
    rng = np.random.default_rng(0)
    coords = np.array([(x * 256, y * 256) for x in range(40) for y in range(40)])
    lab = rng.choice([CLASSES.index(c) for c in KEPT], len(coords))
    X = rng.normal(size=(len(coords), 8))
    feats = slide_feature_dict(lab, X, coords, KEPT)
    assert list(feats) == FROZEN and len(FROZEN) == 23
    assert all(np.isfinite(v) for v in feats.values())


def test_family_passes_only_below_the_split_threshold():
    assert ALPHA == 0.025
    assert verdict([0.2, 0.024]) and not verdict([0.026, 0.3]) and not verdict([])


def test_primary_patients_leave_out_the_explored_ones_and_refuse_a_changed_list(tmp_path):
    import hashlib
    explored = ["P2", "P4"]
    f = tmp_path / "explored.csv"
    pd.DataFrame({"patient": explored}).to_csv(f, index=False)
    sha = hashlib.sha256("\n".join(explored).encode()).hexdigest()
    assert primary_patients(["P1", "P2", "P3", "P4"], f, sha) == ["P1", "P3"]
    with pytest.raises(ValueError):
        primary_patients(["P1"], f, "0" * 64)
