import numpy as np
import pytest

from ier_audit.stats import bh_fdr, cindex, comparable, groups_without_pairs, patient_error
from tests.ier_audit_tests.paper import paper_module


def _data(seed, n=60):
    rng = np.random.default_rng(seed)
    t = rng.integers(1, 40, n).astype(float)          # integer times so ties occur
    e = rng.integers(0, 2, n)
    r = np.round(rng.normal(size=n), 1)                # rounded so risk ties occur
    g = rng.choice(["a", "b", "c"], n)
    return t, e, r, g


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cindex_equals_the_papers(seed):
    cindex_within = paper_module("analysis.pancan.metrics").cindex_within
    t, e, r, g = _data(seed)
    assert cindex(t, e, r, g) == pytest.approx(cindex_within(t, e, r, g))
    assert cindex(t, e, r) == pytest.approx(cindex_within(t, e, r, np.zeros(len(t))))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_patient_error_equals_the_papers(seed):
    t, e, r, g = _data(seed)
    err, n = patient_error(t, e, r, g)
    err0, n0 = paper_module("analysis.pancan.metrics").patient_error_within(t, e, r, g)
    np.testing.assert_allclose(err, err0, equal_nan=True)
    np.testing.assert_array_equal(n, n0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_comparable_equals_the_papers(seed):
    pytest.importorskip("torch")  # the paper's patient_bootstrap_shapley imports region_shapley, which imports torch
    paper_comparable = paper_module("analysis.patient_bootstrap_shapley").comparable
    t, e, r, g = _data(seed)
    np.testing.assert_array_equal(comparable(t, e), paper_comparable(t, e))
    same = (g[:, None] == g[None, :]).astype(np.float32)
    np.testing.assert_array_equal(comparable(t, e, g), paper_comparable(t, e) * same)


def test_bh_equals_the_papers():
    p = np.random.default_rng(3).uniform(size=40) ** 3
    np.testing.assert_allclose(bh_fdr(p), paper_module("analysis.pathomic_vs_survival").bh_fdr(p))


def test_hand_case():
    assert cindex([1, 2, 3], [1, 1, 0], [3, 2, 1]) == 1.0


def test_group_without_pairs_is_listed_and_ignored():
    t, e, r, g = _data(0)
    t2, e2, r2 = np.append(t, 5.0), np.append(e, 1), np.append(r, 9.0)
    g2 = np.append(g, "lonely")
    t3, e3, r3, g3 = np.append(t2, [7.0, 9.0]), np.append(e2, [0, 0]), np.append(r2, [1.0, -1.0]), np.append(g2, ["censored", "censored"])
    assert groups_without_pairs(t3, e3, g3) == ["censored", "lonely"]
    assert cindex(t3, e3, r3, g3) == pytest.approx(cindex(t, e, r, g))
    err, n = patient_error(t3, e3, r3, g3)
    assert np.isnan(err[-3:]).all() and (n[-3:] == 0).all()
