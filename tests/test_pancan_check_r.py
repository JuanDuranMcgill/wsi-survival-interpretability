import numpy as np
import pandas as pd
import pytest

from analysis.pancan.check_r_core import clinical_matrix, oob_risk, profile_cindex


def _round(path, patients, cidx, risk):
    path.mkdir(parents=True)
    np.savez(path / "oob.npz", patient=np.array(patients), time=np.arange(len(patients), dtype=float) + 1,
             event=np.ones(len(patients)), type=np.array(["A"] * len(patients)),
             risk=np.array(risk, dtype=float), cindex=np.array(cidx), region_weights=np.zeros((0, 2)))


def test_oob_risk_uses_the_epoch_with_the_best_mean_cindex_and_averages_over_rounds(tmp_path):
    # epoch 2 has the best mean C over the two rounds (0.6 and 0.7 vs 0.65 and 0.5)
    _round(tmp_path / "round_000", ["P1", "P2"], [0.65, 0.6], [[9, 9], [1.0, 2.0]])
    _round(tmp_path / "round_001", ["P2", "P3"], [0.5, 0.7], [[9, 9], [3.0, 5.0]])
    r = oob_risk(tmp_path).set_index("patient")
    # each round's risks are put on one scale (z within round and type) before averaging: [1, 2] and [3, 5] -> [-1, 1]
    assert r.loc["P1", "risk"] == pytest.approx(-1.0) and r.loc["P3", "risk"] == pytest.approx(1.0)
    assert r.loc["P2", "risk"] == pytest.approx(0.0) and r.loc["P2", "n_oob"] == 2
    assert int(r.attrs["epoch"]) == 2


def test_oob_risk_removes_each_rounds_own_offset_and_scale(tmp_path):
    # the same ranking from two models on different scales: after pooling, P1 and P3 (each round's top) are equal
    _round(tmp_path / "round_000", ["P1", "P2"], [0.6], [[101.0, 100.0]])
    _round(tmp_path / "round_001", ["P3", "P4"], [0.6], [[0.2, 0.1]])
    r = oob_risk(tmp_path).set_index("patient")
    assert r.loc["P1", "risk"] == pytest.approx(r.loc["P3", "risk"])
    assert r.loc["P2", "risk"] == pytest.approx(r.loc["P4", "risk"]) and r.loc["P1", "risk"] > r.loc["P2", "risk"]


def test_clinical_matrix_codes_stage_grade_sex_and_type():
    c = pd.DataFrame({"patient": ["P1", "P2", "P3"], "type": ["OV", "BRCA", "BRCA"], "age": [60.0, None, 40.0],
                      "sex": ["FEMALE", "FEMALE", "MALE"], "ajcc_pathologic_tumor_stage": [None, "Stage IIA", None],
                      "clinical_stage": ["Stage IIIC", None, None], "histological_grade": ["G3", None, "G1"]})
    X = clinical_matrix(c)
    assert X.loc["P1", "stage"] == 3 and X.loc["P2", "stage"] == 2 and X.loc["P3", "stage_na"] == 1
    assert X.loc["P1", "grade"] == 3 and X.loc["P2", "grade_na"] == 1
    assert X.loc["P3", "male"] == 1 and X.loc["P1", "type_OV"] == 1 and X.loc["P2", "type_OV"] == 0
    assert not X.isna().any().any()


def test_profile_cindex_is_within_type():
    t = np.array([1.0, 2.0, 3.0, 4.0])
    e = np.array([1, 1, 1, 1])
    r = np.array([10.0, 11.0, 1.0, 0.0])
    s = np.array(["A", "A", "B", "B"])
    c, ci = profile_cindex(np.ones(4, bool), t, e, r, s, n_boot=50)
    assert c == pytest.approx(0.5) and len(ci) == 2


def test_null_risk_shuffles_within_type_only():
    from analysis.pancan.check_r_core import null_risk
    risk = np.arange(10, dtype=float)
    types = np.array(["A"] * 5 + ["B"] * 5)
    a, b = null_risk(risk, types, seed=1), null_risk(risk, types, seed=1)
    assert np.array_equal(a, b) and not np.array_equal(a, risk)
    assert sorted(a[:5]) == [0, 1, 2, 3, 4] and sorted(a[5:]) == [5, 6, 7, 8, 9]


def test_rf_scores_follow_the_papers_split_and_forest():
    pytest.importorskip("sklearn")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from analysis.pancan.check_r_core import rf_scores
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] + rng.normal(size=200) > 0).astype(int)
    Xe = rng.normal(size=(50, 3))
    names = ["a", "b", "c"]
    seed = 1000 + 7  # run_single_med3pa's seed for run 7
    xd = pd.DataFrame(X, columns=names)
    pool, _, ypool, _ = train_test_split(xd, y, test_size=0.3, random_state=seed, stratify=y)
    xt, _, yt, _ = train_test_split(pool, ypool, test_size=0.25, random_state=seed, stratify=ypool)
    clf = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=seed, class_weight="balanced", n_jobs=1)
    want = clf.fit(xt, yt).predict_proba(pd.DataFrame(Xe, columns=names))[:, 1]
    assert np.allclose(rf_scores(X, y, Xe, names, 7), want)


def test_align_features_keeps_patients_with_features_in_risk_order_and_the_epoch():
    from analysis.pancan.check_r_core import align_features
    d = pd.DataFrame({"patient": ["P1", "P2", "P3"], "risk": [0.1, 0.2, 0.3]})
    d.attrs["epoch"] = 7
    F = pd.DataFrame({"f": [3.0, 1.0]}, index=["P3", "P1"])  # P2 has no image features (e.g. KIRC in HistoAtlas)
    d2, F2 = align_features(d, F)
    assert list(d2["patient"]) == ["P1", "P3"] and list(F2.index) == ["P1", "P3"]
    assert list(F2["f"]) == [1.0, 3.0] and d2.attrs["epoch"] == 7
