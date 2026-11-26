import numpy as np
import pandas as pd
import pytest

COMPS = ["tumour", "normal_epithelium", "stroma"]


def test_compartment_of_takes_the_longest_name():
    from analysis.pancan.check_e import compartment_of
    assert compartment_of("normal_epithelium_H_original_firstorder_Mean_mean", COMPS + ["normal"]) == \
        "normal_epithelium"
    assert compartment_of("stroma_E_original_glcm_Contrast_sd", COMPS) == "stroma"


def test_clean_drops_missing_constant_and_degenerate_and_z_scores():
    from analysis.pancan.check_e import clean
    rng = np.random.default_rng(0)
    n = 100
    X = pd.DataFrame({"good": rng.normal(5, 2, n), "mostly_missing": np.where(np.arange(n) < 20, 1.0, np.nan),
                      "constant": np.ones(n), "saturated": np.where(np.arange(n) < 60, 255.0, rng.normal(0, 1, n)),
                      "few_values": rng.integers(0, 5, n).astype(float),
                      "some_missing": np.where(np.arange(n) < 5, np.nan, rng.normal(0, 1, n))})
    Z, info = clean(X)
    assert list(Z.columns) == ["good", "some_missing"]
    assert info == {"features_in": 6, "dropped_missing": 1, "dropped_constant": 1, "dropped_degenerate": 2,
                    "features_tested": 2}
    assert np.allclose(Z.mean(), 0) and np.allclose(Z.std(ddof=0), 1) and Z.notna().all().all()


def _cohort(n=600, seed=0):
    rng = np.random.default_rng(seed)
    types = np.repeat(["A", "B", "C"], n // 3)
    base = {"A": 0.002, "B": 0.01, "C": 0.05}  # very different baseline hazards by type
    f1 = rng.normal(0, 1, n)
    hazard = np.array([base[t] for t in types]) * np.exp(0.5 * f1)
    time = rng.exponential(1 / hazard)
    cens = rng.uniform(0, np.quantile(time, 0.9), n)
    event = (time <= cens).astype(int)
    time = np.minimum(time, cens)
    type_only = np.array([{"A": 0.0, "B": 3.0, "C": 6.0}[t] for t in types]) + rng.normal(0, 0.3, n)
    Z = pd.DataFrame({"tumour_H_f1_mean": f1, "stroma_E_noise_mean": rng.normal(0, 1, n),
                      "stroma_H_typeonly_mean": type_only}, index=[f"P{i}" for i in range(n)])
    return Z, time, event, types


def test_cox_is_stratified_by_type_and_finds_the_real_feature():
    pytest.importorskip("lifelines")
    from analysis.pancan.check_e import cox_per_feature, per_compartment
    from analysis.pancan.verdicts import e_check
    Z, time, event, types = _cohort()
    cox = cox_per_feature(Z, time, event, types, COMPS).set_index("feature")
    assert cox.loc["tumour_H_f1_mean", "q"] < 1e-6 and cox.loc["tumour_H_f1_mean", "hr"] > 1.3
    assert cox.loc["stroma_E_noise_mean", "q"] > 0.05
    # a feature that only says which cancer type a patient has is not prognostic within type
    assert cox.loc["stroma_H_typeonly_mean", "q"] > 0.05
    assert e_check(cox["q"].dropna())
    pc = per_compartment(cox.reset_index())
    assert pc["tumour"]["n_q_below_0.05"] == 1 and pc["stroma"]["n_q_below_0.05"] == 0


def test_surrogate_finds_the_compartment_that_drives_the_risk():
    pytest.importorskip("sklearn")
    from analysis.pancan.check_e import surrogate
    rng = np.random.default_rng(1)
    n = 400
    Z = pd.DataFrame({"tumour_a_mean": rng.normal(0, 1, n), "stroma_b_mean": rng.normal(0, 1, n),
                      "normal_epithelium_c_mean": rng.normal(0, 1, n)})
    y = 2 * Z["tumour_a_mean"].to_numpy() + rng.normal(0, 0.3, n)
    s = surrogate(Z, y, COMPS, n_trees=200, n_repeats=5, n_jobs=1)
    assert s["test_r2"] > 0.7
    share = s["perm_share_by_compartment"]
    assert max(share, key=share.get) == "tumour" and share["tumour"] > 0.8


def test_load_table_aligns_features_by_name(tmp_path, monkeypatch):
    import analysis.pancan.check_e as ce
    monkeypatch.setattr(ce, "PANCAN", tmp_path)
    d = tmp_path / "pathomics_stroma" / "BLCA"
    d.mkdir(parents=True)
    np.savez(d / "s1.npz", feature_vector=np.array([1.0, 2.0]), feature_names=np.array(["tumour_x", "stroma_y"]),
             compartments=np.array(["tumour", "stroma"]))
    np.savez(d / "s2.npz", feature_vector=np.array([20.0, 10.0]), feature_names=np.array(["stroma_y", "tumour_x"]),
             compartments=np.array(["tumour", "stroma"]))
    rows = pd.DataFrame({"patient": ["P1", "P2", "P3"], "type": ["BLCA"] * 3,
                         "bag": ["/b/BLCA/s1.pt", "/b/BLCA/s2.pt", "/b/BLCA/s3.pt"]})
    X, comps, missing = ce.load_table(rows, "stroma")
    assert missing == ["P3"] and comps == ["tumour", "stroma"]
    assert X.loc["P1", "tumour_x"] == 1.0 and X.loc["P2", "tumour_x"] == 10.0 and X.loc["P2", "stroma_y"] == 20.0
