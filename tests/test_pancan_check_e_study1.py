import numpy as np
import pandas as pd

import pytest

from analysis.pancan.check_e_study1 import FEATURE_SETS, explains, load_risk, restrict, study1_patients


def test_explains_rejects_an_unknown_feature_set_before_loading_any_data(tmp_path):
    assert FEATURE_SETS == ("hovernet+tissue", "histoplus+tissue", "histoatlas")
    with pytest.raises(ValueError):
        explains(tmp_path, ["texture"])


def test_study1_patients_reads_the_modelled_list(tmp_path):
    f = tmp_path / "modelled_patients_blca.txt"
    f.write_text("TCGA-AA-0001\nTCGA-AA-0002\n\n")
    assert study1_patients(f) == ["TCGA-AA-0001", "TCGA-AA-0002"]


def test_restrict_keeps_only_listed_patients_and_aligns_the_cohort():
    F = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=["a", "b", "c"])
    c = pd.DataFrame({"pfi_time": [10, 20, 30], "pfi_event": [1, 0, 1], "type": ["BLCA"] * 3}, index=["a", "b", "c"])
    F2, c2 = restrict(F, c, ["c", "a", "z"])
    assert sorted(F2.index) == ["a", "c"] and list(F2.index) == list(c2.index)
    assert F2.loc["c", "x"] == 3.0


def test_load_risk_reads_patient_ids_and_mean_risk(tmp_path):
    f = tmp_path / "oob_risk_blca.npz"
    np.savez(f, patient_ids=np.array(["a", "b"]), mean_risk=np.array([0.1, -0.2]))
    r = load_risk(f)
    assert list(r.index) == ["a", "b"] and np.allclose(r.values, [0.1, -0.2])
