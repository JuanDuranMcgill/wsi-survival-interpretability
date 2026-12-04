import numpy as np
import pandas as pd

from analysis.pancan.check_e_cell import ALPHA, MODEL_RULE_DEADLINE, explains, keep_present, positive_control, prognostic_verdict


def test_rules_and_deadline_are_frozen():
    assert ALPHA == 0.025 and MODEL_RULE_DEADLINE == "2026-11-30"
    assert prognostic_verdict([0.3, 0.02]) and not prognostic_verdict([0.03])


def test_features_present_on_fewer_than_half_the_slides_are_dropped():
    F = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0], "b": [np.nan, np.nan, np.nan, 1.0]})
    assert list(keep_present(F).columns) == ["a"]


def test_explains_needs_the_real_r2_above_the_no_skill_95th_percentile():
    null = np.linspace(-0.05, 0.05, 20)
    assert explains(0.10, null) and not explains(0.04, null)


def test_positive_control_is_protective_lymphocytes_in_tumour():
    cox = pd.DataFrame({"feature": ["immune_density_tumour", "x"], "hr": [0.85, 1.2]})
    assert positive_control(cox, "hovernet") == {"feature": "immune_density_tumour", "hr": 0.85, "protective": True}


def test_declared_subsets_drop_true_20x_slides_or_kidney_types():
    # declared sensitivity analyses: without true-20x slides (mpp >= 0.4); HistoPLUS also without KIRC and KIRP
    from analysis.pancan.check_e_cell import in_subset
    types = np.array(["KIRC", "BRCA", "KIRP", "LUAD"])
    mpps = np.array([0.25, 0.50, 0.25, 0.25])
    assert in_subset(types, mpps, "all").tolist() == [True, True, True, True]
    assert in_subset(types, mpps, "no20x").tolist() == [True, False, True, True]
    assert in_subset(types, mpps, "nokidney").tolist() == [False, True, False, True]
